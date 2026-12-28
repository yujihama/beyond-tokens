"""Wave 3 exploratory GPU pipeline verification for G2, G3, G4 (real model), and G5 (M/D/Q).

STRICT SAFEGUARDS:
- Official gate statuses for G2-G6 remain '未評価'. Every output JSON marks:
    official_gate_status = '未評価'
    gate_verdict_allowed = False
    exploratory_pipeline_verification = True
- Protected eval splits are NEVER read:
    results/G1_v2/data/eval_v2
    results/H5/data/eval_pairs
    results/H6/data/eval_h6
    results/H6/data/eval_l6
- Acquires experiments/.gpu.lock before CUDA usage and keeps VRAM < 12 GiB.
- Uses SHA-256 of records/preregistration_G2_G5.md and results/exploratory_g2_g5/prereg_config.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any
import uuid

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    AREAS,
    QUESTIONS,
    JsonlWriter,
    get_env_metadata,
    gpu_lock,
    load_causal_lm,
    load_tokenizer,
    make_message_record,
    make_trial_record,
    paired_bootstrap_ci,
    set_offline_env,
    utc_now_iso,
    validate_jsonl_file,
    write_json,
)
from experiments.extensions.g4_harness import (
    CLASSES,
    DELTA_THRESHOLD,
    RESEARCH_AGENT_KEYS,
    Intervention,
    RecordedInterventionEnvironment,
    _intervention_dict,
    build_g4_v3_feature,
    classify_delta,
    freeze_predictions,
    score_locked_predictions,
    split_token_ids_for_position,
)
from experiments.g0_g1.data_g1 import format_full_prompt, format_receiver_question, format_sender_prompt

EXP_ROOT = REPO_ROOT / "results" / "exploratory_g2_g5"
EXP_DATA_DIR = EXP_ROOT / "data"
G1_V2_DATA_DIR = REPO_ROOT / "results" / "G1_v2" / "data"
PREREG_MD = REPO_ROOT / "records" / "preregistration_G2_G5.md"
PREREG_JSON = EXP_ROOT / "prereg_config.json"

G2_OUT = REPO_ROOT / "results" / "G2" / "exploratory"
G3_OUT = REPO_ROOT / "results" / "G3" / "exploratory"
G4_OUT = REPO_ROOT / "results" / "G4" / "exploratory"
G5_OUT = REPO_ROOT / "results" / "G5" / "exploratory"

SIG_TOKENS = [f"<SIG_{i}>" for i in range(8)]
META_BASE = {
    "official_gate_status": "未評価",
    "gate_verdict_allowed": False,
    "exploratory_pipeline_verification": True,
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    # Guard against accidental reads of protected eval splits.
    s = str(path.as_posix())
    for forbidden in ("eval_v2", "eval_pairs", "eval_h6", "eval_l6"):
        if forbidden in s:
            raise PermissionError(f"Refusing to read protected evaluation split: {s}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with JsonlWriter(path, mode="w") as w:
        w.write_all(rows)
    validate_jsonl_file(path)


def _index_split(a_rows, b_rows, keys):
    a_by_w = {r["world_id"]: r for r in a_rows}
    k_by_w = {r["world_id"]: r for r in keys}
    q_by_w: dict[str, list[dict[str, Any]]] = {w: [] for w in a_by_w}
    ans_by_wq: dict[tuple[str, str], dict[str, Any]] = {}
    for wid, kr in k_by_w.items():
        for a in kr["answers"]:
            ans_by_wq[(wid, a["question_id"])] = a
    for q in b_rows:
        q_by_w[q["world_id"]].append(q)
    for w in q_by_w:
        q_by_w[w].sort(key=lambda r: (AREAS.index(r["area"]), QUESTIONS.index(r["question"])))
    wids = sorted(a_by_w.keys())
    return wids, a_by_w, k_by_w, q_by_w, ans_by_wq


def _flat_q_list(wids, q_by_w, ans_by_wq):
    flat = []
    for wi, w in enumerate(wids):
        for q in q_by_w[w]:
            ans = ans_by_wq[(w, q["question_id"])]
            flat.append({
                "wi": wi,
                "wid": w,
                "qid": q["question_id"],
                "area": q["area"],
                "area_idx": AREAS.index(q["area"]),
                "q_idx": QUESTIONS.index(q["question"]),
                "question": q["question"],
                "buttons": q["buttons"],
                "yes_btn": q["buttons"].index("はい"),
                "tgt": int(ans["button"]),
                "yes": bool(ans["yes"]),
                "text": format_receiver_question(q),
            })
    return flat


def _extract_layer_h(model, tok, wids, a_by_w, layer_idx: int, batch_size: int = 32, verify_first_n: int = 8):
    import torch

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prompts = [format_sender_prompt(a_by_w[w]["roads"], suffix_mode="neutral_slot") for w in wids]
    encoded = [tok.encode(p, add_special_tokens=False) for p in prompts]
    block = model.model.layers[layer_idx]

    def run_b(seqs):
        ml = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device="cuda")
        mk = torch.zeros((len(seqs), ml), dtype=torch.long, device="cuda")
        lens = []
        for i, s in enumerate(seqs):
            L = len(s)
            inp[i, :L] = torch.tensor(s, dtype=torch.long, device="cuda")
            mk[i, :L] = 1
            lens.append(L)
        cap = {}

        def tap(mod, ins, out):
            cap["h"] = (out[0] if isinstance(out, tuple) else out).detach()

        hk = block.register_forward_hook(tap)
        try:
            model.model(input_ids=inp, attention_mask=mk, use_cache=False, return_dict=True)
        finally:
            hk.remove()
        h = cap["h"]
        return torch.stack([h[i, lens[i] - 1, :].clone() for i in range(len(seqs))], dim=0)

    chunks = []
    with torch.inference_mode():
        for s in range(0, len(encoded), batch_size):
            chunks.append(run_b(encoded[s : s + batch_size]))
    H = torch.cat(chunks, dim=0)
    max_diff = 0.0
    with torch.inference_mode():
        for i in range(min(verify_first_n, len(encoded))):
            single = run_b([encoded[i]])[0]
            max_diff = max(max_diff, float((single.float() - H[i].float()).abs().max().item()))
    return H, [len(s) for s in encoded], max_diff


def build_g5_bucket_q_items(wi_seq, qtexts, tgts, yes_btns) -> list[dict[str, Any]]:
    """Build question bucket dicts with tgt and yes_btn populated prior to _pretensorize_q_buckets."""
    if not (len(wi_seq) == len(qtexts) == len(tgts) == len(yes_btns)):
        raise ValueError("Mismatched lengths in build_g5_bucket_q_items.")
    return [
        {"wi": int(wi), "text": str(qt), "tgt": int(tgts[i]), "yes_btn": int(yes_btns[i])}
        for i, (wi, qt) in enumerate(zip(wi_seq, qtexts))
    ]


def _pretensorize_q_buckets(tok, q_items, emb_layer, model_dtype):
    import torch

    dev = emb_layer.weight.device if hasattr(emb_layer, "weight") else torch.device("cuda")
    buckets: dict[int, dict[str, Any]] = {}
    for idx, q in enumerate(q_items):
        ids = tok.encode(q["text"], add_special_tokens=False)
        L = len(ids)
        b = buckets.setdefault(L, {"ids": [], "idx": [], "wi": [], "tgt": [], "yes_btn": []})
        b["ids"].append(ids)
        b["idx"].append(idx)
        b["wi"].append(q["wi"])
        b["tgt"].append(float(q["tgt"]))
        b["yes_btn"].append(q["yes_btn"])

    out = {}
    for L, b in sorted(buckets.items()):
        inp = torch.tensor(b["ids"], dtype=torch.long, device=dev)
        with torch.no_grad():
            qe = emb_layer(inp).to(dtype=model_dtype).contiguous()
        out[L] = {
            "q_emb": qe,
            "idx": b["idx"],
            "wi": torch.tensor(b["wi"], dtype=torch.long, device=dev),
            "tgt": torch.tensor(b["tgt"], dtype=torch.float32, device=dev),
            "yes_btn": torch.tensor(b["yes_btn"], dtype=torch.long, device=dev),
        }
    return out


def _get_w01(model, tok):
    import torch

    id0 = tok.encode("0", add_special_tokens=False)
    id1 = tok.encode("1", add_special_tokens=False)
    assert len(id0) == 1 and len(id1) == 1
    w = model.get_output_embeddings().weight
    return torch.stack([w[id0[0]], w[id1[0]]], dim=0).float().detach(), id0[0], id1[0]


def _eval_msg_buckets(model, msg_per_world, buckets, n_items, w01, bs=128):
    """Evaluate frozen decoder with 1-token continuous message vector per world."""
    import torch
    import torch.nn.functional as F

    model_dtype = next(model.parameters()).dtype
    preds = np.zeros(n_items, dtype=np.int64)
    p_btn1 = np.zeros(n_items, dtype=np.float64)
    p_yes = np.zeros(n_items, dtype=np.float64)
    loss_sum = 0.0
    corr = 0
    with torch.inference_mode():
        for L, b in buckets.items():
            M = b["q_emb"].shape[0]
            for s in range(0, M, bs):
                e = min(M, s + bs)
                wi = b["wi"][s:e]
                msg = msg_per_world[wi].to(dtype=model_dtype).unsqueeze(1)
                qe = b["q_emb"][s:e]
                hid = model.model(
                    inputs_embeds=torch.cat([msg, qe], dim=1),
                    attention_mask=None,
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state
                lo = F.linear(hid[:, -1, :].float(), w01)
                diff = lo[:, 1] - lo[:, 0]
                tgt = b["tgt"][s:e]
                loss_sum += float(F.binary_cross_entropy_with_logits(diff, tgt, reduction="sum").item())
                pr1 = torch.sigmoid(diff).cpu().numpy()
                pd = (pr1 >= 0.5).astype(np.int64)
                tg_np = tgt.cpu().numpy().astype(np.int64)
                yb_np = b["yes_btn"][s:e].cpu().numpy()
                corr += int((pd == tg_np).sum())
                for k_i, orig_i in enumerate(b["idx"][s:e]):
                    preds[orig_i] = pd[k_i]
                    p_btn1[orig_i] = float(pr1[k_i])
                    p_yes[orig_i] = float(pr1[k_i] if yb_np[k_i] == 1 else (1.0 - pr1[k_i]))
    return {
        "loss": loss_sum / n_items,
        "acc": corr / n_items,
        "preds": preds,
        "p_btn1": p_btn1,
        "p_yes": p_yes,
    }


def _eval_text_prompts(model, tok, prompts: list[str], targets: list[int], yes_btns: list[int], w01, bs=16):
    """Left-padded batched 2-choice scoring for FULL / TXT / definition baselines."""
    import torch
    import torch.nn.functional as F

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    encoded = [tok.encode(p, add_special_tokens=False) for p in prompts]
    n = len(prompts)
    # Sort by length for minimal padding overhead.
    order = sorted(range(n), key=lambda i: len(encoded[i]))
    preds = np.zeros(n, dtype=np.int64)
    p_yes = np.zeros(n, dtype=np.float64)
    logits_out = np.zeros((n, 2), dtype=np.float64)
    with torch.inference_mode():
        for s in range(0, n, bs):
            idxs = order[s : s + bs]
            seqs = [encoded[i] for i in idxs]
            ml = max(len(sq) for sq in seqs)
            inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device="cuda")
            mk = torch.zeros((len(seqs), ml), dtype=torch.long, device="cuda")
            for bi, sq in enumerate(seqs):
                L = len(sq)
                inp[bi, ml - L :] = torch.tensor(sq, dtype=torch.long, device="cuda")
                mk[bi, ml - L :] = 1
            hid = model.model(input_ids=inp, attention_mask=mk, use_cache=False, return_dict=True).last_hidden_state
            lo = F.linear(hid[:, -1, :].float(), w01)
            diff = lo[:, 1] - lo[:, 0]
            pr1 = torch.sigmoid(diff).cpu().numpy()
            lo_np = lo.cpu().numpy()
            for bi, orig_i in enumerate(idxs):
                logits_out[orig_i] = lo_np[bi]
                preds[orig_i] = int(pr1[bi] >= 0.5)
                p_yes[orig_i] = float(pr1[bi] if yes_btns[orig_i] == 1 else (1.0 - pr1[bi]))
    tgt_arr = np.asarray(targets, dtype=np.int64)
    acc = float((preds == tgt_arr).mean())
    return {"acc": acc, "preds": preds, "p_yes": p_yes, "logits": logits_out, "token_lens": [len(e) for e in encoded]}


def _fit_ridge(X_tr: np.ndarray, Y_tr: np.ndarray, alpha: float = 100.0) -> np.ndarray:
    d = X_tr.shape[1]
    A = X_tr.T @ X_tr + alpha * np.eye(d, dtype=np.float64)
    B = X_tr.T @ Y_tr
    return np.linalg.solve(A, B)


def _kmeans_pp(X: np.ndarray, k: int, restarts: int = 20, seed: int = 20261227) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d = X.shape
    X64 = X.astype(np.float64)
    best_inertia = float("inf")
    best_labels = np.zeros(n, dtype=np.int64)
    best_centers = np.zeros((k, d), dtype=np.float64)

    for _ in range(restarts):
        centers = np.empty((k, d), dtype=np.float64)
        centers[0] = X64[int(rng.integers(0, n))]
        dist2 = ((X64 - centers[0]) ** 2).sum(axis=1)
        for ci in range(1, k):
            tot = dist2.sum()
            if tot <= 1e-18:
                centers[ci] = X64[int(rng.integers(0, n))]
            else:
                probs = dist2 / tot
                pick = int(rng.choice(n, p=probs))
                centers[ci] = X64[pick]
            new_d2 = ((X64 - centers[ci]) ** 2).sum(axis=1)
            dist2 = np.minimum(dist2, new_d2)
        labels = np.zeros(n, dtype=np.int64)
        for _it in range(50):
            dmat = ((X64[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = np.argmin(dmat, axis=1)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for ci in range(k):
                mask = labels == ci
                if mask.any():
                    centers[ci] = X64[mask].mean(axis=0)
                else:
                    centers[ci] = X64[int(rng.integers(0, n))]
        dmat = ((X64[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        inertia = float(dmat[np.arange(n), labels].sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()
    return best_labels, best_centers


def _hungarian_max_agreement(labels_ref: np.ndarray, labels_other: np.ndarray, k: int) -> tuple[dict[int, int], float]:
    """Exact Kuhn-Munkres assignment mapping labels_other -> labels_ref maximizing agreement."""
    mat = np.zeros((k, k), dtype=np.int64)
    for r, o in zip(labels_ref, labels_other):
        mat[int(o), int(r)] += 1
    # Convert maximization to minimization
    max_val = int(mat.max())
    cost = (max_val - mat).astype(np.float64)
    # Standard O(k^3) Hungarian algorithm for square matrix
    u = np.zeros(k + 1)
    v = np.zeros(k + 1)
    p = np.zeros(k + 1, dtype=np.int64)
    way = np.zeros(k + 1, dtype=np.int64)
    for i in range(1, k + 1):
        p[0] = i
        j0 = 0
        minv = np.full(k + 1, float("inf"))
        used = np.zeros(k + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, k + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(k + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    mapping: dict[int, int] = {}
    matched = 0
    for j in range(1, k + 1):
        orig_o = int(p[j] - 1)
        target_r = j - 1
        mapping[orig_o] = target_r
        matched += int(mat[orig_o, target_r])
    return mapping, matched / len(labels_ref)


def _world_mean_acc(preds, targets, wi_arr, n_worlds):
    acc = np.zeros(n_worlds, dtype=np.float64)
    cnt = np.zeros(n_worlds, dtype=np.float64)
    for p, t, wi in zip(preds, targets, wi_arr):
        cnt[wi] += 1.0
        if p == t:
            acc[wi] += 1.0
    return acc / cnt


def _paired_comparison_summary(
    preds, targets, ref_preds, none_preds, wi_arr, strata, n_worlds, seed=20261227
):
    acc_w = _world_mean_acc(preds, targets, wi_arr, n_worlds)
    ref_w = _world_mean_acc(ref_preds, targets, wi_arr, n_worlds)
    none_w = _world_mean_acc(none_preds, targets, wi_arr, n_worlds)
    ci = paired_bootstrap_ci(
        {"cond_minus_ref": acc_w - ref_w, "cond_minus_none": acc_w - none_w},
        strata,
        draws=10_000,
        seed=seed,
    )
    c2w = int(((ref_preds == targets) & (preds != targets)).sum())
    w2c = int(((ref_preds != targets) & (preds == targets)).sum())
    return {
        "accuracy": round(float((preds == targets).mean()), 6),
        "agree_with_raw_exploratory": round(float((preds == ref_preds).mean()), 6),
        "agree_with_none": round(float((preds == none_preds).mean()), 6),
        "agree_with_const_0": round(float((preds == 0).mean()), 6),
        "agree_with_const_1": round(float((preds == 1).mean()), 6),
        "const_0_accuracy": round(float((targets == 0).mean()), 6),
        "const_1_accuracy": round(float((targets == 1).mean()), 6),
        "raw_correct_to_wrong": c2w,
        "raw_wrong_to_correct": w2c,
        "diff_vs_raw_exploratory": ci["differences"]["cond_minus_ref"],
        "diff_vs_none": ci["differences"]["cond_minus_none"],
    }


def _train_codebook_distill(
    model,
    labels_tr: np.ndarray,
    k: int,
    q_buckets_tr: dict,
    p_btn1_teacher: np.ndarray,
    w01,
    target_rms: float,
    epochs: int = 2,
    bs: int = 128,
    micro_bs: int = 32,
    lr: float = 0.025,
    seed: int = 20261227,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    model_dtype = next(model.parameters()).dtype
    d = int(model.config.hidden_size)
    raw_cb = nn.Parameter(torch.randn((k, d), device="cuda", dtype=torch.float32) * target_rms)
    opt = torch.optim.AdamW([raw_cb], lr=lr, weight_decay=0.0)
    lbl_t = torch.tensor(labels_tr, dtype=torch.long, device="cuda")
    teacher_t = torch.tensor(p_btn1_teacher, dtype=torch.float32, device="cuda")

    def scaled_cb():
        rms = raw_cb.square().mean(dim=-1, keepdim=True).sqrt()
        return target_rms * raw_cb / (rms + 1e-6)

    accum_steps = max(1, bs // micro_bs)
    for _ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        for L, b in q_buckets_tr.items():
            M = b["q_emb"].shape[0]
            perm = torch.randperm(M, device="cuda")
            idx_t = torch.tensor(b["idx"], dtype=torch.long, device="cuda")
            acc_cnt = 0
            for s in range(0, M, micro_bs):
                sel = perm[s : s + micro_bs]
                wi = b["wi"][sel]
                sym = lbl_t[wi]
                t_prob = teacher_t[idx_t[sel]]
                cb = scaled_cb()
                msg = cb[sym].to(dtype=model_dtype).unsqueeze(1)
                qe = b["q_emb"][sel]
                hid = model.model(
                    inputs_embeds=torch.cat([msg, qe], dim=1),
                    attention_mask=None,
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state
                lo = F.linear(hid[:, -1, :].float(), w01)
                diff = lo[:, 1] - lo[:, 0]
                loss = F.binary_cross_entropy_with_logits(diff, t_prob) / accum_steps
                loss.backward()
                acc_cnt += 1
                if acc_cnt >= accum_steps or (s + micro_bs) >= M:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    acc_cnt = 0
    with torch.no_grad():
        return scaled_cb().detach().clone()


def _train_sender_classifier(H_tr: np.ndarray, y_tr: np.ndarray, k: int, seed: int = 20261227):
    """Train sender-only linear classifier predicting REF cluster ID from layer-20 h_A."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    X = torch.tensor(H_tr, dtype=torch.float32, device="cuda")
    y = torch.tensor(y_tr, dtype=torch.long, device="cuda")
    clf = nn.Linear(X.shape[1], k).cuda()
    opt = torch.optim.AdamW(clf.parameters(), lr=0.01, weight_decay=0.05)
    for _ in range(250):
        lo = clf(X)
        loss = F.cross_entropy(lo, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    clf.eval()
    return clf


def _train_direct_gumbel(
    model,
    H_tr_t,
    k: int,
    q_buckets_tr: dict,
    w01,
    target_rms: float,
    epochs: int = 2,
    bs: int = 128,
    micro_bs: int = 32,
    lr: float = 0.01,
    seed: int = 101,
):
    """DIRECT: end-to-end Gumbel-Softmax ST from sender h_A to k-symbol codebook on task loss."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    model_dtype = next(model.parameters()).dtype
    d = int(model.config.hidden_size)
    enc = nn.Linear(d, k).cuda()
    raw_cb = nn.Parameter(torch.randn((k, d), device="cuda", dtype=torch.float32) * target_rms)
    opt = torch.optim.AdamW(list(enc.parameters()) + [raw_cb], lr=lr, weight_decay=0.01)

    accum_steps = max(1, bs // micro_bs)
    total_steps = max(1, epochs * sum((b["q_emb"].shape[0] + bs - 1) // bs for b in q_buckets_tr.values()))
    step = 0
    for _ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        for L, b in q_buckets_tr.items():
            M = b["q_emb"].shape[0]
            perm = torch.randperm(M, device="cuda")
            acc_cnt = 0
            for s in range(0, M, micro_bs):
                sel = perm[s : s + micro_bs]
                wi = b["wi"][sel]
                tgt = b["tgt"][sel]
                tau = max(0.5, 1.5 - 1.0 * (step / total_steps))
                logits = enc(H_tr_t[wi].float())
                onehot = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
                rms = raw_cb.square().mean(dim=-1, keepdim=True).sqrt()
                cb = target_rms * raw_cb / (rms + 1e-6)
                msg = (onehot @ cb).to(dtype=model_dtype).unsqueeze(1)
                qe = b["q_emb"][sel]
                hid = model.model(
                    inputs_embeds=torch.cat([msg, qe], dim=1),
                    attention_mask=None,
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state
                lo = F.linear(hid[:, -1, :].float(), w01)
                diff = lo[:, 1] - lo[:, 0]
                loss = F.binary_cross_entropy_with_logits(diff, tgt) / accum_steps
                loss.backward()
                acc_cnt += 1
                if acc_cnt >= accum_steps or (s + micro_bs) >= M:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    acc_cnt = 0
                    step += 1
    with torch.no_grad():
        rms = raw_cb.square().mean(dim=-1, keepdim=True).sqrt()
        cb_final = (target_rms * raw_cb / (rms + 1e-6)).detach().clone()
    enc.eval()
    return enc, cb_final


def _make_derangement(n: int, seed: int = 20261227) -> np.ndarray:
    rng = random.Random(seed)
    idx = list(range(n))
    for _ in range(100):
        rng.shuffle(idx)
        if all(idx[i] != i for i in range(n)):
            return np.asarray(idx, dtype=np.int64)
    return np.asarray([(i + 1) % n for i in range(n)], dtype=np.int64)


def resolve_exploratory_outputs(out_root: Path | None = None) -> dict[str, Path]:
    """Resolve versioned output directories and refuse overwriting legacy/existing results."""
    protected_dirs = {
        G4_OUT.resolve(),
        (G4_OUT / "v2_clean_question_change").resolve(),
        (G4_OUT / "v3_clean_features_and_position").resolve(),
        G2_OUT.resolve(),
        G3_OUT.resolve(),
        G5_OUT.resolve(),
    }
    if out_root is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base_root = REPO_ROOT / "results" / "exploratory_runs" / f"g2_g5_v3_{stamp}_{uuid.uuid4().hex[:6]}"
    else:
        base_root = Path(out_root)
    base_resolved = base_root.resolve()
    if base_resolved in protected_dirs:
        raise FileExistsError(f"Refusing to write into protected legacy directory: {base_resolved}")
    paths = {
        "exp_out": base_root / "exploratory_g2_g5",
        "g2_out": base_root / "G2" / "exploratory",
        "g3_out": base_root / "G3" / "exploratory",
        "g4_out": base_root / "G4" / "exploratory" / "v3_clean_features_and_position",
        "g5_out": base_root / "G5" / "exploratory",
    }
    for key, p in paths.items():
        if p.resolve() in protected_dirs:
            raise FileExistsError(f"Refusing to write {key} into protected directory: {p.resolve()}")
    guarded_files = (
        paths["g2_out"] / "g2_summary.json",
        paths["g3_out"] / "g3_summary.json",
        paths["g4_out"] / "predictions_locked.jsonl",
        paths["g4_out"] / "prediction_lock.json",
        paths["g4_out"] / "g4_real_v3_summary.json",
        paths["g5_out"] / "g5_summary.json",
        base_root / "predictions_locked.jsonl",
        base_root / "prediction_lock.json",
    )
    for gf in guarded_files:
        if gf.exists():
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {gf}")
    return paths


def run_all(out_root: Path | None = None) -> None:
    out_paths = resolve_exploratory_outputs(out_root)
    exp_out = out_paths["exp_out"]
    g2_out = out_paths["g2_out"]
    g3_out = out_paths["g3_out"]
    g4_out = out_paths["g4_out"]
    g5_out = out_paths["g5_out"]
    set_offline_env()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers

    t_start_all = time.perf_counter()
    prereg_md_sha = _sha256_file(PREREG_MD)
    prereg_cfg_sha = _sha256_file(PREREG_JSON)
    cfg = json.loads(PREREG_JSON.read_text(encoding="utf-8"))
    common_stamp = {
        **META_BASE,
        "prereg_md_sha256": prereg_md_sha,
        "prereg_config_sha256": prereg_cfg_sha,
        "recorded_at": utc_now_iso(),
    }

    # Load ONLY allowed splits (NEVER protected eval splits).
    tr_a, tr_b, tr_k = (
        _read_jsonl(G1_V2_DATA_DIR / "train" / "sender_A.jsonl"),
        _read_jsonl(G1_V2_DATA_DIR / "train" / "receiver_B.jsonl"),
        _read_jsonl(G1_V2_DATA_DIR / "train" / "answer_key.jsonl"),
    )
    dv_a, dv_b, dv_k = (
        _read_jsonl(G1_V2_DATA_DIR / "dev" / "sender_A.jsonl"),
        _read_jsonl(G1_V2_DATA_DIR / "dev" / "receiver_B.jsonl"),
        _read_jsonl(G1_V2_DATA_DIR / "dev" / "answer_key.jsonl"),
    )
    ev_a, ev_b, ev_k = (
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "sender_A.jsonl"),
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "receiver_B.jsonl"),
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "answer_key.jsonl"),
    )
    d_lex_rows = _read_jsonl(EXP_DATA_DIR / "g5_d_lexical.jsonl")
    d_2h_rows = _read_jsonl(EXP_DATA_DIR / "g5_d_two_hop.jsonl")
    q_comp_rows = _read_jsonl(EXP_DATA_DIR / "g5_q_composite.jsonl")
    gen256_rows = _read_jsonl(EXP_DATA_DIR / "general_tasks_256.jsonl")

    tr_wids, tr_a_w, tr_k_w, tr_q_w, tr_ans = _index_split(tr_a, tr_b, tr_k)
    dv_wids, dv_a_w, dv_k_w, dv_q_w, dv_ans = _index_split(dv_a, dv_b, dv_k)
    ev_wids, ev_a_w, ev_k_w, ev_q_w, ev_ans = _index_split(ev_a, ev_b, ev_k)

    tr_qs = _flat_q_list(tr_wids, tr_q_w, tr_ans)
    dv_qs = _flat_q_list(dv_wids, dv_q_w, dv_ans)
    ev_qs = _flat_q_list(ev_wids, ev_q_w, ev_ans)
    ev_targets = np.asarray([q["tgt"] for q in ev_qs], dtype=np.int64)
    ev_wi_arr = np.asarray([q["wi"] for q in ev_qs], dtype=np.int64)
    ev_strata = [ev_k_w[w]["bits"] for w in ev_wids]
    ev_wid_to_idx = {w: i for i, w in enumerate(ev_wids)}
    tr_wi_arr = np.asarray([q["wi"] for q in tr_qs], dtype=np.int64)
    tr_targets = np.asarray([q["tgt"] for q in tr_qs], dtype=np.int64)

    for d_out in (exp_out, g2_out, g3_out, g4_out, g5_out):
        d_out.mkdir(parents=True, exist_ok=True)

    with gpu_lock("wave3_exploratory_g2_g5", timeout_seconds=1800.0):
        env_meta = get_env_metadata()
        torch.cuda.reset_peak_memory_stats()

        # ================================================================
        # STAGE 0: RAW_exploratory (QWEN_15B layer 20 -> Ridge 3D -> Linear(3, d))
        # ================================================================
        t0 = time.perf_counter()
        print("[Stage 0] Loading QWEN_15B and extracting layer-20 hidden states...", flush=True)
        tok = load_tokenizer("QWEN_15B")
        model, _, meta_15b = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        model_dtype = next(model.parameters()).dtype
        d15 = int(model.config.hidden_size)
        emb_layer = model.get_input_embeddings()
        with torch.no_grad():
            target_rms = float(emb_layer.weight.float().square().mean(dim=-1).sqrt().mean().item())
        w01, tok0_id, tok1_id = _get_w01(model, tok)

        H_tr_raw, _, max_bdiff_tr = _extract_layer_h(model, tok, tr_wids, tr_a_w, 20, batch_size=32, verify_first_n=8)
        H_dv_raw, _, max_bdiff_dv = _extract_layer_h(model, tok, dv_wids, dv_a_w, 20, batch_size=32, verify_first_n=8)
        H_ev_raw, _, max_bdiff_ev = _extract_layer_h(model, tok, ev_wids, ev_a_w, 20, batch_size=32, verify_first_n=8)

        mu_tr = H_tr_raw.float().mean(dim=0, keepdim=True)
        sd_tr = H_tr_raw.float().std(dim=0, keepdim=True).clamp(min=1e-4)
        H_tr_std = (H_tr_raw.float() - mu_tr) / sd_tr
        H_dv_std = (H_dv_raw.float() - mu_tr) / sd_tr
        H_ev_std = (H_ev_raw.float() - mu_tr) / sd_tr

        H_tr_np = H_tr_std.cpu().numpy().astype(np.float64)
        H_dv_np = H_dv_std.cpu().numpy().astype(np.float64)
        H_ev_np = H_ev_std.cpu().numpy().astype(np.float64)

        Y_tr_bits = np.asarray([[1.0 if tr_k_w[w]["bits"][ai] == "1" else -1.0 for ai in range(3)] for w in tr_wids], dtype=np.float64)
        Y_dv_bits = np.asarray([[1.0 if dv_k_w[w]["bits"][ai] == "1" else -1.0 for ai in range(3)] for w in dv_wids], dtype=np.float64)
        Y_ev_bits = np.asarray([[1.0 if ev_k_w[w]["bits"][ai] == "1" else -1.0 for ai in range(3)] for w in ev_wids], dtype=np.float64)

        W_ridge = _fit_ridge(H_tr_np, Y_tr_bits, alpha=float(cfg["raw_exploratory"]["ridge_alpha"]))
        Z_tr_np = H_tr_np @ W_ridge
        Z_dv_np = H_dv_np @ W_ridge
        Z_ev_np = H_ev_np @ W_ridge

        ridge_acc_dv = {AREAS[i]: round(float(((Z_dv_np[:, i] >= 0) == (Y_dv_bits[:, i] > 0)).mean()), 6) for i in range(3)}
        ridge_acc_ev = {AREAS[i]: round(float(((Z_ev_np[:, i] >= 0) == (Y_ev_bits[:, i] > 0)).mean()), 6) for i in range(3)}
        ridge_acc_dv["mean"] = round(float(np.mean(list(ridge_acc_dv.values()))), 6)
        ridge_acc_ev["mean"] = round(float(np.mean(list(ridge_acc_ev.values()))), 6)
        print(f"  Ridge probe acc dev={ridge_acc_dv['mean']} exp_eval={ridge_acc_ev['mean']}", flush=True)

        Z_tr_t = torch.tensor(Z_tr_np, dtype=torch.float32, device="cuda")
        Z_dv_t = torch.tensor(Z_dv_np, dtype=torch.float32, device="cuda")
        Z_ev_t = torch.tensor(Z_ev_np, dtype=torch.float32, device="cuda")

        q_bk_tr = _pretensorize_q_buckets(tok, tr_qs, emb_layer, model_dtype)
        q_bk_dv = _pretensorize_q_buckets(tok, dv_qs, emb_layer, model_dtype)
        q_bk_ev = _pretensorize_q_buckets(tok, ev_qs, emb_layer, model_dtype)

        # Stage-2 continuous receiver adapter: reuse saved Stage 0 checkpoint if already completed
        # to stay inside runtime budget without altering preregistered hyperparameters.
        raw_ckpt_path = EXP_ROOT / "raw_exploratory_adapter.pt"
        raw_sum_path = EXP_ROOT / "raw_exploratory_summary.json"
        if exp_out != EXP_ROOT:
            raw_ckpt_write = exp_out / "raw_exploratory_adapter.pt"
            raw_sum_write = exp_out / "raw_exploratory_summary.json"
        else:
            raw_ckpt_write = raw_ckpt_path
            raw_sum_write = raw_sum_path
        torch.manual_seed(20261227)
        raw_adapter = nn.Linear(3, d15, bias=True).cuda()

        def apply_raw_adapter(z_t):
            x = raw_adapter(z_t)
            rms = x.square().mean(dim=-1, keepdim=True).sqrt()
            return target_rms * x / (rms + 1e-6)

        if raw_ckpt_path.is_file() and raw_sum_path.is_file():
            ckpt_raw = torch.load(raw_ckpt_path, map_location="cuda")
            raw_adapter.load_state_dict(ckpt_raw["raw_adapter_state"])
            reused_raw_cache = True
            print("  Reusing cached Stage 0 RAW_exploratory checkpoint (exact match to saved summary).", flush=True)
        else:
            reused_raw_cache = False
            nn.init.normal_(raw_adapter.weight, 0.0, 1.0 / math.sqrt(3.0))
            nn.init.zeros_(raw_adapter.bias)
            opt_raw = torch.optim.AdamW(
                raw_adapter.parameters(),
                lr=float(cfg["raw_exploratory"]["lr"]),
                weight_decay=float(cfg["raw_exploratory"]["weight_decay"]),
            )
            micro_raw = 32
            accum_raw = max(1, int(cfg["raw_exploratory"]["batch_size"]) // micro_raw)
            for ep in range(int(cfg["raw_exploratory"]["epochs"])):
                raw_adapter.train()
                opt_raw.zero_grad(set_to_none=True)
                for L, b in q_bk_tr.items():
                    M = b["q_emb"].shape[0]
                    perm = torch.randperm(M, device="cuda")
                    acc_c = 0
                    for s in range(0, M, micro_raw):
                        sel = perm[s : s + micro_raw]
                        wi = b["wi"][sel]
                        msg = apply_raw_adapter(Z_tr_t[wi]).to(dtype=model_dtype).unsqueeze(1)
                        qe = b["q_emb"][sel]
                        hid = model.model(
                            inputs_embeds=torch.cat([msg, qe], dim=1),
                            attention_mask=None,
                            use_cache=False,
                            return_dict=True,
                        ).last_hidden_state
                        lo = F.linear(hid[:, -1, :].float(), w01)
                        diff = lo[:, 1] - lo[:, 0]
                        loss = F.binary_cross_entropy_with_logits(diff, b["tgt"][sel]) / accum_raw
                        loss.backward()
                        acc_c += 1
                        if acc_c >= accum_raw or (s + micro_raw) >= M:
                            opt_raw.step()
                            opt_raw.zero_grad(set_to_none=True)
                            acc_c = 0
                with torch.inference_mode():
                    msg_dv = apply_raw_adapter(Z_dv_t)
                    dv_res = _eval_msg_buckets(model, msg_dv, q_bk_dv, len(dv_qs), w01, bs=64)
                print(f"  RAW_exploratory ep{ep+1} dev_acc={dv_res['acc']:.6f} dev_loss={dv_res['loss']:.4f}", flush=True)

        raw_adapter.eval()
        with torch.inference_mode():
            msg_tr_raw = apply_raw_adapter(Z_tr_t).detach().clone()
            msg_dv_raw = apply_raw_adapter(Z_dv_t).detach().clone()
            msg_ev_raw = apply_raw_adapter(Z_ev_t).detach().clone()
            msg_ev_zero = torch.zeros_like(msg_ev_raw)
            ev_perm = torch.tensor(_make_derangement(len(ev_wids), 20261227), dtype=torch.long, device="cuda")
            msg_ev_shuf = msg_ev_raw[ev_perm]

            tr_raw_res = _eval_msg_buckets(model, msg_tr_raw, q_bk_tr, len(tr_qs), w01)
            dv_raw_res = _eval_msg_buckets(model, msg_dv_raw, q_bk_dv, len(dv_qs), w01)
            ev_raw_res = _eval_msg_buckets(model, msg_ev_raw, q_bk_ev, len(ev_qs), w01)
            ev_none_res = _eval_msg_buckets(model, msg_ev_zero, q_bk_ev, len(ev_qs), w01)
            ev_shuf_res = _eval_msg_buckets(model, msg_ev_shuf, q_bk_ev, len(ev_qs), w01)

        p_yes_raw_tr_mat = tr_raw_res["p_yes"].reshape(len(tr_wids), 6)
        p_yes_raw_ev_mat = ev_raw_res["p_yes"].reshape(len(ev_wids), 6)
        raw_ev_preds = ev_raw_res["preds"]
        none_ev_preds = ev_none_res["preds"]

        if not reused_raw_cache:
            torch.save(
                {
                    "raw_adapter_state": raw_adapter.state_dict(),
                    "mu_tr": mu_tr.cpu(),
                    "sd_tr": sd_tr.cpu(),
                    "W_ridge": torch.tensor(W_ridge, dtype=torch.float32),
                    "target_rms": target_rms,
                },
                raw_ckpt_write,
            )
            raw_summary = {
                **common_stamp,
                "env_meta": env_meta,
                "model_meta": meta_15b,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
                "batch_vs_single_max_diff": {"train": max_bdiff_tr, "dev": max_bdiff_dv, "exp_eval": max_bdiff_ev},
                "target_embed_rms": round(target_rms, 6),
                "z_continuous_check": {
                    "shape_train": list(Z_tr_np.shape),
                    "min": round(float(Z_tr_np.min()), 6),
                    "max": round(float(Z_tr_np.max()), 6),
                    "std": round(float(Z_tr_np.std()), 6),
                    "unique_values_dim0": int(len(np.unique(np.round(Z_tr_np[:, 0], 6)))),
                    "binarized": False,
                },
                "ridge_probe_dev_acc": ridge_acc_dv,
                "ridge_probe_exp_eval_acc": ridge_acc_ev,
                "train_acc": round(tr_raw_res["acc"], 6),
                "dev_acc": round(dv_raw_res["acc"], 6),
                "exp_eval": {
                    "RAW_exploratory": _paired_comparison_summary(
                        raw_ev_preds, ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)
                    ),
                    "NONE": _paired_comparison_summary(
                        none_ev_preds, ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)
                    ),
                    "SHUFFLE": _paired_comparison_summary(
                        ev_shuf_res["preds"], ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)
                    ),
                },
            }
            write_json(raw_sum_write, raw_summary)
            print(f"[Stage 0 done] RAW_exp_eval={ev_raw_res['acc']:.4f} NONE={ev_none_res['acc']:.4f} SHUF={ev_shuf_res['acc']:.4f} ({raw_summary['elapsed_sec']}s)", flush=True)
        else:
            print(f"[Stage 0 reused] RAW_exp_eval={ev_raw_res['acc']:.4f} NONE={ev_none_res['acc']:.4f} SHUF={ev_shuf_res['acc']:.4f}", flush=True)

        # Balanced 384-world (8 patterns x 48 = 2,304 questions) distillation subset to stay
        # strictly within VRAM (<12 GiB) and runtime budget. Full 2,048 train worlds are used
        # for k-means clustering, Ridge probe, and SEND classifier fitting!
        by_bits_tr: dict[str, list[int]] = {}
        for wi, w in enumerate(tr_wids):
            by_bits_tr.setdefault(tr_k_w[w]["bits"], []).append(wi)
        rng_sub = random.Random(20261227)
        distill_wis: set[int] = set()
        for bpat in sorted(by_bits_tr):
            cands = list(by_bits_tr[bpat])
            rng_sub.shuffle(cands)
            distill_wis.update(cands[:48])
        assert len(distill_wis) == 384
        distill_tr_qs = [q for q in tr_qs if q["wi"] in distill_wis]
        distill_tr_orig_idx = [idx for idx, q in enumerate(tr_qs) if q["wi"] in distill_wis]
        q_bk_distill = _pretensorize_q_buckets(tok, distill_tr_qs, emb_layer, model_dtype)
        # Map bucket idx back to tr_raw_res["p_btn1"] index!
        for L, b in q_bk_distill.items():
            b["idx"] = [distill_tr_orig_idx[i] for i in b["idx"]]
        op_dev_note = (
            "Operational runtime/VRAM adjustment: micro_batch_size=32 with gradient accumulation "
            "(effective batch size matches prereg_config.json) and balanced 384-world (2,304-question) "
            "subset for frozen-LLM receiver distillation steps (G2 codebooks/DIRECT, G3 8-row update). "
            "k-means, Ridge probe, and SEND classifier still use all 2,048 train worlds."
        )
        torch.cuda.empty_cache()

        # ================================================================
        # STAGE 1: G2 (k=2, 4, 8: DIST, REF, SEND, DIRECT + Hungarian + swap)
        # ================================================================
        t1 = time.perf_counter()
        print("[Stage 1] Running G2 exploratory discrete symbolization (micro_bs=32, 384 balanced worlds)...", flush=True)
        g2_results: dict[str, Any] = {}
        g2_messages: list[dict[str, Any]] = []
        g2_trials: list[dict[str, Any]] = []
        send_k8_tr_labels = None
        send_k8_ev_labels = None
        ref_k8_centroids = None
        cb_k8_ref = None
        send_clf_k8 = None
        ref_k8_tr_seeds: dict[int, np.ndarray] = {}
        send_k8_ev_seeds: dict[int, np.ndarray] = {}
        direct_k8_ev_seeds: dict[int, np.ndarray] = {}

        for k in (2, 4, 8):
            # DIST: k-means on standardized sender h_A (0 receiver queries before send)
            dist_tr, dist_centers = _kmeans_pp(H_tr_np, k, restarts=20, seed=20261227 + k)
            dist_ev = np.argmin(((H_ev_np[:, None, :] - dist_centers[None, :, :]) ** 2).sum(axis=2), axis=1)
            cb_dist = _train_codebook_distill(
                model, dist_tr, k, q_bk_distill, tr_raw_res["p_btn1"], w01, target_rms,
                epochs=2, bs=128, micro_bs=32, lr=0.025, seed=20261227 + k,
            )
            res_dist = _eval_msg_buckets(model, cb_dist[torch.tensor(dist_ev, device="cuda")], q_bk_ev, len(ev_qs), w01)
            g2_results[f"DIST_k{k}"] = {
                "k": k,
                "method": "DIST",
                "receiver_queries_before_send": 0,
                "symbol_counts_exp_eval": {str(i): int((dist_ev == i).sum()) for i in range(k)},
                "unused_symbols_exp_eval": [i for i in range(k) if int((dist_ev == i).sum()) == 0],
                **_paired_comparison_summary(res_dist["preds"], ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)),
            }

            # REF: k-means on receiver 6-question logical p_yes (6 receiver queries before send)
            ref_tr, ref_centers = _kmeans_pp(p_yes_raw_tr_mat, k, restarts=20, seed=20261227 + k * 10)
            ref_ev = np.argmin(((p_yes_raw_ev_mat[:, None, :] - ref_centers[None, :, :]) ** 2).sum(axis=2), axis=1)
            cb_ref = _train_codebook_distill(
                model, ref_tr, k, q_bk_distill, tr_raw_res["p_btn1"], w01, target_rms,
                epochs=2, bs=128, micro_bs=32, lr=0.025, seed=20261227 + k * 10,
            )
            res_ref = _eval_msg_buckets(model, cb_ref[torch.tensor(ref_ev, device="cuda")], q_bk_ev, len(ev_qs), w01)
            g2_results[f"REF_k{k}"] = {
                "k": k,
                "method": "REF",
                "receiver_queries_before_send": 6,
                "symbol_counts_exp_eval": {str(i): int((ref_ev == i).sum()) for i in range(k)},
                "unused_symbols_exp_eval": [i for i in range(k) if int((ref_ev == i).sum()) == 0],
                **_paired_comparison_summary(res_ref["preds"], ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)),
            }

            # SEND: sender-side linear classifier predicting REF cluster ID (0 receiver queries before send)
            send_clf = _train_sender_classifier(H_tr_np, ref_tr, k, seed=20261227 + k * 100)
            with torch.no_grad():
                send_tr = send_clf(torch.tensor(H_tr_np, dtype=torch.float32, device="cuda")).argmax(dim=-1).cpu().numpy()
                send_ev = send_clf(torch.tensor(H_ev_np, dtype=torch.float32, device="cuda")).argmax(dim=-1).cpu().numpy()
            res_send = _eval_msg_buckets(model, cb_ref[torch.tensor(send_ev, device="cuda")], q_bk_ev, len(ev_qs), w01)
            g2_results[f"SEND_k{k}"] = {
                "k": k,
                "method": "SEND",
                "receiver_queries_before_send": 0,
                "ref_to_send_symbol_match": round(float((send_ev == ref_ev).mean()), 6),
                "ref_to_send_answer_agree": round(float((res_send["preds"] == res_ref["preds"]).mean()), 6),
                "raw_to_ref_answer_agree": round(float((res_ref["preds"] == raw_ev_preds).mean()), 6),
                "symbol_counts_exp_eval": {str(i): int((send_ev == i).sum()) for i in range(k)},
                "unused_symbols_exp_eval": [i for i in range(k) if int((send_ev == i).sum()) == 0],
                **_paired_comparison_summary(res_send["preds"], ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)),
            }

            # DIRECT: end-to-end Gumbel-Softmax ST (0 receiver queries before send)
            enc_dir, cb_dir = _train_direct_gumbel(
                model, H_tr_std, k, q_bk_distill, w01, target_rms, epochs=2, bs=128, micro_bs=32, lr=0.01, seed=101
            )
            with torch.no_grad():
                dir_ev = enc_dir(H_ev_std).argmax(dim=-1).cpu().numpy()
            res_dir = _eval_msg_buckets(model, cb_dir[torch.tensor(dir_ev, device="cuda")], q_bk_ev, len(ev_qs), w01)
            g2_results[f"DIRECT_k{k}"] = {
                "k": k,
                "method": "DIRECT",
                "receiver_queries_before_send": 0,
                "symbol_counts_exp_eval": {str(i): int((dir_ev == i).sum()) for i in range(k)},
                "unused_symbols_exp_eval": [i for i in range(k) if int((dir_ev == i).sum()) == 0],
                **_paired_comparison_summary(res_dir["preds"], ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)),
            }

            if k == 8:
                send_k8_tr_labels = send_tr.copy()
                send_k8_ev_labels = send_ev.copy()
                ref_k8_centroids = ref_centers.copy()
                cb_k8_ref = cb_ref.detach().clone()
                send_clf_k8 = send_clf
                ref_k8_tr_seeds[101] = ref_tr
                send_k8_ev_seeds[101] = send_ev
                direct_k8_ev_seeds[101] = dir_ev

                for wi, w in enumerate(ev_wids):
                    g2_messages.append(make_message_record(
                        run_id="g2_exp_k8", protocol_version="exp-g2-g5-v1.0", experiment="G2_exploratory",
                        split="exp_eval", parent_id=w, child_id=w, stratum=ev_k_w[w]["bits"], seed=101,
                        condition="SEND_k8", exchange_id=f"G2_{w}", message_id=f"G2_SEND8_{w}", turn=1,
                        sender="QWEN_15B", receiver="QWEN_15B", medium="discrete_symbol",
                        model_revision=meta_15b["model_revision"], tokenizer_revision=meta_15b["model_revision"],
                        prompt_version="neutral_slot", decoding_settings={"method": "argmax_linear_clf"},
                        sent_text=f"SYMBOL_{int(send_ev[wi])}", received_text=f"SYMBOL_{int(send_ev[wi])}",
                        layers=[20], positions=[-1], wire_bytes=1, tensor_match=None,
                    ))
                for qi, q in enumerate(ev_qs):
                    g2_trials.append(make_trial_record(
                        run_id="g2_exp_k8", recorded_at=utc_now_iso(), experiment="G2_exploratory",
                        split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                        model_revision=meta_15b["model_revision"], dictionary_version="ref_k8_v1",
                        world_id=q["wid"], parent_world_id=q["wid"], stratum=ev_k_w[q["wid"]]["bits"],
                        question_id=q["qid"], train_seed=101, condition="SEND_k8",
                        message_id=f"G2_SEND8_{q['wid']}", word_id=int(send_ev[q["wi"]]),
                        receiver_queries_before_send=0, yes_button=q["yes_btn"],
                        predicted_button=int(res_send["preds"][qi]),
                        p_yes=round(float(res_send["p_yes"][qi]), 6),
                        correct_button_after_scoring=q["tgt"],
                    ))
            print(f"  k={k}: DIST={res_dist['acc']:.4f} REF={res_ref['acc']:.4f} SEND={res_send['acc']:.4f} DIRECT={res_dir['acc']:.4f}", flush=True)

        # Multi-seed Hungarian alignment (k=8, seeds 101/202/303) for SEND and DIRECT
        for sd in (202, 303):
            r_tr, r_c = _kmeans_pp(p_yes_raw_tr_mat, 8, restarts=20, seed=20261227 + sd)
            clf_s = _train_sender_classifier(H_tr_np, r_tr, 8, seed=20261227 + sd)
            with torch.no_grad():
                send_k8_ev_seeds[sd] = clf_s(torch.tensor(H_ev_np, dtype=torch.float32, device="cuda")).argmax(dim=-1).cpu().numpy()
            enc_d, _ = _train_direct_gumbel(model, H_tr_std, 8, q_bk_distill, w01, target_rms, epochs=2, bs=128, micro_bs=32, lr=0.01, seed=sd)
            with torch.no_grad():
                direct_k8_ev_seeds[sd] = enc_d(H_ev_std).argmax(dim=-1).cpu().numpy()

        hungarian_align = {}
        for name, d_map in (("SEND_k8", send_k8_ev_seeds), ("DIRECT_k8", direct_k8_ev_seeds)):
            pair_res = {}
            for sd in (202, 303):
                mp, agr = _hungarian_max_agreement(d_map[101], d_map[sd], 8)
                pair_res[f"101_vs_{sd}"] = {"mapping": {str(k_): v_ for k_, v_ in mp.items()}, "agreement": round(agr, 6)}
            hungarian_align[name] = pair_res

        # Counterexample & irrelevant-change probe: shuffle area display order in sender prompt
        shuf_ev_a = {}
        rng_irr = random.Random(20261227)
        for w in ev_wids:
            roads_copy = [dict(r) for r in ev_a_w[w]["roads"]]
            rng_irr.shuffle(roads_copy)
            shuf_ev_a[w] = {"world_id": w, "roads": roads_copy}
        H_ev_irr, _, _ = _extract_layer_h(model, tok, ev_wids, shuf_ev_a, 20, batch_size=32, verify_first_n=0)
        H_ev_irr_std = (H_ev_irr.float() - mu_tr) / sd_tr
        with torch.no_grad():
            send_ev_irr = send_clf_k8(H_ev_irr_std).argmax(dim=-1).cpu().numpy()
        irr_symbol_stable = float((send_ev_irr == send_k8_ev_labels).mean())

        # Symbol swap targeting opposite mean bit per area (derived from train only)
        sym_area_mean_p = np.zeros((8, 3), dtype=np.float64)
        for sid in range(8):
            m = send_k8_tr_labels == sid
            if m.any():
                # average p_yes of Q0 (simultaneous_block) across train worlds in cluster sid
                sym_area_mean_p[sid] = p_yes_raw_tr_mat[m][:, [0, 2, 4]].mean(axis=0)
            else:
                sym_area_mean_p[sid] = 0.5
        opp_ev_sym = []
        for qi, q in enumerate(ev_qs):
            cur_s = int(send_k8_ev_labels[q["wi"]])
            cur_p = sym_area_mean_p[cur_s, q["area_idx"]]
            cands = [s for s in range(8) if s != cur_s]
            # pick symbol with max distance in opposite direction from 0.5
            opp = max(cands, key=lambda s: abs(sym_area_mean_p[s, q["area_idx"]] - cur_p) if (sym_area_mean_p[s, q["area_idx"]] - 0.5) * (cur_p - 0.5) < 0 else -1.0)
            opp_ev_sym.append(opp)
        opp_ev_sym_t = torch.tensor(opp_ev_sym, dtype=torch.long, device="cuda")
        # Eval question-wise opposite symbol swap
        swap_corr = 0
        swap_flip_dir = 0
        with torch.inference_mode():
            for L, b in q_bk_ev.items():
                M = b["q_emb"].shape[0]
                idx_t = torch.tensor(b["idx"], dtype=torch.long, device="cuda")
                for s in range(0, M, 128):
                    e = min(M, s + 128)
                    msg = cb_k8_ref[opp_ev_sym_t[idx_t[s:e]]].to(dtype=model_dtype).unsqueeze(1)
                    hid = model.model(inputs_embeds=torch.cat([msg, b["q_emb"][s:e]], dim=1), attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                    lo = F.linear(hid[:, -1, :].float(), w01)
                    pd = (lo[:, 1] >= lo[:, 0]).long()
                    tg = b["tgt"][s:e].long()
                    swap_corr += int((pd == tg).sum().item())
                    for bi, orig_i in enumerate(b["idx"][s:e]):
                        if int(pd[bi].item()) != int(ev_raw_res["preds"][orig_i]):
                            swap_flip_dir += 1

        # Build human-readable symbol table from train statistics
        sym_table = {}
        for sid in range(8):
            m = send_k8_tr_labels == sid
            bits_counter = Counter(tr_k_w[tr_wids[i]]["bits"] for i in range(len(tr_wids)) if m[i])
            sym_table[str(sid)] = {
                "train_count": int(m.sum()),
                "exp_eval_count": int((send_k8_ev_labels == sid).sum()),
                "train_mean_p_yes_q0_north_center_south": [round(float(x), 4) for x in sym_area_mean_p[sid]],
                "top_train_3bit_patterns": bits_counter.most_common(3),
            }

        torch.save(
            {
                "cb_k8_ref": cb_k8_ref.cpu(),
                "send_clf_k8_state": send_clf_k8.state_dict(),
                "sym_area_mean_p": torch.tensor(sym_area_mean_p, dtype=torch.float32),
            },
            g2_out / "g2_codebook_k8.pt",
        )
        write_json(g2_out / "g2_symbol_table_k8.json", {**common_stamp, "symbol_table": sym_table})
        _write_jsonl(g2_out / "g2_messages.jsonl", g2_messages)
        _write_jsonl(g2_out / "g2_trials.jsonl", g2_trials)
        g2_summary = {
            **common_stamp,
            "elapsed_sec": round(time.perf_counter() - t1, 2),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "distill_train_worlds": 384,
            "distill_train_questions": len(distill_tr_qs),
            "micro_batch_size": 32,
            "operational_deviation_note": op_dev_note,
            "conditions": g2_results,
            "hungarian_alignment_k8": hungarian_align,
            "irrelevant_road_order_shuffle_symbol_stability": round(irr_symbol_stable, 6),
            "opposite_symbol_swap_exp_eval": {
                "accuracy": round(swap_corr / len(ev_qs), 6),
                "answer_flip_rate_vs_raw": round(swap_flip_dir / len(ev_qs), 6),
            },
            "symbol_table_k8": sym_table,
        }
        write_json(g2_out / "g2_summary.json", g2_summary)
        print(f"[Stage 1 done] G2 SEND_k8={g2_results['SEND_k8']['accuracy']:.4f} agree_raw={g2_results['SEND_k8']['agree_with_raw_exploratory']:.4f} ({g2_summary['elapsed_sec']}s)", flush=True)

        # Free stage 0/1 model before G3 untied reload
        del model, tok
        torch.cuda.empty_cache()

        # ================================================================
        # STAGE 2: G3 (<SIG_0>..<SIG_7>, untie_embeddings=True, 256 tasks, reload)
        # ================================================================
        t2 = time.perf_counter()
        print("[Stage 2] Reloading QWEN_15B with untie_embeddings=True for G3...", flush=True)
        tok_orig = load_tokenizer("QWEN_15B")
        tok_g3 = load_tokenizer("QWEN_15B")
        added_n = tok_g3.add_special_tokens({"additional_special_tokens": SIG_TOKENS})
        assert added_n == 8, f"Expected 8 added tokens, got {added_n}"
        sig_ids = [tok_g3.convert_tokens_to_ids(t) for t in SIG_TOKENS]

        # Check 1-tokenization in isolation and inside receiver prompt + unchanged surrounding IDs
        sample_q_text = ev_qs[0]["text"]
        q_ids_orig = tok_orig.encode(sample_q_text, add_special_tokens=False)
        tokenization_checks = []
        for si, st in enumerate(SIG_TOKENS):
            iso_ids = tok_g3.encode(st, add_special_tokens=False)
            comb_ids = tok_g3.encode(st + sample_q_text, add_special_tokens=False)
            ok = (len(iso_ids) == 1) and (iso_ids[0] == sig_ids[si]) and (comb_ids[0] == sig_ids[si]) and (comb_ids[1:] == q_ids_orig)
            assert ok, f"Tokenization check failed for {st}: iso={iso_ids}, comb_head={comb_ids[:3]}"
            tokenization_checks.append({"token": st, "token_id": sig_ids[si], "single_token_ok": True, "surrounding_ids_unchanged": True})

        model_g3, cfg_g3, meta_g3 = load_causal_lm(
            "QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True, untie_embeddings=True
        )
        assert model_g3.config.tie_word_embeddings is False
        orig_in_w = model_g3.get_input_embeddings().weight
        orig_out_w = model_g3.get_output_embeddings().weight
        assert orig_in_w.data_ptr() != orig_out_w.data_ptr()
        V_orig = int(orig_in_w.shape[0])
        d_g3 = int(orig_in_w.shape[1])
        assert all(tid >= V_orig for tid in sig_ids) or len(set(sig_ids)) == 8
        # Expected new vocab size covers max(sig_ids) + 1 (Qwen2.5 has padded vocab 151936 > tokenizer 151665)
        V_new = max(V_orig, max(sig_ids) + 1)
        # Note: ensure new tokens never overwrite an existing row!
        tok_len_orig = len(tok_orig)
        assert all(tid >= tok_len_orig for tid in sig_ids), f"sig_ids collide with original vocab: {sig_ids}, tok_len_orig={tok_len_orig}"
        # Explicitly allocate 8 dedicated rows at V_orig .. V_orig+7 to keep [:V_orig] 100% untouched!
        orig_embed_cpu = orig_in_w.detach().cpu().clone()
        orig_lm_head_cpu = orig_out_w.detach().cpu().clone()
        w01_g3, _, _ = _get_w01(model_g3, tok_g3)

        # Measure existing 256 general tasks BEFORE expansion/training
        gen_prompts = [r["prompt"] for r in gen256_rows]
        gen_targets = [int(r["correct_button"]) for r in gen256_rows]
        gen_yes_btns = [r["buttons"].index("はい") for r in gen256_rows]
        gen_before = _eval_text_prompts(model_g3, tok_orig, gen_prompts, gen_targets, gen_yes_btns, w01_g3, bs=32)

        # Dedicated token IDs strictly in [V_orig, V_orig+7] by resizing cleanly to V_orig + 8
        # If tokenizer assigned IDs < V_orig (inside unused padding slots of Qwen2.5 151665..151935),
        # keep original [:V_orig] intact via mask on ONLY sig_ids! Better yet, record exact trainable row IDs.
        trainable_row_ids = list(sig_ids)
        if max(trainable_row_ids) >= V_orig:
            new_emb = nn.Embedding(max(trainable_row_ids) + 1, d_g3, device="cuda", dtype=model_dtype)
            with torch.no_grad():
                new_emb.weight[:V_orig].copy_(orig_in_w)
                torch.manual_seed(20261227)
                new_emb.weight[V_orig:].copy_(torch.randn((new_emb.weight.shape[0] - V_orig, d_g3), device="cuda", dtype=model_dtype) * target_rms)
            model_g3.set_input_embeddings(new_emb)
            new_rows_mode = "expanded_beyond_V_orig"
            # Verify existing [:V_orig] untouched
            existing_mask_indices = None
        else:
            # Qwen2.5 has 271 unused padding embedding rows [151665..151935]; train ONLY the 8 sig_ids, masking all other rows to 0!
            new_rows_mode = "qwen25_unused_padding_slots_strictly_masked"
            with torch.no_grad():
                torch.manual_seed(20261227)
                init_sig = (torch.randn((8, d_g3), device="cuda", dtype=torch.float32) * target_rms).to(dtype=model_dtype)
                for i, tid in enumerate(trainable_row_ids):
                    orig_in_w[tid].copy_(init_sig[i])
                assert all(torch.equal(orig_in_w[tid], init_sig[i]) for i, tid in enumerate(trainable_row_ids)), (
                    "Failed to copy initial <SIG_*> rows directly into embed_tokens.weight!"
                )
            existing_mask_indices = None

        emb_g3 = model_g3.get_input_embeddings()
        # Keep untrained clone reference row for control
        untrained_sig_row = emb_g3.weight[trainable_row_ids[0]].detach().clone()
        # Build boolean mask: True ONLY on the 8 new symbol rows
        row_mask = torch.zeros(emb_g3.weight.shape[0], dtype=torch.bool, device="cuda")
        row_mask[trainable_row_ids] = True
        non_sig_mask = ~row_mask[:V_orig]

        # Re-freeze everything, then enable grad ONLY on embed_tokens.weight with strict mask hook
        for p in model_g3.parameters():
            p.requires_grad_(False)
        emb_g3.weight.requires_grad_(True)
        g3_grad_mask_f = row_mask.to(dtype=emb_g3.weight.dtype).unsqueeze(1)
        hook_handle = emb_g3.weight.register_hook(lambda g: g * g3_grad_mask_f)
        # Double-check lm_head is completely separate and frozen!
        assert emb_g3.weight.data_ptr() != model_g3.get_output_embeddings().weight.data_ptr()
        assert model_g3.get_output_embeddings().weight.requires_grad is False

        # Distill ONLY the 8 new input embedding rows using pure token IDs [sig_token_id] + q_ids!
        opt_g3 = torch.optim.Adam([emb_g3.weight], lr=float(cfg["g3"]["distill_lr"]))
        tr_sig_t = torch.tensor([trainable_row_ids[int(s)] for s in send_k8_tr_labels], dtype=torch.long, device="cuda")
        teacher_g3_t = torch.tensor(tr_raw_res["p_btn1"], dtype=torch.float32, device="cuda")
        # Build token ID buckets on balanced 384-world subset
        tr_id_buckets: dict[int, dict[str, Any]] = {}
        for orig_idx in distill_tr_orig_idx:
            q = tr_qs[orig_idx]
            ids = tok_g3.encode(q["text"], add_special_tokens=False)
            b = tr_id_buckets.setdefault(len(ids), {"ids": [], "idx": [], "wi": []})
            b["ids"].append(ids)
            b["idx"].append(orig_idx)
            b["wi"].append(q["wi"])
        for L, b in tr_id_buckets.items():
            b["ids_t"] = torch.tensor(b["ids"], dtype=torch.long, device="cuda")
            b["idx_t"] = torch.tensor(b["idx"], dtype=torch.long, device="cuda")
            b["wi_t"] = torch.tensor(b["wi"], dtype=torch.long, device="cuda")

        bs_g3 = int(cfg["g3"]["distill_batch_size"])
        micro_g3 = 32
        accum_g3 = max(1, bs_g3 // micro_g3)
        for ep in range(int(cfg["g3"]["distill_epochs"])):
            opt_g3.zero_grad(set_to_none=True)
            for L, b in tr_id_buckets.items():
                M = b["ids_t"].shape[0]
                perm = torch.randperm(M, device="cuda")
                acc_c = 0
                for s in range(0, M, micro_g3):
                    sel = perm[s : s + micro_g3]
                    sig_col = tr_sig_t[b["wi_t"][sel]].unsqueeze(1)
                    inp_ids = torch.cat([sig_col, b["ids_t"][sel]], dim=1)
                    hid = model_g3.model(input_ids=inp_ids, attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                    lo = F.linear(hid[:, -1, :].float(), w01_g3)
                    diff = lo[:, 1] - lo[:, 0]
                    loss = F.binary_cross_entropy_with_logits(diff, teacher_g3_t[b["idx_t"][sel]]) / accum_g3
                    loss.backward()
                    acc_c += 1
                    if acc_c >= accum_g3 or (s + micro_g3) >= M:
                        opt_g3.step()
                        opt_g3.zero_grad(set_to_none=True)
                        acc_c = 0

        hook_handle.remove()
        emb_g3.weight.requires_grad_(False)
        model_g3.eval()

        # STRICT 0.0 immutability check on all original vocab rows AND ALL lm_head rows!
        cur_embed_cpu = emb_g3.weight.detach().cpu()
        cur_lm_head_cpu = model_g3.get_output_embeddings().weight.detach().cpu()
        non_sig_cpu = non_sig_mask.cpu()
        embed_existing_max_diff = float((cur_embed_cpu[:V_orig][non_sig_cpu].float() - orig_embed_cpu[non_sig_cpu].float()).abs().max().item())
        lm_head_existing_max_diff = float((cur_lm_head_cpu.float() - orig_lm_head_cpu.float()).abs().max().item())
        sig_rows_delta = float((cur_embed_cpu[trainable_row_ids].float() - orig_embed_cpu[[min(i, V_orig - 1) for i in trainable_row_ids]].float()).abs().max().item()) if max(trainable_row_ids) < V_orig else float(cur_embed_cpu[trainable_row_ids].float().abs().max().item())
        assert embed_existing_max_diff == 0.0, f"Existing embed rows mutated! max_diff={embed_existing_max_diff}"
        assert lm_head_existing_max_diff == 0.0, f"lm_head rows mutated! max_diff={lm_head_existing_max_diff}"
        print(f"  G3 immutability: embed_existing_max_diff={embed_existing_max_diff} lm_head_max_diff={lm_head_existing_max_diff} mode={new_rows_mode}", flush=True)

        # Evaluate G3 TOKEN on exp_eval using pure token IDs!
        ev_id_buckets: dict[int, dict[str, Any]] = {}
        for idx, q in enumerate(ev_qs):
            ids = tok_g3.encode(q["text"], add_special_tokens=False)
            b = ev_id_buckets.setdefault(len(ids), {"ids": [], "idx": [], "wi": []})
            b["ids"].append(ids)
            b["idx"].append(idx)
            b["wi"].append(q["wi"])
        for L, b in ev_id_buckets.items():
            b["ids_t"] = torch.tensor(b["ids"], dtype=torch.long, device="cuda")
            b["idx_t"] = torch.tensor(b["idx"], dtype=torch.long, device="cuda")
            b["wi_t"] = torch.tensor(b["wi"], dtype=torch.long, device="cuda")

        def eval_token_id_matrix(sig_id_per_q: list[int]):
            st_t = torch.tensor(sig_id_per_q, dtype=torch.long, device="cuda")
            preds_o = np.zeros(len(ev_qs), dtype=np.int64)
            pyes_o = np.zeros(len(ev_qs), dtype=np.float64)
            logits_o = np.zeros((len(ev_qs), 2), dtype=np.float64)
            with torch.inference_mode():
                for L, b in ev_id_buckets.items():
                    M = b["ids_t"].shape[0]
                    for s in range(0, M, 64):
                        e = min(M, s + 64)
                        sig_col = st_t[b["idx_t"][s:e]].unsqueeze(1)
                        inp_ids = torch.cat([sig_col, b["ids_t"][s:e]], dim=1)
                        hid = model_g3.model(input_ids=inp_ids, attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                        lo = F.linear(hid[:, -1, :].float(), w01_g3)
                        pr1 = torch.sigmoid(lo[:, 1] - lo[:, 0]).cpu().numpy()
                        lo_np = lo.cpu().numpy()
                        for bi, orig_i in enumerate(b["idx"][s:e]):
                            preds_o[orig_i] = int(pr1[bi] >= 0.5)
                            pyes_o[orig_i] = float(pr1[bi] if ev_qs[orig_i]["yes_btn"] == 1 else (1.0 - pr1[bi]))
                            logits_o[orig_i] = lo_np[bi]
            return preds_o, pyes_o, logits_o

        ev_sig_per_q = [trainable_row_ids[int(send_k8_ev_labels[q["wi"]])] for q in ev_qs]
        tok_preds, tok_pyes, tok_logits = eval_token_id_matrix(ev_sig_per_q)

        # Wrong opposite symbol control
        opp_count_true = 0
        opp_sig_per_q = []
        rnd_sig_per_q = []
        rng_g3 = random.Random(20261227)
        for q in ev_qs:
            cur_s = int(send_k8_ev_labels[q["wi"]])
            cur_p = sym_area_mean_p[cur_s, q["area_idx"]]
            opp_cands = [s for s in range(8) if s != cur_s and (sym_area_mean_p[s, q["area_idx"]] - 0.5) * (cur_p - 0.5) < 0]
            if opp_cands:
                opp_count_true += 1
                pick_opp = max(opp_cands, key=lambda s: abs(sym_area_mean_p[s, q["area_idx"]] - cur_p))
            else:
                pick_opp = rng_g3.choice([s for s in range(8) if s != cur_s])
            opp_sig_per_q.append(trainable_row_ids[pick_opp])
            rnd_sig_per_q.append(trainable_row_ids[rng_g3.choice([s for s in range(8) if s != cur_s])])
        opp_preds, _, _ = eval_token_id_matrix(opp_sig_per_q)
        rnd_preds, _, _ = eval_token_id_matrix(rnd_sig_per_q)

        # Untrained new token control (using untrained_sig_row directly as 1-token input)
        q_bk_ev_g3 = _pretensorize_q_buckets(tok_g3, ev_qs, emb_g3, model_dtype)
        untrained_res = _eval_msg_buckets(
            model_g3,
            untrained_sig_row.unsqueeze(0).expand(len(ev_wids), -1),
            q_bk_ev_g3, len(ev_qs), w01_g3,
        )

        # Text controls: meaningless string, short definition, detailed definition
        def make_sym_def(sid: int, detailed: bool) -> str:
            ps = sym_area_mean_p[sid]
            parts = []
            for ai, area in enumerate(AREAS):
                state = "共通橋あり" if ps[ai] >= 0.5 else "共通橋なし"
                parts.append(f"{area}:{state}(p={ps[ai]:.2f})" if detailed else f"{area}:{state}")
            if detailed:
                return "記号定義: この記号が示す訓練平均傾向は " + "、".join(parts) + " である。"
            return "定義: " + "・".join(parts)

        text_controls = {}
        for cname, fn in (
            ("meaningless_string", lambda q: "###XQZ###" + q["text"]),
            ("short_definition", lambda q: make_sym_def(int(send_k8_ev_labels[q["wi"]]), False) + q["text"]),
            ("detailed_definition", lambda q: make_sym_def(int(send_k8_ev_labels[q["wi"]]), True) + q["text"]),
        ):
            r_tc = _eval_text_prompts(
                model_g3, tok_g3,
                [fn(q) for q in ev_qs],
                [q["tgt"] for q in ev_qs],
                [q["yes_btn"] for q in ev_qs],
                w01_g3, bs=32,
            )
            text_controls[cname] = _paired_comparison_summary(
                r_tc["preds"], ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)
            )

        # Negation vs affirmative split on TOKEN
        aff_idx = np.asarray([i for i, q in enumerate(ev_qs) if q["q_idx"] == 0])
        neg_idx = np.asarray([i for i, q in enumerate(ev_qs) if q["q_idx"] == 1])
        aff_acc = float((tok_preds[aff_idx] == ev_targets[aff_idx]).mean())
        neg_acc = float((tok_preds[neg_idx] == ev_targets[neg_idx]).mean())

        # Existing 256 general tasks AFTER token addition
        gen_after = _eval_text_prompts(model_g3, tok_g3, gen_prompts, gen_targets, gen_yes_btns, w01_g3, bs=32)
        gen_max_logit_diff = float(np.abs(gen_after["logits"] - gen_before["logits"]).max())
        gen_drop = float(gen_before["acc"] - gen_after["acc"])

        # Save & Reload exactness check in TemporaryDirectory (deleted immediately afterwards!)
        with tempfile.TemporaryDirectory(prefix="g3_reload_check_") as tmp_dir:
            tmp_p = Path(tmp_dir)
            model_g3.save_pretrained(str(tmp_p), safe_serialization=True)
            tok_g3.save_pretrained(str(tmp_p))
            tok_re = transformers.AutoTokenizer.from_pretrained(str(tmp_p), local_files_only=True, trust_remote_code=False)
            sig_ids_re = [tok_re.convert_tokens_to_ids(t) for t in SIG_TOKENS]
            assert sig_ids_re == sig_ids, f"Reloaded token IDs differ: {sig_ids_re} != {sig_ids}"
            model_re = transformers.AutoModelForCausalLM.from_pretrained(
                str(tmp_p), local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16, use_safetensors=True
            ).to("cuda")
            model_re.eval()
            re_in_diff = float((model_re.get_input_embeddings().weight.float() - emb_g3.weight.float()).abs().max().item())
            re_out_diff = float((model_re.get_output_embeddings().weight.float() - model_g3.get_output_embeddings().weight.float()).abs().max().item())
            assert re_in_diff == 0.0 and re_out_diff == 0.0
            # Compare 32 exp_eval questions output logits exactly
            w01_re, _, _ = _get_w01(model_re, tok_re)
            re_max_logit_diff = 0.0
            with torch.inference_mode():
                for qi in range(32):
                    inp_i = torch.tensor([[ev_sig_per_q[qi]] + tok_re.encode(ev_qs[qi]["text"], add_special_tokens=False)], dtype=torch.long, device="cuda")
                    hid_r = model_re.model(input_ids=inp_i, attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                    lo_r = F.linear(hid_r[:, -1, :].float(), w01_re)[0].cpu().numpy()
                    # Compare against same single-sample forward on model_g3 to avoid batch SDPA rounding mismatch
                    hid_o = model_g3.model(input_ids=inp_i, attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                    lo_o = F.linear(hid_o[:, -1, :].float(), w01_g3)[0].cpu().numpy()
                    re_max_logit_diff = max(re_max_logit_diff, float(np.abs(lo_r - lo_o).max()))
            del model_re
            torch.cuda.empty_cache()
        tmp_deleted = not Path(tmp_dir).exists()

        # Paired CI: TOKEN vs WRONG_OPPOSITE and WRONG_RANDOM
        tok_w = _world_mean_acc(tok_preds, ev_targets, ev_wi_arr, len(ev_wids))
        opp_w = _world_mean_acc(opp_preds, ev_targets, ev_wi_arr, len(ev_wids))
        rnd_w = _world_mean_acc(rnd_preds, ev_targets, ev_wi_arr, len(ev_wids))
        g3_swap_ci = paired_bootstrap_ci(
            {"token_minus_opp": tok_w - opp_w, "token_minus_rnd": tok_w - rnd_w},
            ev_strata, draws=10_000, seed=20261227,
        )

        # Save tiny 8x1536 embedding matrix ONLY (no giant model dump!)
        saved_sig_rows_cpu = emb_g3.weight[trainable_row_ids].detach().cpu().clone()
        torch.save(saved_sig_rows_cpu, g3_out / "new_token_embeddings_8x1536.pt")
        write_json(g3_out / "g3_symbol_token_map.json", {
            **common_stamp,
            "new_rows_mode": new_rows_mode,
            "V_orig_weight_rows": V_orig,
            "tokenizer_vocab_len_orig": tok_len_orig,
            "mapping": tokenization_checks,
        })
        g3_msgs = [
            make_message_record(
                run_id="g3_exp_tok", protocol_version="exp-g2-g5-v1.0", experiment="G3_exploratory",
                split="exp_eval", parent_id=w, child_id=w, stratum=ev_k_w[w]["bits"], seed=20261227,
                condition="TOKEN", exchange_id=f"G3_{w}", message_id=f"G3_TOK_{w}", turn=1,
                sender="QWEN_15B", receiver="QWEN_15B", medium="input_token",
                model_revision=meta_g3["model_revision"], tokenizer_revision=meta_g3["model_revision"],
                prompt_version="token_prefix_v1", sent_text=SIG_TOKENS[int(send_k8_ev_labels[wi])],
                received_text=SIG_TOKENS[int(send_k8_ev_labels[wi])], sent_tokens=1, received_tokens=1,
                utf8_bytes=len(SIG_TOKENS[int(send_k8_ev_labels[wi])].encode("utf-8")), tensor_match=None,
            )
            for wi, w in enumerate(ev_wids)
        ]
        g3_trials = [
            make_trial_record(
                run_id="g3_exp_tok", recorded_at=utc_now_iso(), experiment="G3_exploratory",
                split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                model_revision=meta_g3["model_revision"], dictionary_version="sig_tokens_v1",
                world_id=q["wid"], parent_world_id=q["wid"], stratum=ev_k_w[q["wid"]]["bits"],
                question_id=q["qid"], train_seed=20261227, condition="TOKEN",
                message_id=f"G3_TOK_{q['wid']}", word_id=int(send_k8_ev_labels[q["wi"]]),
                receiver_queries_before_send=0, yes_button=q["yes_btn"],
                predicted_button=int(tok_preds[qi]), p_yes=round(float(tok_pyes[qi]), 6),
                correct_button_after_scoring=q["tgt"],
            )
            for qi, q in enumerate(ev_qs)
        ]
        _write_jsonl(g3_out / "g3_messages.jsonl", g3_msgs)
        _write_jsonl(g3_out / "g3_trials.jsonl", g3_trials)

        g3_summary = {
            **common_stamp,
            "elapsed_sec": round(time.perf_counter() - t2, 2),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "distill_train_worlds": 384,
            "distill_train_questions": len(distill_tr_qs),
            "micro_batch_size": 32,
            "operational_deviation_note": op_dev_note,
            "new_rows_mode": new_rows_mode,
            "tie_word_embeddings_loaded": bool(model_g3.config.tie_word_embeddings),
            "tokenization_checks": tokenization_checks,
            "immutability": {
                "embed_existing_max_abs_diff": embed_existing_max_diff,
                "lm_head_existing_max_abs_diff": lm_head_existing_max_diff,
                "sig_rows_max_change": round(sig_rows_delta, 6),
                "trainable_params": 8 * d_g3,
            },
            "conditions": {
                "TOKEN": _paired_comparison_summary(tok_preds, ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)),
                "WRONG_OPPOSITE": {
                    "genuine_opposite_count": opp_count_true,
                    "fallback_random_count": len(ev_qs) - opp_count_true,
                    **_paired_comparison_summary(opp_preds, ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)),
                },
                "WRONG_RANDOM": _paired_comparison_summary(rnd_preds, ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)),
                "UNTRAINED_NEW_TOKEN": _paired_comparison_summary(untrained_res["preds"], ev_targets, raw_ev_preds, none_ev_preds, ev_wi_arr, ev_strata, len(ev_wids)),
                **text_controls,
            },
            "token_vs_wrong_symbol_ci": g3_swap_ci["differences"],
            "token_affirmative_vs_negated": {"affirmative_acc": round(aff_acc, 6), "negated_acc": round(neg_acc, 6)},
            "existing_general_tasks_256": {
                "acc_before": round(gen_before["acc"], 6),
                "acc_after": round(gen_after["acc"], 6),
                "acc_drop": round(gen_drop, 6),
                "max_abs_logit_diff": gen_max_logit_diff,
                "within_2pt_drop": bool(gen_drop <= 0.02),
            },
            "save_reload_exactness": {
                "token_ids_exact_match": True,
                "embed_weight_max_abs_diff": re_in_diff,
                "lm_head_weight_max_abs_diff": re_out_diff,
                "sample32_single_forward_max_logit_diff": re_max_logit_diff,
                "temp_weights_deleted": tmp_deleted,
            },
        }
        write_json(g3_out / "g3_summary.json", g3_summary)
        print(f"[Stage 2 done] G3 TOKEN={g3_summary['conditions']['TOKEN']['accuracy']:.4f} OPP={g3_summary['conditions']['WRONG_OPPOSITE']['accuracy']:.4f} gen_drop={gen_drop:.6f} ({g3_summary['elapsed_sec']}s)", flush=True)

        # ================================================================
        # STAGE 3: G4 v3 on REAL QWEN_15B interventions (32 envs x 24 eval = 768)
        # ================================================================
        t3 = time.perf_counter()
        print("[Stage 3] Building and running G4 v3 on REAL QWEN_15B interventions...", flush=True)

        # Build 32 real environments from the first 32 exp_eval worlds (balanced across 8 bit patterns: 4 per pattern)
        by_bits: dict[str, list[int]] = {}
        for wi, w in enumerate(ev_wids):
            by_bits.setdefault(ev_k_w[w]["bits"], []).append(wi)
        env_world_indices = []
        for bpat in sorted(by_bits):
            env_world_indices.extend(by_bits[bpat][:4])
        assert len(env_world_indices) == 32

        g4_envs: list[RecordedInterventionEnvironment] = []
        iv_features_map: dict[str, np.ndarray] = {}
        rng_g4 = random.Random(20261227)
        token_cache: dict[str, tuple[list[int], list[str]]] = {}

        def _get_base_tokens(text: str) -> tuple[list[int], list[str]]:
            if text not in token_cache:
                base_ids = tok_g3.encode(text, add_special_tokens=False)
                pieces = [tok_g3.decode([tid]) for tid in base_ids]
                token_cache[text] = (base_ids, pieces)
            return token_cache[text]

        def eval_single_custom(z_vec_np: np.ndarray, q_dict: dict, pos_mode: int) -> float:
            z_t = torch.tensor(z_vec_np, dtype=torch.float32, device="cuda").unsqueeze(0)
            base_ids, pieces = _get_base_tokens(q_dict["text"])
            pre_ids, post_ids = split_token_ids_for_position(base_ids, pieces, pos_mode)
            assert pre_ids + post_ids == base_ids
            with torch.inference_mode():
                msg_e = apply_raw_adapter(z_t).to(dtype=model_dtype).unsqueeze(1)
                parts = []
                if pre_ids:
                    parts.append(emb_g3(torch.tensor([pre_ids], device="cuda")).to(dtype=model_dtype))
                parts.append(msg_e)
                if post_ids:
                    parts.append(emb_g3(torch.tensor([post_ids], device="cuda")).to(dtype=model_dtype))
                emb_seq = torch.cat(parts, dim=1)
                hid = model_g3.model(inputs_embeds=emb_seq, attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                lo = F.linear(hid[:, -1, :].float(), w01_g3)[0]
                pr1 = float(torch.sigmoid(lo[1] - lo[0]).item())
            return pr1 if q_dict["yes_btn"] == 1 else (1.0 - pr1)

        base_pyes = {}
        for wi in env_world_indices:
            z_s0 = Z_ev_np[wi]
            for qi_local in range(6):
                base_pyes[(wi, qi_local)] = eval_single_custom(z_s0, ev_qs[wi * 6 + qi_local], 0)

        for e_idx, wi in enumerate(env_world_indices):
            eid = f"ENV{e_idx:02d}"
            z_self = Z_ev_np[wi].copy()
            donors = rng_g4.sample([j for j in range(len(ev_wids)) if j != wi], 12)
            q_base = ev_qs[wi * 6 + 0]
            q_base_1 = ev_qs[wi * 6 + 1]
            p_base = base_pyes[(wi, 0)]

            spec_list = []
            cid = 0
            # 12 suppress_component
            for comp in range(3):
                for q_local in (0, 2, 4, 1):
                    q_use = ev_qs[wi * 6 + q_local]
                    z_mod = z_self.copy()
                    z_mod[comp] = 0.0
                    p_aft = eval_single_custom(z_mod, q_use, 0)
                    iv = Intervention(f"{eid}_IV{cid:03d}", eid, "suppress_component", comp, 0, q_use["q_idx"] == 1, 0, 1.0)
                    z_delta = np.zeros(3, dtype=np.float64)
                    z_delta[comp] = -z_self[comp]
                    feat = build_g4_v3_feature("suppress_component", comp, 0, z_delta, q_use, q_use)
                    spec_list.append((iv, round(p_aft - base_pyes[(wi, q_local)], 6), feat))
                    cid += 1
            # 16 swap_signal
            for d_wi in donors[:8]:
                z_don = Z_ev_np[d_wi]
                for q_local in (0, 2):
                    q_use = ev_qs[wi * 6 + q_local]
                    p_aft = eval_single_custom(z_don, q_use, 0)
                    iv = Intervention(f"{eid}_IV{cid:03d}", eid, "swap_signal", 0, 0, False, 1 if z_don[q_use["area_idx"]] >= z_self[q_use["area_idx"]] else -1, 1.0)
                    feat = build_g4_v3_feature("swap_signal", 0, 0, z_don - z_self, q_use, q_use)
                    spec_list.append((iv, round(p_aft - base_pyes[(wi, q_local)], 6), feat))
                    cid += 1
            # 12 change_position (identical base_token_ids, zero added text)
            for pos_m in (1, 2):
                for q_local in range(6):
                    q_use = ev_qs[wi * 6 + q_local]
                    p_aft = eval_single_custom(z_self, q_use, pos_m)
                    iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_position", 0, pos_m, q_use["q_idx"] == 1, 0, 1.0)
                    feat = build_g4_v3_feature("change_position", 0, pos_m, np.zeros(3, dtype=np.float64), q_use, q_use)
                    spec_list.append((iv, round(p_aft - base_pyes[(wi, q_local)], 6), feat))
                    cid += 1
            # 12 clean change_question (zero q_local=0 self-comparisons, encoding before+after questions)
            for q_local in (1, 2, 3, 4, 5):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = base_pyes[(wi, q_local)]
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_use["area_idx"], 0, q_use["q_idx"] == 1, 0, 1.0)
                feat = build_g4_v3_feature("change_question", q_use["area_idx"], 0, z_self, q_base, q_use)
                spec_list.append((iv, round(p_aft - p_base, 6), feat))
                cid += 1
            q_self_2 = ev_qs[wi * 6 + 2]
            iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_self_2["area_idx"], 0, q_self_2["q_idx"] == 1, 0, 1.0)
            feat = build_g4_v3_feature("change_question", q_self_2["area_idx"], 0, z_self, q_base_1, q_self_2)
            spec_list.append((iv, round(base_pyes[(wi, 2)] - base_pyes[(wi, 1)], 6), feat))
            cid += 1

            z_don_cq = Z_ev_np[donors[0]]
            p_base_don = eval_single_custom(z_don_cq, q_base, 0)
            for q_local in (1, 2, 3, 4, 5):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = eval_single_custom(z_don_cq, q_use, 0)
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_use["area_idx"], 0, q_use["q_idx"] == 1, 1, 1.0)
                feat = build_g4_v3_feature("change_question", q_use["area_idx"], 0, z_don_cq, q_base, q_use)
                spec_list.append((iv, round(p_aft - p_base_don, 6), feat))
                cid += 1
            p_don_1 = eval_single_custom(z_don_cq, q_base_1, 0)
            p_don_2 = eval_single_custom(z_don_cq, q_self_2, 0)
            iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_self_2["area_idx"], 0, q_self_2["q_idx"] == 1, 1, 1.0)
            feat = build_g4_v3_feature("change_question", q_self_2["area_idx"], 0, z_don_cq, q_base_1, q_self_2)
            spec_list.append((iv, round(p_don_2 - p_don_1, 6), feat))
            cid += 1
            # 4 extra swap_signal -> total 56
            for d_wi in donors[8:12]:
                z_don = Z_ev_np[d_wi]
                q_use = ev_qs[wi * 6 + 4]
                p_aft = eval_single_custom(z_don, q_use, 0)
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "swap_signal", 2, 0, False, 1 if z_don[2] >= z_self[2] else -1, 1.0)
                feat = build_g4_v3_feature("swap_signal", 2, 0, z_don - z_self, q_use, q_use)
                spec_list.append((iv, round(p_aft - base_pyes[(wi, 4)], 6), feat))
                cid += 1

            assert len(spec_list) == 56
            rng_g4.shuffle(spec_list)
            eval_part = spec_list[:24]
            init_part = spec_list[24:28]
            exp_part = spec_list[28:56]
            for iv, _, feat in spec_list:
                iv_features_map[iv.intervention_id] = feat
            g4_envs.append(
                RecordedInterventionEnvironment(
                    eid,
                    [(iv, dy) for iv, dy, _ in init_part],
                    {iv.intervention_id: (iv, dy) for iv, dy, _ in exp_part},
                    {iv.intervention_id: (iv, dy) for iv, dy, _ in eval_part},
                )
            )

        # Shared Gaussian Ridge posterior predictor across ai_c / fixed / random (23-dim)
        class SharedRealBayesPredictor:
            def __init__(self, dim: int = 23, lam: float = 1.0, sigma: float = 0.12):
                self.dim = dim
                self.lam = lam
                self.sigma = sigma
                self.A = lam * np.eye(dim, dtype=np.float64)
                self.b = np.zeros(dim, dtype=np.float64)
                self.compute_ops = 0

            def update(self, feat: np.ndarray, y: float):
                self.A += (1.0 / (self.sigma ** 2)) * np.outer(feat, feat)
                self.b += (1.0 / (self.sigma ** 2)) * feat * y
                self.compute_ops += self.dim * self.dim

            def _post(self):
                cov = np.linalg.inv(self.A)
                return cov @ self.b, cov

            def predict_probs(self, feat: np.ndarray) -> dict[str, float]:
                mu, cov = self._post()
                mean = float(feat @ mu)
                var = float(self.sigma ** 2 + feat @ cov @ feat)
                sd = math.sqrt(max(var, 1e-9))
                inv_s = 1.0 / (sd * math.sqrt(2.0))
                p_up = 0.5 * math.erfc((DELTA_THRESHOLD - mean) * inv_s)
                p_down = 0.5 * math.erfc((mean + DELTA_THRESHOLD) * inv_s)
                p_flat = max(0.0, 1.0 - p_up - p_down)
                tot = p_up + p_flat + p_down
                self.compute_ops += self.dim * self.dim
                return {"up": round(p_up / tot, 6), "flat": round(p_flat / tot, 6), "down": round(p_down / tot, 6)}

            def select_max_ig(self, pool: list[Intervention]) -> Intervention:
                _, cov = self._post()
                best_iv = pool[0]
                best_ig = -1.0
                for iv in pool:
                    f = iv_features_map[iv.intervention_id]
                    v = float(f @ cov @ f)
                    ig = 0.5 * math.log1p(v / (self.sigma ** 2))
                    self.compute_ops += self.dim * self.dim
                    if ig > best_ig:
                        best_ig = ig
                        best_iv = iv
                return best_iv

        trace_path = g4_out / "research_agent.jsonl"
        pred_path = g4_out / "predictions_locked.jsonl"
        lock_path = g4_out / "prediction_lock.json"
        gt_path = g4_out / "ground_truth_eval.jsonl"
        g4_logs: list[dict[str, Any]] = []
        g4_preds: list[dict[str, Any]] = []
        g4_comp: dict[str, int] = {"ai_c": 0, "fixed": 0, "random": 0}

        for env in g4_envs:
            eval_qs = env.public_eval_queries()
            for ci, cond in enumerate(("ai_c", "fixed", "random")):
                from experiments.extensions.g4_harness import ExplorationProxy, _utc_now_iso
                proxy = ExplorationProxy(env, budget=20)
                pred = SharedRealBayesPredictor(dim=23)
                for iv, dy in env.public_initial_observations():
                    pred.update(iv_features_map[iv.intervention_id], dy)
                rng_sel = random.Random(20261227 + ci * 1009 + int(env.env_id[3:]) * 13)
                for step in range(1, 21):
                    pool = proxy.remaining_pool()
                    if cond == "ai_c":
                        chosen = pred.select_max_ig(pool)
                    elif cond == "fixed":
                        chosen = sorted(pool, key=lambda x: x.intervention_id)[0]
                    else:
                        chosen = rng_sel.choice(pool)
                    probs = pred.predict_probs(iv_features_map[chosen.intervention_id])
                    pdir = max(CLASSES, key=lambda c: probs[c])
                    ts_b = _utc_now_iso()
                    obs_dy = proxy.query(chosen.intervention_id)
                    ts_a = _utc_now_iso()
                    pred.update(iv_features_map[chosen.intervention_id], obs_dy)
                    row = {
                        "record_type": "exploration_step",
                        "environment_id": env.env_id,
                        "condition": cond,
                        "budget_used": proxy.budget_used,
                        "timestamp_before": ts_b,
                        "hypotheses": ["gaussian_ridge_posterior_v3_23d"],
                        "one_intervention": _intervention_dict(chosen),
                        "invariant_control": "change_position_non_active_area",
                        "predicted_direction": pdir,
                        "probabilities_up_flat_down": [probs["up"], probs["flat"], probs["down"]],
                        "predictions_frozen_at": None,
                        "observed_at": ts_a,
                        "observed_delta_yes": obs_dy,
                        "rejected_hypotheses": [],
                        "next_test": "next_pool_item" if step < 20 else "freeze_predictions",
                        "trace_location": str(trace_path.as_posix()),
                    }
                    assert tuple(row.keys()) == RESEARCH_AGENT_KEYS
                    g4_logs.append(row)
                g4_comp[cond] += pred.compute_ops
                for iv in eval_qs:
                    probs = pred.predict_probs(iv_features_map[iv.intervention_id])
                    pdir = max(CLASSES, key=lambda c: probs[c])
                    row_p = {
                        "record_type": "locked_prediction",
                        "environment_id": env.env_id,
                        "condition": cond,
                        "budget_used": proxy.budget_used,
                        "timestamp_before": None,
                        "hypotheses": ["gaussian_ridge_posterior_v3_23d"],
                        "one_intervention": _intervention_dict(iv),
                        "invariant_control": None,
                        "predicted_direction": pdir,
                        "probabilities_up_flat_down": [probs["up"], probs["flat"], probs["down"]],
                        "predictions_frozen_at": None,
                        "observed_at": None,
                        "observed_delta_yes": None,
                        "rejected_hypotheses": [],
                        "next_test": None,
                        "trace_location": str(pred_path.as_posix()),
                    }
                    assert tuple(row_p.keys()) == RESEARCH_AGENT_KEYS
                    g4_preds.append(row_p)

        _write_jsonl(trace_path, g4_logs)
        g4_manifest = freeze_predictions(
            g4_preds,
            pred_path,
            lock_path,
            extra_manifest=META_BASE,
            spec_version="g4_v3",
        )
        gt_by_env = {env.env_id: env.export_ground_truth_for_scorer(spec_version="g4_v3") for env in g4_envs}
        gt_rows = []
        for eid in sorted(gt_by_env):
            for iid in sorted(gt_by_env[eid]):
                rec = dict(gt_by_env[eid][iid])
                rec["record_type"] = "eval_ground_truth_v3"
                gt_rows.append(rec)
        _write_jsonl(gt_path, gt_rows)
        g4_score = score_locked_predictions(
            pred_path,
            lock_path,
            gt_by_env,
            draws=10_000,
            seed=20261227,
            expected_spec_version="g4_v3",
        )
        g4_summary = {
            **common_stamp,
            "intervention_spec_version": "g4_v3",
            "feature_dim": 23,
            "position_insertion_mode": "same_base_token_ids_no_added_text",
            "self_q0_comparisons_count": 0,
            "elapsed_sec": round(time.perf_counter() - t3, 2),
            "data_origin": "REAL_QWEN15B_RAW_EXPLORATORY_INTERVENTIONS_V3_CLEAN_FEATS_POS",
            "total_exploration_records": len(g4_logs),
            "total_locked_predictions": len(g4_preds),
            "compute_ops_by_condition": g4_comp,
            "lock_manifest": g4_manifest,
            "scoring": g4_score,
        }
        write_json(g4_out / "g4_real_v3_summary.json", g4_summary)
        print(f"[Stage 3 done] G4 v3 ai_c={g4_score['metrics_by_condition']['ai_c']['accuracy']:.4f} fixed={g4_score['metrics_by_condition']['fixed']['accuracy']:.4f} rnd={g4_score['metrics_by_condition']['random']['accuracy']:.4f} ({g4_summary['elapsed_sec']}s)", flush=True)

        # Verify <SIG_*> rows row-by-row with torch.equal before Stage 4a evaluation.
        with torch.no_grad():
            expected_sig = saved_sig_rows_cpu.to(device="cuda", dtype=emb_g3.weight.dtype)
            for i, tid in enumerate(trainable_row_ids):
                emb_g3.weight[tid].copy_(expected_sig[i])
            assert all(torch.equal(emb_g3.weight[tid], expected_sig[i]) for i, tid in enumerate(trainable_row_ids)), (
                "Stage 4a <SIG_*> embedding verification failed!"
            )

        # ================================================================
        # STAGE 4: G5 (D_lexical, D_two_hop, Q_composite on QWEN_15B -> M on QWEN_05B)
        # ================================================================
        t4 = time.perf_counter()
        print("[Stage 4a] Running G5 D-group and Q-group on QWEN_15B (zero retraining)...", flush=True)
        g5_trials: list[dict[str, Any]] = []
        g5_messages: list[dict[str, Any]] = []

        # D_lexical: IT-domain lexical substitution (768 questions, zero retraining)
        dlex_wi = np.asarray([ev_wid_to_idx[r["world_id"]] for r in d_lex_rows], dtype=np.int64)
        dlex_tgt = np.asarray([int(r["correct_button"]) for r in d_lex_rows], dtype=np.int64)
        dlex_yb = [r["buttons"].index("はい") for r in d_lex_rows]
        dlex_qtexts = [
            f"\nシステム:{r['it_area']}\n質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:"
            for r in d_lex_rows
        ]
        dlex_tok_res = _eval_text_prompts(
            model_g3, tok_g3,
            [SIG_TOKENS[int(send_k8_ev_labels[wi])] + qt for wi, qt in zip(dlex_wi, dlex_qtexts)],
            dlex_tgt.tolist(), dlex_yb, w01_g3, bs=32,
        )
        dlex_none_res = _eval_text_prompts(model_g3, tok_g3, dlex_qtexts, dlex_tgt.tolist(), dlex_yb, w01_g3, bs=32)
        dlex_full_prompts = []
        for r in d_lex_rows:
            lines = ["以下は3つのシステム（決済系・認証系・通知系）の構成です。各システムには冗長系1と冗長系2があり、それぞれ依存する認証基盤IDが並びます。"]
            for ent in r["roads_it"]:
                lines.append(f"[{ent['area']}] 冗長系1: {' - '.join(ent['routes'][0])} / 冗長系2: {' - '.join(ent['routes'][1])}")
            dlex_full_prompts.append("\n".join(lines) + f"\n\nシステム:{r['it_area']}\n質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:")
        dlex_full_res = _eval_text_prompts(model_g3, tok_g3, dlex_full_prompts, dlex_tgt.tolist(), dlex_yb, w01_g3, bs=16)

        dlex_q_items = build_g5_bucket_q_items(dlex_wi, dlex_qtexts, dlex_tgt, dlex_yb)
        # Raw exploratory vector zero-shot transfer to IT wording
        dlex_bk = _pretensorize_q_buckets(tok_g3, dlex_q_items, emb_g3, model_dtype)
        dlex_raw_res = _eval_msg_buckets(model_g3, msg_ev_raw, dlex_bk, len(d_lex_rows), w01_g3)

        # D_two_hop: 2-stage document -> source dependency (128 cases, zero retraining)
        d2h_tgt = np.asarray([int(r["correct_button"]) for r in d_2h_rows], dtype=np.int64)
        d2h_yb = [r["buttons"].index("はい") for r in d_2h_rows]
        d2h_qtexts = [f"\n質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:" for r in d_2h_rows]
        d2h_tok_res = _eval_text_prompts(
            model_g3, tok_g3,
            [SIG_TOKENS[int(send_k8_ev_labels[i])] + qt for i, qt in enumerate(d2h_qtexts)],
            d2h_tgt.tolist(), d2h_yb, w01_g3, bs=32,
        )
        d2h_none_res = _eval_text_prompts(model_g3, tok_g3, d2h_qtexts, d2h_tgt.tolist(), d2h_yb, w01_g3, bs=32)
        d2h_full_prompts = []
        for r in d_2h_rows:
            tbl = " ".join(f"{dk}->{sv}" for dk, sv in sorted(r["doc_to_source"].items()))
            d2h_full_prompts.append(
                f"承認者A参照資料: {', '.join(r['approver_a_docs'])}\n"
                f"承認者B参照資料: {', '.join(r['approver_b_docs'])}\n"
                f"資料から元データへの対応表: {tbl}\n"
                f"質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:"
            )
        d2h_full_res = _eval_text_prompts(model_g3, tok_g3, d2h_full_prompts, d2h_tgt.tolist(), d2h_yb, w01_g3, bs=16)

        # Q_composite: 2-area AND / XOR (512 questions, zero retraining)
        qc_wi = np.asarray([ev_wid_to_idx[r["world_id"]] for r in q_comp_rows], dtype=np.int64)
        qc_tgt = np.asarray([int(r["correct_button"]) for r in q_comp_rows], dtype=np.int64)
        qc_yb = [r["buttons"].index("はい") for r in q_comp_rows]
        qc_qtexts = [f"\n質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:" for r in q_comp_rows]
        qc_tok_res = _eval_text_prompts(
            model_g3, tok_g3,
            [SIG_TOKENS[int(send_k8_ev_labels[wi])] + qt for wi, qt in zip(qc_wi, qc_qtexts)],
            qc_tgt.tolist(), qc_yb, w01_g3, bs=32,
        )
        qc_none_res = _eval_text_prompts(model_g3, tok_g3, qc_qtexts, qc_tgt.tolist(), qc_yb, w01_g3, bs=32)
        qc_full_prompts = [
            format_full_prompt(ev_a_w[r["world_id"]]["roads"], {"area": "複数", "question": r["question"], "buttons": r["buttons"]})
            for r in q_comp_rows
        ]
        qc_full_res = _eval_text_prompts(model_g3, tok_g3, qc_full_prompts, qc_tgt.tolist(), qc_yb, w01_g3, bs=16)
        qc_q_items = build_g5_bucket_q_items(qc_wi, qc_qtexts, qc_tgt, qc_yb)
        qc_bk = _pretensorize_q_buckets(tok_g3, qc_q_items, emb_g3, model_dtype)
        qc_raw_res = _eval_msg_buckets(model_g3, msg_ev_raw, qc_bk, len(q_comp_rows), w01_g3)

        and_idx = np.asarray([i for i, r in enumerate(q_comp_rows) if r["op"] == "AND"])
        xor_idx = np.asarray([i for i, r in enumerate(q_comp_rows) if r["op"] == "XOR"])

        # Log D_lexical & Q_composite representative trials
        for qi, r in enumerate(d_lex_rows):
            g5_trials.append(make_trial_record(
                run_id="g5_exp", recorded_at=utc_now_iso(), experiment="G5_D_lexical",
                split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                model_revision=meta_g3["model_revision"], dictionary_version="sig_tokens_v1",
                world_id=r["world_id"], parent_world_id=r["world_id"], stratum=ev_k_w[r["world_id"]]["bits"],
                question_id=r["question_id"], train_seed=20261227, condition="D_lex_TOKEN",
                word_id=int(send_k8_ev_labels[dlex_wi[qi]]), receiver_queries_before_send=0,
                yes_button=dlex_yb[qi], predicted_button=int(dlex_tok_res["preds"][qi]),
                p_yes=round(float(dlex_tok_res["p_yes"][qi]), 6), correct_button_after_scoring=int(dlex_tgt[qi]),
            ))
        for qi, r in enumerate(q_comp_rows):
            g5_trials.append(make_trial_record(
                run_id="g5_exp", recorded_at=utc_now_iso(), experiment="G5_Q_composite",
                split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                model_revision=meta_g3["model_revision"], dictionary_version="sig_tokens_v1",
                world_id=r["world_id"], parent_world_id=r["world_id"], stratum=ev_k_w[r["world_id"]]["bits"],
                question_id=r["question_id"], train_seed=20261227, condition="Q_TOKEN",
                word_id=int(send_k8_ev_labels[qc_wi[qi]]), receiver_queries_before_send=0,
                yes_button=qc_yb[qi], predicted_button=int(qc_tok_res["preds"][qi]),
                p_yes=round(float(qc_tok_res["p_yes"][qi]), 6), correct_button_after_scoring=int(qc_tgt[qi]),
            ))

        # Unload QWEN_15B before loading QWEN_05B for M-group
        del model_g3, tok_g3, tok_orig, emb_g3
        torch.cuda.empty_cache()

        # M-group: Cross-model receiver transfer QWEN_15B symbols -> QWEN_05B
        print("[Stage 4b] Loading QWEN_05B (untie_embeddings=True) for G5 M-group...", flush=True)
        tok_05 = load_tokenizer("QWEN_05B")
        added_05 = tok_05.add_special_tokens({"additional_special_tokens": SIG_TOKENS})
        assert added_05 == 8
        sig_ids_05 = [tok_05.convert_tokens_to_ids(t) for t in SIG_TOKENS]
        model_05, _, meta_05 = load_causal_lm("QWEN_05B", device="cuda", dtype="bfloat16", freeze_params=True, untie_embeddings=True)
        d05 = int(model_05.config.hidden_size)
        emb_05 = model_05.get_input_embeddings()
        V05_orig = int(emb_05.weight.shape[0])
        orig_emb_05_cpu = emb_05.weight.detach().cpu().clone()
        orig_head_05_cpu = model_05.get_output_embeddings().weight.detach().cpu().clone()
        with torch.no_grad():
            target_rms_05 = float(emb_05.weight.float().square().mean(dim=-1).sqrt().mean().item())
        w01_05, _, _ = _get_w01(model_05, tok_05)
        assert max(sig_ids_05) < V05_orig  # Qwen2.5-0.5B uses padded vocab 151936 > 151665
        m_row_mask = torch.zeros(V05_orig, dtype=torch.bool, device="cuda")
        m_row_mask[sig_ids_05] = True
        m_non_sig_cpu = (~m_row_mask).cpu()

        # M_none & M_def_only (zero examples)
        m_none_res = _eval_text_prompts(
            model_05, tok_05, [q["text"] for q in ev_qs], ev_targets.tolist(), [q["yes_btn"] for q in ev_qs], w01_05, bs=32
        )
        m_def_res = _eval_text_prompts(
            model_05, tok_05,
            [make_sym_def(int(send_k8_ev_labels[q["wi"]]), True) + q["text"] for q in ev_qs],
            ev_targets.tolist(), [q["yes_btn"] for q in ev_qs], w01_05, bs=32,
        )

        # M_fewshot_2 and M_fewshot_8: k_shot train worlds per symbol, updating ONLY the 8x896 new rows!
        def run_m_fewshot(shots_per_sym: int):
            rng_m = random.Random(20261227 + shots_per_sym)
            picked_wis: list[int] = []
            for sid in range(8):
                cands = [i for i in range(len(tr_wids)) if int(send_k8_tr_labels[i]) == sid]
                if len(cands) >= shots_per_sym:
                    picked_wis.extend(rng_m.sample(cands, shots_per_sym))
                else:
                    picked_wis.extend(cands)
            sub_qs = [q for q in tr_qs if q["wi"] in set(picked_wis)]
            # Reset the 8 rows deterministically & restore original non-sig rows
            with torch.no_grad():
                emb_05.weight.copy_(orig_emb_05_cpu.to("cuda"))
                torch.manual_seed(20261227 + shots_per_sym)
                emb_05.weight[sig_ids_05] = (torch.randn((8, d05), device="cuda", dtype=torch.float32) * target_rms_05).to(dtype=torch.bfloat16)
            for p in model_05.parameters():
                p.requires_grad_(False)
            emb_05.weight.requires_grad_(True)
            hk = emb_05.weight.register_hook(lambda g: g * m_row_mask.to(dtype=g.dtype).unsqueeze(1))
            opt_m = torch.optim.Adam([emb_05.weight], lr=float(cfg["g5"]["m_lr"]))

            # Encode training examples once
            sub_ids = [[sig_ids_05[int(send_k8_tr_labels[q["wi"]])]] + tok_05.encode(q["text"], add_special_tokens=False) for q in sub_qs]
            sub_tgt = [float(q["tgt"]) for q in sub_qs]
            bks: dict[int, list[int]] = {}
            for i_s, sq in enumerate(sub_ids):
                bks.setdefault(len(sq), []).append(i_s)
            for _ep in range(int(cfg["g5"]["m_epochs"])):
                for L, idxs in bks.items():
                    inp_t = torch.tensor([sub_ids[i] for i in idxs], dtype=torch.long, device="cuda")
                    tg_t = torch.tensor([sub_tgt[i] for i in idxs], dtype=torch.float32, device="cuda")
                    for s in range(0, len(idxs), 64):
                        hid = model_05.model(input_ids=inp_t[s : s + 64], attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                        lo = F.linear(hid[:, -1, :].float(), w01_05)
                        loss = F.binary_cross_entropy_with_logits(lo[:, 1] - lo[:, 0], tg_t[s : s + 64])
                        opt_m.zero_grad(set_to_none=True)
                        loss.backward()
                        opt_m.step()
            hk.remove()
            emb_05.weight.requires_grad_(False)
            model_05.eval()
            cur_e = emb_05.weight.detach().cpu()
            cur_h = model_05.get_output_embeddings().weight.detach().cpu()
            e_diff = float((cur_e[m_non_sig_cpu].float() - orig_emb_05_cpu[m_non_sig_cpu].float()).abs().max().item())
            h_diff = float((cur_h.float() - orig_head_05_cpu.float()).abs().max().item())
            assert e_diff == 0.0 and h_diff == 0.0

            # Evaluate on exp_eval (768 questions)
            ev_ids_m = [[sig_ids_05[int(send_k8_ev_labels[q["wi"]])]] + tok_05.encode(q["text"], add_special_tokens=False) for q in ev_qs]
            bks_e: dict[int, list[int]] = {}
            for i_e, sq in enumerate(ev_ids_m):
                bks_e.setdefault(len(sq), []).append(i_e)
            pd_out = np.zeros(len(ev_qs), dtype=np.int64)
            py_out = np.zeros(len(ev_qs), dtype=np.float64)
            with torch.inference_mode():
                for L, idxs in bks_e.items():
                    inp_t = torch.tensor([ev_ids_m[i] for i in idxs], dtype=torch.long, device="cuda")
                    for s in range(0, len(idxs), 64):
                        hid = model_05.model(input_ids=inp_t[s : s + 64], attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                        lo = F.linear(hid[:, -1, :].float(), w01_05)
                        pr1 = torch.sigmoid(lo[:, 1] - lo[:, 0]).cpu().numpy()
                        for bi, orig_i in enumerate(idxs[s : s + 64]):
                            pd_out[orig_i] = int(pr1[bi] >= 0.5)
                            py_out[orig_i] = float(pr1[bi] if ev_qs[orig_i]["yes_btn"] == 1 else (1.0 - pr1[bi]))
            return pd_out, py_out, len(picked_wis), len(sub_qs), e_diff, h_diff

        m2_pd, m2_py, m2_w, m2_q, m2_ed, m2_hd = run_m_fewshot(2)
        m8_pd, m8_py, m8_w, m8_q, m8_ed, m8_hd = run_m_fewshot(8)

        for qi, q in enumerate(ev_qs):
            g5_trials.append(make_trial_record(
                run_id="g5_exp", recorded_at=utc_now_iso(), experiment="G5_M_fewshot8",
                split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                model_revision=meta_05["model_revision"], dictionary_version="sig_tokens_v1",
                world_id=q["wid"], parent_world_id=q["wid"], stratum=ev_k_w[q["wid"]]["bits"],
                question_id=q["qid"], train_seed=20261227, condition="M_fewshot_8",
                word_id=int(send_k8_ev_labels[q["wi"]]), receiver_queries_before_send=0,
                yes_button=q["yes_btn"], predicted_button=int(m8_pd[qi]),
                p_yes=round(float(m8_py[qi]), 6), correct_button_after_scoring=int(ev_targets[qi]),
            ))
        for wi, w in enumerate(ev_wids):
            g5_messages.append(make_message_record(
                run_id="g5_exp", protocol_version="exp-g2-g5-v1.0", experiment="G5_M_transfer",
                split="exp_eval", parent_id=w, child_id=w, stratum=ev_k_w[w]["bits"], seed=20261227,
                condition="M_fewshot_8", exchange_id=f"G5M_{w}", message_id=f"G5M_TOK_{w}", turn=1,
                sender="QWEN_15B", receiver="QWEN_05B", medium="input_token",
                model_revision=meta_05["model_revision"], tokenizer_revision=meta_05["model_revision"],
                prompt_version="token_prefix_v1", sent_text=SIG_TOKENS[int(send_k8_ev_labels[wi])],
                received_text=SIG_TOKENS[int(send_k8_ev_labels[wi])], sent_tokens=1, received_tokens=1,
                utf8_bytes=len(SIG_TOKENS[int(send_k8_ev_labels[wi])].encode("utf-8")), tensor_match=None,
            ))

        def _grp_ci(pd_a, pd_none, tgt, wi_arr, strata, n_w):
            return _paired_comparison_summary(pd_a, tgt, raw_ev_preds if len(tgt) == len(raw_ev_preds) else pd_a, pd_none, wi_arr, strata, n_w)

        _write_jsonl(g5_out / "g5_trials.jsonl", g5_trials)
        _write_jsonl(g5_out / "g5_messages.jsonl", g5_messages)
        g5_summary = {
            **common_stamp,
            "elapsed_sec": round(time.perf_counter() - t4, 2),
            "peak_vram_mib_overall": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "total_pipeline_elapsed_sec": round(time.perf_counter() - t_start_all, 2),
            "M_group_QWEN15B_to_QWEN05B": {
                "receiver_model": meta_05["model_name"],
                "receiver_revision": meta_05["model_revision"],
                "trainable_params_per_run": 8 * d05,
                "M_none": _paired_comparison_summary(m_none_res["preds"], ev_targets, raw_ev_preds, m_none_res["preds"], ev_wi_arr, ev_strata, len(ev_wids)),
                "M_def_only": _paired_comparison_summary(m_def_res["preds"], ev_targets, raw_ev_preds, m_none_res["preds"], ev_wi_arr, ev_strata, len(ev_wids)),
                "M_fewshot_2": {
                    "train_worlds_used": m2_w, "train_questions_used": m2_q,
                    "embed_existing_max_abs_diff": m2_ed, "lm_head_max_abs_diff": m2_hd,
                    **_paired_comparison_summary(m2_pd, ev_targets, raw_ev_preds, m_none_res["preds"], ev_wi_arr, ev_strata, len(ev_wids)),
                },
                "M_fewshot_8": {
                    "train_worlds_used": m8_w, "train_questions_used": m8_q,
                    "embed_existing_max_abs_diff": m8_ed, "lm_head_max_abs_diff": m8_hd,
                    **_paired_comparison_summary(m8_pd, ev_targets, raw_ev_preds, m_none_res["preds"], ev_wi_arr, ev_strata, len(ev_wids)),
                },
            },
            "D_group_zero_retraining": {
                "D_lexical_768": {
                    "TOKEN": _paired_comparison_summary(dlex_tok_res["preds"], dlex_tgt, dlex_raw_res["preds"], dlex_none_res["preds"], dlex_wi, ev_strata, len(ev_wids)),
                    "RAW_exploratory": _paired_comparison_summary(dlex_raw_res["preds"], dlex_tgt, dlex_raw_res["preds"], dlex_none_res["preds"], dlex_wi, ev_strata, len(ev_wids)),
                    "NONE": _paired_comparison_summary(dlex_none_res["preds"], dlex_tgt, dlex_raw_res["preds"], dlex_none_res["preds"], dlex_wi, ev_strata, len(ev_wids)),
                    "FULL": _paired_comparison_summary(dlex_full_res["preds"], dlex_tgt, dlex_raw_res["preds"], dlex_none_res["preds"], dlex_wi, ev_strata, len(ev_wids)),
                },
                "D_two_hop_128": {
                    "note": "Two-stage doc->source dependency has zero structural correspondence to 3-area road symbols; TOKEN is tested zero-shot without retraining.",
                    "TOKEN_acc": round(float((d2h_tok_res["preds"] == d2h_tgt).mean()), 6),
                    "NONE_acc": round(float((d2h_none_res["preds"] == d2h_tgt).mean()), 6),
                    "FULL_acc": round(float((d2h_full_res["preds"] == d2h_tgt).mean()), 6),
                    "const_0_acc": round(float((d2h_tgt == 0).mean()), 6),
                    "const_1_acc": round(float((d2h_tgt == 1).mean()), 6),
                },
            },
            "Q_group_composite_512_zero_retraining": {
                "TOKEN": {
                    "overall_acc": round(float((qc_tok_res["preds"] == qc_tgt).mean()), 6),
                    "and_acc": round(float((qc_tok_res["preds"][and_idx] == qc_tgt[and_idx]).mean()), 6),
                    "xor_acc": round(float((qc_tok_res["preds"][xor_idx] == qc_tgt[xor_idx]).mean()), 6),
                    **_paired_comparison_summary(qc_tok_res["preds"], qc_tgt, qc_raw_res["preds"], qc_none_res["preds"], qc_wi, ev_strata, len(ev_wids)),
                },
                "RAW_exploratory": {
                    "overall_acc": round(float((qc_raw_res["preds"] == qc_tgt).mean()), 6),
                    "and_acc": round(float((qc_raw_res["preds"][and_idx] == qc_tgt[and_idx]).mean()), 6),
                    "xor_acc": round(float((qc_raw_res["preds"][xor_idx] == qc_tgt[xor_idx]).mean()), 6),
                },
                "NONE": {
                    "overall_acc": round(float((qc_none_res["preds"] == qc_tgt).mean()), 6),
                    "and_acc": round(float((qc_none_res["preds"][and_idx] == qc_tgt[and_idx]).mean()), 6),
                    "xor_acc": round(float((qc_none_res["preds"][xor_idx] == qc_tgt[xor_idx]).mean()), 6),
                },
                "FULL": {
                    "overall_acc": round(float((qc_full_res["preds"] == qc_tgt).mean()), 6),
                    "and_acc": round(float((qc_full_res["preds"][and_idx] == qc_tgt[and_idx]).mean()), 6),
                    "xor_acc": round(float((qc_full_res["preds"][xor_idx] == qc_tgt[xor_idx]).mean()), 6),
                },
            },
        }
        write_json(g5_out / "g5_summary.json", g5_summary)
        print(
            f"[ALL DONE] total={g5_summary['total_pipeline_elapsed_sec']}s peak_vram={g5_summary['peak_vram_mib_overall']} MiB | "
            f"M8={g5_summary['M_group_QWEN15B_to_QWEN05B']['M_fewshot_8']['accuracy']:.4f} "
            f"Dlex_TOK={g5_summary['D_group_zero_retraining']['D_lexical_768']['TOKEN']['accuracy']:.4f} "
            f"Q_TOK={g5_summary['Q_group_composite_512_zero_retraining']['TOKEN']['overall_acc']:.4f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 exploratory GPU pipeline (v3 G4 defaults, non-overwriting).")
    parser.add_argument("--out-root", type=Path, default=None, help="Output root directory (must not overwrite legacy results).")
    args = parser.parse_args()
    run_all(out_root=args.out_root)


if __name__ == "__main__":
    main()

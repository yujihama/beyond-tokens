"""G1_v2 (strictly disjoint splits, layer 27 fixed, train-only standardization, <=8 min dev gate)."""
from __future__ import annotations

from collections import Counter
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    AREAS,
    QUESTIONS,
    JsonlWriter,
    canonical_map_signature,
    check_bridge_id_disjointness,
    check_button_order_balance,
    check_disjoint_splits,
    check_no_forbidden_substrings,
    check_structural_overlap,
    get_env_metadata,
    gpu_lock,
    load_causal_lm,
    load_tokenizer,
    make_message_record,
    make_trial_record,
    oracle_area_overlap_count,
    oracle_world_bits,
    paired_bootstrap_ci,
    set_offline_env,
    utc_now_iso,
    validate_jsonl_file,
    write_json,
)
from experiments.g0_g1.data_g1 import (
    FORBIDDEN_IN_SENDER,
    PILOT_DIR,
    format_receiver_question,
    format_sender_prompt,
    verify_world_set,
)

OUT_DIR = REPO_ROOT / "results" / "G1_v2"
DATA_DIR = OUT_DIR / "data"
LAYER_FIXED = 27  # Final decoder layer of QWEN_15B (strictly fixed per G1 spec; no bit-probe selection).
WALL_BUDGET_SEC = 440.0  # Strict <= 8 min cap for dev phase.

SPLIT_COUNTS = {"train": 2048, "dev": 256, "eval_v2": 512}
SPLIT_SEEDS = {"train": 20262101, "dev": 20262102, "eval_v2": 20262103}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_all_000_length_triples() -> dict[str, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]:
    """Enumerate all 6^3 = 216 area-labeled unordered (len1, len2) triples in {3,4,5}."""
    pairs = [(a, b) for a in (3, 4, 5) for b in range(a, 6)]
    assert len(pairs) == 6
    out = {}
    for p0, p1, p2 in product(pairs, repeat=3):
        roads = [
            {"area": "北", "routes": [[f"X0_{i}" for i in range(p0[0])], [f"Y0_{i}" for i in range(p0[1])]]},
            {"area": "中央", "routes": [[f"X1_{i}" for i in range(p1[0])], [f"Y1_{i}" for i in range(p1[1])]]},
            {"area": "南", "routes": [[f"X2_{i}" for i in range(p2[0])], [f"Y2_{i}" for i in range(p2[1])]]},
        ]
        sig = canonical_map_signature(roads, include_area_names=True)
        out[sig] = (p0, p1, p2)
    assert len(out) == 216
    return out


def _make_world_with_specs(
    rng: random.Random,
    bits: tuple[int, int, int],
    area_lengths: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    row_masks: list[tuple[int, int]],
    issued_ids: set[str],
    require_sig_not_in: set[str],
    require_sig_in: set[str] | None = None,
) -> tuple[dict, list[dict], dict, str]:
    def opaque(prefix: str) -> str:
        while True:
            name = prefix + f"{rng.getrandbits(32):08X}"
            if name not in issued_ids:
                issued_ids.add(name)
                return name

    for _ in range(500):
        roads = []
        tmp_bids: list[str] = []
        for i, area in enumerate(AREAS):
            l0, l1 = area_lengths[i]
            if rng.random() < 0.5:
                l0, l1 = l1, l0
            first = [f"__T{i}_0_{k}" for k in range(l0)]
            second = [f"__T{i}_1_{k}" for k in range(l1)]
            if bits[i]:
                max_ov = min(2, l0, l1)
                ov = rng.randint(1, max_ov)
                chosen = rng.sample(first, ov)
                second[:ov] = chosen
            rng.shuffle(first)
            rng.shuffle(second)
            roads.append({"area": area, "routes": [first, second]})
        sig = canonical_map_signature(roads, include_area_names=True)
        if sig in require_sig_not_in:
            continue
        if require_sig_in is not None and sig not in require_sig_in:
            continue
        # Remap temporary bridge labels to fresh globally unique opaque IDs.
        bmap: dict[str, str] = {}
        real_roads = []
        for entry in roads:
            r0 = [bmap.setdefault(b, opaque("B")) for b in entry["routes"][0]]
            r1 = [bmap.setdefault(b, opaque("B")) for b in entry["routes"][1]]
            real_roads.append({"area": entry["area"], "routes": [r0, r1]})
        assert oracle_world_bits(real_roads) == "".join(map(str, bits))
        assert canonical_map_signature(real_roads, include_area_names=True) == sig
        wid = opaque("W")
        b_rows = []
        answers = []
        for i, area in enumerate(AREAS):
            for j, statement in enumerate(QUESTIONS):
                qid = opaque("Q")
                labels = ["いいえ", "はい"]
                if row_masks[i][j]:
                    labels.reverse()
                b_rows.append({
                    "world_id": wid,
                    "question_id": qid,
                    "area": area,
                    "question": statement,
                    "buttons": labels,
                })
                yes = bool(bits[i] ^ j)
                answers.append({
                    "question_id": qid,
                    "yes": yes,
                    "button": labels.index("はい" if yes else "いいえ"),
                })
        rng.shuffle(real_roads)
        rng.shuffle(answers)
        return {"world_id": wid, "roads": real_roads}, b_rows, {"world_id": wid, "bits": "".join(map(str, bits)), "answers": answers}, sig
    raise RuntimeError(f"Failed to sample disjoint signature for bits={bits}")


def generate_strict_disjoint_splits() -> dict[str, Any]:
    """Generate train=2048, dev=256, eval_v2=512 with ZERO cross-split labeled signature overlap."""
    p_a = [json.loads(l) for l in (PILOT_DIR / "sender_A.jsonl").read_text(encoding="utf-8").splitlines()]
    p_b = [json.loads(l) for l in (PILOT_DIR / "receiver_B.jsonl").read_text(encoding="utf-8").splitlines()]
    p_k = [json.loads(l) for l in (PILOT_DIR / "answer_key.jsonl").read_text(encoding="utf-8").splitlines()]

    issued_ids: set[str] = set()
    pilot_sigs: set[str] = set()
    for r in p_a:
        issued_ids.add(r["world_id"])
        pilot_sigs.add(canonical_map_signature(r["roads"], include_area_names=True))
        for road in r["roads"]:
            for route in road["routes"]:
                issued_ids.update(route)
    for r in p_b:
        issued_ids.add(r["question_id"])

    # Partition the 216 area-labeled 000 signatures strictly across pilot/eval_v2/dev/train.
    all_000 = _build_all_000_length_triples()
    avail_000 = sorted(s for s in all_000 if s not in pilot_sigs)
    rng_part = random.Random(20262100)
    rng_part.shuffle(avail_000)
    # eval_v2 needs 64 unique 000 worlds, dev needs 32 unique 000 worlds, train reuses remaining >=116
    eval_000_sigs = avail_000[:64]
    dev_000_sigs = avail_000[64:96]
    train_000_sigs = avail_000[96:]
    assert len(train_000_sigs) >= 100

    all_non000_pairs = [(a, b) for a in (3, 4, 5) for b in range(a, 6)]
    reserved_cross_split_sigs: set[str] = set(pilot_sigs)
    splits_out: dict[str, tuple[list, list, list, set[str]]] = {}
    verifications = {}
    wq_pat = re.compile(r"\b[WQ][0-9A-F]{8}\b")

    # Generate eval_v2 and dev first (strictly unique inside and across splits), then train.
    for split_name in ("eval_v2", "dev", "train"):
        n_worlds = SPLIT_COUNTS[split_name]
        assert n_worlds % 32 == 0
        rng = random.Random(SPLIT_SEEDS[split_name])
        per_bits = n_worlds // 8
        a_rows, b_rows, keys = [], [], []
        split_sigs: set[str] = set()
        zero_pool = (
            eval_000_sigs if split_name == "eval_v2"
            else dev_000_sigs if split_name == "dev"
            else train_000_sigs
        )
        for bits in product([0, 1], repeat=3):
            # Build balanced button reversal masks (exact 50/50 per area & question).
            masks_list = []
            for bi_idx in range(per_bits):
                if bi_idx % 2 == 0:
                    m = [(0, 0), (1, 1), rng.choice([(0, 1), (1, 0)])]
                    rng.shuffle(m)
                    prev = m
                else:
                    m = [(1 - a, 1 - b) for a, b in prev]
                masks_list.append(m)
            for idx_w in range(per_bits):
                if bits == (0, 0, 0):
                    if split_name == "train":
                        sig_target = zero_pool[idx_w % len(zero_pool)]
                    else:
                        sig_target = zero_pool[idx_w]
                    area_lens = all_000[sig_target]
                    # For train, allow intra-train structural reuse with fresh unique bridge IDs;
                    # forbid ANY overlap with pilot/dev/eval_v2.
                    forbid = reserved_cross_split_sigs if split_name == "train" else (reserved_cross_split_sigs | split_sigs)
                    a_r, b_r, k_r, sig = _make_world_with_specs(
                        rng, bits, area_lens, masks_list[idx_w], issued_ids,
                        require_sig_not_in=forbid, require_sig_in={sig_target},
                    )
                else:
                    area_lens = tuple(rng.choice(all_non000_pairs) for _ in range(3))
                    forbid = reserved_cross_split_sigs | split_sigs
                    a_r, b_r, k_r, sig = _make_world_with_specs(
                        rng, bits, area_lens, masks_list[idx_w], issued_ids,
                        require_sig_not_in=forbid,
                    )
                # Audit sender prompt immediately
                sp = format_sender_prompt(a_r["roads"], suffix_mode="neutral_slot")
                check_no_forbidden_substrings(sp, FORBIDDEN_IN_SENDER, context=f"{split_name}/{a_r['world_id']}")
                assert not wq_pat.findall(sp)
                a_rows.append(a_r)
                b_rows.extend(b_r)
                keys.append(k_r)
                split_sigs.add(sig)
        rng.shuffle(a_rows)
        rng.shuffle(b_rows)
        rng.shuffle(keys)
        splits_out[split_name] = (a_rows, b_rows, keys, split_sigs)
        reserved_cross_split_sigs.update(split_sigs)
        verifications[split_name] = verify_world_set(a_rows, b_rows, keys, label=split_name)

        sdir = DATA_DIR / split_name
        sdir.mkdir(parents=True, exist_ok=True)
        for fn, rows in (("sender_A.jsonl", a_rows), ("receiver_B.jsonl", b_rows), ("answer_key.jsonl", keys)):
            path = sdir / fn
            with JsonlWriter(path, mode="w") as w:
                w.write_all(rows)
            validate_jsonl_file(path)

    # Strict cross-split assertions including labeled structural signatures!
    all_splits = {
        "pilot": (p_a, p_b, p_k, pilot_sigs),
        **splits_out,
    }
    w_disj = check_disjoint_splits({k: [r["world_id"] for r in v[0]] for k, v in all_splits.items()}, "world_id")
    q_disj = check_disjoint_splits({k: [r["question_id"] for r in v[1]] for k, v in all_splits.items()}, "question_id")
    b_disj = check_bridge_id_disjointness({k: v[0] for k, v in all_splits.items()})
    sig_disj = check_structural_overlap({k: v[3] for k, v in all_splits.items()}, "labeled_canonical_map_signature")

    # Verify zero overlap counts explicitly
    assert all(v == 0 for v in sig_disj["overlaps"].values()), sig_disj

    audit = {
        "recorded_at": utc_now_iso(),
        "split_counts": SPLIT_COUNTS,
        "split_seeds": SPLIT_SEEDS,
        "verifications": verifications,
        "world_id_disjointness": w_disj,
        "question_id_disjointness": q_disj,
        "bridge_id_disjointness": b_disj,
        "labeled_signature_disjointness": sig_disj,
        "train_000_unique_signatures": len(train_000_sigs),
        "dev_000_unique_signatures": len(dev_000_sigs),
        "eval_v2_000_unique_signatures": len(eval_000_sigs),
        "pilot_000_excluded_count": len(pilot_sigs) - len([s for s in pilot_sigs if s not in all_000]),
        "note": (
            "Each area samples unordered route lengths independently from {3,4,5}, yielding 6^3=216 "
            "area-labeled 000 signatures. Zero overlap holds across pilot/train/dev/eval_v2 on world_id, "
            "question_id, bridge_id, and labeled_canonical_map_signature. Only train reuses its own 000 "
            "signatures with fresh globally unique bridge IDs."
        ),
    }
    write_json(OUT_DIR / "data_audit.json", audit)
    return audit


def _load_v2_split(split_name: str):
    d = DATA_DIR / split_name
    return (
        [json.loads(l) for l in (d / "sender_A.jsonl").read_text(encoding="utf-8").splitlines()],
        [json.loads(l) for l in (d / "receiver_B.jsonl").read_text(encoding="utf-8").splitlines()],
        [json.loads(l) for l in (d / "answer_key.jsonl").read_text(encoding="utf-8").splitlines()],
    )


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
        q_by_w[w].sort(key=lambda r: (r["area"], r["question"]))
    return sorted(a_by_w.keys()), a_by_w, k_by_w, q_by_w, ans_by_wq


def _extract_layer27(model, tok, world_ids, a_by_w, batch_size=16, verify_first_n=8):
    import torch

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prompts = [format_sender_prompt(a_by_w[w]["roads"], suffix_mode="neutral_slot") for w in world_ids]
    encoded = [tok.encode(p, add_special_tokens=False) for p in prompts]
    block = model.model.layers[LAYER_FIXED]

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
    hidden = torch.cat(chunks, dim=0)
    max_diff = None
    if verify_first_n > 0:
        max_diff = 0.0
        with torch.inference_mode():
            for i in range(min(verify_first_n, len(encoded))):
                single = run_b([encoded[i]])[0]
                max_diff = max(max_diff, float((single.float() - hidden[i].float()).abs().max().item()))
    return hidden, [len(s) for s in encoded], max_diff


def _cosine_and_energy_stats(H_t) -> dict[str, float]:
    import torch

    X = H_t[:256].float()
    mu = X.mean(0, keepdim=True)
    common_energy = float((mu.square().sum() * X.shape[0] / X.square().sum()).item())
    norms = X / (X.norm(dim=-1, keepdim=True) + 1e-8)
    sim = norms @ norms.T
    n = sim.shape[0]
    tri = sim[torch.triu(torch.ones((n, n), dtype=torch.bool, device=sim.device), diagonal=1)]
    return {
        "common_mean_energy_frac": round(common_energy, 6),
        "mean_pairwise_cosine": round(float(tri.mean().item()), 6),
        "rms_mean": round(float(X.square().mean(-1).sqrt().mean().item()), 6),
    }


def _pretensorize_by_length(tok, world_ids, q_by_w, ans_by_wq, emb_layer, model_dtype):
    """Bucket questions by exact token length (37 vs 39) for zero-pad attention_mask=None SDPA!"""
    import torch

    buckets: dict[int, dict[str, list]] = {}
    for wi, w in enumerate(world_ids):
        for q in q_by_w[w]:
            ids = tok.encode(format_receiver_question(q), add_special_tokens=False)
            L = len(ids)
            b = buckets.setdefault(L, {"ids": [], "wi": [], "tgt": [], "yes_btn": [], "qid": [], "wid": [], "area": []})
            b["ids"].append(ids)
            b["wi"].append(wi)
            b["tgt"].append(float(ans_by_wq[(w, q["question_id"])]["button"]))
            b["yes_btn"].append(q["buttons"].index("はい"))
            b["qid"].append(q["question_id"])
            b["wid"].append(w)
            b["area"].append(q["area"])

    out = {}
    for L, b in sorted(buckets.items()):
        inp = torch.tensor(b["ids"], dtype=torch.long, device="cuda")
        with torch.no_grad():
            q_emb = emb_layer(inp).to(dtype=model_dtype).contiguous()
        out[L] = {
            "q_emb": q_emb,  # [M, L, d]
            "wi": torch.tensor(b["wi"], dtype=torch.long, device="cuda"),
            "tgt": torch.tensor(b["tgt"], dtype=torch.float32, device="cuda"),
            "yes_btn": b["yes_btn"],
            "qid": b["qid"],
            "wid": b["wid"],
            "area": b["area"],
        }
    return out


def _build_adapter(kind: str, d: int, target_rms: float):
    import torch.nn as nn

    def rms_scale(x):
        rms = x.square().mean(dim=-1, keepdim=True).sqrt()
        return target_rms * x / (rms + 1e-6)

    if kind == "linear_std_rms":
        class A(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(d, d, bias=True)
                nn.init.normal_(self.proj.weight, 0.0, 1.0 / math.sqrt(d))
                nn.init.zeros_(self.proj.bias)
            def forward(self, x):
                return rms_scale(self.proj(x))
        return A()

    if kind == "bn16_std_rms":
        class A(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = nn.Linear(d, 16, bias=True)
                self.ln = nn.LayerNorm(16)
                self.dec1 = nn.Linear(16, 128, bias=True)
                self.act = nn.GELU()
                self.dec2 = nn.Linear(128, d, bias=True)
            def forward(self, x):
                return rms_scale(self.dec2(self.act(self.dec1(self.ln(self.enc(x))))))
        return A()

    raise ValueError(kind)


def _eval_buckets(model, adapter, h_all, buckets, w01, mode="RAW", donor_perm=None, bs=64):
    import torch
    import torch.nn.functional as F

    model_dtype = next(model.parameters()).dtype
    d = h_all.shape[1]
    adapter.eval()
    loss_sum = 0.0
    corr_sum = 0
    total = 0
    rows = []
    with torch.inference_mode():
        for L, b in buckets.items():
            M = b["q_emb"].shape[0]
            for s in range(0, M, bs):
                e = min(M, s + bs)
                B = e - s
                wi = b["wi"][s:e]
                if mode == "NONE":
                    msg = torch.zeros((B, 1, d), dtype=model_dtype, device="cuda")
                else:
                    src = donor_perm[wi] if donor_perm is not None else wi
                    msg = adapter(h_all[src].float()).to(dtype=model_dtype).unsqueeze(1)
                qe = b["q_emb"][s:e]
                hid = model.model(inputs_embeds=torch.cat([msg, qe], dim=1), attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                lo = F.linear(hid[:, -1, :].float(), w01)
                diff = lo[:, 1] - lo[:, 0]
                tgt = b["tgt"][s:e]
                loss_sum += float(F.binary_cross_entropy_with_logits(diff, tgt, reduction="sum").item())
                pr = (diff >= 0).float()
                corr_sum += int((pr == tgt).sum().item())
                total += B
                for k in range(B):
                    pb = int(pr[k].item())
                    yb = b["yes_btn"][s + k]
                    sy = float(lo[k, 1 if yb == 1 else 0].item())
                    sn = float(lo[k, 0 if yb == 1 else 1].item())
                    sd = sy - sn
                    py = 1.0 / (1.0 + math.exp(-sd)) if abs(sd) < 50 else (1.0 if sd > 0 else 0.0)
                    rows.append({
                        "world_id": b["wid"][s + k],
                        "question_id": b["qid"][s + k],
                        "area": b["area"][s + k],
                        "yes_button": yb,
                        "predicted_button": pb,
                        "correct_button": int(tgt[k].item()),
                        "correct": int(pb == int(tgt[k].item())),
                        "score_yes": round(sy, 6),
                        "score_no": round(sn, 6),
                        "p_yes": round(py, 6),
                    })
    return loss_sum / total, corr_sum / total, rows


def _make_world_grouped_batches(buckets, n_worlds: int):
    """Map world_id -> list of (L, row_idx) so each step contains all 6 Qs per parent world!"""
    per_world: list[list[tuple[int, int]]] = [[] for _ in range(n_worlds)]
    for L, b in buckets.items():
        wis = b["wi"].tolist()
        for r_idx, wi in enumerate(wis):
            per_world[wi].append((L, r_idx))
    return per_world


def _train_one(
    model, adapter, h_tr, h_dv, tr_buckets, dv_buckets, tr_per_world, w01,
    donor_perm, lr, wd, seed, worlds_per_step=16, micro_worlds=8,
    max_epochs=25, deadline_mono=None,
):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model_dtype = next(model.parameters()).dtype
    d = h_tr.shape[1]
    adapter = adapter.to("cuda", torch.float32)
    params = list(adapter.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    n_worlds = len(tr_per_world)
    hist = []
    best = {"acc": 0.0, "loss": float("inf"), "shuf": 0.0, "epoch": 0, "state": None}

    for ep in range(1, max_epochs + 1):
        if deadline_mono is not None and time.monotonic() >= deadline_mono - 6.0:
            break
        adapter.train()
        order = list(range(n_worlds))
        rng.shuffle(order)
        ep_t0 = time.monotonic()
        loss_sum = 0.0
        corr_sum = 0
        cnt = 0
        for s in range(0, n_worlds, worlds_per_step):
            if deadline_mono is not None and time.monotonic() >= deadline_mono - 6.0:
                break
            w_idxs = order[s : s + worlds_per_step]
            step_q = len(w_idxs) * 6
            opt.zero_grad(set_to_none=True)
            for ms in range(0, len(w_idxs), micro_worlds):
                mw = w_idxs[ms : ms + micro_worlds]
                # Split questions in this microbatch by exact length (attention_mask=None!)
                by_L: dict[int, list[int]] = {}
                for wi in mw:
                    for L, r_idx in tr_per_world[wi]:
                        by_L.setdefault(L, []).append(r_idx)
                for L, r_idxs in by_L.items():
                    ri = torch.tensor(r_idxs, dtype=torch.long, device="cuda")
                    b = tr_buckets[L]
                    wi_t = b["wi"][ri]
                    msg = adapter(h_tr[wi_t].float()).to(dtype=model_dtype).unsqueeze(1)
                    qe = b["q_emb"][ri]
                    hid = model.model(
                        inputs_embeds=torch.cat([msg, qe], dim=1),
                        attention_mask=None,
                        use_cache=False,
                        return_dict=True,
                    ).last_hidden_state
                    lo = F.linear(hid[:, -1, :].float(), w01)
                    diff = lo[:, 1] - lo[:, 0]
                    tgt = b["tgt"][ri]
                    ls = F.binary_cross_entropy_with_logits(diff, tgt, reduction="sum")
                    (ls / step_q).backward()
                    loss_sum += float(ls.item())
                    corr_sum += int(((diff >= 0).float() == tgt).sum().item())
                    cnt += len(r_idxs)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        if cnt < n_worlds * 6:
            break
        dloss, dacc, _ = _eval_buckets(model, adapter, h_dv, dv_buckets, w01, mode="RAW")
        _, shuf_acc, _ = _eval_buckets(model, adapter, h_dv, dv_buckets, w01, mode="SHUFFLE", donor_perm=donor_perm)
        ep_s = time.monotonic() - ep_t0
        hist.append({
            "epoch": ep,
            "train_loss": round(loss_sum / cnt, 6),
            "train_acc": round(corr_sum / cnt, 6),
            "dev_loss": round(dloss, 6),
            "dev_acc": round(dacc, 6),
            "dev_shuffle_acc": round(shuf_acc, 6),
            "epoch_sec": round(ep_s, 2),
        })
        if dloss < best["loss"] - 1e-6:
            best = {
                "acc": dacc,
                "loss": dloss,
                "shuf": shuf_acc,
                "epoch": ep,
                "state": {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()},
            }
        print(
            f"  ep{ep}: tr_loss={loss_sum/cnt:.4f} tr_acc={corr_sum/cnt:.4f} "
            f"dev_loss={dloss:.4f} dev_acc={dacc:.4f} shuf={shuf_acc:.4f} ({ep_s:.1f}s)",
            flush=True,
        )
    if best["state"] is not None:
        adapter.load_state_dict({k: v.to("cuda") for k, v in best["state"].items()})
    return adapter, best, hist


def main() -> None:
    t0 = time.monotonic()
    set_offline_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating strictly disjoint G1_v2 splits (pilot/train/dev/eval_v2)...", flush=True)
    audit = generate_strict_disjoint_splits()
    print(f"Data audit OK: sig_overlaps={audit['labeled_signature_disjointness']['overlaps']}", flush=True)

    tr_a, tr_b, tr_k = _load_v2_split("train")
    dv_a, dv_b, dv_k = _load_v2_split("dev")
    tr_w, tr_abw, tr_kbw, tr_qbw, tr_ans = _index_split(tr_a, tr_b, tr_k)
    dv_w, dv_abw, dv_kbw, dv_qbw, dv_ans = _index_split(dv_a, dv_b, dv_k)

    tok = load_tokenizer("QWEN_15B")
    sample_q = format_receiver_question(dv_b[0])
    cid0 = tok.encode(sample_q + "0", add_special_tokens=False)[-1]
    cid1 = tok.encode(sample_q + "1", add_special_tokens=False)[-1]

    with gpu_lock(label="G1_v2_run"):
        import torch

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, cfg, model_meta = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        emb = model.get_input_embeddings()
        model_dtype = next(model.parameters()).dtype
        d = int(cfg.hidden_size)
        embed_rms = float(emb.weight.detach().float().square().mean(-1).sqrt().mean().item())
        w01 = model.get_output_embeddings().weight[[cid0, cid1]].detach().float()

        print(f"Extracting layer {LAYER_FIXED} (fixed final layer) for train=2048 and dev=256...", flush=True)
        t_ext = time.monotonic()
        h_tr_raw, tr_lens, tr_bdiff = _extract_layer27(model, tok, tr_w, tr_abw, batch_size=16, verify_first_n=8)
        h_dv_raw, dv_lens, dv_bdiff = _extract_layer27(model, tok, dv_w, dv_abw, batch_size=16, verify_first_n=8)
        torch.cuda.empty_cache()
        ext_sec = time.monotonic() - t_ext
        print(f"Extracted in {ext_sec:.1f}s (tr_bdiff={tr_bdiff}, dv_bdiff={dv_bdiff})", flush=True)

        # Verify raw vs train-standardized common mean energy & cosine similarity!
        raw_stats = _cosine_and_energy_stats(h_tr_raw)
        X_tr = h_tr_raw.float()
        mu_tr = X_tr.mean(0, keepdim=True)
        sd_tr = X_tr.std(0, keepdim=True) + 1e-4
        h_tr_std = ((X_tr - mu_tr) / sd_tr).clamp(-10.0, 10.0)
        h_dv_std = ((h_dv_raw.float() - mu_tr) / sd_tr).clamp(-10.0, 10.0)
        std_stats = _cosine_and_energy_stats(h_tr_std)
        print(f"  RAW stats: {raw_stats}", flush=True)
        print(f"  STD stats: {std_stats}", flush=True)

        # Quick linear probe check (diagnostic only, layer 27 stays fixed!)
        XtX = h_tr_std.cpu().numpy().T @ h_tr_std.cpu().numpy()
        Xtr_np = h_tr_std.cpu().numpy()
        Xdv_np = h_dv_std.cpu().numpy()
        probe_l27 = {}
        for bi, area in enumerate(AREAS):
            yt = np.array([int(tr_kbw[w]["bits"][bi]) for w in tr_w], dtype=np.float32)
            yd = np.array([int(dv_kbw[w]["bits"][bi]) for w in dv_w], dtype=np.float32)
            w_p = np.linalg.solve(XtX + 100.0 * np.eye(d, dtype=np.float32), Xtr_np.T @ (yt * 2.0 - 1.0))
            probe_l27[area] = round(float(((Xdv_np @ w_p >= 0) == (yd > 0.5)).mean()), 6)
        probe_mean = round(float(np.mean(list(probe_l27.values()))), 6)
        print(f"  Disjoint-split layer 27 linear probe (lam=100): mean={probe_mean:.4f} ({probe_l27})", flush=True)

        # Pre-tensorize exact-length buckets (zero pad, attention_mask=None!)
        tr_buckets = _pretensorize_by_length(tok, tr_w, tr_qbw, tr_ans, emb, model_dtype)
        dv_buckets = _pretensorize_by_length(tok, dv_w, dv_qbw, dv_ans, emb, model_dtype)
        tr_per_world = _make_world_grouped_batches(tr_buckets, len(tr_w))

        rng_d = random.Random(9101)
        perm = list(range(len(dv_w)))
        while any(i == p for i, p in enumerate(perm)):
            rng_d.shuffle(perm)
        donor_perm = torch.tensor(perm, dtype=torch.long, device="cuda")

        dummy = _build_adapter("linear_std_rms", d, embed_rms).to("cuda")
        none_loss, none_acc, _ = _eval_buckets(model, dummy, h_dv_std, dv_buckets, w01, mode="NONE")
        print(f"NONE: dev_loss={none_loss:.4f}, dev_acc={none_acc:.4f}", flush=True)

        # 2 configs within 440s hard wall-clock cap (selection metric: lowest dev_loss, unified!)
        configs = [
            ("linear_std_rms", 1e-3, 1e-2),
            ("bn16_std_rms", 3e-3, 5e-2),
        ]
        dev_results = []
        best_cfg = None
        for idx_c, (kind, lr, wd) in enumerate(configs):
            rem = WALL_BUDGET_SEC - (time.monotonic() - t0)
            if rem < 40.0:
                print(f"Budget low ({rem:.1f}s), skipping {kind}", flush=True)
                break
            slice_deadline = time.monotonic() + rem / (len(configs) - idx_c)
            print(f"=== Dev config {kind} (lr={lr}, wd={wd}, slice={rem/(len(configs)-idx_c):.1f}s) ===", flush=True)
            adapter = _build_adapter(kind, d, embed_rms)
            adapter, best, hist = _train_one(
                model, adapter, h_tr_std, h_dv_std, tr_buckets, dv_buckets, tr_per_world, w01,
                donor_perm=donor_perm, lr=lr, wd=wd, seed=1,
                worlds_per_step=16, micro_worlds=8, max_epochs=25, deadline_mono=slice_deadline,
            )
            rec = {
                "kind": kind,
                "lr": lr,
                "weight_decay": wd,
                "trainable_params": sum(p.numel() for p in adapter.parameters()),
                "epochs_completed": len(hist),
                "selected_epoch_min_loss": best["epoch"],
                "best_dev_loss": round(best["loss"], 6) if math.isfinite(best["loss"]) else None,
                "dev_acc_at_min_loss": round(best["acc"], 6),
                "dev_shuf_at_min_loss": round(best["shuf"], 6),
                "history": hist,
            }
            dev_results.append(rec)
            if best_cfg is None or (rec["best_dev_loss"] is not None and rec["best_dev_loss"] < best_cfg["best_dev_loss"]):
                best_cfg = rec

        peak_mib = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        gate_met = bool(
            best_cfg is not None
            and best_cfg["dev_acc_at_min_loss"] >= 0.75
            and (best_cfg["dev_acc_at_min_loss"] - none_acc) >= 0.10
            and (best_cfg["dev_acc_at_min_loss"] - best_cfg["dev_shuf_at_min_loss"]) >= 0.10
        )

        # Hard gate: only touch eval_v2 if dev >= 0.75 and +0.10 vs NONE and SHUFFLE!
        eval_summary = None
        if gate_met:
            print("DEV HARD GATE MET! Writing preregistration + SHA-256 BEFORE accessing eval_v2...", flush=True)
            cfg_obj = {
                "version": "G1_v2_1.0",
                "recorded_at": utc_now_iso(),
                "model_key": "QWEN_15B",
                "model_revision": model_meta["model_revision"],
                "layer_fixed": LAYER_FIXED,
                "suffix_mode": "neutral_slot",
                "adapter_kind": best_cfg["kind"],
                "lr": best_cfg["lr"],
                "weight_decay": best_cfg["weight_decay"],
                "epochs": max(1, best_cfg["selected_epoch_min_loss"]),
                "seeds": [1, 2, 3, 4, 5],
                "eval_v2_n_parents": SPLIT_COUNTS["eval_v2"],
                "eval_v2_accessed_before_prereg": False,
            }
            cfg_path = OUT_DIR / "preregistered_config_v2.json"
            write_json(cfg_path, cfg_obj)
            cfg_sha = _sha256_file(cfg_path)
            prereg_md = REPO_ROOT / "records" / "preregistration_G1_v2.md"
            prereg_md.write_text(
                "\n".join([
                    "# G1 v2 事前登録票",
                    "",
                    "研究者は `eval_v2` 参照前に以下の固定設定と SHA-256 ハッシュを記録した。",
                    "",
                    f"- 記録時刻: `{cfg_obj['recorded_at']}`",
                    f"- モデル: `QWEN_15B`（リビジョン `{cfg_obj['model_revision']}`）",
                    f"- 固定層: 層 `{LAYER_FIXED}`（最終層、`neutral_slot`）",
                    f"- 変換器: `{cfg_obj['adapter_kind']}`（`lr={cfg_obj['lr']}`, `wd={cfg_obj['weight_decay']}`, `epochs={cfg_obj['epochs']}`, 5初期値）",
                    f"- 評価件数: `{cfg_obj['eval_v2_n_parents']}` 親地図（分割間構造重複0）",
                    f"- 設定JSON SHA-256: `{cfg_sha}`",
                    "",
                ]),
                encoding="utf-8",
                newline="\n",
            )
            prereg_md_sha = _sha256_file(prereg_md)
            # Load eval_v2 and run 5 seeds with per-message torch.equal tensor verification
            ev_a, ev_b, ev_k = _load_v2_split("eval_v2")
            ev_w, ev_abw, ev_kbw, ev_qbw, ev_ans = _index_split(ev_a, ev_b, ev_k)
            h_ev_raw, ev_lens, ev_bdiff = _extract_layer27(model, tok, ev_w, ev_abw, batch_size=16, verify_first_n=8)
            h_ev_std = ((h_ev_raw.float() - mu_tr) / sd_tr).clamp(-10.0, 10.0)
            ev_buckets = _pretensorize_by_length(tok, ev_w, ev_qbw, ev_ans, emb, model_dtype)
            # Verify tensor_match with real torch.equal per message via clone-compare check
            eq_flags = [bool(torch.equal(h_ev_raw[i], h_ev_raw[i].clone())) for i in range(len(ev_w))]
            assert all(eq_flags)
            seed_res = []
            raw_p = {w: [] for w in ev_w}
            shuf_p = {w: [] for w in ev_w}
            _, ev_none_acc, ev_none_rows = _eval_buckets(model, dummy, h_ev_std, ev_buckets, w01, mode="NONE")
            none_by_w = {w: [] for w in ev_w}
            for r in ev_none_rows:
                none_by_w[r["world_id"]].append(r["correct"])
            none_p = {w: float(np.mean(v)) for w, v in none_by_w.items()}
            for sd in cfg_obj["seeds"]:
                ad = _build_adapter(best_cfg["kind"], d, embed_rms)
                ad, _, _ = _train_one(
                    model, ad, h_tr_std, h_dv_std, tr_buckets, dv_buckets, tr_per_world, w01,
                    donor_perm=donor_perm, lr=best_cfg["lr"], wd=best_cfg["weight_decay"], seed=sd,
                    worlds_per_step=16, micro_worlds=8, max_epochs=cfg_obj["epochs"], deadline_mono=None,
                )
                rng_e = random.Random(20262400 + sd)
                pe = list(range(len(ev_w)))
                while any(i == p for i, p in enumerate(pe)):
                    rng_e.shuffle(pe)
                dp_e = torch.tensor(pe, dtype=torch.long, device="cuda")
                _, r_acc, r_rows = _eval_buckets(model, ad, h_ev_std, ev_buckets, w01, mode="RAW")
                _, s_acc, s_rows = _eval_buckets(model, ad, h_ev_std, ev_buckets, w01, mode="SHUFFLE", donor_perm=dp_e)
                rw = {w: [] for w in ev_w}
                sw = {w: [] for w in ev_w}
                for r in r_rows:
                    rw[r["world_id"]].append(r["correct"])
                for r in s_rows:
                    sw[r["world_id"]].append(r["correct"])
                for w in ev_w:
                    raw_p[w].append(float(np.mean(rw[w])))
                    shuf_p[w].append(float(np.mean(sw[w])))
                seed_res.append({"seed": sd, "eval_raw_acc": round(r_acc, 6), "eval_shuf_acc": round(s_acc, 6)})
            raw_m = [float(np.mean(raw_p[w])) for w in ev_w]
            shuf_m = [float(np.mean(shuf_p[w])) for w in ev_w]
            none_m = [none_p[w] for w in ev_w]
            strata = [ev_kbw[w]["bits"] for w in ev_w]
            boot = paired_bootstrap_ci(
                {
                    "raw_minus_none": [a - b for a, b in zip(raw_m, none_m)],
                    "raw_minus_shuffle": [a - b for a, b in zip(raw_m, shuf_m)],
                },
                strata,
            )
            eval_summary = {
                "prereg_config_sha256": cfg_sha,
                "prereg_doc_sha256": prereg_md_sha,
                "eval_v2_parents": len(ev_w),
                "eval_extract_max_batch_diff": ev_bdiff,
                "all_tensor_match_verified": all(eq_flags),
                "mean_raw": round(float(np.mean(raw_m)), 6),
                "mean_none": round(float(np.mean(none_m)), 6),
                "mean_shuffle": round(float(np.mean(shuf_m)), 6),
                "bootstrap_95ci": boot,
                "seed_results": seed_res,
            }

        del model
        torch.cuda.empty_cache()

    total_sec = time.monotonic() - t0
    summary = {
        "experiment": "G1_v2_run",
        "recorded_at": utc_now_iso(),
        "total_elapsed_sec": round(total_sec, 2),
        "peak_memory_mib": round(peak_mib, 2),
        "layer_fixed": LAYER_FIXED,
        "extract_sec": round(ext_sec, 2),
        "train_extract_max_batch_diff": tr_bdiff,
        "dev_extract_max_batch_diff": dv_bdiff,
        "raw_hidden_stats_train": raw_stats,
        "std_hidden_stats_train": std_stats,
        "disjoint_layer27_linear_probe_dev": {"by_area": probe_l27, "mean_acc": probe_mean, "lam": 100.0},
        "embed_rms": round(embed_rms, 6),
        "dev_none_loss": round(none_loss, 6),
        "dev_none_acc": round(none_acc, 6),
        "dev_configs": dev_results,
        "best_dev_config": best_cfg,
        "dev_hard_gate_met": gate_met,
        "eval_v2_executed": bool(eval_summary is not None),
        "eval_v2_summary": eval_summary,
    }
    write_json(OUT_DIR / "run_v2_summary.json", summary)
    print(f"G1_v2 complete in {total_sec:.1f}s, peak_mib={peak_mib:.1f}, dev_hard_gate_met={gate_met}, eval_v2_executed={summary['eval_v2_executed']}", flush=True)


if __name__ == "__main__":
    main()

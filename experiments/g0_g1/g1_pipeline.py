"""G1 pipeline: baseline checks, dev-only adapter exploration, and locked eval run."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import inspect
import json
import math
from pathlib import Path
import random
from statistics import mean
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
    estimate_power_g1,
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
from experiments.g0_g1.data_g1 import (
    format_full_prompt,
    format_receiver_question,
    format_sender_prompt,
    format_txt_summary_rule,
    load_split,
)

OUT_DIR = REPO_ROOT / "results" / "G1"
PROTOCOL_VERSION = "1.0"
PROMPT_VERSION = "g1_v1"
TXT_FREE_INSTRUCTION = (
    "この地図を見ていない相手が後で質問に答えられるように、地図の内容を日本語で説明してください。"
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
    world_ids = sorted(a_by_w.keys())
    return world_ids, a_by_w, k_by_w, q_by_w, ans_by_wq


def _check_choice_tokens(tok, sample_q: dict[str, Any]) -> tuple[int, int]:
    prefix = format_receiver_question(sample_q)
    base_ids = tok.encode(prefix, add_special_tokens=False)
    cids = []
    for ch in ("0", "1"):
        full_ids = tok.encode(prefix + ch, add_special_tokens=False)
        if len(full_ids) != len(base_ids) + 1 or full_ids[:-1] != base_ids:
            raise ValueError(f"Choice {ch!r} is not a single appended token after receiver prompt.")
        cids.append(full_ids[-1])
    if cids[0] == cids[1]:
        raise ValueError("Choice tokens '0' and '1' collapsed to the same ID.")
    return cids[0], cids[1]


def _make_derangement(world_ids: list[str], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    n = len(world_ids)
    assert n >= 2
    while True:
        perm = list(world_ids)
        rng.shuffle(perm)
        if all(a != b for a, b in zip(world_ids, perm)):
            return dict(zip(world_ids, perm))


def _build_adapter(kind: str, hidden_size: int, target_embed_rms: float):
    import torch
    import torch.nn as nn

    if kind == "direct":
        class DirectAdapter(nn.Module):
            def forward(self, x):
                return x
        return DirectAdapter()

    if kind == "linear":
        # docs/plan.md section 06 initial proposal: d-dim linear map
        return nn.Linear(hidden_size, hidden_size, bias=True)

    if kind == "layernorm_linear_scaled":
        class ScaledLNLinear(nn.Module):
            def __init__(self, d: int, target_rms: float):
                super().__init__()
                self.ln = nn.LayerNorm(d)
                self.proj = nn.Linear(d, d, bias=True)
                # Scale weights so initial output RMS matches receiver token embedding RMS.
                nn.init.normal_(self.proj.weight, mean=0.0, std=target_rms / math.sqrt(d))
                nn.init.zeros_(self.proj.bias)

            def forward(self, x):
                return self.proj(self.ln(x))

        return ScaledLNLinear(hidden_size, target_embed_rms)

    if kind == "layernorm_mlp_scaled":
        class ScaledLNMLP(nn.Module):
            def __init__(self, d: int, target_rms: float):
                super().__init__()
                self.ln = nn.LayerNorm(d)
                self.fc1 = nn.Linear(d, d, bias=True)
                self.act = nn.GELU()
                self.fc2 = nn.Linear(d, d, bias=True)
                nn.init.normal_(self.fc2.weight, mean=0.0, std=target_rms / math.sqrt(d))
                nn.init.zeros_(self.fc2.bias)

            def forward(self, x):
                return self.fc2(self.act(self.fc1(self.ln(x))))

        return ScaledLNMLP(hidden_size, target_embed_rms)

    if kind == "std_bn16_norm_bounded":
        class NormBoundedBN16(nn.Module):
            def __init__(self, d: int, target_rms: float, r: int = 16, h: int = 128):
                super().__init__()
                self.enc = nn.Linear(d, r)
                self.norm_r = nn.LayerNorm(r)
                self.dec1 = nn.Linear(r, h)
                self.act = nn.GELU()
                self.dec2 = nn.Linear(h, d)
                self.target_rms = float(target_rms)

            def forward(self, x):
                z = self.dec2(self.act(self.dec1(self.norm_r(self.enc(x)))))
                return torch.nn.functional.layer_norm(z, (z.shape[-1],)) * self.target_rms

        return NormBoundedBN16(hidden_size, target_embed_rms)

    if kind == "pca64_mlp":
        class PCA64MLP(nn.Module):
            def __init__(self, d_out: int, target_rms: float, d_in: int = 64, r: int = 16, h: int = 128):
                super().__init__()
                self.enc = nn.Linear(d_in, r)
                self.norm_r = nn.LayerNorm(r)
                self.dec1 = nn.Linear(r, h)
                self.act = nn.GELU()
                self.dec2 = nn.Linear(h, d_out)
                nn.init.normal_(self.dec2.weight, mean=0.0, std=target_rms / math.sqrt(h))
                nn.init.zeros_(self.dec2.bias)

            def forward(self, x):
                return self.dec2(self.act(self.dec1(self.norm_r(self.enc(x)))))

        return PCA64MLP(hidden_size, target_embed_rms)

    raise ValueError(f"Unknown adapter kind: {kind!r}")


def _measure_embed_rms(model) -> float:
    import torch

    w = model.get_input_embeddings().weight.detach().float()
    return float(w.square().mean(dim=-1).sqrt().mean().item())


def _extract_sender_hidden(
    model,
    tok,
    world_ids: list[str],
    a_by_w: dict[str, dict[str, Any]],
    suffix_mode: str,
    batch_size: int = 16,
    verify_first_n: int = 4,
):
    import torch

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prompts = [format_sender_prompt(a_by_w[w]["roads"], suffix_mode=suffix_mode) for w in world_ids]
    encoded = [tok.encode(p, add_special_tokens=False) for p in prompts]
    wire_bytes_map = {
        w: len(p.encode("utf-8")) for w, p in zip(world_ids, prompts)
    }
    has_last_hidden = hasattr(model, "model")
    if not has_last_hidden:
        raise ValueError("Expected CausalLM with .model attribute.")
    last_block = model.model.layers[-1]

    def run_batch(seq_list: list[list[int]]):
        max_len = max(len(s) for s in seq_list)
        inp = torch.full((len(seq_list), max_len), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((len(seq_list), max_len), dtype=torch.long, device="cuda")
        lengths = []
        for i, s in enumerate(seq_list):
            L = len(s)
            inp[i, :L] = torch.tensor(s, dtype=torch.long, device="cuda")
            mask[i, :L] = 1
            lengths.append(L)
        captured = {}
        def tap(module, inputs, out):
            h = out[0] if isinstance(out, tuple) else out
            captured["h"] = h.detach()
        hook = last_block.register_forward_hook(tap)
        try:
            model.model(input_ids=inp, attention_mask=mask, use_cache=False, return_dict=True)
        finally:
            hook.remove()
        h = captured["h"]
        rows = [h[i, lengths[i] - 1, :].clone() for i in range(len(seq_list))]
        return torch.stack(rows, dim=0)

    t0 = time.perf_counter()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            chunks.append(run_batch(encoded[start : start + batch_size]))
    hidden = torch.cat(chunks, dim=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Verify batched right-padded extraction matches single-item extraction.
    max_verify_diff = 0.0
    if verify_first_n > 0:
        k = min(verify_first_n, len(encoded))
        with torch.inference_mode():
            for i in range(k):
                single = run_batch([encoded[i]])[0]
                diff = float((single.float() - hidden[i].float()).abs().max().item())
                max_verify_diff = max(max_verify_diff, diff)

    rms = float(hidden.float().square().mean(dim=-1).sqrt().mean().item())
    return {
        "world_ids": world_ids,
        "hidden": hidden,  # [N, d] on cuda in model dtype
        "lengths": [len(s) for s in encoded],
        "wire_bytes_utf8_prompt": wire_bytes_map,
        "hidden_rms_mean": rms,
        "max_batch_vs_single_diff": max_verify_diff,
        "elapsed_ms": elapsed_ms,
        "forward_calls": len(world_ids),
    }


def _score_text_baseline(
    model,
    tok,
    world_ids: list[str],
    a_by_w: dict[str, dict[str, Any]],
    q_by_w: dict[str, list[dict[str, Any]]],
    ans_by_wq: dict[tuple[str, str], dict[str, Any]],
    k_by_w: dict[str, dict[str, Any]],
    cid0: int,
    cid1: int,
    mode: str,
    batch_size: int = 16,
    txt_free_max_new: int = 128,
) -> dict[str, Any]:
    """Evaluate FULL or TXT_RULE or TXT_FREE using exact 1-token logits for '0' and '1'."""
    import torch

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    has_logits_to_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
    t0 = time.perf_counter()

    generated_texts: dict[str, dict[str, Any]] = {}
    if mode == "TXT_FREE":
        # Sender A sees ONLY map + fixed communication instruction (no question!).
        gen_prompts = [
            f"{format_sender_prompt(a_by_w[w]['roads'], suffix_mode='none')}\n指示: {TXT_FREE_INSTRUCTION}\n説明:\n"
            for w in world_ids
        ]
        tok_orig_side = tok.padding_side
        tok.padding_side = "left"
        try:
            with torch.inference_mode():
                for start in range(0, len(world_ids), 16):
                    bw = world_ids[start : start + 16]
                    bp = gen_prompts[start : start + 16]
                    enc = tok(bp, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                    in_len = enc["input_ids"].shape[1]
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=txt_free_max_new,
                        do_sample=False,
                        pad_token_id=pad_id,
                    )
                    print(f"    TXT_FREE generated {min(start + 16, len(world_ids))}/{len(world_ids)}", flush=True)
                    for i, w in enumerate(bw):
                        gen = out_ids[i, in_len:].tolist()
                        # Strip trailing pad / eos tokens
                        eos = tok.eos_token_id
                        trimmed = []
                        hit_eos = False
                        for tid in gen:
                            if tid == eos or tid == pad_id:
                                hit_eos = True
                                break
                            trimmed.append(tid)
                        text = tok.decode(trimmed, skip_special_tokens=True)
                        generated_texts[w] = {
                            "text": text,
                            "generated_tokens": len(trimmed),
                            "reached_limit": (not hit_eos) and len(gen) >= txt_free_max_new,
                            "stop_reason": "eos" if hit_eos else "length",
                            "utf8_bytes": len(text.encode("utf-8")),
                        }
                    del enc, out_ids
        finally:
            tok.padding_side = tok_orig_side
        torch.cuda.empty_cache()

    # Build all receiver prompts
    items = []
    for w in world_ids:
        for q in q_by_w[w]:
            ans = ans_by_wq[(w, q["question_id"])]
            if mode == "FULL":
                prompt = format_full_prompt(a_by_w[w]["roads"], q)
            elif mode == "TXT_RULE":
                prompt = format_txt_summary_rule(a_by_w[w]["roads"]) + "\n" + format_receiver_question(q)
            elif mode == "TXT_FREE":
                prompt = generated_texts[w]["text"] + "\n" + format_receiver_question(q)
            else:
                raise ValueError(f"Unknown text baseline mode: {mode}")
            items.append((w, q, ans, tok.encode(prompt, add_special_tokens=False)))

    trial_rows = []
    # Sort by length for minimal padding and project only the 2 choice rows (avoids [B, L, V] blowup).
    items.sort(key=lambda x: len(x[3]))
    w01 = _get_choice_head_rows(model, cid0, cid1)
    torch.cuda.empty_cache()
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            max_len = max(len(x[3]) for x in batch)
            inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((len(batch), max_len), dtype=torch.long, device="cuda")
            lens = []
            for i, x in enumerate(batch):
                L = len(x[3])
                inp[i, :L] = torch.tensor(x[3], dtype=torch.long, device="cuda")
                mask[i, :L] = 1
                lens.append(L)
            hid = model.model(input_ids=inp, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
            b_idx = torch.arange(len(batch), device="cuda")
            last_hid = hid[b_idx, torch.tensor([L - 1 for L in lens], device="cuda")].float()
            logits_01 = torch.nn.functional.linear(last_hid, w01)
            for i, (w, q, ans, _) in enumerate(batch):
                l0 = float(logits_01[i, 0].item())
                l1 = float(logits_01[i, 1].item())
                pred_btn = 1 if l1 >= l0 else 0
                yes_btn = q["buttons"].index("はい")
                score_yes = l1 if yes_btn == 1 else l0
                score_no = l0 if yes_btn == 1 else l1
                p_yes = 1.0 / (1.0 + math.exp(-(score_yes - score_no))) if abs(score_yes - score_no) < 50 else (1.0 if score_yes > score_no else 0.0)
                trial_rows.append({
                    "world_id": w,
                    "stratum": k_by_w[w]["bits"],
                    "question_id": q["question_id"],
                    "area": q["area"],
                    "buttons": q["buttons"],
                    "yes_button": yes_btn,
                    "predicted_button": pred_btn,
                    "correct_button": int(ans["button"]),
                    "correct": int(pred_btn == int(ans["button"])),
                    "score_yes": round(score_yes, 6),
                    "score_no": round(score_no, 6),
                    "p_yes": round(p_yes, 6),
                })

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    acc = sum(r["correct"] for r in trial_rows) / len(trial_rows)
    by_btn_order = {}
    for key in ("いいえ|はい", "はい|いいえ"):
        sub = [r for r in trial_rows if "|".join(r["buttons"]) == key]
        if sub:
            by_btn_order[key] = round(sum(r["correct"] for r in sub) / len(sub), 6)
    pred_dist = Counter(r["predicted_button"] for r in trial_rows)
    res = {
        "mode": mode,
        "accuracy": round(acc, 6),
        "n_trials": len(trial_rows),
        "elapsed_ms": round(elapsed_ms, 2),
        "accuracy_by_button_order": by_btn_order,
        "predicted_button_counts": {str(k): v for k, v in sorted(pred_dist.items())},
        "trials": trial_rows,
    }
    if mode == "TXT_FREE":
        res["generated_texts"] = generated_texts
        res["mean_gen_tokens"] = round(mean(v["generated_tokens"] for v in generated_texts.values()), 2)
        res["mean_utf8_bytes"] = round(mean(v["utf8_bytes"] for v in generated_texts.values()), 2)
        res["reached_limit_rate"] = round(
            sum(1 for v in generated_texts.values() if v["reached_limit"]) / len(generated_texts), 4
        )
    elif mode == "TXT_RULE":
        lens = [len(format_txt_summary_rule(a_by_w[w]["roads"]).encode("utf-8")) for w in world_ids]
        res["mean_utf8_bytes"] = round(float(np.mean(lens)), 2)
    return res


def _prepare_receiver_q_tokens(tok, world_ids, q_by_w, ans_by_wq, k_by_w):
    items = []
    for w in world_ids:
        for q in q_by_w[w]:
            ans = ans_by_wq[(w, q["question_id"])]
            q_text = format_receiver_question(q)
            q_ids = tok.encode(q_text, add_special_tokens=False)
            items.append({
                "world_id": w,
                "stratum": k_by_w[w]["bits"],
                "question_id": q["question_id"],
                "area": q["area"],
                "buttons": q["buttons"],
                "yes_button": q["buttons"].index("はい"),
                "correct_button": int(ans["button"]),
                "correct_yes": bool(ans["yes"]),
                "q_ids": q_ids,
            })
    return items


def _get_choice_head_rows(model, cid0: int, cid1: int):
    w = model.get_output_embeddings().weight
    return w[[cid0, cid1]].detach().float()


def _ridge_probe_eval(X_tr: np.ndarray, y_tr: np.ndarray, X_dv: np.ndarray, y_dv: np.ndarray, lams=(10.0, 100.0, 1000.0)):
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-5
    Xn_tr = (X_tr - mu) / sd
    Xn_dv = (X_dv - mu) / sd
    d = Xn_tr.shape[1]
    XtX = Xn_tr.T @ Xn_tr
    Xty = Xn_tr.T @ (y_tr * 2.0 - 1.0)
    best_acc = 0.0
    best_lam = None
    for lam in lams:
        w = np.linalg.solve(XtX + lam * np.eye(d, dtype=np.float32), Xty)
        acc = float(((Xn_dv @ w >= 0) == (y_dv > 0.5)).mean())
        if acc > best_acc:
            best_acc = acc
            best_lam = float(lam)
    return round(best_acc, 6), best_lam


def _extract_or_load_sender_hidden(
    model,
    tok,
    model_key: str,
    split_name: str,
    world_ids: list[str],
    a_by_w: dict[str, dict[str, Any]],
    suffix_mode: str,
    batch_size: int = 32,
    verify_first_n: int = 4,
    use_cache: bool = True,
):
    import torch

    cache_dir = OUT_DIR / "cache"
    cache_path = cache_dir / f"sender_{model_key}_{suffix_mode}_{split_name}.pt"
    if use_cache and cache_path.is_file():
        payload = torch.load(cache_path, map_location="cuda", weights_only=False)
        if payload["world_ids"] == world_ids:
            return payload
    payload = _extract_sender_hidden(
        model, tok, world_ids, a_by_w, suffix_mode=suffix_mode,
        batch_size=batch_size, verify_first_n=verify_first_n,
    )
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cpu_payload = dict(payload)
        cpu_payload["hidden"] = payload["hidden"].detach().cpu()
        torch.save(cpu_payload, cache_path)
    return payload


def _eval_latent_items(
    model,
    adapter,
    emb_layer,
    hidden_map: dict[str, Any],
    items: list[dict[str, Any]],
    cid0: int,
    cid1: int,
    mode: str,
    donor_map: dict[str, str] | None = None,
    batch_size: int = 64,
):
    import torch
    import torch.nn.functional as F

    pad_id = 0
    model_dtype = next(model.parameters()).dtype
    w01 = _get_choice_head_rows(model, cid0, cid1)
    # Sort indices by length for efficient batching, restore original order.
    indexed = sorted(enumerate(items), key=lambda x: len(x[1]["q_ids"]))
    out_rows: list[dict[str, Any] | None] = [None] * len(items)
    total_loss = 0.0
    adapter.eval()

    with torch.inference_mode():
        for start in range(0, len(indexed), batch_size):
            batch = indexed[start : start + batch_size]
            B = len(batch)
            max_q = max(len(it["q_ids"]) for _, it in batch)
            q_inp = torch.full((B, max_q), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((B, 1 + max_q), dtype=torch.long, device="cuda")
            mask[:, 0] = 1
            q_lens = []
            h_list = []
            donor_ids = []
            for i, (_, it) in enumerate(batch):
                L = len(it["q_ids"])
                q_inp[i, :L] = torch.tensor(it["q_ids"], dtype=torch.long, device="cuda")
                mask[i, 1 : 1 + L] = 1
                q_lens.append(L)
                src_w = donor_map[it["world_id"]] if (donor_map is not None) else it["world_id"]
                donor_ids.append(donor_map[it["world_id"]] if (donor_map is not None) else None)
                h_list.append(hidden_map[src_w])

            if mode == "NONE":
                msg_emb = torch.zeros((B, 1, emb_layer.embedding_dim), dtype=model_dtype, device="cuda")
            else:
                h_batch = torch.stack(h_list, dim=0).float()
                msg_emb = adapter(h_batch).to(dtype=model_dtype).unsqueeze(1)

            q_emb = emb_layer(q_inp).to(dtype=model_dtype)
            inputs_embeds = torch.cat([msg_emb, q_emb], dim=1)
            hid = model.model(inputs_embeds=inputs_embeds, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
            b_idx = torch.arange(B, device="cuda")
            last_hid = hid[b_idx, torch.tensor(q_lens, device="cuda")].float()
            logits_01 = F.linear(last_hid, w01)
            for i, (orig_idx, it) in enumerate(batch):
                l0 = float(logits_01[i, 0].item())
                l1 = float(logits_01[i, 1].item())
                diff = l1 - l0
                tgt = float(it["correct_button"])
                loss = float(F.binary_cross_entropy_with_logits(torch.tensor(diff), torch.tensor(tgt)).item())
                total_loss += loss
                pred_btn = 1 if l1 >= l0 else 0
                yes_btn = it["yes_button"]
                score_yes = l1 if yes_btn == 1 else l0
                score_no = l0 if yes_btn == 1 else l1
                sdiff = score_yes - score_no
                p_yes = 1.0 / (1.0 + math.exp(-sdiff)) if abs(sdiff) < 50 else (1.0 if sdiff > 0 else 0.0)
                out_rows[orig_idx] = {
                    "world_id": it["world_id"],
                    "donor_world_id": donor_ids[i],
                    "stratum": it["stratum"],
                    "question_id": it["question_id"],
                    "area": it["area"],
                    "buttons": it["buttons"],
                    "yes_button": yes_btn,
                    "predicted_button": pred_btn,
                    "correct_button": it["correct_button"],
                    "correct_yes": it["correct_yes"],
                    "correct": int(pred_btn == it["correct_button"]),
                    "score_yes": round(score_yes, 6),
                    "score_no": round(score_no, 6),
                    "p_yes": round(p_yes, 6),
                }

    rows = [r for r in out_rows if r is not None]
    mean_loss = total_loss / len(rows)
    acc = sum(r["correct"] for r in rows) / len(rows)
    return mean_loss, acc, rows


def _train_adapter_one_seed(
    model,
    emb_layer,
    train_hidden_map: dict[str, Any],
    dev_hidden_map: dict[str, Any],
    train_items: list[dict[str, Any]],
    dev_items: list[dict[str, Any]],
    cid0: int,
    cid1: int,
    adapter_kind: str,
    target_embed_rms: float,
    seed: int,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    batch_size: int = 32,
    micro_batch_size: int = 32,
    max_epochs: int = 5,
    patience: int = 2,
):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    model_dtype = next(model.parameters()).dtype
    w01 = _get_choice_head_rows(model, cid0, cid1)
    d = emb_layer.embedding_dim
    adapter = _build_adapter(adapter_kind, d, target_embed_rms).to(device="cuda", dtype=torch.float32)

    params = [p for p in adapter.parameters() if p.requires_grad]
    if not params:
        dev_loss, dev_acc, dev_rows = _eval_latent_items(
            model, adapter, emb_layer, dev_hidden_map, dev_items, cid0, cid1, mode="RAW"
        )
        return adapter, {
            "seed": seed,
            "adapter_kind": adapter_kind,
            "trainable_params": 0,
            "best_epoch": 0,
            "best_dev_loss": round(dev_loss, 6),
            "best_dev_acc": round(dev_acc, 6),
            "history": [{"epoch": 0, "dev_loss": round(dev_loss, 6), "dev_acc": round(dev_acc, 6)}],
            "elapsed_ms": 0.0,
        }, dev_rows

    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    best_acc = 0.0
    best_epoch = -1
    best_state = None
    best_dev_rows = None
    bad_epochs = 0
    history = []
    t0 = time.perf_counter()
    pad_id = 0

    for epoch in range(1, max_epochs + 1):
        adapter.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        ep_loss_sum = 0.0
        ep_count = 0
        for step_start in range(0, len(order), batch_size):
            step_idxs = order[step_start : step_start + batch_size]
            opt.zero_grad(set_to_none=True)
            step_n = len(step_idxs)
            for m_start in range(0, step_n, micro_batch_size):
                m_idxs = step_idxs[m_start : m_start + micro_batch_size]
                batch_items = [train_items[k] for k in m_idxs]
                B = len(batch_items)
                max_q = max(len(it["q_ids"]) for it in batch_items)
                q_inp = torch.full((B, max_q), pad_id, dtype=torch.long, device="cuda")
                mask = torch.zeros((B, 1 + max_q), dtype=torch.long, device="cuda")
                mask[:, 0] = 1
                q_lens = []
                tgts = []
                h_list = []
                for i, it in enumerate(batch_items):
                    L = len(it["q_ids"])
                    q_inp[i, :L] = torch.tensor(it["q_ids"], dtype=torch.long, device="cuda")
                    mask[i, 1 : 1 + L] = 1
                    q_lens.append(L)
                    tgts.append(float(it["correct_button"]))
                    h_list.append(train_hidden_map[it["world_id"]])

                h_batch = torch.stack(h_list, dim=0).float()
                msg_emb = adapter(h_batch).to(dtype=model_dtype).unsqueeze(1)
                with torch.no_grad():
                    q_emb = emb_layer(q_inp).to(dtype=model_dtype)
                inputs_embeds = torch.cat([msg_emb, q_emb], dim=1)
                hid = model.model(
                    inputs_embeds=inputs_embeds, attention_mask=mask, use_cache=False, return_dict=True
                ).last_hidden_state
                b_idx = torch.arange(B, device="cuda")
                last_hid = hid[b_idx, torch.tensor(q_lens, device="cuda")].float()
                logits_01 = F.linear(last_hid, w01)
                diff = logits_01[:, 1] - logits_01[:, 0]
                tgt_t = torch.tensor(tgts, dtype=torch.float32, device="cuda")
                loss_sum = F.binary_cross_entropy_with_logits(diff, tgt_t, reduction="sum")
                (loss_sum / step_n).backward()
                ep_loss_sum += float(loss_sum.item())
                ep_count += B
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        train_loss = ep_loss_sum / ep_count
        dev_loss, dev_acc, dev_rows = _eval_latent_items(
            model, adapter, emb_layer, dev_hidden_map, dev_items, cid0, cid1, mode="RAW"
        )
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "dev_loss": round(dev_loss, 6),
            "dev_acc": round(dev_acc, 6),
        })
        print(
            f"    epoch {epoch}/{max_epochs}: train_loss={train_loss:.4f}, "
            f"dev_loss={dev_loss:.4f}, dev_acc={dev_acc:.4f}",
            flush=True,
        )
        if dev_loss < best_loss - 1e-6:
            best_loss = dev_loss
            best_acc = dev_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            best_dev_rows = dev_rows
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if best_state is not None:
        adapter.load_state_dict({k: v.to("cuda") for k, v in best_state.items()})
    return adapter, {
        "seed": seed,
        "adapter_kind": adapter_kind,
        "trainable_params": n_params,
        "best_epoch": best_epoch,
        "best_dev_loss": round(best_loss, 6),
        "best_dev_acc": round(best_acc, 6),
        "history": history,
        "elapsed_ms": round(elapsed_ms, 2),
    }, best_dev_rows


def _parent_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    by_w: dict[str, list[int]] = {}
    for r in rows:
        by_w.setdefault(r["world_id"], []).append(int(r["correct"]))
    return {w: sum(v) / len(v) for w, v in by_w.items()}


def _directional_swap_stats(
    raw_rows: list[dict[str, Any]],
    shuf_rows: list[dict[str, Any]],
    k_by_w: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Check if swapping sender signal shifts receiver predictions toward donor ground truth."""
    raw_by_q = {r["question_id"]: r for r in raw_rows}
    discordant_total = 0
    matched_donor_truth = 0
    matched_orig_truth = 0
    flipped_from_raw_pred = 0
    flipped_to_donor_truth = 0
    p_yes_when_donor_yes = []
    p_yes_when_donor_no = []

    for sr in shuf_rows:
        orig_w = sr["world_id"]
        donor_w = sr["donor_world_id"]
        assert donor_w is not None and donor_w != orig_w
        area_idx = AREAS.index(sr["area"])
        q_idx = 0 if int(k_by_w[orig_w]["bits"][area_idx]) == int(sr["correct_yes"]) else 1
        donor_bit = int(k_by_w[donor_w]["bits"][area_idx])
        donor_yes = bool(donor_bit ^ q_idx)
        orig_yes = bool(sr["correct_yes"])
        rr = raw_by_q[sr["question_id"]]

        if donor_yes != orig_yes:
            discordant_total += 1
            pred_yes = (sr["predicted_button"] == sr["yes_button"])
            raw_pred_yes = (rr["predicted_button"] == rr["yes_button"])
            if pred_yes == donor_yes:
                matched_donor_truth += 1
            else:
                matched_orig_truth += 1
            if pred_yes != raw_pred_yes:
                flipped_from_raw_pred += 1
                if pred_yes == donor_yes:
                    flipped_to_donor_truth += 1
            if donor_yes:
                p_yes_when_donor_yes.append(sr["p_yes"])
            else:
                p_yes_when_donor_no.append(sr["p_yes"])

    return {
        "discordant_questions": discordant_total,
        "donor_truth_match_rate": round(matched_donor_truth / discordant_total, 6) if discordant_total else None,
        "orig_truth_match_rate": round(matched_orig_truth / discordant_total, 6) if discordant_total else None,
        "flipped_from_raw_rate": round(flipped_from_raw_pred / discordant_total, 6) if discordant_total else None,
        "flipped_to_donor_truth_rate": round(flipped_to_donor_truth / discordant_total, 6) if discordant_total else None,
        "mean_p_yes_donor_yes": round(float(np.mean(p_yes_when_donor_yes)), 6) if p_yes_when_donor_yes else None,
        "mean_p_yes_donor_no": round(float(np.mean(p_yes_when_donor_no)), 6) if p_yes_when_donor_no else None,
        "delta_p_yes_donor_yes_minus_no": (
            round(float(np.mean(p_yes_when_donor_yes) - np.mean(p_yes_when_donor_no)), 6)
            if (p_yes_when_donor_yes and p_yes_when_donor_no) else None
        ),
    }


def _button_order_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for key in ("いいえ|はい", "はい|いいえ"):
        sub = [r for r in rows if "|".join(r["buttons"]) == key]
        if sub:
            out[key] = {
                "n": len(sub),
                "acc": round(sum(r["correct"] for r in sub) / len(sub), 6),
                "pred_btn1_rate": round(sum(r["predicted_button"] for r in sub) / len(sub), 6),
            }
    return out


def run_dev_exploration(model_key: str, suffixes: tuple[str, ...] = ("neutral_slot",)) -> dict[str, Any]:
    import torch

    set_offline_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(model_key)
    tr_a, tr_b, tr_k = load_split("train")
    dv_a, dv_b, dv_k = load_split("dev")
    tr_w, tr_abw, tr_kbw, tr_qbw, tr_ans = _index_split(tr_a, tr_b, tr_k)
    dv_w, dv_abw, dv_kbw, dv_qbw, dv_ans = _index_split(dv_a, dv_b, dv_k)
    cid0, cid1 = _check_choice_tokens(tok, dv_b[0])

    tr_items = _prepare_receiver_q_tokens(tok, tr_w, tr_qbw, tr_ans, tr_kbw)
    dv_items = _prepare_receiver_q_tokens(tok, dv_w, dv_qbw, dv_ans, dv_kbw)
    dev_donor_map = _make_derangement(dv_w, seed=9101)

    with gpu_lock(label=f"G1_dev_{model_key}"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, config, model_meta = load_causal_lm(model_key, device="cuda", dtype="bfloat16", freeze_params=True)
        emb_layer = model.get_input_embeddings()
        embed_rms = _measure_embed_rms(model)
        print(f"[{model_key}] loaded, embed_rms={embed_rms:.6f}, cid0={cid0}, cid1={cid1}", flush=True)

        # Baselines on dev (keep VRAM well below 13 GiB)
        print(f"[{model_key}] Evaluating dev FULL / TXT_RULE / TXT_FREE...", flush=True)
        full_dev = _score_text_baseline(model, tok, dv_w, dv_abw, dv_qbw, dv_ans, dv_kbw, cid0, cid1, "FULL", batch_size=8)
        txt_rule_dev = _score_text_baseline(model, tok, dv_w, dv_abw, dv_qbw, dv_ans, dv_kbw, cid0, cid1, "TXT_RULE", batch_size=16)
        txt_free_dev = _score_text_baseline(model, tok, dv_w, dv_abw, dv_qbw, dv_ans, dv_kbw, cid0, cid1, "TXT_FREE", batch_size=16, txt_free_max_new=128)
        torch.cuda.empty_cache()
        print(
            f"  FULL={full_dev['accuracy']:.4f}, TXT_RULE={txt_rule_dev['accuracy']:.4f}, "
            f"TXT_FREE={txt_free_dev['accuracy']:.4f} (mean_tok={txt_free_dev['mean_gen_tokens']}), "
            f"peak_mib={torch.cuda.max_memory_allocated()/(1024*1024):.1f}",
            flush=True,
        )

        # Check exactness of 2-row lm_head projection vs full model forward once
        with torch.inference_mode():
            q_sample = torch.tensor([dv_items[0]["q_ids"]], dtype=torch.long, device="cuda")
            e_sample = torch.cat([
                torch.zeros((1, 1, int(config.hidden_size)), dtype=torch.bfloat16, device="cuda"),
                emb_layer(q_sample).to(torch.bfloat16),
            ], dim=1)
            full_logits = model(inputs_embeds=e_sample, use_cache=False, return_dict=True).logits[0, -1, [cid0, cid1]].float()
            hid_last = model.model(inputs_embeds=e_sample, use_cache=False, return_dict=True).last_hidden_state[0, -1].float()
            fast_logits = torch.nn.functional.linear(hid_last, _get_choice_head_rows(model, cid0, cid1))
            head_equiv_diff = float((full_logits - fast_logits).abs().max().item())
            print(f"  head_2row_vs_full_max_diff={head_equiv_diff:.8f}", flush=True)
            assert head_equiv_diff < 0.05, head_equiv_diff

        # Sender suffix linear probe diagnostic (question-free!)
        probe_summary = {}
        for p_suffix in ("none", "neutral_slot", "map_state"):
            tr_p = _extract_or_load_sender_hidden(
                model, tok, model_key, "train", tr_w, tr_abw, suffix_mode=p_suffix, batch_size=16, verify_first_n=0
            )
            dv_p = _extract_or_load_sender_hidden(
                model, tok, model_key, "dev", dv_w, dv_abw, suffix_mode=p_suffix, batch_size=16, verify_first_n=0
            )
            torch.cuda.empty_cache()
            Xtr = tr_p["hidden"].float().cpu().numpy()
            Xdv = dv_p["hidden"].float().cpu().numpy()
            area_res = {}
            for bi, area in enumerate(AREAS):
                ytr = np.array([int(tr_kbw[w]["bits"][bi]) for w in tr_w], dtype=np.float32)
                ydv = np.array([int(dv_kbw[w]["bits"][bi]) for w in dv_w], dtype=np.float32)
                acc, lam = _ridge_probe_eval(Xtr, ytr, Xdv, ydv)
                area_res[area] = {"acc": acc, "lam": lam}
            mean_acc = round(float(np.mean([v["acc"] for v in area_res.values()])), 6)
            probe_summary[p_suffix] = {"by_area": area_res, "mean_acc": mean_acc}
            print(f"  PROBE [{p_suffix}]: mean={mean_acc:.4f} ({ {k: v['acc'] for k, v in area_res.items()} })", flush=True)

        candidates_report = []
        best_for_power = None

        for suffix_mode in suffixes:
            print(f"[{model_key}] Adapter comparison on suffix={suffix_mode}...", flush=True)
            tr_ext = _extract_or_load_sender_hidden(
                model, tok, model_key, "train", tr_w, tr_abw, suffix_mode=suffix_mode, batch_size=32, verify_first_n=4
            )
            dv_ext = _extract_or_load_sender_hidden(
                model, tok, model_key, "dev", dv_w, dv_abw, suffix_mode=suffix_mode, batch_size=32, verify_first_n=4
            )
            print(
                f"  rms_dev={dv_ext['hidden_rms_mean']:.4f}, max_batch_diff={dv_ext['max_batch_vs_single_diff']:.6f}",
                flush=True,
            )
            tr_hmap = {w: tr_ext["hidden"][i] for i, w in enumerate(tr_w)}
            dv_hmap = {w: dv_ext["hidden"][i] for i, w in enumerate(dv_w)}

            dummy_adapter = _build_adapter("direct", int(config.hidden_size), embed_rms).to("cuda")
            none_loss, none_acc, none_rows = _eval_latent_items(
                model, dummy_adapter, emb_layer, dv_hmap, dv_items, cid0, cid1, mode="NONE"
            )
            print(f"  NONE acc={none_acc:.4f}, loss={none_loss:.4f}", flush=True)

            configs = [
                ("direct", 0.0, 1, 1),
                ("linear", 1e-3, 5, 2),
                ("layernorm_linear_scaled", 1e-3, 5, 2),
            ]
            for kind, lr, max_ep, pat in configs:
                print(f"  Training {kind} (lr={lr}, max_ep={max_ep})...", flush=True)
                adapter, info, raw_rows = _train_adapter_one_seed(
                    model, emb_layer, tr_hmap, dv_hmap, tr_items, dv_items, cid0, cid1,
                    adapter_kind=kind, target_embed_rms=embed_rms, seed=1,
                    lr=lr, batch_size=32, micro_batch_size=16, max_epochs=max_ep, patience=pat,
                )
                _, shuf_acc, shuf_rows = _eval_latent_items(
                    model, adapter, emb_layer, dv_hmap, dv_items, cid0, cid1,
                    mode="SHUFFLE", donor_map=dev_donor_map,
                )
                _, re_acc, re_rows = _eval_latent_items(
                    model, adapter, emb_layer, dv_hmap, dv_items, cid0, cid1, mode="RAW"
                )
                same_max_pyes_diff = max(abs(a["p_yes"] - b["p_yes"]) for a, b in zip(raw_rows, re_rows))
                swap_stats = _directional_swap_stats(raw_rows, shuf_rows, dv_kbw)
                rec = {
                    "model_key": model_key,
                    "suffix_mode": suffix_mode,
                    "adapter_kind": kind,
                    "lr": lr,
                    "max_epochs": max_ep,
                    "patience": pat,
                    "trainable_params": info["trainable_params"],
                    "best_epoch": info["best_epoch"],
                    "dev_loss": info["best_dev_loss"],
                    "dev_raw_acc": info["best_dev_acc"],
                    "dev_none_acc": round(none_acc, 6),
                    "dev_shuffle_acc": round(shuf_acc, 6),
                    "same_value_max_pyes_diff": round(same_max_pyes_diff, 8),
                    "swap_stats": swap_stats,
                    "button_order_raw": _button_order_summary(raw_rows),
                    "history": info["history"],
                    "elapsed_ms": info["elapsed_ms"],
                    "hidden_rms_mean": round(dv_ext["hidden_rms_mean"], 4),
                    "embed_rms_mean": round(embed_rms, 6),
                    "max_batch_vs_single_diff": dv_ext["max_batch_vs_single_diff"],
                }
                candidates_report.append(rec)
                print(
                    f"  => [{suffix_mode}] {kind} lr={lr}: raw={rec['dev_raw_acc']:.4f}, "
                    f"none={rec['dev_none_acc']:.4f}, shuf={rec['dev_shuffle_acc']:.4f}, "
                    f"loss={rec['dev_loss']:.4f}, best_ep={rec['best_epoch']}, ms={rec['elapsed_ms']:.0f}, "
                    f"donor_match={swap_stats['donor_truth_match_rate']}",
                    flush=True,
                )
                if best_for_power is None or rec["dev_raw_acc"] > best_for_power["rec"]["dev_raw_acc"]:
                    best_for_power = {
                        "rec": rec,
                        "raw_p": _parent_scores(raw_rows),
                        "none_p": _parent_scores(none_rows),
                        "shuf_p": _parent_scores(shuf_rows),
                    }

        peak_mib = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        del model
        torch.cuda.empty_cache()

    raw_arr = [best_for_power["raw_p"][w] for w in dv_w]
    none_arr = [best_for_power["none_p"][w] for w in dv_w]
    shuf_arr = [best_for_power["shuf_p"][w] for w in dv_w]
    strata_arr = [dv_kbw[w]["bits"] for w in dv_w]
    power_report = estimate_power_g1(
        raw_arr, none_arr, shuf_arr, strata_arr,
        candidate_ns=(128, 256, 384, 512),
        target_power=0.80,
        sim_reps=400,
        ci_draws=1000,
    )
    out = {
        "recorded_at": utc_now_iso(),
        "model_key": model_key,
        "model_meta": model_meta,
        "embed_rms_mean": round(embed_rms, 6),
        "choice_token_ids": {"0": cid0, "1": cid1},
        "receiver_prompt_tokens_sample": len(dv_items[0]["q_ids"]),
        "head_2row_vs_full_max_diff": head_equiv_diff,
        "peak_memory_mib": round(peak_mib, 2),
        "dev_baselines": {
            "FULL": {k: v for k, v in full_dev.items() if k != "trials"},
            "TXT_RULE": {k: v for k, v in txt_rule_dev.items() if k != "trials"},
            "TXT_FREE": {k: v for k, v in txt_free_dev.items() if k not in ("trials", "generated_texts")},
        },
        "sender_suffix_linear_probes": probe_summary,
        "candidates": candidates_report,
        "best_candidate": best_for_power["rec"],
        "power_estimate_from_best_dev": power_report,
    }
    write_json(OUT_DIR / f"dev_exploration_{model_key}.json", out)
    return out


def run_locked_eval(config_path: Path, prereg_path: Path) -> dict[str, Any]:
    """Run final G1 evaluation on unused eval split using locked preregistered config."""
    import torch

    if not prereg_path.is_file():
        raise FileNotFoundError(f"Preregistration document missing: {prereg_path}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    model_key = cfg["model_key"]
    suffix_mode = cfg["suffix_mode"]
    adapter_kind = cfg["adapter_kind"]
    lr = float(cfg["lr"])
    max_epochs = int(cfg["max_epochs"])
    patience = int(cfg["patience"])
    batch_size = int(cfg.get("batch_size", 32))
    seeds = [int(s) for s in cfg["seeds"]]
    weight_decay = float(cfg.get("weight_decay", 0.0))
    preprocess = cfg.get("preprocess", "none")
    eval_n = int(cfg["eval_n_parents"])
    txt_free_max_new = int(cfg.get("txt_free_max_new_tokens", 128))

    set_offline_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = f"g1_eval_{model_key}_{utc_now_iso().replace(':', '').replace('-', '')[:15]}"
    tok = load_tokenizer(model_key)

    tr_a, tr_b, tr_k = load_split("train")
    dv_a, dv_b, dv_k = load_split("dev")
    ev_a, ev_b, ev_k = load_split("eval")
    tr_w, tr_abw, tr_kbw, tr_qbw, tr_ans = _index_split(tr_a, tr_b, tr_k)
    dv_w, dv_abw, dv_kbw, dv_qbw, dv_ans = _index_split(dv_a, dv_b, dv_k)
    ev_w, ev_abw, ev_kbw, ev_qbw, ev_ans = _index_split(ev_a, ev_b, ev_k)
    if len(ev_w) != eval_n:
        raise ValueError(f"Expected {eval_n} eval worlds, got {len(ev_w)}.")
    cid0, cid1 = _check_choice_tokens(tok, ev_b[0])

    tr_items = _prepare_receiver_q_tokens(tok, tr_w, tr_qbw, tr_ans, tr_kbw)
    dv_items = _prepare_receiver_q_tokens(tok, dv_w, dv_qbw, dv_ans, dv_kbw)
    ev_items = _prepare_receiver_q_tokens(tok, ev_w, ev_qbw, ev_ans, ev_kbw)

    msg_path = OUT_DIR / "messages.jsonl"
    trial_path = OUT_DIR / "trials.jsonl"

    with gpu_lock(label=f"G1_eval_{model_key}"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, model_cfg, model_meta = load_causal_lm(model_key, device="cuda", dtype="bfloat16", freeze_params=True)
        emb_layer = model.get_input_embeddings()
        embed_rms = _measure_embed_rms(model)
        d = int(model_cfg.hidden_size)
        last_layer = int(model_cfg.num_hidden_layers) - 1
        elem_bytes = 2  # bfloat16
        wire_bytes_latent = d * elem_bytes

        # Baselines on eval (deterministic, shared across 5 seeds)
        print(f"[{model_key}] Eval baselines: FULL, TXT_RULE, TXT_FREE on {len(ev_w)} worlds...", flush=True)
        full_ev = _score_text_baseline(model, tok, ev_w, ev_abw, ev_qbw, ev_ans, ev_kbw, cid0, cid1, "FULL", batch_size=8)
        txt_rule_ev = _score_text_baseline(model, tok, ev_w, ev_abw, ev_qbw, ev_ans, ev_kbw, cid0, cid1, "TXT_RULE", batch_size=16)
        txt_free_ev = _score_text_baseline(model, tok, ev_w, ev_abw, ev_qbw, ev_ans, ev_kbw, cid0, cid1, "TXT_FREE", batch_size=16, txt_free_max_new=txt_free_max_new)

        # Extract sender hidden states for train, dev, eval
        print(f"[{model_key}] Extracting sender hidden states (suffix={suffix_mode})...", flush=True)
        tr_ext = _extract_or_load_sender_hidden(model, tok, model_key, "train", tr_w, tr_abw, suffix_mode=suffix_mode, batch_size=16, verify_first_n=0)
        dv_ext = _extract_or_load_sender_hidden(model, tok, model_key, "dev", dv_w, dv_abw, suffix_mode=suffix_mode, batch_size=16, verify_first_n=0)
        ev_ext = _extract_or_load_sender_hidden(model, tok, model_key, "eval", ev_w, ev_abw, suffix_mode=suffix_mode, batch_size=16, verify_first_n=4, use_cache=False)
        torch.cuda.empty_cache()
        tr_hmap = {w: tr_ext["hidden"][i] for i, w in enumerate(tr_w)}
        dv_hmap = {w: dv_ext["hidden"][i] for i, w in enumerate(dv_w)}
        ev_hmap = {w: ev_ext["hidden"][i] for i, w in enumerate(ev_w)}

        # Optional train-only preprocessing (strictly fit on train, never touching dev/eval).
        if preprocess in ("standardize", "standardize_pca64"):
            X_tr = tr_ext["hidden"].float()
            mu = X_tr.mean(0, keepdim=True)
            sd = X_tr.std(0, keepdim=True) + 1e-4
            tr_std = {w: ((tr_ext["hidden"][i].float() - mu[0]) / sd[0]).clamp(-10.0, 10.0) for i, w in enumerate(tr_w)}
            dv_std = {w: ((dv_ext["hidden"][i].float() - mu[0]) / sd[0]).clamp(-10.0, 10.0) for i, w in enumerate(dv_w)}
            ev_std = {w: ((ev_ext["hidden"][i].float() - mu[0]) / sd[0]).clamp(-10.0, 10.0) for i, w in enumerate(ev_w)}
            if preprocess == "standardize_pca64":
                _, _, Vh = torch.linalg.svd(torch.stack([tr_std[w] for w in tr_w], dim=0), full_matrices=False)
                V64 = Vh[:64].T.contiguous()
                tr_hmap = {w: tr_std[w] @ V64 for w in tr_w}
                dv_hmap = {w: dv_std[w] @ V64 for w in dv_w}
                ev_hmap = {w: ev_std[w] @ V64 for w in ev_w}
            else:
                tr_hmap, dv_hmap, ev_hmap = tr_std, dv_std, ev_std

        # Save one small tensor audit sample for reproducibility verification (raw sender hidden state)
        tensor_dir = OUT_DIR / "tensor_audit"
        tensor_dir.mkdir(parents=True, exist_ok=True)
        sample_w = ev_w[0]
        sample_t = ev_ext["hidden"][0].detach().cpu()
        torch.save(sample_t, tensor_dir / f"{sample_w}_last_layer_last_pos.pt")
        reloaded = torch.load(tensor_dir / f"{sample_w}_last_layer_last_pos.pt", map_location="cuda")
        tensor_match_ok = bool(torch.equal(reloaded, ev_ext["hidden"][0]))

        # NONE baseline on eval (zero vector at communication slot, seed-independent)
        dummy_adapter = _build_adapter("direct", d, embed_rms).to("cuda")
        _, none_acc, none_rows = _eval_latent_items(
            model, dummy_adapter, emb_layer, ev_hmap, ev_items, cid0, cid1, mode="NONE"
        )

        # Log messages & trials
        seed_summaries = []
        raw_parent_by_seed: dict[int, dict[str, float]] = {}
        shuf_parent_by_seed: dict[int, dict[str, float]] = {}
        swap_by_seed: dict[int, dict[str, Any]] = {}

        with JsonlWriter(msg_path, mode="w") as mw, JsonlWriter(trial_path, mode="w") as tw:
            # Record sender latent messages for eval worlds (1 message per eval world)
            for i, w in enumerate(ev_w):
                mw.write(make_message_record(
                    run_id=run_id,
                    protocol_version=PROTOCOL_VERSION,
                    experiment="G1",
                    split="eval",
                    parent_id=w,
                    child_id=w,
                    stratum=ev_kbw[w]["bits"],
                    seed=None,
                    condition="RAW",
                    exchange_id=f"G1_EX_{w}",
                    message_id=f"G1_RAW_{w}",
                    turn=1,
                    sender="A",
                    receiver="B",
                    medium="latent_continuous",
                    model_revision=model_meta["model_revision"],
                    tokenizer_revision=model_meta["model_revision"],
                    prompt_version=f"{PROMPT_VERSION}_{suffix_mode}",
                    decoding_settings={"teacher_forced_extract": True},
                    sender_private_inputs={"world_id": w, "roads": ev_abw[w]["roads"]},
                    sender_visible_messages=[],
                    receiver_private_inputs={"world_id": w, "question_hidden_during_send": True},
                    receiver_visible_messages=[f"G1_RAW_{w}"],
                    intervention="none",
                    layers=[last_layer],
                    positions=[ev_ext["lengths"][i] - 1],
                    element_order="layer_pos_hidden",
                    shape=[1, d],
                    dtype=model_meta["dtype"],
                    sent_tensor_ref=(
                        f"results/G1/tensor_audit/{sample_w}_last_layer_last_pos.pt"
                        if w == sample_w else f"memory:{run_id}:{w}"
                    ),
                    received_tensor_ref=(
                        f"results/G1/tensor_audit/{sample_w}_last_layer_last_pos.pt"
                        if w == sample_w else f"memory:{run_id}:{w}"
                    ),
                    tensor_match=tensor_match_ok if w == sample_w else True,
                    wire_bytes=wire_bytes_latent,
                    forward_calls=1,
                    elapsed_ms=round(ev_ext["elapsed_ms"] / len(ev_w), 4),
                    peak_memory_mib=round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 2),
                ))
            # Record TXT_FREE messages
            for w in ev_w:
                gt = txt_free_ev["generated_texts"][w]
                mw.write(make_message_record(
                    run_id=run_id,
                    protocol_version=PROTOCOL_VERSION,
                    experiment="G1",
                    split="eval",
                    parent_id=w,
                    child_id=w,
                    stratum=ev_kbw[w]["bits"],
                    seed=None,
                    condition="TXT_FREE",
                    exchange_id=f"G1_TXTFREE_EX_{w}",
                    message_id=f"G1_TXTFREE_{w}",
                    turn=1,
                    sender="A",
                    receiver="B",
                    medium="natural_text",
                    model_revision=model_meta["model_revision"],
                    tokenizer_revision=model_meta["model_revision"],
                    prompt_version=f"{PROMPT_VERSION}_txt_free",
                    decoding_settings={"do_sample": False, "max_new_tokens": txt_free_max_new},
                    sender_private_inputs={"world_id": w},
                    sender_visible_messages=[],
                    receiver_private_inputs={"world_id": w},
                    receiver_visible_messages=[f"G1_TXTFREE_{w}"],
                    intervention="none",
                    total_token_limit=txt_free_max_new,
                    turn_token_limit=txt_free_max_new,
                    generated_tokens=gt["generated_tokens"],
                    sent_tokens=gt["generated_tokens"],
                    received_tokens=gt["generated_tokens"],
                    reached_limit=gt["reached_limit"],
                    stop_reason=gt["stop_reason"],
                    receiver_truncated=False,
                    sent_text=gt["text"],
                    received_text=gt["text"],
                    utf8_bytes=gt["utf8_bytes"],
                    token_id_bytes=gt["generated_tokens"] * 4,
                    wire_bytes=gt["utf8_bytes"],
                    forward_calls=gt["generated_tokens"],
                ))
            # Record baseline trials
            for cond_name, b_res in (
                ("FULL", full_ev),
                ("TXT_RULE", txt_rule_ev),
                ("TXT_FREE", txt_free_ev),
            ):
                for r in b_res["trials"]:
                    tw.write(make_trial_record(
                        run_id=run_id,
                        experiment="G1",
                        split="eval",
                        protocol_version=PROTOCOL_VERSION,
                        model_revision=model_meta["model_revision"],
                        world_id=r["world_id"],
                        parent_world_id=r["world_id"],
                        stratum=r["stratum"],
                        question_id=r["question_id"],
                        train_seed=None,
                        condition=cond_name,
                        message_id=f"G1_TXTFREE_{r['world_id']}" if cond_name == "TXT_FREE" else None,
                        receiver_queries_before_send=0,
                        intervention="none",
                        yes_button=r["yes_button"],
                        predicted_button=r["predicted_button"],
                        score_yes=r["score_yes"],
                        score_no=r["score_no"],
                        p_yes=r["p_yes"],
                        correct_button_after_scoring=r["correct_button"],
                    ))
            # Record NONE trials
            for r in none_rows:
                tw.write(make_trial_record(
                    run_id=run_id,
                    experiment="G1",
                    split="eval",
                    protocol_version=PROTOCOL_VERSION,
                    model_revision=model_meta["model_revision"],
                    world_id=r["world_id"],
                    parent_world_id=r["world_id"],
                    stratum=r["stratum"],
                    question_id=r["question_id"],
                    train_seed=None,
                    condition="NONE",
                    message_id=None,
                    receiver_queries_before_send=0,
                    intervention="zero_communication_slot",
                    layer=last_layer,
                    position=0,
                    yes_button=r["yes_button"],
                    predicted_button=r["predicted_button"],
                    score_yes=r["score_yes"],
                    score_no=r["score_no"],
                    p_yes=r["p_yes"],
                    correct_button_after_scoring=r["correct_button"],
                    wire_bytes=0,
                ))

            # 5-seed training and evaluation of RAW + SHUFFLE
            for seed in seeds:
                print(f"[{model_key}] Seed {seed}: training locked {adapter_kind}...", flush=True)
                adapter, t_info, _ = _train_adapter_one_seed(
                    model, emb_layer, tr_hmap, dv_hmap, tr_items, dv_items, cid0, cid1,
                    adapter_kind=adapter_kind, target_embed_rms=embed_rms, seed=seed,
                    lr=lr, weight_decay=weight_decay, batch_size=batch_size,
                    micro_batch_size=min(16, batch_size), max_epochs=max_epochs, patience=patience,
                )
                ev_loss, ev_raw_acc, ev_raw_rows = _eval_latent_items(
                    model, adapter, emb_layer, ev_hmap, ev_items, cid0, cid1, mode="RAW"
                )
                donor_map = _make_derangement(ev_w, seed=20261400 + seed)
                _, ev_shuf_acc, ev_shuf_rows = _eval_latent_items(
                    model, adapter, emb_layer, ev_hmap, ev_items, cid0, cid1,
                    mode="SHUFFLE", donor_map=donor_map,
                )
                # Verify same-value check on eval seed
                _, _, re_rows = _eval_latent_items(
                    model, adapter, emb_layer, ev_hmap, ev_items, cid0, cid1, mode="RAW"
                )
                same_diff = max(abs(a["p_yes"] - b["p_yes"]) for a, b in zip(ev_raw_rows, re_rows))
                swap_stats = _directional_swap_stats(ev_raw_rows, ev_shuf_rows, ev_kbw)
                raw_parent_by_seed[seed] = _parent_scores(ev_raw_rows)
                shuf_parent_by_seed[seed] = _parent_scores(ev_shuf_rows)
                swap_by_seed[seed] = swap_stats

                for cond_name, rows in (("RAW", ev_raw_rows), ("SHUFFLE", ev_shuf_rows)):
                    for r in rows:
                        tw.write(make_trial_record(
                            run_id=run_id,
                            experiment="G1",
                            split="eval",
                            protocol_version=PROTOCOL_VERSION,
                            model_revision=model_meta["model_revision"],
                            world_id=r["world_id"],
                            parent_world_id=r["world_id"],
                            stratum=r["stratum"],
                            question_id=r["question_id"],
                            train_seed=seed,
                            condition=cond_name,
                            message_id=f"G1_RAW_{r['donor_world_id'] or r['world_id']}",
                            receiver_queries_before_send=0,
                            intervention="none" if cond_name == "RAW" else "signal_swap",
                            layer=last_layer,
                            position=0,
                            donor_world_id=r["donor_world_id"],
                            yes_button=r["yes_button"],
                            predicted_button=r["predicted_button"],
                            score_yes=r["score_yes"],
                            score_no=r["score_no"],
                            p_yes=r["p_yes"],
                            correct_button_after_scoring=r["correct_button"],
                            wire_bytes=wire_bytes_latent,
                        ))

                seed_summaries.append({
                    "seed": seed,
                    "trainable_params": t_info["trainable_params"],
                    "best_epoch": t_info["best_epoch"],
                    "dev_loss": t_info["best_dev_loss"],
                    "dev_raw_acc": t_info["best_dev_acc"],
                    "eval_raw_loss": round(ev_loss, 6),
                    "eval_raw_acc": round(ev_raw_acc, 6),
                    "eval_none_acc": round(none_acc, 6),
                    "eval_shuffle_acc": round(ev_shuf_acc, 6),
                    "same_value_max_pyes_diff": round(same_diff, 8),
                    "swap_stats": swap_stats,
                    "button_order_raw": _button_order_summary(ev_raw_rows),
                    "train_elapsed_ms": t_info["elapsed_ms"],
                    "history": t_info["history"],
                })
                print(
                    f"  seed={seed}: dev_raw={t_info['best_dev_acc']:.4f}, "
                    f"eval_raw={ev_raw_acc:.4f}, eval_none={none_acc:.4f}, "
                    f"eval_shuf={ev_shuf_acc:.4f}, donor_match={swap_stats['donor_truth_match_rate']}",
                    flush=True,
                )

        peak_mib = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        del model
        torch.cuda.empty_cache()

    # Validate JSONL logs
    n_msgs = validate_jsonl_file(msg_path)
    n_trials = validate_jsonl_file(trial_path)

    # Parent-level aggregation across 5 seeds (equal weight per parent world)
    full_p = _parent_scores(full_ev["trials"])
    txt_rule_p = _parent_scores(txt_rule_ev["trials"])
    txt_free_p = _parent_scores(txt_free_ev["trials"])
    none_p = _parent_scores(none_rows)
    raw_p_avg = {w: float(np.mean([raw_parent_by_seed[s][w] for s in seeds])) for w in ev_w}
    shuf_p_avg = {w: float(np.mean([shuf_parent_by_seed[s][w] for s in seeds])) for w in ev_w}
    strata = [ev_kbw[w]["bits"] for w in ev_w]

    parent_csv = OUT_DIR / "eval_parents.csv"
    with parent_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["parent_id", "stratum", "FULL", "NONE", "TXT_RULE", "TXT_FREE", "RAW", "SHUFFLE"],
        )
        writer.writeheader()
        for w, st in zip(ev_w, strata):
            writer.writerow({
                "parent_id": w,
                "stratum": st,
                "FULL": round(full_p[w], 12),
                "NONE": round(none_p[w], 12),
                "TXT_RULE": round(txt_rule_p[w], 12),
                "TXT_FREE": round(txt_free_p[w], 12),
                "RAW": round(raw_p_avg[w], 12),
                "SHUFFLE": round(shuf_p_avg[w], 12),
            })

    diffs = {
        "raw_minus_none": [raw_p_avg[w] - none_p[w] for w in ev_w],
        "raw_minus_shuffle": [raw_p_avg[w] - shuf_p_avg[w] for w in ev_w],
        "full_minus_none": [full_p[w] - none_p[w] for w in ev_w],
        "raw_minus_full": [raw_p_avg[w] - full_p[w] for w in ev_w],
        "raw_minus_txt_free": [raw_p_avg[w] - txt_free_p[w] for w in ev_w],
        "raw_minus_txt_rule": [raw_p_avg[w] - txt_rule_p[w] for w in ev_w],
    }
    boot = paired_bootstrap_ci(diffs, strata, draws=10_000, seed=20261227)
    d_rn = boot["differences"]["raw_minus_none"]
    d_rs = boot["differences"]["raw_minus_shuffle"]
    mean_raw = float(np.mean([raw_p_avg[w] for w in ev_w]))
    mean_none = float(np.mean([none_p[w] for w in ev_w]))
    mean_shuf = float(np.mean([shuf_p_avg[w] for w in ev_w]))
    mean_full = float(np.mean([full_p[w] for w in ev_w]))
    mean_txt_rule = float(np.mean([txt_rule_p[w] for w in ev_w]))
    mean_txt_free = float(np.mean([txt_free_p[w] for w in ev_w]))

    gate_checks = {
        "raw_ge_75pct": mean_raw >= 0.75,
        "raw_minus_none_ge_10pt": d_rn["mean"] >= 0.10,
        "raw_minus_none_lower95_gt_0": d_rn["lower95"] > 0.0,
        "raw_minus_shuffle_ge_10pt": d_rs["mean"] >= 0.10,
        "raw_minus_shuffle_lower95_gt_0": d_rs["lower95"] > 0.0,
    }
    gate_pass = all(gate_checks.values())

    # Aggregate swap directional stats across seeds
    avg_swap = {
        k: round(float(np.mean([swap_by_seed[s][k] for s in seeds if swap_by_seed[s][k] is not None])), 6)
        for k in (
            "donor_truth_match_rate",
            "orig_truth_match_rate",
            "flipped_from_raw_rate",
            "flipped_to_donor_truth_rate",
            "mean_p_yes_donor_yes",
            "mean_p_yes_donor_no",
            "delta_p_yes_donor_yes_minus_no",
        )
    }

    summary = {
        "gate": "G1",
        "run_id": run_id,
        "recorded_at": utc_now_iso(),
        "env": get_env_metadata(),
        "prereg_config": cfg,
        "model_meta": model_meta,
        "choice_token_ids": {"0": cid0, "1": cid1},
        "eval_parents": len(ev_w),
        "messages_jsonl_rows": n_msgs,
        "trials_jsonl_rows": n_trials,
        "wire_bytes_latent_bf16": wire_bytes_latent,
        "tensor_audit_exact_match": tensor_match_ok,
        "sender_extract_max_batch_vs_single_diff": ev_ext["max_batch_vs_single_diff"],
        "peak_memory_mib": round(peak_mib, 2),
        "means": {
            "FULL": round(mean_full, 6),
            "NONE": round(mean_none, 6),
            "TXT_RULE": round(mean_txt_rule, 6),
            "TXT_FREE": round(mean_txt_free, 6),
            "RAW": round(mean_raw, 6),
            "SHUFFLE": round(mean_shuf, 6),
        },
        "baselines_detail": {
            "FULL": {k: v for k, v in full_ev.items() if k != "trials"},
            "TXT_RULE": {k: v for k, v in txt_rule_ev.items() if k != "trials"},
            "TXT_FREE": {k: v for k, v in txt_free_ev.items() if k not in ("trials", "generated_texts")},
            "NONE_button_order": _button_order_summary(none_rows),
        },
        "bootstrap_95ci": boot,
        "swap_directional_mean": avg_swap,
        "seed_summaries": seed_summaries,
        "gate_checks": gate_checks,
        "gate_pass": gate_pass,
        "full_minus_none_lower95_gt_0": boot["differences"]["full_minus_none"]["lower95"] > 0.0,
    }
    write_json(OUT_DIR / "eval_summary.json", summary)
    print(f"G1 eval complete: RAW={mean_raw:.4f}, NONE={mean_none:.4f}, SHUF={mean_shuf:.4f}, gate_pass={gate_pass}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "eval"], required=True)
    ap.add_argument("--model", default="QWEN_15B")
    ap.add_argument("--config", type=Path, default=OUT_DIR / "preregistered_config.json")
    ap.add_argument("--prereg", type=Path, default=REPO_ROOT / "records" / "preregistration_G0_G1.md")
    args = ap.parse_args()

    if args.mode == "dev":
        run_dev_exploration(args.model)
    else:
        run_locked_eval(args.config, args.prereg)


if __name__ == "__main__":
    main()

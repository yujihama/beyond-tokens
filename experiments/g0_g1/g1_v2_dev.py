"""G1_v2 fast dev-only experiment (<= 5 min, zero eval access, zero G1_v1 edits)."""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    AREAS,
    gpu_lock,
    layer_indices_by_fraction,
    load_causal_lm,
    load_tokenizer,
    set_offline_env,
    utc_now_iso,
    write_json,
)
from experiments.g0_g1.data_g1 import format_receiver_question, format_sender_prompt, load_split

OUT_DIR = REPO_ROOT / "results" / "G1_v2"
WALL_BUDGET_SEC = 275.0  # Strict <= 5 min cutoff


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
    # Deterministic order within world (area x question)
    for w in q_by_w:
        q_by_w[w].sort(key=lambda r: (r["area"], r["question"]))
    return sorted(a_by_w.keys()), a_by_w, k_by_w, q_by_w, ans_by_wq


def _extract_layers_hidden(model, tok, world_ids, a_by_w, layer_idxs: list[int], suffix_mode="neutral_slot", batch_size=16):
    import torch

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prompts = [format_sender_prompt(a_by_w[w]["roads"], suffix_mode=suffix_mode) for w in world_ids]
    encoded = [tok.encode(p, add_special_tokens=False) for p in prompts]
    blocks = model.model.layers
    out_by_layer: dict[int, list[Any]] = {li: [] for li in layer_idxs}

    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            seq_list = encoded[start : start + batch_size]
            max_len = max(len(s) for s in seq_list)
            inp = torch.full((len(seq_list), max_len), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((len(seq_list), max_len), dtype=torch.long, device="cuda")
            lens = []
            for i, s in enumerate(seq_list):
                L = len(s)
                inp[i, :L] = torch.tensor(s, dtype=torch.long, device="cuda")
                mask[i, :L] = 1
                lens.append(L)
            captured = {}
            hooks = []
            for li in layer_idxs:
                def make_tap(idx):
                    def tap(module, inputs, out):
                        captured[idx] = (out[0] if isinstance(out, tuple) else out).detach()
                    return tap
                hooks.append(blocks[li].register_forward_hook(make_tap(li)))
            try:
                model.model(input_ids=inp, attention_mask=mask, use_cache=False, return_dict=True)
            finally:
                for h in hooks:
                    h.remove()
            for li in layer_idxs:
                h = captured[li]
                rows = torch.stack([h[i, lens[i] - 1, :].clone() for i in range(len(seq_list))], dim=0)
                out_by_layer[li].append(rows)
    return {li: torch.cat(chunks, dim=0) for li, chunks in out_by_layer.items()}


def _ridge_probe(X_tr_t, y_tr_list, X_dv_t, y_dv_list):
    X_tr = X_tr_t.float().cpu().numpy()
    X_dv = X_dv_t.float().cpu().numpy()
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-5
    Xn_tr = (X_tr - mu) / sd
    Xn_dv = (X_dv - mu) / sd
    d = Xn_tr.shape[1]
    XtX = Xn_tr.T @ Xn_tr
    by_area = {}
    for bi, area in enumerate(AREAS):
        yt = np.asarray(y_tr_list[bi], dtype=np.float32)
        yd = np.asarray(y_dv_list[bi], dtype=np.float32)
        Xty = Xn_tr.T @ (yt * 2.0 - 1.0)
        best = 0.0
        best_lam = None
        for lam in (10.0, 100.0, 1000.0):
            w = np.linalg.solve(XtX + lam * np.eye(d, dtype=np.float32), Xty)
            acc = float(((Xn_dv @ w >= 0) == (yd > 0.5)).mean())
            if acc > best:
                best = acc
                best_lam = lam
        by_area[area] = {"acc": round(best, 6), "lam": best_lam}
    return {"by_area": by_area, "mean_acc": round(float(np.mean([v["acc"] for v in by_area.values()])), 6)}


def _pretensorize_questions(tok, world_ids, q_by_w, ans_by_wq, emb_layer, model_dtype):
    """Pre-build GPU tensors grouped by world index [N_worlds, 6, ...]."""
    import torch

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    all_ids = []
    all_lens = []
    all_tgts = []
    max_q = 0
    for w in world_ids:
        qs = q_by_w[w]
        assert len(qs) == 6
        for q in qs:
            ids = tok.encode(format_receiver_question(q), add_special_tokens=False)
            max_q = max(max_q, len(ids))
            all_ids.append(ids)
            all_lens.append(len(ids))
            all_tgts.append(float(ans_by_wq[(w, q["question_id"])]["button"]))

    N = len(world_ids)
    q_inp = torch.full((N * 6, max_q), pad_id, dtype=torch.long, device="cuda")
    q_mask = torch.zeros((N * 6, 1 + max_q), dtype=torch.long, device="cuda")
    q_mask[:, 0] = 1
    for idx, ids in enumerate(all_ids):
        L = len(ids)
        q_inp[idx, :L] = torch.tensor(ids, dtype=torch.long, device="cuda")
        q_mask[idx, 1 : 1 + L] = 1
    with torch.no_grad():
        q_emb = emb_layer(q_inp).to(dtype=model_dtype).view(N, 6, max_q, -1).contiguous()
    return {
        "q_emb": q_emb,  # [N, 6, max_q, d] on GPU
        "q_mask": q_mask.view(N, 6, 1 + max_q).contiguous(),
        "q_lens": torch.tensor(all_lens, dtype=torch.long, device="cuda").view(N, 6).contiguous(),
        "tgts": torch.tensor(all_tgts, dtype=torch.float32, device="cuda").view(N, 6).contiguous(),
        "max_q": max_q,
    }


def _build_rms_norm_adapter(kind: str, d: int, target_rms: float):
    import torch
    import torch.nn as nn

    def rms_scale(x):
        rms = x.square().mean(dim=-1, keepdim=True).sqrt()
        return target_rms * x / (rms + 1e-6)

    if kind == "ln_lin_rms":
        class Adapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.ln = nn.LayerNorm(d)
                self.proj = nn.Linear(d, d, bias=True)
                nn.init.normal_(self.proj.weight, 0.0, 1.0 / math.sqrt(d))
                nn.init.zeros_(self.proj.bias)

            def forward(self, x):
                return rms_scale(self.proj(self.ln(x)))
        return Adapter()

    if kind == "bn16_mlp_rms":
        class Adapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.ln = nn.LayerNorm(d)
                self.enc = nn.Linear(d, 16, bias=True)
                self.ln_r = nn.LayerNorm(16)
                self.dec1 = nn.Linear(16, 128, bias=True)
                self.act = nn.GELU()
                self.dec2 = nn.Linear(128, d, bias=True)

            def forward(self, x):
                z = self.dec2(self.act(self.dec1(self.ln_r(self.enc(self.ln(x))))))
                return rms_scale(z)
        return Adapter()

    if kind == "res_scale_lin_rms":
        class Adapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.ln = nn.LayerNorm(d)
                self.proj = nn.Linear(d, d, bias=True)
                nn.init.normal_(self.proj.weight, 0.0, 0.05 / math.sqrt(d))
                nn.init.zeros_(self.proj.bias)
                self.alpha = nn.Parameter(torch.tensor(target_rms, dtype=torch.float32))

            def forward(self, x):
                nx = self.ln(x)
                raw = nx + self.proj(nx)
                rms = raw.square().mean(dim=-1, keepdim=True).sqrt()
                return self.alpha.clamp(0.005, 0.2) * raw / (rms + 1e-6)
        return Adapter()

    raise ValueError(kind)


def _eval_packed(model, adapter, h_all, packed, w01, mode="RAW", donor_perm=None, world_bs=16):
    import torch
    import torch.nn.functional as F

    N = h_all.shape[0]
    model_dtype = next(model.parameters()).dtype
    d = h_all.shape[1]
    adapter.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    preds = []
    with torch.inference_mode():
        for s in range(0, N, world_bs):
            e = min(N, s + world_bs)
            W = e - s
            if mode == "NONE":
                msg = torch.zeros((W * 6, 1, d), dtype=model_dtype, device="cuda")
            else:
                idx = donor_perm[s:e] if (donor_perm is not None) else slice(s, e)
                hw = h_all[idx].float()
                msg_w = adapter(hw).to(dtype=model_dtype)  # [W, d]
                msg = msg_w.unsqueeze(1).expand(W, 6, d).reshape(W * 6, 1, d)
            q_emb = packed["q_emb"][s:e].reshape(W * 6, packed["max_q"], d)
            q_mask = packed["q_mask"][s:e].reshape(W * 6, 1 + packed["max_q"])
            q_lens = packed["q_lens"][s:e].reshape(W * 6)
            tgts = packed["tgts"][s:e].reshape(W * 6)

            hid = model.model(
                inputs_embeds=torch.cat([msg, q_emb], dim=1),
                attention_mask=q_mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            lh = hid[torch.arange(W * 6, device="cuda"), q_lens].float()
            lo = F.linear(lh, w01)
            diff = lo[:, 1] - lo[:, 0]
            loss_sum += float(F.binary_cross_entropy_with_logits(diff, tgts, reduction="sum").item())
            pr = (diff >= 0).float()
            correct += int((pr == tgts).sum().item())
            total += W * 6
            preds.append(pr.cpu())
    return loss_sum / total, correct / total


def main() -> None:
    t_global = time.monotonic()
    set_offline_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Strictly train + dev ONLY (eval NEVER loaded).
    tr_a, tr_b, tr_k = load_split("train")
    dv_a, dv_b, dv_k = load_split("dev")
    tr_w, tr_abw, tr_kbw, tr_qbw, tr_ans = _index_split(tr_a, tr_b, tr_k)
    dv_w, dv_abw, dv_kbw, dv_qbw, dv_ans = _index_split(dv_a, dv_b, dv_k)

    tok = load_tokenizer("QWEN_15B")
    sample_q = format_receiver_question(dv_b[0])
    cid0 = tok.encode(sample_q + "0", add_special_tokens=False)[-1]
    cid1 = tok.encode(sample_q + "1", add_special_tokens=False)[-1]

    layers = layer_indices_by_fraction(28, (0.75, 1.00))  # [20, 27]
    print(f"G1_v2 dev-only start: layers={layers}, wall_budget={WALL_BUDGET_SEC}s", flush=True)

    with gpu_lock(label="G1_v2_dev"):
        import torch
        import torch.nn.functional as F

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, cfg, meta = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        emb = model.get_input_embeddings()
        model_dtype = next(model.parameters()).dtype
        d = int(cfg.hidden_size)
        embed_rms = float(emb.weight.detach().float().square().mean(dim=-1).sqrt().mean().item())
        w01 = model.get_output_embeddings().weight[[cid0, cid1]].detach().float()

        # Extract layers [20 (75%), 27 (100%)] for train & dev (neutral_slot, question-free)
        t_ext0 = time.monotonic()
        tr_layers = _extract_layers_hidden(model, tok, tr_w, tr_abw, layers, suffix_mode="neutral_slot", batch_size=16)
        dv_layers = _extract_layers_hidden(model, tok, dv_w, dv_abw, layers, suffix_mode="neutral_slot", batch_size=16)
        torch.cuda.empty_cache()
        ext_sec = time.monotonic() - t_ext0
        print(f"Extracted layers {layers} in {ext_sec:.1f}s", flush=True)

        # Linear probe comparison: layer 20 (75%) vs layer 27 (100%)
        y_tr_bits = [[int(tr_kbw[w]["bits"][bi]) for w in tr_w] for bi in range(3)]
        y_dv_bits = [[int(dv_kbw[w]["bits"][bi]) for w in dv_w] for bi in range(3)]
        probes = {}
        for li in layers:
            probes[str(li)] = _ridge_probe(tr_layers[li], y_tr_bits, dv_layers[li], y_dv_bits)
            print(f"  PROBE layer {li}: mean={probes[str(li)]['mean_acc']:.4f} ({probes[str(li)]['by_area']})", flush=True)

        # Choose better layer on dev linear probe strictly before adapter sweep
        best_layer = max(layers, key=lambda li: probes[str(li)]["mean_acc"])
        print(f"Selected layer by dev probe: {best_layer}", flush=True)

        # Pre-tensorize balanced 256-world train subset (32/stratum) so 15-20 epochs run in <= 5 min,
        # plus full 256-world dev split. Also report exact probe on full 2,048 train worlds above.
        by_bits: dict[str, list[int]] = {}
        for i, w in enumerate(tr_w):
            by_bits.setdefault(tr_kbw[w]["bits"], []).append(i)
        rng_sub = random.Random(20261227)
        sub_idxs = []
        for b in sorted(by_bits):
            pool = list(by_bits[b])
            rng_sub.shuffle(pool)
            sub_idxs.extend(pool[:32])
        sub_idxs.sort()
        tr_sub_w = [tr_w[i] for i in sub_idxs]
        tr_pack = _pretensorize_questions(tok, tr_sub_w, tr_qbw, tr_ans, emb, model_dtype)
        dv_pack = _pretensorize_questions(tok, dv_w, dv_qbw, dv_ans, emb, model_dtype)
        sub_idx_t = torch.tensor(sub_idxs, dtype=torch.long, device="cuda")

        # Standardize input strictly on full train stats (fit on train only)
        def std_pair(tr_t, dv_t):
            X = tr_t.float()
            mu = X.mean(0, keepdim=True)
            sd = X.std(0, keepdim=True) + 1e-4
            return ((tr_t.float() - mu) / sd).clamp(-10.0, 10.0), ((dv_t.float() - mu) / sd).clamp(-10.0, 10.0)

        h_tr_raw, h_dv_raw = tr_layers[best_layer], dv_layers[best_layer]

        # Fixed dev donor derangement
        rng_d = random.Random(9101)
        perm = list(range(len(dv_w)))
        while any(i == p for i, p in enumerate(perm)):
            rng_d.shuffle(perm)
        donor_perm = torch.tensor(perm, dtype=torch.long, device="cuda")

        # Measure NONE baseline
        dummy = _build_rms_norm_adapter("ln_lin_rms", d, embed_rms).to("cuda")
        none_loss, none_acc = _eval_packed(model, dummy, h_dv_raw, dv_pack, w01, mode="NONE")
        print(f"NONE: dev_loss={none_loss:.4f}, dev_acc={none_acc:.4f}", flush=True)

        # Parent-grouped 16 worlds/step (= 96 Qs/step, balanced across 6 Qs/world), micro=4 worlds (24 Qs, VRAM < 10 GiB)
        runs_plan = [
            ("res_scale_lin_rms", best_layer, "std", 3e-3, 1e-2, 16, 4),
            ("bn16_mlp_rms", best_layer, "std", 3e-3, 5e-2, 16, 4),
        ]

        run_results = []
        for r_idx, (kind, li, prep, lr, wd, worlds_per_step, micro_worlds) in enumerate(runs_plan):
            remaining = WALL_BUDGET_SEC - (time.monotonic() - t_global)
            if remaining < 20.0:
                print(f"Stopping early due to wall-clock budget (remaining={remaining:.1f}s)", flush=True)
                break
            slice_budget = remaining / (len(runs_plan) - r_idx)
            h_tr_full, h_dv_use = (std_pair(tr_layers[li], dv_layers[li]) if prep == "std" else (tr_layers[li], dv_layers[li]))
            h_tr_use = h_tr_full[sub_idx_t]

            torch.manual_seed(1)
            rng = random.Random(1)
            adapter = _build_rms_norm_adapter(kind, d, embed_rms).to("cuda", torch.float32)
            params = list(adapter.parameters())
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
            n_worlds = len(tr_sub_w)
            hist = []
            best_acc = 0.0
            best_loss = float("inf")
            best_shuf = 0.0
            t_run0 = time.monotonic()

            print(f"=== Run {kind} layer={li} prep={prep} n_tr={n_worlds} lr={lr} wd={wd} slice_budget={slice_budget:.1f}s ===", flush=True)
            for ep in range(1, 26):
                if (time.monotonic() - t_run0) >= slice_budget - 4.0 or (time.monotonic() - t_global) >= WALL_BUDGET_SEC - 4.0:
                    print(f"  budget reached before ep {ep}", flush=True)
                    break
                adapter.train()
                order = list(range(n_worlds))
                rng.shuffle(order)
                ep_t0 = time.monotonic()
                loss_sum = 0.0
                corr_sum = 0
                cnt = 0
                for s in range(0, n_worlds, worlds_per_step):
                    w_idxs = order[s : s + worlds_per_step]
                    step_q = len(w_idxs) * 6
                    opt.zero_grad(set_to_none=True)
                    for ms in range(0, len(w_idxs), micro_worlds):
                        mw = w_idxs[ms : ms + micro_worlds]
                        W = len(mw)
                        idx_t = torch.tensor(mw, dtype=torch.long, device="cuda")
                        hw = h_tr_use[idx_t].float()
                        msg_w = adapter(hw).to(dtype=model_dtype)
                        msg = msg_w.unsqueeze(1).expand(W, 6, d).reshape(W * 6, 1, d)
                        q_emb = tr_pack["q_emb"][idx_t].reshape(W * 6, tr_pack["max_q"], d)
                        q_mask = tr_pack["q_mask"][idx_t].reshape(W * 6, 1 + tr_pack["max_q"])
                        q_lens = tr_pack["q_lens"][idx_t].reshape(W * 6)
                        tgts = tr_pack["tgts"][idx_t].reshape(W * 6)
                        hid = model.model(
                            inputs_embeds=torch.cat([msg, q_emb], dim=1),
                            attention_mask=q_mask,
                            use_cache=False,
                            return_dict=True,
                        ).last_hidden_state
                        lh = hid[torch.arange(W * 6, device="cuda"), q_lens].float()
                        lo = F.linear(lh, w01)
                        diff = lo[:, 1] - lo[:, 0]
                        ls = F.binary_cross_entropy_with_logits(diff, tgts, reduction="sum")
                        (ls / step_q).backward()
                        loss_sum += float(ls.item())
                        corr_sum += int(((diff >= 0).float() == tgts).sum().item())
                        cnt += W * 6
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()

                dloss, dacc = _eval_packed(model, adapter, h_dv_use, dv_pack, w01, mode="RAW")
                _, shuf_acc = _eval_packed(model, adapter, h_dv_use, dv_pack, w01, mode="SHUFFLE", donor_perm=donor_perm)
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
                if dacc > best_acc or (dacc == best_acc and dloss < best_loss):
                    best_acc = dacc
                    best_loss = dloss
                    best_shuf = shuf_acc
                if ep <= 5 or ep % 5 == 0 or dacc >= 0.60:
                    print(
                        f"  ep{ep}: tr_loss={loss_sum/cnt:.4f} tr_acc={corr_sum/cnt:.4f} "
                        f"dev_loss={dloss:.4f} dev_acc={dacc:.4f} shuf={shuf_acc:.4f} ({ep_s:.1f}s)",
                        flush=True,
                    )

            run_results.append({
                "kind": kind,
                "layer": li,
                "preprocess": prep,
                "lr": lr,
                "weight_decay": wd,
                "worlds_per_step": worlds_per_step,
                "micro_worlds": micro_worlds,
                "trainable_params": sum(p.numel() for p in params),
                "epochs_completed": len(hist),
                "best_dev_acc": round(best_acc, 6),
                "best_dev_loss": round(best_loss, 6) if math.isfinite(best_loss) else None,
                "best_dev_shuffle_acc": round(best_shuf, 6),
                "history": hist,
            })

        peak_mib = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        del model
        torch.cuda.empty_cache()

    total_sec = time.monotonic() - t_global
    best_run = max(run_results, key=lambda r: r["best_dev_acc"]) if run_results else None
    promising = bool(
        best_run is not None
        and best_run["best_dev_acc"] >= 0.75
        and (best_run["best_dev_acc"] - none_acc) >= 0.10
        and (best_run["best_dev_acc"] - best_run["best_dev_shuffle_acc"]) >= 0.10
    )
    summary = {
        "experiment": "G1_v2_dev",
        "recorded_at": utc_now_iso(),
        "eval_accessed": False,
        "g1_v1_files_modified": False,
        "total_elapsed_sec": round(total_sec, 2),
        "peak_memory_mib": round(peak_mib, 2),
        "embed_rms": round(embed_rms, 6),
        "extract_sec": round(ext_sec, 2),
        "layers_probed": layers,
        "linear_probes_dev": probes,
        "selected_layer_by_probe": best_layer,
        "dev_none_loss": round(none_loss, 6),
        "dev_none_acc": round(none_acc, 6),
        "train_subset_n_worlds": 256,
        "train_subset_note": "Balanced 32 worlds x 8 bits strata for rapid 15-25 epoch saddle-point test within 5-minute budget; linear probe used all 2048 train worlds.",
        "runs": run_results,
        "best_run": best_run,
        "promising_for_re_prereg_eval": promising,
        "note": (
            "Parent-grouped batches (6 questions/world), pre-tensorized GPU inputs, 2-row lm_head, "
            "output RMS-normalized single-vector adapters. Hard wall-clock cap 275s."
        ),
    }
    write_json(OUT_DIR / "dev_v2_summary.json", summary)
    print(f"G1_v2 dev done in {total_sec:.1f}s, peak_mib={peak_mib:.1f}, promising={promising}", flush=True)


if __name__ == "__main__":
    main()

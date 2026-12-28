"""Fast dev-only diagnostic & cache builder for H5 and L5 (never reads eval_pairs!)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import (
    get_env_metadata,
    gpu_lock,
    layer_indices_by_fraction,
    load_causal_lm,
    load_tokenizer,
    set_offline_env,
    write_json,
)
from experiments.study5 import data_h5_l5 as d5
from experiments.study5 import h5_config as h5c
from experiments.study5 import l5_pipeline as l5p
from experiments.study5.run_h5 import (
    DATA_DIR,
    OUT_DIR as H5_OUT_DIR,
    _extract_sender_features,
    _precompute_question_tensors,
    build_receiver_post_ids,
    build_sender_ids_with_16_slots,
    fit_eval_linear_probe,
    get_receiver_chat_wrappers,
    load_or_extract_sender_cache,
    score_full_text_split,
    slice_condition_features,
    standardize_by_train,
    train_and_eval_adapter,
    verify_single_digit_tokens,
)
from experiments.study5.run_l5 import OUT_DIR as L5_OUT_DIR, generate_batched_greedy

CACHE_DIR = H5_OUT_DIR / "cache"


def main() -> None:
    import torch

    set_offline_env()
    t0_all = time.perf_counter()
    ds = d5.read_dataset(DATA_DIR)
    sp = ds["splits"]
    four_layers = layer_indices_by_fraction(28, h5c.LAYER_FRACTIONS)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    with gpu_lock("study5_dev_fast"):
        env_meta = get_env_metadata()
        tokenizer = load_tokenizer("QWEN_15B")
        tok0, tok1 = verify_single_digit_tokens(tokenizer)
        model, _, model_meta = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        torch.cuda.reset_peak_memory_stats()

        emb_w = model.get_input_embeddings().weight.detach().float()
        target_embed_rms = float(emb_w.square().mean(dim=-1).sqrt().mean().item())
        pre_ids, _ = get_receiver_chat_wrappers(tokenizer)
        sample_sender_ids, slot_tok_id = build_sender_ids_with_16_slots(tokenizer, sp["dev_pairs"]["sender_A"][0]["roads"])
        sample_post_ids = build_receiver_post_ids(
            tokenizer,
            sp["dev_basic"]["receiver_B"][0]["area"],
            sp["dev_basic"]["receiver_B"][0]["question"],
            sp["dev_basic"]["receiver_B"][0]["buttons"],
        )
        print(
            f"[dev] tok0={tok0} tok1={tok1} slot_tok={slot_tok_id} "
            f"sender_len={len(sample_sender_ids)} pre_len={len(pre_ids)} post_len={len(sample_post_ids)} "
            f"embed_rms={target_embed_rms:.6f}",
            flush=True,
        )

        # 1. FULL sanity check on dev_pairs (with Qwen2.5 chat template!).
        t1 = time.perf_counter()
        full_dev = score_full_text_split(
            model, tokenizer,
            sp["dev_pairs"]["sender_A"],
            sp["dev_pairs"]["receiver_B"],
            sp["dev_pairs"]["answer_key"],
            tok0, tok1, batch_size=16, device="cuda",
        )
        full_summary = {k: v for k, v in full_dev.items() if k != "predictions"}
        print(
            f"[dev] FULL dev_pairs ({time.perf_counter()-t1:.1f}s): "
            f"basic={full_summary['basic_accuracy']} extra={full_summary['extra_accuracy']} "
            f"btn1_rate={full_summary['pred_button_1_rate']} "
            f"extra_ci={full_summary['extra_minus_05_ci']['differences']['extra_minus_05']}",
            flush=True,
        )

        # 2. Extract and cache frozen sender features for train, dev_basic, probe_train, dev_pairs.
        feats = {}
        ext_times = {}
        def _extract_fn(rows):
            return _extract_sender_features(model, tokenizer, rows, four_layers, batch_size=16)

        for split_name in ("train", "dev_basic", "probe_train", "dev_pairs"):
            cache_pt = CACHE_DIR / f"{split_name}_4l16.pt"
            t_s = time.perf_counter()
            f_t, cinfo = load_or_extract_sender_cache(
                cache_pt,
                sp[split_name]["sender_A"],
                tokenizer,
                model_meta["model_revision"],
                four_layers,
                _extract_fn,
                model_artifact_sha256=model_meta.get("model_artifact_sha256", ""),
            )
            elapsed = 0.0 if cinfo["cache_status"] == "hit" else round(time.perf_counter() - t_s, 2)
            ext_times[split_name] = elapsed
            print(
                f"[dev] {split_name} {tuple(f_t.shape)} ({cinfo['cache_status']}, {elapsed}s)",
                flush=True,
            )
            feats[split_name] = f_t

        # 3. Diagnostic linear probe (probe_train -> dev_pairs, extra count 1 vs 2; NEVER used for layer selection!).
        pt_w2i = {s["world_id"]: i for i, s in enumerate(sp["probe_train"]["sender_A"])}
        dp_w2i = {s["world_id"]: i for i, s in enumerate(sp["dev_pairs"]["sender_A"])}
        pt_k_by_w = {k["world_id"]: k for k in sp["probe_train"]["answer_key"]}
        dp_k_by_w = {k["world_id"]: k for k in sp["dev_pairs"]["answer_key"]}
        pt_idx = [pt_w2i[s["world_id"]] for s in sp["probe_train"]["sender_A"]]
        dp_idx = [dp_w2i[s["world_id"]] for s in sp["dev_pairs"]["sender_A"]]
        y_pt = np.array([int(pt_k_by_w[s["world_id"]]["shared_count_target"] == 2) for s in sp["probe_train"]["sender_A"]])
        y_dp = np.array([int(dp_k_by_w[s["world_id"]]["shared_count_target"] == 2) for s in sp["dev_pairs"]["sender_A"]])

        probe_diag = {}
        for cond_name, lay in [("main_4x4", None)] + [(f"layer_{l}_16", l) for l in four_layers]:
            spec = h5c.build_h5_slot_spec(28, "main" if lay is None else "control1", single_layer=lay)
            xpt = slice_condition_features(feats["probe_train"], four_layers, spec)[pt_idx].float().numpy().reshape(len(pt_idx), -1)
            xdp = slice_condition_features(feats["dev_pairs"], four_layers, spec)[dp_idx].float().numpy().reshape(len(dp_idx), -1)
            probe_diag[cond_name] = fit_eval_linear_probe(xpt, y_pt, xdp, y_dp)
        print(f"[dev] diagnostic count probe (probe_train->dev_pairs): {probe_diag}", flush=True)

        # 4. Fast single-layer selection strictly on dev_basic 6 basic questions (balanced subset 256 train maps x 2 ep for speed check).
        # Select exact 32 maps per 3-bit pattern = 256 balanced train maps for timing & quick screening.
        tr_by_bits: dict[str, list[int]] = {}
        tr_k_by_w = {k["world_id"]: k for k in sp["train"]["answer_key"]}
        for i, s in enumerate(sp["train"]["sender_A"]):
            bits = tr_k_by_w[s["world_id"]]["bits"]
            tr_by_bits.setdefault(bits, []).append(i)
        sub_tr_idx = [idx for bits in sorted(tr_by_bits) for idx in tr_by_bits[bits][:32]]
        tr_wids_sub = [sp["train"]["sender_A"][i]["world_id"] for i in sub_tr_idx]
        tr_w2i_sub = {w: i for i, w in enumerate(tr_wids_sub)}
        tr_k_sub = [tr_k_by_w[w] for w in tr_wids_sub]
        tr_q_sub_raw = [q for q in sp["train"]["receiver_B"] if q["world_id"] in tr_w2i_sub]
        tr_q_sub = _precompute_question_tensors(tokenizer, tr_q_sub_raw, tr_k_sub, tr_w2i_sub)

        dv_wids = [s["world_id"] for s in sp["dev_basic"]["sender_A"]]
        dv_w2i = {w: i for i, w in enumerate(dv_wids)}
        dv_q = _precompute_question_tensors(tokenizer, sp["dev_basic"]["receiver_B"], sp["dev_basic"]["answer_key"], dv_w2i)

        # Standardize using FULL train statistics (2,048 maps) even for the 256-map timing/screening probe!
        layer_sel_records = []
        for lay in four_layers:
            spec = h5c.build_h5_slot_spec(28, "control1", single_layer=lay)
            x_tr_full = slice_condition_features(feats["train"], four_layers, spec)
            x_dv_full = slice_condition_features(feats["dev_basic"], four_layers, spec)
            (x_tr_s, x_dv_s), _ = standardize_by_train(x_tr_full, x_dv_full)
            x_tr_sub = x_tr_s[sub_tr_idx].to("cuda")
            x_dv_gpu = x_dv_s.to("cuda")
            t_l = time.perf_counter()
            _, info = train_and_eval_adapter(
                model, tokenizer, pre_ids, tok0, tok1,
                x_tr_sub, tr_wids_sub, tr_q_sub,
                x_dv_gpu, dv_wids, dv_q,
                arch="linear_rms", target_embed_rms=target_embed_rms,
                lr=3e-3, weight_decay=0.01, epochs=2, patience=2,
                worlds_per_step=16, micro_worlds=2, seed=101,
            )
            rec = {
                "layer": lay,
                "split": "dev_basic",
                "question_type": "basic",
                "selection_source": "dev_basic_6q_adapter_n256_2ep",
                "includes_extra_questions": False,
                "dev_basic_accuracy": info["best_dev_acc"],
                "dev_basic_loss": info["best_dev_loss"],
                "train_elapsed_s": info["train_elapsed_s"],
                "param_count": info["param_count"],
                "history": info["history"],
            }
            layer_sel_records.append(rec)
            print(
                f"[dev] layer_sel layer={lay} ({time.perf_counter()-t_l:.1f}s): "
                f"acc={info['best_dev_acc']} loss={info['best_dev_loss']} hist={info['history']}",
                flush=True,
            )
            del x_tr_sub, x_dv_gpu
            torch.cuda.empty_cache()

        chosen_single_layer = h5c.select_single_layer_from_dev_basic(
            layer_sel_records, candidate_layers=four_layers
        )

        # Quick check of main (linear_rms vs bn64_rms, n=256 maps x 2 ep) for timing & loss comparison.
        main_spec = h5c.build_h5_slot_spec(28, "main")
        (xm_tr, xm_dv), _ = standardize_by_train(
            slice_condition_features(feats["train"], four_layers, main_spec),
            slice_condition_features(feats["dev_basic"], four_layers, main_spec),
        )
        xm_tr_sub = xm_tr[sub_tr_idx].to("cuda")
        xm_dv_gpu = xm_dv.to("cuda")
        arch_checks = []
        for arch in ("linear_rms", "bn64_rms"):
            _, info = train_and_eval_adapter(
                model, tokenizer, pre_ids, tok0, tok1,
                xm_tr_sub, tr_wids_sub, tr_q_sub,
                xm_dv_gpu, dv_wids, dv_q,
                arch=arch, target_embed_rms=target_embed_rms,
                lr=3e-3, weight_decay=0.01, epochs=2, patience=2,
                worlds_per_step=16, micro_worlds=2, seed=101,
            )
            arch_checks.append({"arch": arch, **info})
            print(
                f"[dev] main arch={arch}: acc={info['best_dev_acc']} loss={info['best_dev_loss']} "
                f"elapsed={info['train_elapsed_s']}s params={info['param_count']}",
                flush=True,
            )
        del xm_tr_sub, xm_dv_gpu
        torch.cuda.empty_cache()

        # 5. L5 dev sample generations (4 pairs = 8 maps) for visual/manual audit of prose & extractors.
        dp_sample_pairs = sp["dev_pairs"]["pairs"][:4]
        dp_sel_w = {w for p in dp_sample_pairs for w in (p["member_1_world_id"], p["member_2_world_id"])}
        dp_senders = [s for s in sp["dev_pairs"]["sender_A"] if s["world_id"] in dp_sel_w]
        dp_s_by_w = {s["world_id"]: s for s in dp_senders}
        t_l5 = time.perf_counter()
        gens_free = generate_batched_greedy(model, tokenizer, dp_senders, "free", 512, batch_size=8)
        gens_spec = generate_batched_greedy(model, tokenizer, dp_senders, "specified", 512, batch_size=8)
        l5_dev_sec = round(time.perf_counter() - t_l5, 2)
        print(f"[dev] L5 dev 8 maps x 2 modes generated in {l5_dev_sec}s", flush=True)

        l5_samples = []
        for mode_name, gens in (("free", gens_free), ("specified", gens_spec)):
            for g in gens[:4]:
                rev = l5p.review_received_text_blind(g["text"], gold_roads=dp_s_by_w[g["world_id"]]["roads"])
                l5_samples.append({
                    "mode": mode_name,
                    "world_id": g["world_id"],
                    "sent_tokens": g["sent_tokens"],
                    "reached_limit": g["reached_limit"],
                    "stop_reason": g["stop_reason"],
                    "text_excerpt": g["text"][:500],
                    "fact_review": rev,
                })
        write_json(L5_OUT_DIR / "dev_samples.json", {
            "reviewer_mode": "automated_extractors_not_human",
            "l5_dev_gen_elapsed_s": l5_dev_sec,
            "samples": l5_samples,
        })

        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    chosen_arch = min(arch_checks, key=lambda r: (r["best_dev_loss"], -r["best_dev_acc"]))["arch"]
    summary = {
        "mode": "dev_fast",
        "eval_pairs_accessed": False,
        "env": env_meta,
        "model": model_meta,
        "four_layers": four_layers,
        "target_embed_rms": round(target_embed_rms, 6),
        "slot_tok_id": slot_tok_id,
        "sender_len_example": len(sample_sender_ids),
        "pre_len": len(pre_ids),
        "post_len_example": len(sample_post_ids),
        "extract_times_s": ext_times,
        "full_dev_pairs": full_summary,
        "probe_diagnostic_probe_train_to_dev_pairs": probe_diag,
        "layer_selection_dev_basic": layer_sel_records,
        "chosen_single_layer": chosen_single_layer,
        "arch_checks_main_dev_basic": arch_checks,
        "chosen_arch": chosen_arch,
        "l5_dev_gen_elapsed_s": l5_dev_sec,
        "peak_vram_mib": peak_mib,
        "total_elapsed_s": round(time.perf_counter() - t0_all, 2),
        "tok0_id": tok0,
        "tok1_id": tok1,
    }
    write_json(H5_OUT_DIR / "dev_summary.json", summary)
    print(f"[dev] DONE in {summary['total_elapsed_s']}s, peak_vram={peak_mib} MiB, chosen_layer={chosen_single_layer}, chosen_arch={chosen_arch}", flush=True)


if __name__ == "__main__":
    main()

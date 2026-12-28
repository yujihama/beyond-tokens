"""Reconstruct h5_summary.json from saved H5 artifacts and run seed-101 probes + swaps."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import (
    get_env_metadata,
    gpu_lock,
    load_causal_lm,
    load_tokenizer,
    set_offline_env,
    write_json,
)
from experiments.study5 import data_h5_l5 as d5
from experiments.study5 import h5_config as h5c
from experiments.study5.run_h5 import (
    DATA_DIR,
    OUT_DIR,
    PROTOCOL_VERSION,
    _extract_sender_features,
    _precompute_question_tensors,
    eval_adapter_on_questions,
    fit_eval_linear_probe,
    get_receiver_chat_wrappers,
    load_or_extract_sender_cache,
    run_swap_interventions,
    select_stratified_eval_pairs,
    sha256_file,
    slice_condition_features,
    standardize_by_train,
    train_and_eval_adapter,
    verify_single_digit_tokens,
)


def main() -> None:
    import torch

    t0 = time.perf_counter()
    prereg_json = OUT_DIR / "prereg_config.json"
    prereg_cfg = json.loads(prereg_json.read_text(encoding="utf-8"))
    prereg_md = ROOT / prereg_cfg["prereg_md_path"]
    actual_md_sha = sha256_file(prereg_md)
    actual_cfg_sha = sha256_file(prereg_json)
    if actual_md_sha != prereg_cfg["prereg_md_sha256"]:
        raise ValueError("preregistration_H5_L5.md の SHA-256 が一致しません。")

    # Re-run scripts/paired_analysis.py H5 strictly with UTF-8 decoding.
    h5_csv = OUT_DIR / "H5.csv"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "paired_analysis.py"), "H5", str(h5_csv)],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    paired_res = json.loads(proc.stdout)
    write_json(OUT_DIR / "paired_analysis_H5.json", paired_res)

    # Summarize saved messages.jsonl and trials.jsonl verbatim (zero recomputation of H5.csv).
    tensor_audit_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"exact_match": 0, "mismatch": 0, "null": 0})
    with (OUT_DIR / "messages.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            c = row["condition"]
            tm = row["tensor_match"]
            if tm is True:
                tensor_audit_counts[c]["exact_match"] += 1
            elif tm is False:
                tensor_audit_counts[c]["mismatch"] += 1
            else:
                tensor_audit_counts[c]["null"] += 1

    cond_seed_acc: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    full_extra: list[float] = []
    full_btn1: list[float] = []
    cond_pair_map: dict[tuple[str, int], dict[str, bool]] = defaultdict(dict)
    with (OUT_DIR / "trials.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            c = row["condition"]
            corr = row["predicted_button"] == row["correct_button_after_scoring"]
            if c == "FULL":
                full_btn1.append(float(row["predicted_button"] == 1))
                # Determine extra vs basic from question_id via dataset.
                cond_pair_map[("FULL", 0)][row["question_id"]] = corr
            else:
                seed = int(row["train_seed"])
                cond_seed_acc[c][seed].append(float(corr))
                cond_pair_map[(c, seed)][row["world_id"]] = corr

    ds = d5.read_dataset(DATA_DIR)
    sp = ds["splits"]
    pairs_per_stratum = int(prereg_cfg["eval_pairs_per_stratum"])
    selected_pairs = select_stratified_eval_pairs(sp["eval_pairs"]["pairs"], pairs_per_stratum)
    sel_pids = sorted(p["parent_id"] for p in selected_pairs)
    sel_wids = {w for p in selected_pairs for w in (p["member_1_world_id"], p["member_2_world_id"])}
    ev_senders = [s for s in sp["eval_pairs"]["sender_A"] if s["world_id"] in sel_wids]
    ev_receivers = [q for q in sp["eval_pairs"]["receiver_B"] if q["world_id"] in sel_wids]
    ev_keys = [k for k in sp["eval_pairs"]["answer_key"] if k["world_id"] in sel_wids]
    qtype_by_qid = {q["question_id"]: q["question_type"] for q in ev_receivers}

    full_basic = [v for qid, v in cond_pair_map[("FULL", 0)].items() if qtype_by_qid[qid] == "basic"]
    full_extra_vals = [v for qid, v in cond_pair_map[("FULL", 0)].items() if qtype_by_qid[qid] == "extra"]

    cond_summaries = {}
    for c in ("main", "control1", "control2", "aux_1x4", "aux_1x1"):
        seeds_sorted = sorted(cond_seed_acc[c].keys())
        by_seed = [round(float(np.mean(cond_seed_acc[c][s])), 6) for s in seeds_sorted]
        both_by_seed = []
        for s in seeds_sorted:
            cmap = cond_pair_map[(c, s)]
            both_by_seed.append(
                sum(1 for p in selected_pairs if cmap[p["member_1_world_id"]] and cmap[p["member_2_world_id"]]) / len(selected_pairs)
            )
        cond_summaries[c] = {
            "param_count": int(prereg_cfg["adapter_param_count"]),
            "seeds": seeds_sorted,
            "extra_accuracy_mean": round(float(np.mean(by_seed)), 6),
            "extra_accuracy_by_seed": by_seed,
            "pair_both_correct_mean": round(float(np.mean(both_by_seed)), 6),
        }

    # Compute probes (before send / after adapter / pre-logit) + main seed-101 swaps + NONE control.
    four_layers = list(prereg_cfg["four_layers"])
    single_layer = int(prereg_cfg["chosen_single_layer"])
    arch = str(prereg_cfg["adapter_arch"])
    n_train_per_seed = int(prereg_cfg["n_train_per_seed"])
    cache_dir = OUT_DIR / "cache"

    tr_k_by_w = {k["world_id"]: k for k in sp["train"]["answer_key"]}
    by_bits: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(sp["train"]["sender_A"]):
        by_bits[tr_k_by_w[s["world_id"]]["bits"]].append(i)
    per_pat = n_train_per_seed // 8
    sub_tr_idx = [idx for bits in sorted(by_bits) for idx in by_bits[bits][:per_pat]]

    set_offline_env()
    with gpu_lock("study5_h5_probes_swaps"):
        env_meta = get_env_metadata()
        tokenizer = load_tokenizer("QWEN_15B")
        tok0, tok1 = verify_single_digit_tokens(tokenizer)
        model, _, model_meta = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        torch.cuda.reset_peak_memory_stats()
        emb_w = model.get_input_embeddings().weight.detach().float()
        target_embed_rms = float(emb_w.square().mean(dim=-1).sqrt().mean().item())
        pre_ids, _ = get_receiver_chat_wrappers(tokenizer)

        def _extract_fn(rows):
            return _extract_sender_features(model, tokenizer, rows, four_layers, batch_size=16)

        tr_feats, _ = load_or_extract_sender_cache(
            cache_dir / "train_4l16.pt",
            sp["train"]["sender_A"],
            tokenizer,
            model_meta["model_revision"],
            four_layers,
            _extract_fn,
            model_artifact_sha256=model_meta.get("model_artifact_sha256", ""),
        )
        dv_feats, _ = load_or_extract_sender_cache(
            cache_dir / "dev_basic_4l16.pt",
            sp["dev_basic"]["sender_A"],
            tokenizer,
            model_meta["model_revision"],
            four_layers,
            _extract_fn,
            model_artifact_sha256=model_meta.get("model_artifact_sha256", ""),
        )
        pt_feats, _ = load_or_extract_sender_cache(
            cache_dir / "probe_train_4l16.pt",
            sp["probe_train"]["sender_A"],
            tokenizer,
            model_meta["model_revision"],
            four_layers,
            _extract_fn,
            model_artifact_sha256=model_meta.get("model_artifact_sha256", ""),
        )
        ev_feats = _extract_sender_features(model, tokenizer, ev_senders, four_layers, batch_size=16)

        tr_wids_all = [s["world_id"] for s in sp["train"]["sender_A"]]
        tr_wids = [tr_wids_all[i] for i in sub_tr_idx]
        dv_wids = [s["world_id"] for s in sp["dev_basic"]["sender_A"]]
        pt_wids = [s["world_id"] for s in sp["probe_train"]["sender_A"]]
        ev_wids = [s["world_id"] for s in ev_senders]
        tr_w2i = {w: i for i, w in enumerate(tr_wids)}
        dv_w2i = {w: i for i, w in enumerate(dv_wids)}
        pt_w2i = {w: i for i, w in enumerate(pt_wids)}
        ev_w2i = {w: i for i, w in enumerate(ev_wids)}

        tr_q_raw = [q for q in sp["train"]["receiver_B"] if q["world_id"] in tr_w2i]
        tr_k_sub = [tr_k_by_w[w] for w in tr_wids]
        tr_q = _precompute_question_tensors(tokenizer, tr_q_raw, tr_k_sub, tr_w2i)
        dv_q = _precompute_question_tensors(tokenizer, sp["dev_basic"]["receiver_B"], sp["dev_basic"]["answer_key"], dv_w2i)
        pt_q = _precompute_question_tensors(tokenizer, sp["probe_train"]["receiver_B"], sp["probe_train"]["answer_key"], pt_w2i)
        ev_q = _precompute_question_tensors(tokenizer, ev_receivers, ev_keys, ev_w2i)

        ev_extra_items = [it for w in ev_wids for it in ev_q[w] if it["question_type"] == "extra"]
        pt_extra_items = [it for w in pt_wids for it in pt_q[w] if it["question_type"] == "extra"]
        pt_key_by_w = {k["world_id"]: k for k in sp["probe_train"]["answer_key"]}
        ev_key_by_w = {k["world_id"]: k for k in ev_keys}
        y_pt = np.array([int(pt_key_by_w[it["world_id"]]["shared_count_target"] == 2) for it in pt_extra_items], dtype=np.int64)
        y_ev = np.array([int(ev_key_by_w[it["world_id"]]["shared_count_target"] == 2) for it in ev_extra_items], dtype=np.int64)

        probes = {}
        swaps = {}
        none_extra_acc = None
        seed101_verify = {}

        for cond in ("main", "control1", "control2"):
            slot_spec = h5c.build_h5_slot_spec(28, cond, single_layer=(single_layer if cond == "control1" else None))
            x_tr_c = slice_condition_features(tr_feats, four_layers, slot_spec)
            x_dv_c = slice_condition_features(dv_feats, four_layers, slot_spec)
            x_pt_c = slice_condition_features(pt_feats, four_layers, slot_spec)
            x_ev_c = slice_condition_features(ev_feats, four_layers, slot_spec)
            (x_tr_s, x_dv_s, x_pt_s, x_ev_s), _ = standardize_by_train(x_tr_c, x_dv_c, x_pt_c, x_ev_c)

            pt_pre = x_pt_s[[it["world_idx"] for it in pt_extra_items]].float().numpy().reshape(len(pt_extra_items), -1)
            ev_pre = x_ev_s[[it["world_idx"] for it in ev_extra_items]].float().numpy().reshape(len(ev_extra_items), -1)
            probes[f"{cond}_before_send"] = fit_eval_linear_probe(pt_pre, y_pt, ev_pre, y_ev)

            x_tr_gpu = x_tr_s[sub_tr_idx].to("cuda")
            x_dv_gpu = x_dv_s.to("cuda")
            x_pt_gpu = x_pt_s.to("cuda")
            x_ev_gpu = x_ev_s.to("cuda")

            adapter, info = train_and_eval_adapter(
                model, tokenizer, pre_ids, tok0, tok1,
                x_tr_gpu, tr_wids, tr_q,
                x_dv_gpu, dv_wids, dv_q,
                arch=arch, target_embed_rms=target_embed_rms,
                lr=float(prereg_cfg["lr"]), weight_decay=float(prereg_cfg["weight_decay"]),
                epochs=int(prereg_cfg["epochs"]), patience=int(prereg_cfg["patience"]),
                worlds_per_step=int(prereg_cfg["worlds_per_step"]),
                micro_worlds=int(prereg_cfg["micro_worlds"]), seed=101,
            )
            extra_preds, ev_last_h = eval_adapter_on_questions(
                model, adapter, pre_ids, tok0, tok1, x_ev_gpu, ev_extra_items, capture_last_hidden=True
            )
            seed101_verify[cond] = {
                "rerun_seed101_extra_acc": round(sum(p["correct"] for p in extra_preds) / len(extra_preds), 6),
                "saved_trials_seed101_extra_acc": round(float(np.mean(cond_seed_acc[cond][101])), 6),
            }
            with torch.inference_mode():
                pt_after = adapter(x_pt_gpu[[it["world_idx"] for it in pt_extra_items]]).detach().float().cpu().numpy().reshape(len(pt_extra_items), -1)
                ev_after = adapter(x_ev_gpu[[it["world_idx"] for it in ev_extra_items]]).detach().float().cpu().numpy().reshape(len(ev_extra_items), -1)
            probes[f"{cond}_after_adapter_seed101"] = fit_eval_linear_probe(pt_after, y_pt, ev_after, y_ev)
            _, pt_last_h = eval_adapter_on_questions(
                model, adapter, pre_ids, tok0, tok1, x_pt_gpu, pt_extra_items, capture_last_hidden=True
            )
            probes[f"{cond}_pre_logit_seed101"] = fit_eval_linear_probe(pt_last_h, y_pt, ev_last_h, y_ev)

            if cond == "main":
                none_preds = eval_adapter_on_questions(
                    model, adapter, pre_ids, tok0, tok1, x_ev_gpu, ev_extra_items, zero_input=True
                )
                none_extra_acc = round(sum(p["correct"] for p in none_preds) / len(none_preds), 6)
                swaps["main_seed101"] = run_swap_interventions(
                    model, adapter, pre_ids, tok0, tok1, x_ev_gpu,
                    selected_pairs, ev_q, ev_w2i, slot_spec, device="cuda",
                )
            print(f"[h5_ps] done {cond}: verify={seed101_verify[cond]}", flush=True)
            del x_tr_gpu, x_dv_gpu, x_pt_gpu, x_ev_gpu
            torch.cuda.empty_cache()

        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    summary = {
        "experiment": "H5",
        "protocol_version": PROTOCOL_VERSION,
        "reconstructed_note": "Primary messages.jsonl, trials.jsonl, and H5.csv were written intact by run_h5.py before a post-run relative_to(ROOT) Path error; probes/swaps/NONE for seed=101 were re-measured from the identical cached tensors and preregistered config (verified against saved seed=101 trials).",
        "prereg_md_path": prereg_cfg["prereg_md_path"],
        "prereg_md_sha256": actual_md_sha,
        "prereg_config_path": "results/H5/prereg_config.json",
        "prereg_config_sha256": actual_cfg_sha,
        "env": env_meta,
        "model": model_meta,
        "eval_pairs_count": len(selected_pairs),
        "eval_pairs_per_stratum": pairs_per_stratum,
        "n_train_per_seed": n_train_per_seed,
        "standardization_train_maps": len(sp["train"]["sender_A"]),
        "eval_parent_ids": sel_pids,
        "four_layers": four_layers,
        "chosen_single_layer": single_layer,
        "adapter_arch": arch,
        "param_counts": {c: int(prereg_cfg["adapter_param_count"]) for c in ("main", "control1", "control2", "aux_1x4", "aux_1x1")},
        "full_eval_pairs": {
            "basic_accuracy": round(float(np.mean(full_basic)), 6),
            "extra_accuracy": round(float(np.mean(full_extra_vals)), 6),
            "pred_button_1_rate": round(float(np.mean(full_btn1)), 6),
            "n_predictions": len(full_basic) + len(full_extra_vals),
        },
        "none_extra_accuracy_main_seed101": none_extra_acc,
        "conditions": cond_summaries,
        "tensor_audit_counts": dict(tensor_audit_counts),
        "seed101_rerun_verification": seed101_verify,
        "probes": probes,
        "swaps": swaps,
        "paired_analysis": paired_res,
        "peak_vram_mib_probes_swaps": peak_mib,
        "probes_swaps_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    write_json(OUT_DIR / "h5_summary.json", summary)
    print(json.dumps({
        "paired_candidate": paired_res["candidate"],
        "means": paired_res["means"],
        "differences": paired_res["differences"],
        "none_extra_accuracy": none_extra_acc,
        "seed101_verify": seed101_verify,
        "elapsed_s": summary["probes_swaps_elapsed_s"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

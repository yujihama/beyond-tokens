"""G0 verification (T01-T04): baseline reproduction and bidirectional activation patching."""
from __future__ import annotations

import csv
import inspect
import json
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    JsonlWriter,
    get_env_metadata,
    gpu_lock,
    load_causal_lm,
    load_tokenizer,
    set_offline_env,
    utc_now_iso,
    validate_jsonl_file,
    write_json,
)

# Read-only import of helper functions from local_llm/llm_heatmap.py
from local_llm.llm_heatmap import align, report, sample

OUT_DIR = REPO_ROOT / "results" / "G0"
BASELINE_DIR = REPO_ROOT / "baseline"
PAIRS_PATH = REPO_ROOT / "local_llm" / "pairs_candidates.jsonl"

TOLERANCES = {
    "bfloat16": 0.05,
    "float16": 0.05,
    "float32": 0.001,
}


def run_t01_baseline_reproduction() -> dict[str, Any]:
    """Copy baseline scripts to a temp dir, re-run splits.py, and diff against baseline/*.csv."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="g0_t01_baseline_") as td:
        tmp = Path(td)
        for name in ("train.py", "splits.py"):
            shutil.copy2(BASELINE_DIR / name, tmp / name)
        proc = subprocess.run(
            [sys.executable, str(tmp / "splits.py")],
            cwd=str(tmp),
            capture_output=True,
            text=True,
            check=True,
        )
        files_report: dict[str, Any] = {}
        all_exact = True
        max_float_diff = 0.0
        for csv_name in ("runs.csv", "splits.csv", "layouts.csv"):
            orig_bytes = (BASELINE_DIR / csv_name).read_bytes()
            new_bytes = (tmp / csv_name).read_bytes()
            byte_match = orig_bytes == new_bytes
            with (BASELINE_DIR / csv_name).open(encoding="utf-8-sig", newline="") as f:
                orig_rows = list(csv.DictReader(f))
            with (tmp / csv_name).open(encoding="utf-8-sig", newline="") as f:
                new_rows = list(csv.DictReader(f))
            row_count_match = len(orig_rows) == len(new_rows)
            col_match = (
                list(orig_rows[0].keys()) == list(new_rows[0].keys())
                if row_count_match and orig_rows
                else False
            )
            file_max_diff = 0.0
            mismatches = 0
            if row_count_match and col_match:
                for r_idx, (ro, rn) in enumerate(zip(orig_rows, new_rows)):
                    for col in ro:
                        vo, vn = ro[col], rn[col]
                        if vo == vn:
                            continue
                        try:
                            diff = abs(float(vo) - float(vn))
                            file_max_diff = max(file_max_diff, diff)
                            if diff > 1e-12:
                                mismatches += 1
                        except ValueError:
                            mismatches += 1
            else:
                mismatches += 1
            max_float_diff = max(max_float_diff, file_max_diff)
            if mismatches > 0:
                all_exact = False
            files_report[csv_name] = {
                "rows": len(new_rows),
                "expected_rows": len(orig_rows),
                "byte_exact": byte_match,
                "row_count_match": row_count_match,
                "columns_match": col_match,
                "mismatches_gt_1e12": mismatches,
                "max_abs_float_diff": file_max_diff,
            }

        with (tmp / "runs.csv").open(encoding="utf-8-sig", newline="") as f:
            runs = list(csv.DictReader(f))
        summary_means = {
            k: round(100.0 * mean(float(r[k]) for r in runs), 4)
            for k in ("raw", "null", "shuffle", "w8", "f8", "s8", "match_w8", "match_f8", "match_s8")
        }
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = {
        "task": "T01",
        "recorded_at": utc_now_iso(),
        "python": sys.version,
        "elapsed_ms": round(elapsed_ms, 2),
        "all_exact_within_1e12": all_exact,
        "all_byte_exact": all(v["byte_exact"] for v in files_report.values()),
        "max_abs_float_diff": max_float_diff,
        "files": files_report,
        "recomputed_summary_means_pct": summary_means,
        "expected_test_package_pct": {"raw": 82.29, "s8": 81.29, "match_s8": 89.08, "match_f8": 97.08},
        "stdout_tail": proc.stdout.strip().splitlines()[-12:],
    }
    return result


def _make_labels(tok, a_ids: list[int], b_ids: list[int]) -> list[str]:
    labels = []
    for x, y in zip(a_ids, b_ids):
        def lbl(tid: int) -> str:
            raw = tok.decode([tid], clean_up_tokenization_spaces=False)
            if not raw or "\ufffd" in raw:
                raw = tok.convert_ids_to_tokens(tid)
            return str(raw).replace("\n", "↵").replace(" ", "␣").replace("\t", "⇥")
        labels.append(lbl(x) if x == y else f"{lbl(x)} → {lbl(y)}")
    return labels


def _run_model_dtype_eval(
    model_key: str,
    dtype: str,
    pairs: list[dict[str, Any]],
    save_heatmaps_for: set[str],
    layer_count: int = 8,
    pos_count: int = 12,
) -> dict[str, Any]:
    import torch

    set_offline_env()
    tol = TOLERANCES[dtype]
    tok = load_tokenizer(model_key)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    model, config, model_meta = load_causal_lm(
        model_key, device="cuda", dtype=dtype, freeze_params=True
    )
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    blocks = model.model.layers
    depth = int(config.num_hidden_layers)
    assert len(blocks) == depth
    has_logits_to_keep = "logits_to_keep" in inspect.signature(model.forward).parameters

    def run_direction(
        base_prompt: str,
        ref_prompt: str,
        choice_a: str,
        choice_b: str,
        direction: str,
        pair_id: str,
        build_heatmap: bool = False,
        collect_layer_stats: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]] | None]:
        a_ids, b_ids, changed, cand = align(tok, [base_prompt, ref_prompt], [choice_a, choice_b])
        n = len(a_ids)
        layers = sample(depth, layer_count)
        positions = sample(n, pos_count, [changed])
        # Guarantee last layer, last pos, and changed pos are included
        assert depth - 1 in layers and n - 1 in positions and changed in positions
        base_t = torch.tensor([a_ids], dtype=torch.long, device="cuda")
        ref_t = torch.tensor([b_ids], dtype=torch.long, device="cuda")
        fwd_kwargs: dict[str, Any] = {"use_cache": False, "return_dict": True}
        if has_logits_to_keep:
            fwd_kwargs["logits_to_keep"] = 1

        def score(inp) -> float:
            logits = model(input_ids=inp, **fwd_kwargs).logits[0, -1].float()
            val = (logits[cand[1]] - logits[cand[0]]).item()
            if not math.isfinite(val):
                raise ValueError(f"Non-finite logit diff for {pair_id} {direction}")
            return val

        def residual(out):
            h = out[0] if isinstance(out, tuple) else out
            if not torch.is_tensor(h) or h.ndim != 3 or h.shape[:2] != (1, n):
                raise ValueError(f"Unexpected layer output shape for {pair_id}")
            return h

        def trace(inp):
            saved = []
            def tap(module, inputs, out):
                saved.append(residual(out)[0].detach().clone())
            hooks = [block.register_forward_hook(tap) for block in blocks]
            try:
                s = score(inp)
            finally:
                for hook in hooks:
                    hook.remove()
            if len(saved) != depth:
                raise RuntimeError("Layer trace count mismatch.")
            return s, saved

        def patch_and_score(inp, layer: int, pos: int, donor_vec) -> float:
            def patch(module, inputs, out):
                h = residual(out).clone()
                h[0, pos, :] = donor_vec
                return (h, *out[1:]) if isinstance(out, tuple) else h
            hook = blocks[layer].register_forward_hook(patch)
            try:
                return score(inp)
            finally:
                hook.remove()

        t_p0 = time.perf_counter()
        with torch.inference_mode():
            s0, h0 = trace(base_t)
            s1, h1 = trace(ref_t)

            # T02 optional layer-by-layer summary on pair en-01/ja-01
            layer_stats = None
            if collect_layer_stats:
                layer_stats = []
                for li in range(depth):
                    hb = h0[li].float()
                    hr = h1[li].float()
                    rms_b = hb.square().mean(dim=-1).sqrt()
                    rms_d = (hr - hb).square().mean(dim=-1).sqrt()
                    layer_stats.append({
                        "layer": li,
                        "shape": list(h0[li].shape),
                        "dtype": str(h0[li].dtype),
                        "base_rms_last": round(float(rms_b[-1].item()), 6),
                        "base_rms_changed": round(float(rms_b[changed].item()), 6),
                        "diff_rms_last": round(float(rms_d[-1].item()), 6),
                        "diff_rms_changed": round(float(rms_d[changed].item()), 6),
                        "base_min": round(float(hb.min().item()), 6),
                        "base_max": round(float(hb.max().item()), 6),
                        "all_finite": bool(torch.isfinite(hb).all().item() and torch.isfinite(hr).all().item()),
                    })

            # T04 controls:
            # 1. Identity replacement (base patched with own hidden state)
            identity_errs = []
            for li in (layers[0], layers[len(layers) // 2], depth - 1):
                for pi in sorted({0, changed, n - 1}):
                    val = patch_and_score(base_t, li, pi, h0[li][pi])
                    identity_errs.append(abs(val - s0))
            max_identity_err = max(identity_errs)

            # 2. Common prefix before changed token
            prefix_errs = []
            for pi in range(changed):
                for li in (0, depth // 2, depth - 1):
                    val = patch_and_score(base_t, li, pi, h1[li][pi])
                    prefix_errs.append(abs(val - s0))
            max_prefix_err = max(prefix_errs) if prefix_errs else None

            # 3. Final layer, all non-last positions
            last_nonlast_errs = []
            for pi in range(n - 1):
                val = patch_and_score(base_t, depth - 1, pi, h1[depth - 1][pi])
                last_nonlast_errs.append(abs(val - s0))
            max_last_nonlast_err = max(last_nonlast_errs) if last_nonlast_errs else None

            # 4. Final layer, last position (should match ref score s1)
            val_last_last = patch_and_score(base_t, depth - 1, n - 1, h1[depth - 1][n - 1])
            last_last_err = abs(val_last_last - s1)

            # T03 grid patching (only full grid for bfloat16 or when requested for heatmap)
            effects_grid = None
            heatmap_payload = None
            if build_heatmap:
                baseline_rms = [h.float().square().mean(dim=-1).sqrt().tolist() for h in h0]
                dist_rms = [(r.float() - h.float()).square().mean(dim=-1).sqrt().tolist() for h, r in zip(h0, h1)]
                effects_grid = [[None] * n for _ in range(depth)]
                for li in layers:
                    for pi in positions:
                        effects_grid[li][pi] = patch_and_score(base_t, li, pi, h1[li][pi]) - s0
                labels = _make_labels(tok, a_ids, b_ids)
                fmt = (
                    f"{config.model_type} · cuda · {dtype} · torch {torch.__version__} · "
                    f"transformers {__import__('transformers').__version__}"
                )
                heatmap_payload = dict(
                    labels=labels,
                    changed=changed,
                    a=a_ids,
                    b=b_ids,
                    model=model_meta["model_name"],
                    fmt=fmt,
                    prompts=[base_prompt, ref_prompt],
                    choices=[choice_a, choice_b],
                    candidates=cand,
                    score0=s0,
                    score1=s1,
                    matrices=[baseline_rms, dist_rms, effects_grid],
                )
            else:
                # Sample key cell: changed token across sampled layers (find max positive/abs shift)
                changed_layer_effects = {}
                for li in layers:
                    changed_layer_effects[str(li)] = round(
                        patch_and_score(base_t, li, changed, h1[li][changed]) - s0, 6
                    )

        elapsed_ms = (time.perf_counter() - t_p0) * 1000.0
        # For forward: ref should score higher than base (s1 > s0).
        # For reverse: base/ref swapped while choices fixed, so s1 < s0.
        score_diff = s1 - s0
        ok_identity = max_identity_err <= tol
        ok_prefix = True if max_prefix_err is None else (max_prefix_err <= tol)
        ok_last_nonlast = True if max_last_nonlast_err is None else (max_last_nonlast_err <= tol)
        ok_last_last = last_last_err <= tol
        controls_pass = ok_identity and ok_prefix and ok_last_nonlast and ok_last_last

        rec = {
            "pair_id": pair_id,
            "model_key": model_key,
            "dtype": dtype,
            "direction": direction,
            "seq_len": n,
            "changed_pos": changed,
            "choice_a": choice_a,
            "choice_b": choice_b,
            "candidate_ids": cand,
            "align_pass": True,
            "score_base": round(s0, 6),
            "score_ref": round(s1, 6),
            "score_ref_minus_base": round(score_diff, 6),
            "ref_gt_base": bool(s1 > s0) if direction == "forward" else bool(s1 < s0),
            "patched_last_layer_last_pos": round(val_last_last, 6),
            "max_identity_err": max_identity_err,
            "max_prefix_err": max_prefix_err,
            "max_last_nonlast_err": max_last_nonlast_err,
            "last_last_err": last_last_err,
            "tolerance": tol,
            "controls_pass": controls_pass,
            "sampled_layers": layers,
            "sampled_positions": positions,
            "elapsed_ms": round(elapsed_ms, 2),
        }
        if not build_heatmap:
            rec["changed_pos_layer_effects"] = changed_layer_effects
        else:
            rec["changed_pos_layer_effects"] = {
                str(li): round(effects_grid[li][changed], 6) for li in layers
            }
        return rec, heatmap_payload, layer_stats

    t_all0 = time.perf_counter()
    records = []
    layer_inspections: dict[str, Any] = {}
    heatmaps_saved = []
    out_jsonl = OUT_DIR / f"g0_pairs_{model_key}_{dtype}.jsonl"
    heat_dir = OUT_DIR / "heatmaps"
    heat_dir.mkdir(parents=True, exist_ok=True)

    with JsonlWriter(out_jsonl, mode="w") as writer:
        for pair in pairs:
            pid = pair["id"]
            # Forward
            want_heat_fwd = f"{model_key}:{dtype}:{pid}:forward" in save_heatmaps_for
            want_stats = (dtype == "bfloat16" and pid in {"en-01", "ja-01"})
            rec_f, hmap_f, lstats = run_direction(
                pair["base"], pair["ref"], pair["a"], pair["b"],
                direction="forward", pair_id=pid,
                build_heatmap=want_heat_fwd, collect_layer_stats=want_stats,
            )
            writer.write(rec_f)
            records.append(rec_f)
            if lstats is not None:
                layer_inspections[pid] = lstats
            if hmap_f is not None:
                out_html = heat_dir / f"{model_key}_{dtype}_{pid}_forward.html"
                out_html.write_text(report(**hmap_f), encoding="utf-8", newline="\n")
                heatmaps_saved.append(str(out_html.relative_to(REPO_ROOT)))

            # Reverse (swap base/ref, keep candidate order fixed)
            want_heat_rev = f"{model_key}:{dtype}:{pid}:reverse" in save_heatmaps_for
            rec_r, hmap_r, _ = run_direction(
                pair["ref"], pair["base"], pair["a"], pair["b"],
                direction="reverse", pair_id=pid,
                build_heatmap=want_heat_rev, collect_layer_stats=False,
            )
            writer.write(rec_r)
            records.append(rec_r)
            if hmap_r is not None:
                out_html = heat_dir / f"{model_key}_{dtype}_{pid}_reverse.html"
                out_html.write_text(report(**hmap_r), encoding="utf-8", newline="\n")
                heatmaps_saved.append(str(out_html.relative_to(REPO_ROOT)))

    total_ms = (time.perf_counter() - t_all0) * 1000.0
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    validate_jsonl_file(out_jsonl)

    del model
    torch.cuda.empty_cache()

    fwd = [r for r in records if r["direction"] == "forward"]
    rev = [r for r in records if r["direction"] == "reverse"]
    prefix_vals = [r["max_prefix_err"] for r in records if r["max_prefix_err"] is not None]
    nonlast_vals = [r["max_last_nonlast_err"] for r in records if r["max_last_nonlast_err"] is not None]

    summary = {
        "model_key": model_key,
        "model_meta": model_meta,
        "dtype": dtype,
        "tolerance": tol,
        "load_ms": round(load_ms, 2),
        "total_eval_ms": round(total_ms, 2),
        "peak_memory_mib": round(peak_mib, 2),
        "pairs_total": len(pairs),
        "align_pass_count": sum(1 for r in fwd if r["align_pass"]),
        "forward_ref_gt_base_count": sum(1 for r in fwd if r["ref_gt_base"]),
        "reverse_swapped_lower_count": sum(1 for r in rev if r["ref_gt_base"]),
        "forward_en_ref_gt_base": sum(1 for r in fwd if r["pair_id"].startswith("en-") and r["ref_gt_base"]),
        "forward_ja_ref_gt_base": sum(1 for r in fwd if r["pair_id"].startswith("ja-") and r["ref_gt_base"]),
        "all_controls_pass": all(r["controls_pass"] for r in records),
        "controls_pass_count": sum(1 for r in records if r["controls_pass"]),
        "controls_total_directions": len(records),
        "max_identity_err": max(r["max_identity_err"] for r in records),
        "max_prefix_err": max(prefix_vals) if prefix_vals else None,
        "max_last_nonlast_err": max(nonlast_vals) if nonlast_vals else None,
        "max_last_last_err": max(r["last_last_err"] for r in records),
        "prefix_na_count": sum(1 for r in records if r["max_prefix_err"] is None),
        "jsonl_path": str(out_jsonl.relative_to(REPO_ROOT)),
        "heatmaps_saved": heatmaps_saved,
    }
    if layer_inspections:
        insp_path = OUT_DIR / f"t02_layer_inspection_{model_key}.json"
        write_json(insp_path, {"model_meta": model_meta, "pairs": layer_inspections})
        summary["layer_inspection_path"] = str(insp_path.relative_to(REPO_ROOT))
    return summary


def main() -> None:
    set_offline_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Running G0 T01: baseline reproduction in temporary directory...", flush=True)
    t01 = run_t01_baseline_reproduction()
    write_json(OUT_DIR / "t01_baseline_verification.json", t01)
    print(f"T01 done: all_exact_within_1e12={t01['all_exact_within_1e12']}, "
          f"all_byte_exact={t01['all_byte_exact']}, max_diff={t01['max_abs_float_diff']}", flush=True)

    pairs = [json.loads(line) for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines()]
    assert len(pairs) == 32

    env_meta = get_env_metadata()
    save_heatmaps_for = {
        "QWEN_05B:bfloat16:en-01:forward",
        "QWEN_05B:bfloat16:ja-01:forward",
        "QWEN_05B:bfloat16:ja-01:reverse",
        "QWEN_15B:bfloat16:en-01:forward",
        "QWEN_15B:bfloat16:ja-01:forward",
        "QWEN_15B:bfloat16:ja-01:reverse",
    }

    runs: list[dict[str, Any]] = []
    with gpu_lock(label="G0_T02_T04"):
        for model_key in ("QWEN_05B", "QWEN_15B"):
            for dtype in ("bfloat16", "float32"):
                print(f"Running G0 {model_key} ({dtype})...", flush=True)
                res = _run_model_dtype_eval(
                    model_key=model_key,
                    dtype=dtype,
                    pairs=pairs,
                    save_heatmaps_for=save_heatmaps_for,
                )
                runs.append(res)
                print(
                    f"  done {model_key}/{dtype}: align={res['align_pass_count']}/32, "
                    f"fwd_ref>base={res['forward_ref_gt_base_count']}/32, "
                    f"rev_lower={res['reverse_swapped_lower_count']}/32, "
                    f"controls={res['controls_pass_count']}/{res['controls_total_directions']}, "
                    f"max_id={res['max_identity_err']:.6f}, max_pfx={res['max_prefix_err']:.6f}, "
                    f"max_nonlast={res['max_last_nonlast_err']:.6f}, max_last={res['max_last_last_err']:.6f}, "
                    f"peak_mib={res['peak_memory_mib']:.1f}, time_ms={res['total_eval_ms']:.0f}",
                    flush=True,
                )

    g0_pass = (
        t01["all_exact_within_1e12"]
        and all(
            r["align_pass_count"] == 32
            and r["all_controls_pass"]
            and r["forward_ref_gt_base_count"] >= 24
            and r["reverse_swapped_lower_count"] >= 24
            for r in runs
        )
    )
    summary = {
        "gate": "G0",
        "recorded_at": utc_now_iso(),
        "env": env_meta,
        "t01": {
            "all_exact_within_1e12": t01["all_exact_within_1e12"],
            "all_byte_exact": t01["all_byte_exact"],
            "max_abs_float_diff": t01["max_abs_float_diff"],
        },
        "runs": runs,
        "g0_all_checks_pass": g0_pass,
    }
    write_json(OUT_DIR / "g0_summary.json", summary)
    print(f"G0 complete: g0_all_checks_pass={g0_pass}", flush=True)


if __name__ == "__main__":
    main()

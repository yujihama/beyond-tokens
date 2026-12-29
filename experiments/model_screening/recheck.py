"""Fresh dev-only matched 2-inference button-mapping recheck for H5 and H6.

Never reads protected evaluation splits and never sets gate verdicts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
from pathlib import Path
from statistics import mean
import sys

from experiments.common.gpu_lock import gpu_lock
from experiments.common.power import paired_bootstrap_ci
from experiments.study5 import data_h5_l5 as d5
from experiments.study6 import data_h6_l6 as d6
from . import controls as ctl
from . import diagnostics as diag
from .__main__ import check_capacity
from .cases import CONDITIONS, N_PARENTS, SEEDS as CASE_SEEDS, _bridge_cases, case_digest
from .paired import analyze_pair, averaged_score

SEEDS = {"H5": 410505, "H6": 410606}
MAPPINGS = ctl.MAPPINGS
STEMS = tuple(f"{study}_{cond}" for study in ("h5", "h6") for cond in CONDITIONS)

for _study, _seed in SEEDS.items():
    if _seed == CASE_SEEDS[_study] or _seed == ctl.SEEDS[_study]:
        raise ValueError(f"Recheck seed for {_study} must differ from cases and controls seeds")


def _bridge_recheck():
    for c in _bridge_cases(SEEDS["H5"]):
        header, choices = c.prompt.split("選択肢:\n")
        zero, one, end = choices.splitlines()
        labels = [zero.removeprefix("0: "), one.removeprefix("1: ")]
        yes = diag._h5_yes_button(labels)
        for flip, mapping in enumerate(MAPPINGS):
            lines = [f"{n}: {labels[int(n) ^ flip]}" for n in ("0", "1")]
            prompt = header + "選択肢:\n" + "\n".join([*lines, end])
            name = f"h5_{c.condition}_{mapping}"
            yield c.stratum, diag.DiagCase(
                name, c.study, c.parent, c.question, prompt,
                c.correct ^ flip, yes ^ flip, c.correct == yes,
            )


def _part_recheck():
    data = d6.generate_all_splits(
        split_sizes={"dev": N_PARENTS},
        seeds=dict(d6.DEFAULT_SEEDS, dev=SEEDS["H6"]),
    )["dev"]
    parents = {p.parent_id: p for p in data.parents}
    for q in data.questions:
        if q.kind not in ("subset", "complement"):
            continue
        p = parents[q.parent_id]
        key = data.answer_keys[p.parent_id]
        truth = bool(key.question_answers[q.question_id])
        cond_kwargs = {
            "none": {},
            "full": dict(one_way_text=d6.build_structured_japanese_full_a(p.agent_a_input())),
            "explicit": dict(
                received_m1_text=d6.build_oracle_message_text(1, p.s),
                received_m3_text=d6.build_oracle_message_text(3, key.target_part),
            ),
        }
        for mapping, question in zip(MAPPINGS, (q, d6.flip_question_buttons(q))):
            yes = diag._h6_yes_button(question)
            correct = yes if truth else 1 - yes
            for cond, kwargs in cond_kwargs.items():
                prompt = d6.build_b_query_prompt(p.agent_b_input(), question, **kwargs)
                name = f"h6_{cond}_{mapping}"
                yield p.stratum, diag.DiagCase(
                    name, "H6", p.parent_id, q.question_id,
                    prompt, correct, yes, truth,
                )


def build_recheck():
    arms = {f"{stem}_{mapping}": [] for stem in STEMS for mapping in MAPPINGS}
    strata = {"H5": {}, "H6": {}}
    for gen in (_bridge_recheck, _part_recheck):
        for label, c in gen():
            if c.parent in c.prompt or c.question in c.prompt:
                raise ValueError("Identifier in prompt")
            arms[c.arm].append(c)
            strata[c.study][c.parent] = label
    for name, items in arms.items():
        keys = {(c.parent, c.question) for c in items}
        if (len(items) != len(keys) or len(keys) != 2 * N_PARENTS
                or len({c.parent for c in items}) != N_PARENTS
                or sum(c.yes_button for c in items) != N_PARENTS
                or sum(c.true_is_yes for c in items) != N_PARENTS):
            raise ValueError(f"Invalid recheck arm: {name}")
    return arms, strata


def summarize_model(rows, arms, strata):
    """Score one model's paired button-mapping outputs and validate token-length equality."""
    groups = defaultdict(dict)
    for r in rows:
        key = (r["parent"], r["question"])
        if r["arm"] not in arms or key in groups[r["arm"]]:
            raise ValueError("Unexpected arm or duplicate question")
        if type(r["tokens"]) is not int or r["tokens"] <= 0:
            raise ValueError("Missing token count")
        groups[r["arm"]][key] = r
    if len({r["model"] for r in rows}) != 1:
        raise ValueError("Expected exactly one model")
    for name, cases in arms.items():
        if len(groups[name]) != len(cases):
            raise ValueError(f"Incomplete arm: {name}")
        for c in cases:
            r = groups[name].get((c.parent, c.question))
            if not r or (r["study"], r["yes_button"], r["correct_button"], r["true_is_yes"]) != (
                    c.study, c.yes_button, c.correct, c.true_is_yes):
                raise ValueError(f"Unmatched case: {name}/{c.question}")

    pairs, scores = {}, {}
    for stem in STEMS:
        left, right = (groups[f"{stem}_{m}"] for m in MAPPINGS)
        study = stem[:2].upper()
        if any(r["tokens"] != right[k]["tokens"] for k, r in left.items()):
            raise ValueError("Changing the mapping changed input length")
        pairs[stem] = analyze_pair(left.values(), right.values(), strata[study])
        by_parent = defaultdict(list)
        for key, r in left.items():
            by_parent[key[0]].append(averaged_score(r, right[key]))
        scores[stem] = {pid: mean(vals) for pid, vals in by_parent.items()}
    return {"pairs": pairs}, scores


def _area_contrast_pairs(cases: list) -> list[tuple]:
    body_of = lambda prompt: prompt.split("質問:")[0]
    area_of = lambda prompt: prompt.split("質問: ")[1].split("区画について")[0]
    by_body: dict[str, list] = defaultdict(list)
    for c in cases:
        by_body[body_of(c.prompt)].append(c)
    dedup_pairs = []
    for _, items in sorted(by_body.items()):
        first_by_area = {}
        for c in items:
            first_by_area.setdefault(area_of(c.prompt), c)
        areas = sorted(first_by_area)
        for i in range(len(areas)):
            for j in range(i + 1, len(areas)):
                ci, cj = first_by_area[areas[i]], first_by_area[areas[j]]
                if ci.true_is_yes != cj.true_is_yes:
                    dedup_pairs.append((ci, cj))
    return dedup_pairs


def _extract_area_contrast_scores(
    by_model: dict[str, list[dict]],
    arms: dict,
) -> dict[str, dict[str, list[float]]]:
    """Extract deduplicated same-body different-area opposite-truth scores for full and explicit."""
    body_of = lambda prompt: prompt.split("質問:")[0]
    area_of = lambda prompt: prompt.split("質問: ")[1].split("区画について")[0]
    row_idx = {
        (r["model"], r["arm"], r["parent"], r["question"]): r
        for model_rows in by_model.values()
        for r in model_rows
    }
    pairs_by_cond: dict[str, list[tuple]] = {}
    for cond in ("full", "explicit"):
        cases = arms[f"h5_{cond}_original"]
        if cond == "explicit":
            by_body_area: dict[tuple[str, str], list] = defaultdict(list)
            for c in cases:
                by_body_area[body_of(c.prompt), area_of(c.prompt)].append(c)
            for model in by_model:
                for group in by_body_area.values():
                    scores = {
                        averaged_score(
                            row_idx[model, f"h5_{cond}_original", c.parent, c.question],
                            row_idx[model, f"h5_{cond}_swapped", c.parent, c.question],
                        )
                        for c in group
                    }
                    if len(scores) != 1:
                        raise ValueError(
                            f"Non-identical averaged_score inside same (body, area) for {model}"
                        )
        pairs_by_cond[cond] = _area_contrast_pairs(cases)
    out: dict[str, dict[str, list[float]]] = {}
    for model in by_model:
        out[model] = {}
        for cond in ("full", "explicit"):
            cond_scores = []
            for ci, cj in pairs_by_cond[cond]:
                si = averaged_score(
                    row_idx[model, f"h5_{cond}_original", ci.parent, ci.question],
                    row_idx[model, f"h5_{cond}_swapped", ci.parent, ci.question],
                )
                sj = averaged_score(
                    row_idx[model, f"h5_{cond}_original", cj.parent, cj.question],
                    row_idx[model, f"h5_{cond}_swapped", cj.parent, cj.question],
                )
                cond_scores.append(float(si == 1.0 and sj == 1.0))
            out[model][cond] = cond_scores
    return out


def compare_recheck(
    scores_by_model: dict[str, dict[str, dict[str, float]]],
    strata: dict,
    area_contrast_scores: dict[str, dict[str, list[float]]] | None = None,
    min_area_contrast: float = 0.5,
) -> dict:
    """Evaluate PR #2 task criteria and model-switch eligibility using averaged-margin scores.

    When area_contrast_scores is provided, H5 also requires non-empty same-body
    different-area opposite-truth pairs with mean accuracy >= min_area_contrast
    for BOTH "full" and "explicit". Leaving area_contrast_scores=None preserves
    exact compatibility with saved receiver_recheck_v1 summaries.
    """
    if "baseline" not in scores_by_model:
        raise ValueError("Missing baseline")
    if area_contrast_scores is not None:
        if (type(min_area_contrast) not in (int, float)
                or not math.isfinite(min_area_contrast)
                or not (0.0 < min_area_contrast <= 1.0)):
            raise ValueError(f"Invalid min_area_contrast: {min_area_contrast!r}")
        for name in scores_by_model:
            model_area = area_contrast_scores.get(name)
            if not isinstance(model_area, dict) or (set(model_area) - {"full", "explicit"}):
                raise ValueError(f"Invalid area_contrast_scores for model {name!r}: {model_area!r}")
            for cond, vals in model_area.items():
                if (not isinstance(vals, (list, tuple))
                        or not all(type(v) in (int, float) and math.isfinite(v) for v in vals)):
                    raise ValueError(f"Invalid area_contrast_scores[{name!r}][{cond!r}]")
    report = {}
    for study in ("H5", "H6"):
        prefix = study.lower()
        parents = sorted(strata[study])
        stratum_labels = [strata[study][p] for p in parents]
        baseline_full = [scores_by_model["baseline"][f"{prefix}_full"][p] for p in parents]
        results = {}
        for name, scores in scores_by_model.items():
            acc = {cond: [scores[f"{prefix}_{cond}"][p] for p in parents] for cond in CONDITIONS}
            diffs = {"full_minus_baseline": [a - b for a, b in zip(acc["full"], baseline_full)]}
            for cond in ("full", "explicit"):
                diffs[f"{cond}_minus_none"] = [a - b for a, b in zip(acc[cond], acc["none"])]
            stats = paired_bootstrap_ci(diffs, stratum_labels)
            ci = stats["differences"]
            passes_task_criteria = all(
                mean(acc[cond]) >= 0.75
                and ci[f"{cond}_minus_none"]["mean"] >= 0.10
                and ci[f"{cond}_minus_none"]["lower95"] > 0
                for cond in ("full", "explicit")
            )
            entry = {
                "accuracy": {cond: mean(vals) for cond, vals in acc.items()},
                "bootstrap": stats,
            }
            if area_contrast_scores is not None and study == "H5":
                model_area = area_contrast_scores[name]
                area_pair_counts = {cond: len(model_area.get(cond, ())) for cond in ("full", "explicit")}
                area_means = {
                    cond: (mean(model_area[cond]) if model_area.get(cond) else None)
                    for cond in ("full", "explicit")
                }
                passes_task_criteria = passes_task_criteria and all(
                    area_means[cond] is not None and area_means[cond] >= min_area_contrast
                    for cond in ("full", "explicit")
                )
                entry["area_contrast_pairs"] = area_pair_counts
                entry["area_contrast_mean"] = area_means
                entry["min_area_contrast"] = min_area_contrast
            entry["passes_task_criteria"] = passes_task_criteria
            entry["eligible"] = passes_task_criteria and ci["full_minus_baseline"]["lower95"] > 0
            results[name] = entry
        eligible = [n for n in results if results[n]["eligible"]]
        pick = max(eligible, key=lambda n: (results[n]["accuracy"]["full"], n == "4b"), default=None)
        report[study] = {"models": results, "candidate_for_retest": pick}
    return report


def audit_area_blind_shortcut_and_pairs(summary_path: Path) -> dict:
    """Audit the H5 area-blind rule and explicit-only 18 same-body opposite-truth pairs on CPU.

    The 18 deduplicated opposite-truth different-area pairs are built from
    h5_explicit prompt bodies only; h5_full has 256 unique map prompts and 0
    same-map pairs.
    """
    meta = ctl._load_strict_json(summary_path)
    arms, strata = build_recheck()
    by_model, _, _ = ctl._read_verified_rows(summary_path, meta, arms)
    row_idx = {
        (r["model"], r["arm"], r["parent"], r["question"]): r
        for model_rows in by_model.values()
        for r in model_rows
    }
    scores_by_model = {}
    for model, model_rows in by_model.items():
        _, scores_by_model[model] = summarize_model(model_rows, arms, strata)

    cfg = dict(train_per_pattern=0, dev_basic_per_pattern=0, probe_train_pairs=0,
               dev_pairs=N_PARENTS, eval_pairs=0)
    sp = d5.generate_dataset(seed=SEEDS["H5"], config=cfg)["splits"]["dev_pairs"]
    roads_by_world = {s["world_id"]: s["roads"] for s in sp["sender_A"]}
    keys_by_world = {k["world_id"]: k for k in sp["answer_key"]}
    rule_correct: dict[str, dict[str, list[float]]] = {
        f"h5_{cond}": defaultdict(list) for cond in CONDITIONS
    }
    rule_q_pred_yes: dict[str, dict[tuple[str, str], bool]] = {
        f"h5_{cond}": {} for cond in CONDITIONS
    }
    no_one_bridge_by_q: dict[tuple[str, str], bool] = {}
    for q in sp["receiver_B"]:
        if q["question_type"] != "extra":
            continue
        key = keys_by_world[q["world_id"]]
        pid, qid = key["parent_id"], q["question_id"]
        ans = next(a for a in key["answers"] if a["question_id"] == qid)
        true_is_yes = (q["buttons"][int(ans["button"])] == "はい")
        layout = d5.canonical_roads_by_area(roads_by_world[q["world_id"]])
        pred_yes_map = all(d5.shared_bridge_count(pair) != 1 for pair in layout.values())
        no_one_bridge_by_q[pid, qid] = pred_yes_map
        for cond, pred_yes in (("none", False), ("full", pred_yes_map), ("explicit", pred_yes_map)):
            rule_q_pred_yes[f"h5_{cond}"][pid, qid] = pred_yes
            rule_correct[f"h5_{cond}"][pid].append(float(pred_yes == true_is_yes))

    exp_cases = arms["h5_explicit_original"]
    body_of = lambda prompt: prompt.split("質問:")[0]
    full_bodies = [body_of(c.prompt) for c in arms["h5_full_original"]]
    if len(set(full_bodies)) != 256:
        raise ValueError(f"Expected 256 unique h5_full bodies, got {len(set(full_bodies))}")
    for c in exp_cases:
        has_no_one = ("一本" not in body_of(c.prompt))
        if has_no_one != no_one_bridge_by_q[c.parent, c.question]:
            raise ValueError("Mismatch between explicit text check and canonical layout check")

    # Verify token-length equivalence to presence/absence of "一本" in explicit body.
    token_equiv = {}
    for model, target_len in (("baseline", 149), ("4b", 128)):
        matches = all(
            (row_idx[model, "h5_explicit_original", c.parent, c.question]["tokens"] == target_len)
            == ("一本" not in body_of(c.prompt))
            for c in exp_cases
        )
        token_equiv[model] = {"target_tokens": target_len, "exact_match_no_one_bridge": matches}

    # Build deduplicated same-body, different-area, opposite-truth pairs (and verify explicit uniqueness).
    extracted_scores = _extract_area_contrast_scores(by_model, arms)
    dedup_pairs = _area_contrast_pairs(exp_cases)

    def pair_vec(model_name: str) -> list[float]:
        if model_name == "rule":
            out = []
            for ci, cj in dedup_pairs:
                ok_i = rule_q_pred_yes["h5_explicit"][ci.parent, ci.question] == ci.true_is_yes
                ok_j = rule_q_pred_yes["h5_explicit"][cj.parent, cj.question] == cj.true_is_yes
                out.append(float(ok_i and ok_j))
            return out
        return extracted_scores[model_name]["explicit"]

    pair_both_correct = {
        "baseline": int(sum(pair_vec("baseline"))),
        "4b": int(sum(pair_vec("4b"))),
        "rule": int(sum(pair_vec("rule"))),
    }

    rule_scores = {
        **{k: {p: mean(v) for p, v in by_p.items()} for k, by_p in rule_correct.items()},
        **{k: scores_by_model["baseline"][k] for k in ("h6_none", "h6_full", "h6_explicit")},
    }
    ungated = compare_recheck({"baseline": scores_by_model["baseline"], "4b": rule_scores}, strata)
    area_scores = {
        "baseline": {"explicit": pair_vec("baseline")},
        "4b": {"explicit": pair_vec("rule")},
    }
    gated = compare_recheck(
        {"baseline": scores_by_model["baseline"], "4b": rule_scores},
        strata,
        area_contrast_scores=area_scores,
    )
    full_only_scores = {
        **scores_by_model["4b"],
        "h5_full": {p: mean(v) for p, v in rule_correct["h5_full"].items()},
    }
    fo_ungated = compare_recheck(
        {"baseline": scores_by_model["baseline"], "4b": full_only_scores},
        strata,
    )
    fo_explicit_only = compare_recheck(
        {"baseline": scores_by_model["baseline"], "4b": full_only_scores},
        strata,
        area_contrast_scores={
            "baseline": {"explicit": pair_vec("baseline")},
            "4b": {"explicit": pair_vec("4b")},
        },
    )
    fo_full_failed = compare_recheck(
        {"baseline": scores_by_model["baseline"], "4b": full_only_scores},
        strata,
        area_contrast_scores={
            "baseline": {"full": [1.0], "explicit": pair_vec("baseline")},
            "4b": {"full": [0.0], "explicit": pair_vec("4b")},
        },
    )
    return {
        "rule_correct_counts": {
            cond: int(sum(sum(v) for v in rule_correct[f"h5_{cond}"].values()))
            for cond in CONDITIONS
        },
        "explicit_token_length_equivalence": token_equiv,
        "unique_full_body_count": len(set(full_bodies)),
        "same_full_map_pair_count": 0,
        "dedup_pair_count": len(dedup_pairs),
        "pair_both_correct": pair_both_correct,
        "ungated_h5": ungated["H5"],
        "gated_h5": gated["H5"],
        "full_only_area_blind_4b": {
            "ungated": fo_ungated["H5"],
            "explicit_only_gated": fo_explicit_only["H5"],
            "full_failed_gated": fo_full_failed["H5"],
        },
    }


def verify_saved_recheck(summary_path: Path) -> dict:
    meta = ctl._load_strict_json(summary_path)
    if meta.get("protocol") != "receiver_recheck_v1" or meta.get("gate_verdict_allowed") is not False:
        raise ValueError("Expected development-only receiver_recheck_v1 summary")
    if meta.get("seeds") != SEEDS or meta.get("parents_per_study") != N_PARENTS or meta.get("batch_size") != 1:
        raise ValueError("Summary protocol metadata mismatch")
    arms, strata = build_recheck()
    expected_total_rows = 2 * sum(map(len, arms.values()))
    total_rows_meta = meta.get("total_rows_two_models")
    if type(total_rows_meta) is not int or total_rows_meta != expected_total_rows:
        raise ValueError(
            f"total_rows_two_models mismatch: expected {expected_total_rows}, got {total_rows_meta!r}"
        )
    expected_digests = {k: case_digest(v) for k, v in arms.items()}
    if meta.get("arm_sha256") != expected_digests:
        raise ValueError("arm_sha256 mismatch")
    by_model, rows_digest, has_crlf = ctl._read_verified_rows(summary_path, meta, arms)
    scores_by_model = {}
    for model, model_rows in by_model.items():
        recheck_summary, scores = summarize_model(model_rows, arms, strata)
        recomputed = json.loads(json.dumps(recheck_summary, allow_nan=False))
        saved = meta["models"][model].get("recheck")
        if saved != recomputed:
            raise ValueError(f"Saved recheck summary mismatch for model {model!r}")
        scores_by_model[model] = scores
    results_meta = meta.get("results")
    if not isinstance(results_meta, dict) or not isinstance(results_meta.get("H5"), dict):
        raise ValueError("Invalid H5 results metadata in saved recheck summary")
    h5_models = results_meta["H5"].get("models")
    if not isinstance(h5_models, dict):
        raise ValueError("Invalid H5 models metadata in saved recheck summary")
    has_area = [
        isinstance(h5_models.get(m), dict) and "area_contrast_mean" in h5_models[m]
        for m in by_model
    ]
    if any(has_area) and not all(has_area):
        raise ValueError("Inconsistent area_contrast_mean presence across models")
    if all(has_area):
        recomputed_results = json.loads(json.dumps(
            compare_recheck(
                scores_by_model,
                strata,
                area_contrast_scores=_extract_area_contrast_scores(by_model, arms),
            ),
            allow_nan=False,
        ))
    else:
        recomputed_results = json.loads(json.dumps(compare_recheck(scores_by_model, strata), allow_nan=False))
    if results_meta != recomputed_results:
        raise ValueError("Saved recheck comparison results mismatch")
    return {
        "verified": True,
        "protocol": "receiver_recheck_v1",
        "gate_verdict_allowed": False,
        "rows_sha256": rows_digest,
        "has_crlf": has_crlf,
        "rows": sum(len(v) for v in by_model.values()),
        "models": list(by_model),
        "candidate_for_retest": {
            study: recomputed_results[study]["candidate_for_retest"] for study in ("H5", "H6")
        },
        "passes_task_criteria": {
            study: {m: recomputed_results[study]["models"][m]["passes_task_criteria"] for m in by_model}
            for study in ("H5", "H6")
        },
    }


def run(paths, out: Path, arms, strata, manifest):
    rows_path = diag._default_rows_out(out)
    if out.resolve() == rows_path.resolve():
        raise ValueError("Output JSON and rows JSONL paths must differ.")
    for dest in (out, rows_path):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
    ctl._preflight_model_artifacts(paths)
    import numpy
    import safetensors
    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required")
    diag._check_hardlink_support(out.parent, rows_path.parent)
    report = dict(manifest, rows_jsonl=rows_path.name, python=sys.version, torch=torch.__version__,
                  transformers=transformers.__version__, safetensors=safetensors.__version__,
                  numpy=numpy.__version__, device=torch.cuda.get_device_name(0), models={})
    rows = []
    scores_by_model = {}
    with gpu_lock(label="receiver_recheck"):
        check_capacity(paths, torch.cuda.get_device_properties(0).total_memory)
        for name, root in paths.items():
            try:
                info, model_rows = diag._diagnose_single_model(name, root, {}, arms, manifest["batch_size"])
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            ctl._validate_model_header(name, info)
            recheck_summary, scores = summarize_model(model_rows, arms, strata)
            info["recheck"] = recheck_summary
            report["models"][name] = info
            scores_by_model[name] = scores
            rows.extend(model_rows)
        by_model = {m: [r for r in rows if r["model"] == m] for m in paths}
        area_scores = _extract_area_contrast_scores(by_model, arms)
        report["results"] = compare_recheck(scores_by_model, strata, area_contrast_scores=area_scores)
        report["rows_sha256"] = ctl._rows_sha256(rows)
        diag._publish_diagnostics(report, rows, out, rows_path)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=diag._non_empty_path)
    for arg in ("--baseline", "--qwen4b", "--out"):
        parser.add_argument(arg, type=diag._non_empty_path)
    args = parser.parse_args(argv)
    paths = {"baseline": args.baseline, "4b": args.qwen4b}
    has_run_args = bool(args.out or any(paths.values()))
    if args.check and (args.verify or has_run_args):
        parser.error("--check accepts no other arguments")
    if args.verify and has_run_args:
        parser.error("--verify accepts no model or output paths")
    if args.verify:
        print(json.dumps(verify_saved_recheck(args.verify), indent=2))
        return
    if not args.check and not (args.out and all(paths.values())):
        parser.error("Specify --check, --verify, or provide --baseline, --qwen4b and --out")
    arms, strata = build_recheck()
    prompts_per_model = sum(map(len, arms.values()))
    report = dict(
        protocol="receiver_recheck_v1",
        gate_verdict_allowed=False,
        seeds=SEEDS,
        parents_per_study=N_PARENTS,
        prompts_per_model=prompts_per_model,
        total_rows_two_models=2 * prompts_per_model,
        batch_size=1,
        arm_sha256={k: case_digest(v) for k, v in arms.items()},
    )
    if not args.check:
        run(paths, args.out, arms, strata, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

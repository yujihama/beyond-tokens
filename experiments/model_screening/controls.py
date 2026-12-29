"""Development-only receiver controls. Reuse PR #2's scoring, never its selection decision."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

from experiments.common.gpu_lock import gpu_lock
from experiments.common.power import paired_bootstrap_ci
from experiments.study6 import data_h6_l6 as d6
from . import diagnostics as diag
from .__main__ import check_capacity
from .cases import CONDITIONS, N_PARENTS, _bridge_cases, case_digest
from .paired import _index, analyze_pair, averaged_score

SEEDS = {"H5": 310505, "H6": 310606}
CONTEXTS = ("00", "01", "10", "11")  # district-to-bridge table, first message
H5_INPUTS = (*CONDITIONS, "arabic")
H5 = tuple(f"h5_{kind}_{order}" for kind in H5_INPUTS for order in ("01", "10"))
H6 = ("h6_none", "h6_full") + tuple(
    f"h6_{ctx}_{fact}" for ctx in CONTEXTS for fact in ("true", "other")
)
MAPPINGS = ("original", "swapped")


def _bridge_inputs():
    for c in _bridge_cases(SEEDS["H5"]):
        yield c
        if c.condition == "explicit":
            # Keep all three areas, the question and both options.
            numeric = c.prompt.replace("零本", "0本").replace("一本", "1本").replace("二本", "2本")
            yield replace(c, condition="arabic", prompt=numeric)


def _bridges():
    for c in _bridge_inputs():
        header, choices = c.prompt.split("選択肢:\n")
        zero, one, end = choices.splitlines()
        labels = [zero.removeprefix("0: "), one.removeprefix("1: ")]
        yes = diag._h5_yes_button(labels)
        for flip, mapping in enumerate(MAPPINGS):
            for order in ("01", "10"):
                lines = [f"{n}: {labels[int(n) ^ flip]}" for n in order]
                prompt = header + "選択肢:\n" + "\n".join([*lines, end])
                name = f"h5_{c.condition}_{order}_{mapping}"
                yield c.stratum, diag.DiagCase(name, c.study, c.parent, c.question, prompt,
                                               c.correct ^ flip, yes ^ flip, c.correct == yes)


@dataclass(frozen=True)
class PartCase(diag.DiagCase):
    other_changes_truth: bool


def _other_part(part):
    # The replacement is fixed before seeing any question. Preserve the digit count.
    return {9: 0, 15: 10}.get(part, part + 1)


def _parts():
    data = d6.generate_all_splits(split_sizes={"dev": N_PARENTS},
                                  seeds=dict(d6.DEFAULT_SEEDS, dev=SEEDS["H6"]))["dev"]
    parents = {p.parent_id: p for p in data.parents}
    for q in data.questions:
        if q.kind not in ("subset", "complement"):
            continue
        p = parents[q.parent_id]
        key = data.answer_keys[p.parent_id]
        truth = bool(key.question_answers[q.question_id])
        alternate = _other_part(key.target_part)
        changes = (alternate in q.subset) != truth
        table = d6.format_b_private(p.agent_b_input())
        first = "初回の説明:\n" + d6.build_oracle_message_text(1, p.s)
        full = "届いた説明:\n" + d6.build_structured_japanese_full_a(p.agent_a_input())
        prefixes = {"h6_none": [table], "h6_full": [table, full]}
        for ctx in CONTEXTS:
            before = [s for s, bit in zip((table, first), ctx) if bit == "1"]
            for fact, part in (("true", key.target_part), ("other", alternate)):
                last = "最終の説明:\n" + d6.build_oracle_message_text(3, part)
                prefixes[f"h6_{ctx}_{fact}"] = [*before, last]
        for mapping, question in zip(MAPPINGS, (q, d6.flip_question_buttons(q))):
            yes = diag._h6_yes_button(question)
            for stem, prefix in prefixes.items():
                prompt = "\n\n".join([*prefix, d6.format_b_question_block(question)])
                yield p.stratum, PartCase(f"{stem}_{mapping}", "H6", p.parent_id, q.question_id,
                                          prompt, yes if truth else 1 - yes, yes, truth, changes)


def build_controls():
    arms = {f"{stem}_{mapping}": [] for stem in H5 + H6 for mapping in MAPPINGS}
    strata = {"H5": {}, "H6": {}}
    for gen in (_bridges, _parts):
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
            raise ValueError(f"Invalid control arm: {name}")
    return arms, strata


def _margin_score(records) -> float:
    def margin(r):
        yes = r["yes_button"]
        return r["logits"][yes] - r["logits"][1 - yes]

    if len({r["true_is_yes"] for r in records}) != 1:
        raise ValueError("Expected identical ground truth across paired records")
    combined = mean(margin(r) for r in records)
    if not math.isfinite(combined):
        raise ValueError("Non-finite averaged margin")
    return 0.5 if combined == 0 else float((combined > 0) == records[0]["true_is_yes"])


def _rows_sha256(rows: list[dict]) -> str:
    payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _reject_non_finite_json(token: str):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _load_strict_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite_json)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _validate_extra_row_fields(row: dict) -> None:
    if "full_vocab_valid_mass" in row:
        mass = row["full_vocab_valid_mass"]
        if type(mass) not in (int, float) or not math.isfinite(mass) or not (0.0 <= mass <= 1.0 + 1e-6):
            raise ValueError(f"Invalid full_vocab_valid_mass: {mass!r}")
    if "full_vocab_top1_id" in row:
        if type(row["full_vocab_top1_id"]) is not int or row["full_vocab_top1_id"] < 0:
            raise ValueError(f"Invalid full_vocab_top1_id: {row['full_vocab_top1_id']!r}")
    if "full_vocab_top1_is_valid" in row:
        if type(row["full_vocab_top1_is_valid"]) is not bool:
            raise ValueError(f"Invalid full_vocab_top1_is_valid: {row['full_vocab_top1_is_valid']!r}")
    if "full_vocab_btn_logits" in row:
        flogits = row["full_vocab_btn_logits"]
        if (not isinstance(flogits, list) or len(flogits) != 2
                or not all(type(x) in (int, float) and math.isfinite(x) for x in flogits)):
            raise ValueError(f"Invalid full_vocab_btn_logits: {flogits!r}")
        if "full_vocab_btn_pred" in row:
            fpred = row["full_vocab_btn_pred"]
            if type(fpred) is not int or fpred != int(flogits[1] > flogits[0]):
                raise ValueError(f"Inconsistent full_vocab_btn_pred: {fpred!r}")


def _read_verified_rows(summary_path: Path, meta: dict, arms: dict) -> tuple[dict[str, list[dict]], str, bool]:
    rows_name = meta.get("rows_jsonl")
    if (not isinstance(rows_name, str) or not rows_name
            or Path(rows_name).is_absolute() or Path(rows_name).name != rows_name
            or rows_name in (".", "..")):
        raise ValueError(f"Invalid rows_jsonl reference: {rows_name!r}")
    rows_path = summary_path.parent / rows_name
    raw_bytes = rows_path.read_bytes()
    lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
    if b"\r" in lf_bytes:
        raise ValueError("Stray carriage return in rows JSONL")
    has_crlf = raw_bytes != lf_bytes
    digest = hashlib.sha256(lf_bytes).hexdigest()
    expected_digest = meta.get("rows_sha256")
    if expected_digest is None or digest != expected_digest:
        raise ValueError(f"rows_sha256 mismatch: expected {expected_digest!r}, got {digest!r}")
    models = list(meta["models"])
    if set(models) != {"baseline", "4b"}:
        raise ValueError(f"Unexpected models in summary: {models!r}")
    expected_total = len(models) * sum(map(len, arms.values()))
    if meta.get("prompts_per_model") != sum(map(len, arms.values())):
        raise ValueError("prompts_per_model mismatch")
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    total_rows = 0
    for line in lf_bytes.splitlines():
        row = json.loads(line, parse_constant=_reject_non_finite_json)
        if not isinstance(row, dict):
            raise ValueError("Expected JSON object row")
        if row.get("model") not in meta["models"] or row.get("arm") not in arms:
            raise ValueError(f"Unexpected model or arm in row: {row.get('model')!r}/{row.get('arm')!r}")
        if type(row.get("tokens")) is not int or row["tokens"] <= 0:
            raise ValueError("Missing or invalid token count")
        _validate_extra_row_fields(row)
        grouped[row["model"], row["arm"]].append(row)
        total_rows += 1
    if total_rows != expected_total:
        raise ValueError(f"Unexpected total row count: expected {expected_total}, got {total_rows}")
    if set(grouped) != {(m, arm) for m in models for arm in arms}:
        raise ValueError("Unexpected model/arm coverage in rows JSONL")
    by_model: dict[str, list[dict]] = {m: [] for m in models}
    for (model, arm), arm_rows in grouped.items():
        indexed = _index(arm_rows)
        if len(indexed) != len(arms[arm]):
            raise ValueError(f"Unexpected row count for {model}/{arm}")
        for c in arms[arm]:
            r = indexed.get((c.parent, c.question))
            if r is None or (r["study"], r["yes_button"], r["correct_button"], r["true_is_yes"]) != (
                    c.study, c.yes_button, c.correct, c.true_is_yes):
                raise ValueError(f"Question mismatch: {model}/{arm}/{c.question}")
        by_model[model].extend(arm_rows)
    return by_model, digest, has_crlf


def summarize(rows, arms, strata):
    """Match scores to all generated cases and compute within-parent contrasts."""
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

    pairs, scores, per_question = {}, {}, {}
    for stem in H5 + H6:
        left, right = (groups[f"{stem}_{m}"] for m in MAPPINGS)
        study = stem[:2].upper()
        if any(r["tokens"] != right[k]["tokens"] for k, r in left.items()):
            raise ValueError("Changing the mapping changed input length")
        pairs[stem] = analyze_pair(left.values(), right.values(), strata[study])
        by_parent = defaultdict(list)
        per_question[stem] = {k: averaged_score(r, right[k]) for k, r in left.items()}
        for key, score in per_question[stem].items():
            by_parent[key[0]].append(score)
        scores[stem] = {pid: mean(vals) for pid, vals in by_parent.items()}

    def contrast(study, differences):
        parents = sorted(strata[study])
        values = {name: [scores[a][p] - scores[b][p] for p in parents]
                  for name, (a, b) in differences.items()}
        return paired_bootstrap_ci(values, [strata[study][p] for p in parents])

    h5 = {
        "arabic_minus_kanji": ("h5_arabic_01", "h5_explicit_01"),
        "arabic_minus_kanji_10": ("h5_arabic_10", "h5_explicit_10"),
    }
    sensitivity = {}
    for kind in H5_INPUTS:
        base, rev = f"h5_{kind}_01", f"h5_{kind}_10"
        for m in MAPPINGS:
            backwards = groups[f"{rev}_{m}"]
            if any(r["tokens"] != backwards[k]["tokens"] for k, r in groups[f"{base}_{m}"].items()):
                raise ValueError("Changing the order changed input length")
        h5[kind + "_order_10_minus_01"] = rev, base
        if kind != "none":
            h5[kind + "_minus_none"] = base, "h5_none_01"
            h5[kind + "_10_minus_none_10"] = rev, "h5_none_10"
        # Each edge changes just one factor: the displayed line or the output symbol.
        def answer(stem, mapping, key):
            r = groups[f"{stem}_{mapping}"][key]
            return r["predicted"] == r["yes_button"]

        keys = groups[base + "_original"].keys()
        symbol_pairs = ((base + "_original", rev + "_swapped"),
                        (rev + "_original", base + "_swapped"))
        line_pairs = ((base + "_original", rev + "_original"),
                      (base + "_swapped", rev + "_swapped"))
        four_arms = (base + "_original", base + "_swapped",
                     rev + "_original", rev + "_swapped")
        sensitivity[kind] = {
            "line_only_flip_rate": mean(answer(base, m, k) != answer(rev, m, k)
                                        for k in keys for m in MAPPINGS),
            "symbol_only_flip_rate": mean(answer(base, m, k) != answer(rev, other, k)
                                          for k in keys for m, other in zip(MAPPINGS, reversed(MAPPINGS))),
            "symbol_only_paired_accuracy": mean(
                averaged_score(groups[a][k], groups[b][k]) for k in keys for a, b in symbol_pairs
            ),
            "line_only_paired_accuracy": mean(
                _margin_score((groups[a][k], groups[b][k])) for k in keys for a, b in line_pairs
            ),
            "four_way_margin_accuracy": mean(
                _margin_score(tuple(groups[a][k] for a in four_arms)) for k in keys
            ),
        }

    h6 = {"full_minus_none": ("h6_full", "h6_none"),
          "explicit_minus_none": ("h6_11_true", "h6_none")}
    for bit in ("0", "1"):
        h6["table_added_first_" + bit] = f"h6_1{bit}_true", f"h6_0{bit}_true"
        h6["first_added_table_" + bit] = f"h6_{bit}1_true", f"h6_{bit}0_true"
    subgroups = {}
    for changes in (True, False):
        ids = {c.parent for c in arms["h6_11_true_original"] if c.other_changes_truth == changes}
        sorted_ids = sorted(ids)
        sub_diffs = {
            ctx: [scores[f"h6_{ctx}_true"][p] - scores[f"h6_{ctx}_other"][p] for p in sorted_ids]
            for ctx in CONTEXTS
        }
        sub_strata = [strata["H6"][p] for p in sorted_ids]
        singleton_strata = sorted(k for k, v in Counter(sub_strata).items() if v < 2)
        if singleton_strata:
            ci_strata = ["all"] * len(sorted_ids)
            ci_method = "unstratified_paired_bootstrap_singleton_fallback"
        else:
            ci_strata = sub_strata
            ci_method = "stratified_paired_bootstrap"
        ci_result = paired_bootstrap_ci(sub_diffs, ci_strata)
        ci_result["ci_method"] = ci_method
        ci_result["singleton_strata"] = singleton_strata
        decision_change_rate = {}
        true_higher_rate = {}
        other_higher_rate = {}
        unchanged_rate = {}
        for ctx in CONTEXTS:
            q_pairs = [
                (score, per_question[f"h6_{ctx}_other"][k])
                for k, score in per_question[f"h6_{ctx}_true"].items()
                if k[0] in ids
            ]
            # With the ground truth fixed, changes in score are also changes
            # in semantic decisions. Count a tie as a separate decision.
            decision_change_rate[ctx] = mean(t != o for t, o in q_pairs)
            true_higher_rate[ctx] = mean(t > o for t, o in q_pairs)
            other_higher_rate[ctx] = mean(t < o for t, o in q_pairs)
            unchanged_rate[ctx] = mean(t == o for t, o in q_pairs)
        subgroups["membership_changed" if changes else "membership_unchanged"] = {
            "parents": len(ids),
            "decision_change_rate": decision_change_rate,
            "true_higher_rate": true_higher_rate,
            "other_higher_rate": other_higher_rate,
            "unchanged_rate": unchanged_rate,
            "true_minus_other": {
                ctx: mean(sub_diffs[ctx]) for ctx in CONTEXTS
            },
            "true_minus_other_ci": ci_result,
        }
    for ctx in CONTEXTS:
        good, other = f"h6_{ctx}_true", f"h6_{ctx}_other"
        for m in MAPPINGS:
            wrong = groups[f"{other}_{m}"]
            for key, r in groups[f"{good}_{m}"].items():
                if r["tokens"] != wrong[key]["tokens"]:
                    raise ValueError("Part substitution changed the model input length")
        h6["true_minus_other_" + ctx] = good, other
    return dict(pairs=pairs, h5_sensitivity=sensitivity, h6_subgroups=subgroups,
                h5_contrasts=contrast("H5", h5), h6_contrasts=contrast("H6", h6))


def verify_saved_controls(summary_path: Path) -> dict:
    meta = _load_strict_json(summary_path)
    if meta.get("protocol") != "receiver_controls_v1" or meta.get("gate_verdict_allowed") is not False:
        raise ValueError("Expected development-only receiver_controls_v1 summary")
    if meta.get("seeds") != SEEDS or meta.get("parents_per_study") != N_PARENTS or meta.get("batch_size") != 1:
        raise ValueError("Summary protocol metadata mismatch")
    arms, strata = build_controls()
    expected_digests = {k: case_digest(v) for k, v in arms.items()}
    if meta.get("arm_sha256") != expected_digests:
        raise ValueError("arm_sha256 mismatch")
    by_model, rows_digest, has_crlf = _read_verified_rows(summary_path, meta, arms)
    for model, model_rows in by_model.items():
        recomputed = json.loads(json.dumps(summarize(model_rows, arms, strata), allow_nan=False))
        saved = meta["models"][model].get("controls")
        if saved != recomputed:
            raise ValueError(f"Saved controls summary mismatch for model {model!r}")
    return {
        "verified": True,
        "protocol": "receiver_controls_v1",
        "gate_verdict_allowed": False,
        "rows_sha256": rows_digest,
        "has_crlf": has_crlf,
        "rows": sum(len(v) for v in by_model.values()),
        "models": list(by_model),
    }


def run(paths, out: Path, arms, strata, manifest):
    rows_path = diag._default_rows_out(out)
    if out.resolve() == rows_path.resolve():
        raise ValueError("Output JSON and rows JSONL paths must differ.")
    for dest in (out, rows_path):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
    import numpy
    import safetensors
    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(manifest, rows_jsonl=rows_path.name, python=sys.version, torch=torch.__version__,
                  transformers=transformers.__version__, safetensors=safetensors.__version__,
                  numpy=numpy.__version__, device=torch.cuda.get_device_name(0), models={})
    rows = []
    with gpu_lock(label="receiver_controls"):
        check_capacity(paths, torch.cuda.get_device_properties(0).total_memory)
        for name, root in paths.items():
            try:
                info, model_rows = diag._diagnose_single_model(name, root, {}, arms, manifest["batch_size"])
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            info["controls"] = summarize(model_rows, arms, strata)
            report["models"][name] = info
            rows.extend(model_rows)
    report["rows_sha256"] = _rows_sha256(rows)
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
        print(json.dumps(verify_saved_controls(args.verify), indent=2))
        return
    if not args.check and not (args.out and all(paths.values())):
        parser.error("Specify --check, --verify, or provide --baseline, --qwen4b and --out")
    arms, strata = build_controls()
    report = dict(protocol="receiver_controls_v1", gate_verdict_allowed=False, seeds=SEEDS,
                  parents_per_study=N_PARENTS, prompts_per_model=sum(map(len, arms.values())),
                  batch_size=1, arm_sha256={k: case_digest(v) for k, v in arms.items()})
    if not args.check:
        run(paths, args.out, arms, strata, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

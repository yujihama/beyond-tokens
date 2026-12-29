"""Development-only receiver controls. Reuse PR #2's scoring, never its selection decision."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import gc
import json
from pathlib import Path
from statistics import mean
import sys

from experiments.common.gpu_lock import gpu_lock
from experiments.common.power import paired_bootstrap_ci
from experiments.study6 import data_h6_l6 as d6
from . import diagnostics as diag
from .__main__ import check_capacity
from .cases import CONDITIONS, N_PARENTS, _bridge_cases, case_digest
from .paired import analyze_pair, averaged_score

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
                or sum(c.yes_button for c in items) != N_PARENTS):
            raise ValueError(f"Invalid control arm: {name}")
    return arms, strata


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
            if not r or (r["study"], r["yes_button"], r["correct_button"]) != (
                    c.study, c.yes_button, c.correct):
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

    h5 = {"arabic_minus_kanji": ("h5_arabic_01", "h5_explicit_01")}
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
        # Each edge changes just one factor: the displayed line or the output symbol.
        def answer(stem, mapping, key):
            r = groups[f"{stem}_{mapping}"][key]
            return r["predicted"] == r["yes_button"]

        keys = groups[base + "_original"].keys()
        sensitivity[kind] = {
            "line_only_flip_rate": mean(answer(base, m, k) != answer(rev, m, k)
                                        for k in keys for m in MAPPINGS),
            "symbol_only_flip_rate": mean(answer(base, m, k) != answer(rev, other, k)
                                          for k in keys for m, other in zip(MAPPINGS, reversed(MAPPINGS))),
        }

    h6 = {"full_minus_none": ("h6_full", "h6_none"),
          "explicit_minus_none": ("h6_11_true", "h6_none")}
    for bit in ("0", "1"):
        h6["table_added_first_" + bit] = f"h6_1{bit}_true", f"h6_0{bit}_true"
        h6["first_added_table_" + bit] = f"h6_{bit}1_true", f"h6_{bit}0_true"
    subgroups = {}
    for changes in (True, False):
        ids = {c.parent for c in arms["h6_11_true_original"] if c.other_changes_truth == changes}
        subgroups["membership_changed" if changes else "membership_unchanged"] = {
            "parents": len(ids),
            # With the ground truth fixed, changes in score are also changes
            # in semantic decisions. Count a tie as a separate decision.
            "decision_change_rate": {
                ctx: mean(score != per_question[f"h6_{ctx}_other"][k]
                          for k, score in per_question[f"h6_{ctx}_true"].items() if k[0] in ids)
                for ctx in CONTEXTS
            },
            "true_minus_other": {
                ctx: mean(scores[f"h6_{ctx}_true"][p] - scores[f"h6_{ctx}_other"][p] for p in ids)
                for ctx in CONTEXTS
            },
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


def run(paths, out: Path, arms, strata, manifest):
    import numpy
    import safetensors
    import torch
    import transformers

    rows_path = diag._default_rows_out(out)
    for dest in (out, rows_path):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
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
    diag._publish_diagnostics(report, rows, out, rows_path)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    for arg in ("--baseline", "--qwen4b", "--out"):
        parser.add_argument(arg, type=diag._non_empty_path)
    args = parser.parse_args(argv)
    paths = {"baseline": args.baseline, "4b": args.qwen4b}
    if args.check and (args.out or any(paths.values())):
        parser.error("--check accepts no model or output paths")
    if not args.check and not (args.out and all(paths.values())):
        parser.error("Specify --check or provide --baseline, --qwen4b and --out")
    arms, strata = build_controls()
    report = dict(protocol="receiver_controls_v1", gate_verdict_allowed=False, seeds=SEEDS,
                  parents_per_study=N_PARENTS, prompts_per_model=sum(map(len, arms.values())),
                  batch_size=1, arm_sha256={k: case_digest(v) for k, v in arms.items()})
    if not args.check:
        run(paths, args.out, arms, strata, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

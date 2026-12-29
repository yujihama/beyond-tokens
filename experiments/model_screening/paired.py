"""Replay PR #2's development logits with both button mappings. No gate decisions."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from experiments.common.power import DEFAULT_DRAWS, DEFAULT_SEED, paired_bootstrap_ci
from .cases import build_cases, case_digest
from .diagnostics import _build_calib_arms, build_diagnostic_arms

SOURCE = Path(__file__).resolve().parents[2] / "results" / "model_screening"
ROWS_SHA256 = "135c7a1321e8a0d5f4182f0e48ce0fb395768884077c6f2ab393b6aa3b3c27e9"
PAIRS = ("h5_full", "h5_explicit", "h6_full", "h6_explicit", "h6_explicit_isolated_membership")


def _index(rows):
    indexed = {}
    for r in rows:
        key = r["parent"], r["question"]
        if key in indexed:
            raise ValueError(f"Duplicate question: {key}")
        for field in ("predicted", "correct_button", "yes_button"):
            if type(r[field]) is not int or r[field] not in (0, 1):
                raise ValueError(f"Invalid {field}: {key}")
        truth = r["correct_button"] == r["yes_button"]
        if r["true_is_yes"] is not truth:
            raise ValueError(f"Inconsistent label: {key}")
        logits = r["logits"]
        if (not isinstance(logits, (list, tuple)) or len(logits) != 2
                or not all(type(x) in (int, float) and math.isfinite(x) for x in logits)):
            raise ValueError(f"Invalid button logits: {key}")
        if r["predicted"] != int(logits[1] > logits[0]):
            raise ValueError(f"Inconsistent prediction: {key}")
        indexed[key] = r
    return indexed


def averaged_score(left, right) -> float:
    """Score the mean yes-minus-no margin of one validated question in both orders."""
    def margin(r):
        yes = r["yes_button"]
        return r["logits"][yes] - r["logits"][1 - yes]

    combined = (margin(left) + margin(right)) / 2
    if not math.isfinite(combined):
        raise ValueError("Non-finite averaged margin")
    return 0.5 if combined == 0 else float((combined > 0) == left["true_is_yes"])


def analyze_pair(original, swapped, strata=None) -> dict:
    """Join by parent and question. Keep each parent's two questions together in the CI."""
    left, right = _index(original), _index(swapped)
    if not left or left.keys() != right.keys():
        raise ValueError("Unmatched questions")
    if len({(r["study"], r.get("model")) for side in (left, right) for r in side.values()}) != 1:
        raise ValueError("Mixed studies or models")
    counts = defaultdict(float)
    by_parent = defaultdict(list)
    for key, a in left.items():
        b = right[key]
        if a["true_is_yes"] != b["true_is_yes"] or a["yes_button"] == b["yes_button"]:
            raise ValueError(f"Expected opposite button mappings for the same truth: {key}")
        first = a["predicted"] == a["correct_button"]
        second = b["predicted"] == b["correct_button"]
        score = averaged_score(a, b)
        counts["original_accuracy"] += first
        counts["swapped_accuracy"] += second
        first_yes = a["predicted"] == a["yes_button"]
        second_yes = b["predicted"] == b["yes_button"]
        counts["semantic_agreement"] += first_yes == second_yes
        counts["both_correct"] += first and second
        counts["averaged_margin_accuracy"] += score
        counts["ties"] += score == 0.5
        by_parent[key[0]].append((a["true_is_yes"], score - (first + second) / 2))
    parents = sorted(by_parent)
    if any(sorted(truth for truth, _ in group) != [False, True] for group in by_parent.values()):
        raise ValueError("Expected one yes and one no per parent")
    deltas = [mean(d for _, d in by_parent[p]) for p in parents]
    labels = [strata[p] if strata is not None else "all" for p in parents]
    ci = paired_bootstrap_ci({"delta": deltas}, labels)
    ties = int(counts.pop("ties"))
    return dict(questions=len(left), parents=len(parents), ties=ties,
                delta_vs_mean=ci["differences"]["delta"],
                **{k: v / len(left) for k, v in counts.items()})


def replay(root: Path = SOURCE) -> dict:
    """Check the committed logits and regenerate every dev prompt and label before replay."""
    meta = json.loads((root / "diagnostics_v2.json").read_text(encoding="utf-8"))
    if meta["protocol"] != "receiver_dev_v2_diagnostics" or meta["gate_verdict_allowed"] is not False:
        raise ValueError("Expected development-only diagnostics")
    source = root / "diagnostics_v2_rows.jsonl"
    # Hash the LF bytes of the PR #2 Git blob, including on CRLF checkouts.
    raw = source.read_bytes().replace(b"\r\n", b"\n")
    if meta["rows_jsonl"] != source.name or hashlib.sha256(raw).hexdigest() != ROWS_SHA256:
        raise ValueError("Expected the PR #2 diagnostics rows")
    base = build_cases()
    arms, hashes = build_diagnostic_arms()
    if meta["cases_sha256"] != case_digest(base) or meta["arm_sha256"] != hashes:
        raise ValueError("Development prompt digest mismatch")
    arms.update(_build_calib_arms(base))
    groups = defaultdict(list)
    for line in raw.splitlines():
        r = json.loads(line)
        groups[r["model"], r["arm"]].append(r)
    if set(groups) != {(m, arm) for m in meta["models"] for arm in arms}:
        raise ValueError("Unexpected model or arm coverage")
    for (model, arm), rows in groups.items():
        indexed = _index(rows)
        if len(indexed) != len(arms[arm]):
            raise ValueError(f"Unexpected row count: {model}/{arm}")
        for c in arms[arm]:
            r = indexed.get((c.parent, c.question))
            if r is None or (r["study"], r["yes_button"], r["correct_button"], r["true_is_yes"]) != (
                    c.study, c.yes_button, c.correct, c.true_is_yes):
                raise ValueError(f"Question mismatch: {model}/{arm}/{c.question}")
    results = {}
    for model in meta["models"]:
        results[model] = {}
        for name in PAIRS:
            original = "orig_" + name if "orig_" + name in arms else name
            study = arms[original][0].study
            strata = {c.parent: c.stratum for c in base if c.study == study}
            results[model][name] = analyze_pair(
                groups[model, original], groups[model, name + "_swapped"], strata)
    return dict(gate_verdict_allowed=False, rows_sha256=ROWS_SHA256, rows=sum(map(len, groups.values())),
                draws=DEFAULT_DRAWS, seed=DEFAULT_SEED, models=results)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))

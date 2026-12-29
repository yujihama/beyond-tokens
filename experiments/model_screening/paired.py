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
CASES_SHA256 = "2d8ccccb1783b4572e5c89b3bae6aeadedc050d33a95363ac6fff3424d9ae8bb"
ARM_SHA256 = {
    "h5_explicit_arabic": "85dfe1c795d38b94ea028ba6ce9a556fc4ad5733c2fe3a18ada78ffd9019855a",
    "h5_explicit_isolated": "32c1d1897be76078e39c62732475479f4db166b84d4713ebfedda1cf229e605a",
    "h5_explicit_swapped": "56d0b054369dae134a4ecf551e18108aae9f3a74f87e030a8e63a4a6f84136fc",
    "h5_full_swapped": "72821c4bdf8b1776013118317e2525aab61d74ff319c1aa73315a0b441a9405d",
    "h5_route1_vs_route2_exclusive": "b42394091551c305917212ca23e80766459339b26a2bdb96d3a8473f525221c8",
    "h5_single_bridge_shared": "e600668410b03abaf78ad4ea9d7c32db6b16598aba1c77d3a4948bb07018620b",
    "h5_single_route_presence": "cf6f1e19958cdfa61e30d615e51cbe067ad9b30e38b054c3248ffff1f4b39287",
    "h6_explicit_clause_order_swapped": "7de1ccd2bf507d0a70a8fc0c48f7b9c96bc96d708bd12313d61e4b17f4a6a6f4",
    "h6_explicit_isolated_membership": "36e4497b01d763e132767328c52476a58bf3499918949783e8e3b783c539328e",
    "h6_explicit_isolated_membership_swapped": "45f75538992a0582215a34a3d3a2aecf46027dd2b730030bd7ad64571dbf9991",
    "h6_explicit_swapped": "abdd52cee7007fb7d908a387a8e78abefa45bfeb495343c6595ffa09f2b316e4",
    "h6_full_swapped": "f33f60ca4901e5923f8deab2c2e82df610c82e4ede4d9408738e437616ff5d01",
    "h6_mid_bridge_plus_f_membership": "9fea43d0c2d39c544bfe345cbae133d986814a53986f5b5ec10fe4b67575bd50",
    "h6_one_hop_a_lookup": "f4472e4be599c78c783dd058e5b10220b386c2fd01c6442a05d987e103ad685c",
    "h6_one_hop_b_lookup": "0bed929e5e4f629d583dd93e8729c32e94853865d2263f396c88b54e39818fb3",
}
MODELS = ("baseline", "4b")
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
    source = root / "diagnostics_v2_rows.jsonl"
    # Hash the LF bytes of the PR #2 Git blob, including on CRLF checkouts.
    raw = source.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != ROWS_SHA256:
        raise ValueError("Expected the PR #2 diagnostics rows")
    base = build_cases()
    if case_digest(base) != CASES_SHA256:
        raise ValueError("Development prompt digest mismatch")
    arms, hashes = build_diagnostic_arms()
    if hashes != ARM_SHA256:
        raise ValueError("Diagnostic arm digest mismatch")
    arms.update(_build_calib_arms(base))
    groups = defaultdict(list)
    for line in raw.splitlines():
        r = json.loads(line)
        groups[r["model"], r["arm"]].append(r)
    if set(groups) != {(m, arm) for m in MODELS for arm in arms}:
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
    for model in MODELS:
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

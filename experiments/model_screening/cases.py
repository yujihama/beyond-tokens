"""Build matched, development-only prompts and compare receivers by parent case."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from statistics import mean

from experiments.common.power import paired_bootstrap_ci
from experiments.study5 import data_h5_l5 as d5, l5_text
from experiments.study6 import data_h6_l6 as d6

SEEDS = {"H5": 2026122905, "H6": 2026122906}
N_PARENTS = 128
CONDITIONS = ("none", "full", "explicit")


@dataclass(frozen=True)
class Case:
    study: str
    parent: str
    stratum: str
    question: str
    condition: str
    prompt: str
    correct: int  # index into 0/1 (H5) or A/B (H6)


def _bridge_cases(seed=SEEDS["H5"]):
    config = dict(train_per_pattern=0, dev_basic_per_pattern=0, probe_train_pairs=0,
                  dev_pairs=N_PARENTS, eval_pairs=0)
    split = d5.generate_dataset(seed=seed, config=config)["splits"]["dev_pairs"]
    roads = {s["world_id"]: s["roads"] for s in split["sender_A"]}
    keys = {k["world_id"]: k for k in split["answer_key"]}
    for q in split["receiver_B"]:
        if q["question_type"] != "extra":
            continue
        key = keys[q["world_id"]]
        answer = next(a for a in key["answers"] if a["question_id"] == q["question_id"])
        world = roads[q["world_id"]]
        for cond, text in (
            ("none", None),
            ("full", l5_text.format_map_text(world)),
            ("explicit", l5_text.describe_rule_texts(world)["count"]),
        ):
            prompt = l5_text.build_receiver_question_prompt(text, q["area"], q["question"], q["buttons"])
            yield Case("H5", key["parent_id"], key["stratum"], q["question_id"],
                       cond, prompt, int(answer["button"]))


def _part_cases():
    data = d6.generate_all_splits(split_sizes={"dev": N_PARENTS},
                                  seeds=dict(d6.DEFAULT_SEEDS, dev=SEEDS["H6"]))["dev"]
    parents = {p.parent_id: p for p in data.parents}
    for q in data.questions:
        if q.kind not in ("subset", "complement"):
            continue
        p = parents[q.parent_id]
        key = data.answer_keys[p.parent_id]
        button = q.yes_button if key.question_answers[q.question_id] else q.no_button
        # B sees only A's two incoming messages in the explicit condition.
        for cond, kwargs in (
            ("none", {}),
            ("full", dict(one_way_text=d6.build_structured_japanese_full_a(p.agent_a_input()))),
            ("explicit", dict(received_m1_text=d6.build_oracle_message_text(1, p.s),
                              received_m3_text=d6.build_oracle_message_text(3, key.target_part))),
        ):
            prompt = d6.build_b_query_prompt(p.agent_b_input(), q, **kwargs)
            yield Case("H6", p.parent_id, p.stratum, q.question_id, cond, prompt, "AB".index(button))


def build_cases() -> list[Case]:
    cases = [*_bridge_cases(), *_part_cases()]
    for study in SEEDS:
        parents = defaultdict(lambda: defaultdict(dict))
        for c in cases:
            if c.study == study:
                by_question = parents[c.parent][c.condition]
                if c.question in by_question:
                    raise ValueError(f"Duplicate question: {c.question}")
                by_question[c.question] = c.correct
        if len(parents) != N_PARENTS:
            raise ValueError(f"Unexpected number of parents for {study}")
        for pid, arms in parents.items():
            if (set(arms) != set(CONDITIONS) or sorted(arms["none"].values()) != [0, 1]
                    or any(row != arms["none"] for row in arms.values())):
                raise ValueError(f"Unbalanced or unmatched questions: {pid}")
    return cases


def case_digest(cases: list[Case]) -> str:
    payload = json.dumps([asdict(c) for c in cases], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def compare(cases: list[Case], predictions: dict[str, list[int]]) -> dict:
    """Use the same cases in the same order. Keep both questions of a parent together."""
    if "baseline" not in predictions:
        raise ValueError("Missing baseline")
    for name, pred in predictions.items():
        if len(pred) != len(cases) or not all(type(x) is int and x in (0, 1) for x in pred):
            raise ValueError(f"Invalid predictions for {name}")
    report = {}
    for study in SEEDS:
        groups = defaultdict(lambda: defaultdict(list))
        strata = {}
        for i, c in enumerate(cases):
            if c.study == study:
                groups[c.parent][c.condition].append(i)
                strata[c.parent] = c.stratum

        def scores(name, arm):
            return [mean(predictions[name][i] == cases[i].correct for i in row[arm])
                    for row in groups.values()]

        baseline = scores("baseline", "full")
        results = {}
        for name in predictions:
            acc = {arm: scores(name, arm) for arm in CONDITIONS}
            diffs = {"full_minus_baseline": [a - b for a, b in zip(acc["full"], baseline)]}
            for arm in ("full", "explicit"):
                diffs[arm + "_minus_none"] = [a - b for a, b in zip(acc[arm], acc["none"])]
            stats = paired_bootstrap_ci(diffs, [strata[p] for p in groups])
            ci = stats["differences"]
            passes = all(
                mean(acc[arm]) >= 0.75 and ci[arm + "_minus_none"]["mean"] >= 0.10
                and ci[arm + "_minus_none"]["lower95"] > 0
                for arm in ("full", "explicit")
            )
            results[name] = {
                "accuracy": {arm: mean(vals) for arm, vals in acc.items()},
                "bootstrap": stats,
                "eligible": passes and ci["full_minus_baseline"]["lower95"] > 0,
            }
        eligible = [n for n in results if results[n]["eligible"]]
        pick = max(eligible, key=lambda n: (results[n]["accuracy"]["full"], n == "4b"), default=None)
        report[study] = {"models": results, "candidate_for_retest": pick}
    return report

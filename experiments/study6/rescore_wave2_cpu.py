"""CPU-only Wave 2 post-review updates:
1. Set tensor_match=null across all 512 saved rows of results/H6/messages.jsonl
   (because h6_qwen15b_v1 ran self-clone comparison rather than independent transfer checks).
2. Re-score saved results/L6/messages.jsonl with the updated fact_extractor_l6.py
   and emit L6_rescored.csv, paired_analysis_L6_rescored.json, and l6_rescored_summary.json
   while keeping original L6.csv / paired_analysis_L6.json / l6_summary.json untouched.
3. Report trials->messages message_id referential integrity for both H6 and L6.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

from experiments.common.logging_utils import (
    MESSAGE_KEYS,
    TRIAL_KEYS,
    validate_jsonl_file,
    write_json,
)
from experiments.study6 import data_h6_l6 as d6
from experiments.study6 import fact_extractor_l6 as fe
from experiments.study6 import protocol_harness as ph
from scripts import paired_analysis as pa

ROOT = Path(__file__).resolve().parents[2]
H6_DIR = ROOT / "results" / "H6"
L6_DIR = ROOT / "results" / "L6"
DATA_DIR = H6_DIR / "data"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def update_h6_messages_tensor_match_null() -> dict[str, Any]:
    path = H6_DIR / "messages.jsonl"
    rows = _read_jsonl(path)
    changed = 0
    for r in rows:
        if r.get("tensor_match") is not None:
            r["tensor_match"] = None
            changed += 1
    _write_jsonl(path, rows)
    count = validate_jsonl_file(path, MESSAGE_KEYS)
    null_count = sum(1 for r in _read_jsonl(path) if r.get("tensor_match") is None)
    return {
        "total_rows": count,
        "changed_to_null": changed,
        "null_count": null_count,
    }


def rescore_l6_messages() -> dict[str, Any]:
    eval_bundle = d6.load_bundle_from_dir(DATA_DIR, "eval_h6", d6.DEFAULT_SEEDS["eval_h6"])
    parent_map = {p.parent_id: p for p in eval_bundle.parents}

    msgs = _read_jsonl(L6_DIR / "messages.jsonl")
    by_cond_parent_turn: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for line_no, m in enumerate(msgs, start=1):
        if m["condition"] in ("short", "long"):
            m_with_ln = dict(m)
            m_with_ln["_line_no"] = line_no
            by_cond_parent_turn.setdefault((m["condition"], m["parent_id"]), {})[int(m["turn"])] = m_with_ln

    # Load original L6.csv so all non-rescored columns stay identical.
    with (L6_DIR / "L6.csv").open(encoding="utf-8-sig", newline="") as f:
        orig_rows = list(csv.DictReader(f))

    rescored_facts: dict[str, dict[str, float]] = {"short": {}, "long": {}}
    cond_stats: dict[str, Any] = {}
    changed_items: list[dict[str, Any]] = []
    flagged_lines: dict[str, Any] = {}

    for cond in ("short", "long"):
        n = 0
        orig_recall_sum = 0.0
        new_recall_sum = 0.0
        per_turn_orig = [0, 0, 0]
        per_turn_new = [0, 0, 0]
        disagreements_orig = 0
        disagreements_new = 0
        r1_unk_r2_int_orig = 0
        r1_unk_r2_int_new = 0
        initial_matches_new = 0
        conflict_count_new = [0, 0, 0]

        for row in orig_rows:
            pid = row["parent_id"]
            p = parent_map[pid]
            turns = by_cond_parent_turn[(cond, pid)]
            m1_txt = turns[1]["received_text"]
            m2_txt = turns[2]["received_text"]
            m3_txt = turns[3]["received_text"]
            orig_fr = turns[3]["fact_review"]
            orig_ok = list(orig_fr["correct_after_freeze"])
            orig_vals = list(orig_fr["final_values"])

            new_rev = fe.review_l6_exchange(m1_txt, m2_txt, m3_txt, p.s, p.f, p.g)
            n += 1
            orig_recall_sum += sum(int(x) for x in orig_ok) / 3.0
            new_recall_sum += new_rev.recall
            rescored_facts[cond][pid] = new_rev.recall

            disagreements_orig += int(orig_fr["disagreements"])
            disagreements_new += int(new_rev.disagreements)
            initial_matches_new += int(new_rev.initial_matches)
            for ti in range(3):
                per_turn_orig[ti] += int(orig_ok[ti])
                per_turn_new[ti] += int(new_rev.correct_after_freeze[ti])
                if orig_fr["reviewer_1_values"][ti] == fe.UNKNOWN and isinstance(orig_fr["reviewer_2_values"][ti], int):
                    r1_unk_r2_int_orig += 1
                if new_rev.reviewer_1_values[ti] == fe.UNKNOWN and isinstance(new_rev.reviewer_2_values[ti], int):
                    r1_unk_r2_int_new += 1
                if new_rev.final_values[ti] == fe.CONFLICT:
                    conflict_count_new[ti] += 1

            ln3 = turns[3]["_line_no"]
            if ln3 in (396, 492, 657):
                flagged_lines[str(ln3)] = {
                    "parent_id": pid,
                    "condition": cond,
                    "truth": [p.s, p.g[p.s], p.f[p.g[p.s]]],
                    "orig_final_values": orig_vals,
                    "orig_correct": orig_ok,
                    "new_r1": new_rev.reviewer_1_values,
                    "new_r2": new_rev.reviewer_2_values,
                    "new_final_values": new_rev.final_values,
                    "new_correct": new_rev.correct_after_freeze,
                    "m3_excerpt": m3_txt[:140],
                }
            if orig_vals != new_rev.final_values or orig_ok != new_rev.correct_after_freeze:
                changed_items.append(
                    {
                        "condition": cond,
                        "m3_line_no": ln3,
                        "parent_id": pid,
                        "truth": [p.s, p.g[p.s], p.f[p.g[p.s]]],
                        "orig_final_values": orig_vals,
                        "orig_correct": orig_ok,
                        "new_final_values": new_rev.final_values,
                        "new_correct": new_rev.correct_after_freeze,
                    }
                )

        cond_stats[cond] = {
            "n_parents": n,
            "orig_mean_fact_recall": round(orig_recall_sum / n, 6),
            "new_mean_fact_recall": round(new_recall_sum / n, 6),
            "orig_per_turn_recovery_rate": [round(x / n, 6) for x in per_turn_orig],
            "new_per_turn_recovery_rate": [round(x / n, 6) for x in per_turn_new],
            "orig_disagreements": disagreements_orig,
            "new_disagreements": disagreements_new,
            "new_initial_matches": initial_matches_new,
            "orig_r1_unknown_r2_int_adopted": r1_unk_r2_int_orig,
            "new_r1_unknown_r2_int_adopted": r1_unk_r2_int_new,
            "new_conflict_counts_by_turn": conflict_count_new,
        }

    # Write L6_rescored.csv (preserving original L6.csv untouched).
    rescored_csv = L6_DIR / "L6_rescored.csv"
    with rescored_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ph.L6_CSV_FIELDS)
        writer.writeheader()
        for row in orig_rows:
            out_row = dict(row)
            pid = row["parent_id"]
            out_row["short_facts"] = f"{rescored_facts['short'][pid]:.12f}"
            out_row["long_facts"] = f"{rescored_facts['long'][pid]:.12f}"
            writer.writerow(out_row)

    with rescored_csv.open(encoding="utf-8-sig", newline="") as f:
        pa_report = pa.analyse(f, "L6")
    write_json(L6_DIR / "paired_analysis_L6_rescored.json", pa_report)

    h6_int = ph.check_trial_message_integrity(
        _read_jsonl(H6_DIR / "trials.jsonl"), _read_jsonl(H6_DIR / "messages.jsonl")
    )
    l6_int = ph.check_trial_message_integrity(
        _read_jsonl(L6_DIR / "trials.jsonl"), msgs
    )

    summary = {
        "extractor_version": fe.EXTRACTOR_VERSION,
        "reviewer_kind": fe.REVIEWER_KIND,
        "adjudication_nature_note": (
            "第三自動抽出器は独立した第3モデル・人手裁定者ではなく、r1が不明でr2が整数の場合は"
            "r2の候補を選択する等の決定的規則である。"
        ),
        "conditions": cond_stats,
        "flagged_lines_396_492_657": flagged_lines,
        "changed_items_count": len(changed_items),
        "changed_items": changed_items,
        "paired_analysis_candidate": pa_report["candidate"],
        "paired_analysis_checks": pa_report["checks"],
        "referential_integrity": {
            "H6": h6_int,
            "L6": l6_int,
        },
    }
    write_json(L6_DIR / "l6_rescored_summary.json", summary)
    return summary


def main() -> int:
    h6_upd = update_h6_messages_tensor_match_null()
    l6_res = rescore_l6_messages()
    print(json.dumps({"h6_messages_update": h6_upd, "l6_rescore": {
        "conditions": l6_res["conditions"],
        "flagged_lines": {k: {"orig": v["orig_final_values"], "new": v["new_final_values"], "orig_ok": v["orig_correct"], "new_ok": v["new_correct"]} for k, v in l6_res["flagged_lines_396_492_657"].items()},
        "changed_items_count": l6_res["changed_items_count"],
        "paired_analysis_candidate": l6_res["paired_analysis_candidate"],
        "referential_integrity": l6_res["referential_integrity"],
    }}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

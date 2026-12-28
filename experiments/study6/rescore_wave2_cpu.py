"""CPU-only L6 v2 rescoring tool and separate explicit legacy H6 v1 migration helper.

Normal rescoring (`rescore` subcommand / default) NEVER touches results/H6/messages.jsonl
or existing results/L6/{L6.csv,L6_rescored.csv,paired_analysis_L6*.json,l6_*summary.json}.
It writes exclusively to results/L6/v2_rescored/.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
from typing import Any, Sequence
import uuid

from experiments.common.logging_utils import (
    MESSAGE_KEYS,
    validate_jsonl_file,
)
from experiments.study6 import data_h6_l6 as d6
from experiments.study6 import fact_extractor_l6 as fe
from experiments.study6 import protocol_harness as ph
from scripts import paired_analysis as pa

ROOT = Path(__file__).resolve().parents[2]
H6_DIR = ROOT / "results" / "H6"
L6_DIR = ROOT / "results" / "L6"
DATA_DIR = H6_DIR / "data"
PROTECTED_OUT_DIRS = (
    L6_DIR,
    L6_DIR / "v2_rescored",
    H6_DIR,
    ROOT / "results" / "H6_aligned",
    ROOT / "results" / "L6_aligned",
)


def _default_unique_rescore_out_dir(l6_dir: Path) -> Path:
    base = Path(l6_dir)
    for _ in range(16):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        candidate = base / f"rescore_v2_{stamp}_{uuid.uuid4().hex[:6]}"
        if not candidate.exists():
            return candidate
    raise RuntimeError("一意な再採点出力ディレクトリを生成できませんでした。")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def migrate_legacy_h6_v1_self_clone_messages(src_path: Path, dst_path: Path) -> dict[str, Any]:
    """Explicit one-off migration for legacy h6_qwen15b_v1 messages ONLY.

    Refuses in-place overwrite (src == dst), refuses any row whose run_id != 'h6_qwen15b_v1',
    and refuses any row whose tensor_match is False.
    """
    src_resolved = Path(src_path).resolve()
    dst_resolved = Path(dst_path).resolve()
    if src_resolved == dst_resolved:
        raise ValueError(f"src_path と dst_path は同一ファイルにできません: {src_resolved}")
    rows = _read_jsonl(src_resolved)
    migrated: list[dict[str, Any]] = []
    changed = 0
    for idx, r in enumerate(rows, start=1):
        if r.get("run_id") != "h6_qwen15b_v1":
            raise ValueError(
                f"行 {idx}: run_id={r.get('run_id')!r} は 'h6_qwen15b_v1' ではないため移行を拒否します。"
            )
        if r.get("tensor_match") is False:
            raise ValueError(
                f"行 {idx}: tensor_match=False の行が含まれているため移行を拒否します。"
            )
        copy = dict(r)
        if copy.get("tensor_match") is not None:
            copy["tensor_match"] = None
            changed += 1
        migrated.append(copy)
    _write_jsonl(dst_resolved, migrated)
    total = validate_jsonl_file(dst_resolved, MESSAGE_KEYS)
    return {
        "src_path": str(src_resolved),
        "dst_path": str(dst_resolved),
        "total_rows": total,
        "changed_to_null": changed,
        "null_count": sum(1 for r in migrated if r.get("tensor_match") is None),
    }


def rescore_l6_messages(
    *,
    l6_dir: Path = L6_DIR,
    data_dir: Path = DATA_DIR,
    out_dir: Path | None = None,
    extractor_version: str = fe.EXTRACTOR_VERSION_V2,
) -> dict[str, Any]:
    """Re-score saved L6 messages.jsonl without modifying H6 or any existing output directory."""
    if extractor_version == fe.EXTRACTOR_VERSION_V1:
        raise RuntimeError(
            "l6_auto_blind_v1 は再採点に使えません。既存主集計 results/L6/L6.csv を参照してください。"
        )
    if extractor_version != fe.EXTRACTOR_VERSION_V2:
        raise ValueError(f"未対応の extractor_version です: {extractor_version!r}")

    if out_dir is None:
        out_resolved = _default_unique_rescore_out_dir(l6_dir).resolve()
    else:
        out_resolved = Path(out_dir).resolve()
    protected_resolved = {p.resolve() for p in PROTECTED_OUT_DIRS} | {Path(l6_dir).resolve()}
    if out_resolved in protected_resolved:
        raise RuntimeError(f"保護対象ディレクトリ {out_resolved} への書出しは禁止されています。")
    if out_resolved.exists():
        raise RuntimeError(f"既存パス {out_resolved} への上書きは禁止されています。未使用の --out-dir を指定してください。")

    eval_bundle = d6.load_bundle_from_dir(data_dir, "eval_h6", d6.DEFAULT_SEEDS["eval_h6"])
    parent_map = {p.parent_id: p for p in eval_bundle.parents}

    msgs = _read_jsonl(l6_dir / "messages.jsonl")
    l6_trials = _read_jsonl(l6_dir / "trials.jsonl")
    h6_trials = _read_jsonl(H6_DIR / "trials.jsonl")
    h6_msgs = _read_jsonl(H6_DIR / "messages.jsonl")
    by_cond_parent_turn: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for line_no, m in enumerate(msgs, start=1):
        if m["condition"] in ("short", "long"):
            m_with_ln = dict(m)
            m_with_ln["_line_no"] = line_no
            by_cond_parent_turn.setdefault((m["condition"], m["parent_id"]), {})[int(m["turn"])] = m_with_ln

    with (l6_dir / "L6.csv").open(encoding="utf-8-sig", newline="") as f:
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

            new_rev = fe.review_l6_exchange(
                m1_txt, m2_txt, m3_txt, p.s, p.f, p.g, extractor_version=extractor_version
            )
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

    # Compute all 3 serialized outputs in memory BEFORE creating out_dir or writing any byte.
    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=ph.L6_CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in orig_rows:
        out_row = dict(row)
        pid = row["parent_id"]
        out_row["short_facts"] = f"{rescored_facts['short'][pid]:.12f}"
        out_row["long_facts"] = f"{rescored_facts['long'][pid]:.12f}"
        writer.writerow(out_row)
    csv_text = csv_buf.getvalue()
    pa_report = pa.analyse(io.StringIO(csv_text), "L6")

    h6_int = ph.check_trial_message_integrity(h6_trials, h6_msgs)
    l6_int = ph.check_trial_message_integrity(l6_trials, msgs)

    summary = {
        "extractor_version": extractor_version,
        "original_extractor_version": fe.EXTRACTOR_VERSION_V1,
        "reviewer_kind": fe.REVIEWER_KIND,
        "out_dir": str(out_resolved),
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
            "H6_legacy_v1": h6_int,
            "L6_legacy_v1": l6_int,
        },
    }
    pa_text = json.dumps(pa_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    # Stage all 3 files in a sibling temp dir, then atomically publish out_resolved.
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_resolved.parent / f".stage_{out_resolved.name}_{uuid.uuid4().hex[:6]}"
    try:
        stage_dir.mkdir(parents=False, exist_ok=False)
        (stage_dir / "L6_rescored_v2.csv").write_text(csv_text, encoding="utf-8", newline="")
        (stage_dir / "paired_analysis_L6_rescored_v2.json").write_text(pa_text, encoding="utf-8", newline="")
        (stage_dir / "l6_rescored_v2_summary.json").write_text(summary_text, encoding="utf-8", newline="")
        stage_dir.rename(out_resolved)
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="L6 v2 CPU再採点ツール（H6書換処理とは完全分離）")
    sub = parser.add_subparsers(dest="cmd")

    p_res = sub.add_parser("rescore", help="保存済み results/L6/messages.jsonl を未使用出力先へ再採点します。")
    p_res.add_argument("--l6-dir", type=Path, default=L6_DIR)
    p_res.add_argument("--out-dir", type=Path, default=None)
    p_res.add_argument("--extractor-version", default=fe.EXTRACTOR_VERSION_V2)

    p_mig = sub.add_parser(
        "migrate-legacy-h6-v1",
        help="明示指定時のみ旧 h6_qwen15b_v1 messages.jsonl を別ファイルへ移行します。",
    )
    p_mig.add_argument("--src", type=Path, required=True)
    p_mig.add_argument("--dst", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "migrate-legacy-h6-v1":
        res = migrate_legacy_h6_v1_self_clone_messages(args.src, args.dst)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    l6_dir = L6_DIR if args.cmd is None else args.l6_dir
    out_dir = None if args.cmd is None else args.out_dir
    ext_ver = fe.EXTRACTOR_VERSION_V2 if args.cmd is None else args.extractor_version
    l6_res = rescore_l6_messages(l6_dir=l6_dir, out_dir=out_dir, extractor_version=ext_ver)
    print(
        json.dumps(
            {
                "extractor_version": l6_res["extractor_version"],
                "out_dir": l6_res["out_dir"],
                "conditions": l6_res["conditions"],
                "flagged_lines": {
                    k: {"orig": v["orig_final_values"], "new": v["new_final_values"]}
                    for k, v in l6_res["flagged_lines_396_492_657"].items()
                },
                "changed_items_count": l6_res["changed_items_count"],
                "paired_analysis_candidate": l6_res["paired_analysis_candidate"],
                "referential_integrity_passed": {
                    k: v["passed"] for k, v in l6_res["referential_integrity"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

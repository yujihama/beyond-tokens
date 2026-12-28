"""CPU-only rescoring of saved results/L5/messages.jsonl into a fresh, non-existing directory.

Preserves preregistered outputs (L5.csv, paired_analysis_L5.json, l5_summary.json),
Wave 2 rescoring outputs (L5_rescored.csv, paired_analysis_L5_rescored.json,
l5_rescored_summary.json), and results/L5/v3_contradiction_first/ untouched as audit trail.

Default: --extractor-version l5_auto_blind_v3 --out-dir None (auto-creates
results/L5/rescore_v3_<UTC>_<hex6>). Existing directories are rejected before reading inputs.
Never accesses the unused 392 pairs in results/H5/data/eval_pairs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import write_json
from experiments.study5 import l5_pipeline as l5p

H5_DIR = ROOT / "results" / "H5"
L5_DIR = ROOT / "results" / "L5"
PROTECTED_OUT_DIRS: tuple[Path, ...] = (
    L5_DIR,
    L5_DIR / "v3_contradiction_first",
)
DATA_EVAL_SENDERS = H5_DIR / "data" / "eval_pairs" / "sender_A.jsonl"


def generate_unique_rescore_out_dir(
    extractor_version: str,
    base_dir: Path | None = None,
) -> Path:
    """Return a non-existing unique output directory for CPU rescoring."""
    suffix = "v3" if extractor_version == l5p.L5_EXTRACTOR_V3 else "v2"
    root_dir = Path(base_dir) if base_dir is not None else L5_DIR
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    while True:
        candidate = root_dir / f"rescore_{suffix}_{stamp}_{secrets.token_hex(3)}"
        if not candidate.exists():
            return candidate


def _guard_rescore_args(extractor_version: str, out_dir: Path | None) -> None:
    if extractor_version == l5p.L5_EXTRACTOR_V1:
        raise RuntimeError(
            "l5_auto_blind_v1 は主集計記録版のため再採点に使用できません。"
        )
    if extractor_version not in (l5p.L5_EXTRACTOR_V2, l5p.L5_EXTRACTOR_V3):
        raise ValueError(f"未知の extractor_version です: {extractor_version!r}")
    if out_dir is None:
        return
    out_path = Path(out_dir)
    resolved = out_path.resolve()
    protected = {p.resolve() for p in PROTECTED_OUT_DIRS}
    if resolved in protected:
        raise RuntimeError(
            f"保護ディレクトリ {out_path} への出力は禁止されています。未使用のディレクトリを指定してください。"
        )
    if out_path.exists():
        raise RuntimeError(
            f"出力先 {out_path} は既に存在します。既存成果物の上書き防止のため拒否しました。"
        )


def rescore(
    extractor_version: str = l5p.L5_EXTRACTOR_V3,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    _guard_rescore_args(extractor_version, out_dir)
    target_dir = (Path(out_dir) if out_dir is not None else generate_unique_rescore_out_dir(extractor_version)).resolve()

    # Restrict strictly to the 120 already-evaluated parent pairs from L5.csv / H5.csv.
    orig_rows: dict[str, dict[str, Any]] = {}
    with (L5_DIR / "L5.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            orig_rows[row["parent_id"]] = row
    used_parents = set(orig_rows.keys())
    if len(used_parents) != 120:
        raise ValueError(f"Expected 120 evaluated parents in L5.csv, got {len(used_parents)}.")

    msgs = [
        json.loads(line)
        for line in (L5_DIR / "messages.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    used_wids = {m["child_id"] for m in msgs if m["parent_id"] in used_parents}
    gold_by_wid: dict[str, list[dict[str, Any]]] = {}
    with DATA_EVAL_SENDERS.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["world_id"] in used_wids:
                gold_by_wid[row["world_id"]] = row["roads"]
    if len(gold_by_wid) != len(used_wids):
        raise ValueError("Missing gold roads for some evaluated world_ids.")

    pair_members: dict[str, set[str]] = defaultdict(set)
    cond_stats: dict[str, dict[str, Any]] = {}
    recall_by_cond_wid: dict[str, dict[str, float]] = defaultdict(dict)
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in msgs:
        if m["parent_id"] not in used_parents:
            continue
        by_cond[m["condition"]].append(m)
        pair_members[m["parent_id"]].add(m["child_id"])

    target_conds = (
        "free_32", "free_128", "free_512", "free_2048",
        "specified_32", "specified_512",
        "rule_full", "rule_presence", "rule_count",
    )
    for cname in target_conds:
        items = by_cond[cname]
        init_match_sum = 0
        disagree_sum = 0
        v3_adj_sum = 0
        districts_ok = 0
        districts_total = 0
        contradiction_districts = 0
        maps_all3_ok = 0
        route_rec = 0
        route_tot = 0
        route_add = 0
        recalls = []
        free2048_hits = []
        for m in items:
            wid = m["child_id"]
            fr = l5p.review_received_text_blind(
                m["received_text"],
                gold_roads=gold_by_wid[wid],
                extractor_version=extractor_version,
            )
            init_match_sum += int(fr["initial_matches"])
            disagree_sum += 3 - int(fr["initial_matches"])
            if fr["adjudicated_values"]:
                v3_adj_sum += len(fr["adjudicated_values"])
            contradiction_districts += sum(1 for v in fr["final_values"].values() if v == "矛盾")
            c_ok = int(fr["correct_after_freeze"])
            districts_ok += c_ok
            districts_total += int(fr["n_facts"])
            if c_ok == 3:
                maps_all3_ok += 1
            rec = c_ok / float(fr["n_facts"])
            recalls.append(rec)
            recall_by_cond_wid[cname][wid] = rec
            route_rec += int(fr["route_tuples_recovered"])
            route_tot += int(fr["route_tuples_total"])
            route_add += int(fr["route_tuples_added"])
            if cname == "free_2048" and c_ok > 0:
                free2048_hits.append({
                    "world_id": wid,
                    "correct_districts": c_ok,
                    "final_values": fr["final_values"],
                    "route_tuples_recovered": fr["route_tuples_recovered"],
                    "route_tuples_total": fr["route_tuples_total"],
                    "route_tuples_added": fr["route_tuples_added"],
                })
        cond_stats[cname] = {
            "n_maps": len(items),
            "mean_fact_recall": round(float(np.mean(recalls)), 6),
            "districts_correct": districts_ok,
            "districts_total": districts_total,
            "contradiction_districts": contradiction_districts,
            "maps_all3_correct": maps_all3_ok,
            "extractor_initial_agreement_rate": round(init_match_sum / districts_total, 6),
            "extractor_disagreements": disagree_sum,
            "adjudicated_by_v3_non_unknown": v3_adj_sum,
            "route_tuples_recovered_total": route_rec,
            "route_tuples_expected_total": route_tot,
            "route_tuples_added_total": route_add,
        }
        if cname == "free_2048":
            cond_stats[cname]["maps_with_recovered_districts"] = free2048_hits

    rescored_rows = []
    for pid in sorted(used_parents):
        r = orig_rows[pid]
        wids = sorted(pair_members[pid])
        if len(wids) != 2:
            raise ValueError(f"Parent {pid} does not have 2 worlds: {wids}")
        short_facts = sum(recall_by_cond_wid["free_32"][w] for w in wids) / 2.0
        long_facts = sum(recall_by_cond_wid["free_2048"][w] for w in wids) / 2.0
        rescored_rows.append({
            "parent_id": pid,
            "stratum": r["stratum"],
            "latent": float(r["latent"]),
            "short": float(r["short"]),
            "long": float(r["long"]),
            "short_tokens": float(r["short_tokens"]),
            "long_tokens": float(r["long_tokens"]),
            "short_facts": short_facts,
            "long_facts": long_facts,
        })

    suffix = "v3" if extractor_version == l5p.L5_EXTRACTOR_V3 else "v2"
    target_parent = target_dir.resolve().parent
    target_parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".study5_rescore_{suffix}_", dir=str(target_parent)))
    try:
        csv_path = l5p.write_l5_paired_csv(rescored_rows, stage_dir / f"L5_rescored_{suffix}.csv")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "paired_analysis.py"), "L5", str(csv_path)],
            capture_output=True, text=True, encoding="utf-8", check=True,
        )
        paired_rescored = json.loads(proc.stdout)
        paired_out = stage_dir / f"paired_analysis_L5_rescored_{suffix}.json"
        write_json(paired_out, paired_rescored)

        summary = {
            "experiment": f"L5_rescored_{suffix}_cpu",
            "purpose": "Post-review exploratory/audit CPU rescore of saved results/L5/messages.jsonl with versioned blind extractor.",
            "extractor_version": extractor_version,
            "out_dir": str(target_dir),
            "preregistered_outputs_preserved": [
                "results/L5/L5.csv",
                "results/L5/paired_analysis_L5.json",
                "results/L5/l5_summary.json",
                "results/L5/L5_rescored.csv",
                "results/L5/paired_analysis_L5_rescored.json",
                "results/L5/l5_rescored_summary.json",
                "results/L5/v3_contradiction_first/L5_rescored_v3.csv",
                "results/L5/v3_contradiction_first/paired_analysis_L5_rescored_v3.json",
                "results/L5/v3_contradiction_first/l5_rescored_v3_summary.json",
            ],
            "reviewer_mode": "automated_extractors_not_human_revised",
            "eval_pairs_count": len(used_parents),
            "unused_eval_pairs_accessed": False,
            "conditions": cond_stats,
            "paired_analysis": paired_rescored,
        }
        write_json(stage_dir / f"l5_rescored_{suffix}_summary.json", summary)

        # Commit all three outputs atomically only after full computation succeeds.
        if target_dir.exists():
            raise RuntimeError(
                f"出力先 {target_dir} が実行中に作成されたため上書きを拒否しました。"
            )
        stage_dir.rename(target_dir)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU rescoring for saved L5 messages.jsonl")
    ap.add_argument("--extractor-version", default=l5p.L5_EXTRACTOR_V3)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    summary = rescore(extractor_version=args.extractor_version, out_dir=args.out_dir)
    print(json.dumps({
        "extractor_version": summary["extractor_version"],
        "out_dir": summary["out_dir"],
        "candidate": summary["paired_analysis"]["candidate"],
        "checks": summary["paired_analysis"]["checks"],
        "means": summary["paired_analysis"]["means"],
        "conditions": {
            k: {kk: vv for kk, vv in v.items() if kk != "maps_with_recovered_districts"}
            for k, v in summary["conditions"].items()
        },
        "free_2048_hits_count": len(summary["conditions"]["free_2048"]["maps_with_recovered_districts"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

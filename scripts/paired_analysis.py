"""Compute paired percentile intervals from one row per independent parent."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

DRAWS, SEED = 10_000, 20261227
H = ("main", "control1", "control2")
L = ("latent", "short", "long", "short_tokens", "long_tokens", "short_facts", "long_facts")
FIELDS = {"H5": H, "H6": H, "L5": L, "L6": L + ("one_latent", "one_long")}


def read_parents(stream, mode):
    reader = csv.DictReader(stream)
    required = ("parent_id", "stratum") + FIELDS[mode]
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("CSVのヘッダーがないか、列名が重複しています。")
    missing = set(required) - set(reader.fieldnames)
    if missing:
        raise ValueError(f"必要な列がありません。{sorted(missing)}")
    records, seen = [], set()
    for row in reader:
        if None in row or any(not (row[k] or "").strip() for k in required):
            raise ValueError(f"{reader.line_num}行目の列数または空欄を確認してください。")
        parent, group = (row[k].strip() for k in required[:2])
        if parent in seen:
            raise ValueError(f"{reader.line_num}行目の親IDが重複しています。")
        seen.add(parent)
        scores = []
        for field in required[2:]:
            value = float(row[field])
            if (not np.isfinite(value) or value < 0 or
                    (not field.endswith("_tokens") and value > 1)):
                raise ValueError(f"{reader.line_num}行目の {field} が範囲外です。")
            scores.append(value)
        records.append((group, parent, scores))
    if len(records) < 2:
        raise ValueError("独立した親事例が2件以上必要です。")
    records.sort()
    names, counts = np.unique([x[0] for x in records], return_counts=True)
    if counts.min() < 2:
        raise ValueError("各層の親事例を2件以上用意してください。")
    values = np.asarray([r[2] for r in records], dtype=np.float64)
    return dict(zip(names.tolist(), counts.tolist())), dict(zip(FIELDS[mode], values.T))


def intervals(diffs, sizes):
    # A row is an entire paired vector. Resample rows within each stratum,
    # preserving the observed stratum weights and using all arms together.
    rng = np.random.default_rng(SEED)
    x = np.column_stack(list(diffs.values()))
    totals = np.zeros((DRAWS, x.shape[1]))
    start = 0
    for n in sizes.values():
        for first in range(0, DRAWS, 128):
            batch = totals[first:first + 128]
            ids = rng.integers(start, start + n, size=(len(batch), n))
            batch += x[ids].sum(axis=1)
        start += n
    lo, hi = np.percentile(totals / len(x), [2.5, 97.5], axis=0, method="linear")
    # Round at the decision boundary only. E.g. 0.70 - 0.65 must satisfy >= 0.05.
    return {name: {"mean": round(float(mean), 12), "lower95": round(float(a), 12),
                   "upper95": round(float(b), 12)}
            for name, mean, a, b in zip(diffs, x.mean(axis=0), lo, hi)}


def analyse(stream, mode):
    sizes, v = read_parents(stream, mode)
    means = {k: round(float(np.mean(a)), 12) for k, a in v.items()}
    if not all(np.isfinite(x) for x in means.values()):
        raise ValueError("平均値が有限の範囲を超えています。")
    if mode in ("H5", "H6"):
        scores = intervals({"main_minus_" + k: v["main"] - v[k] for k in H[1:]}, sizes)
        checks = {k: diff["mean"] >= 0.05 and diff["lower95"] > 0 for k, diff in scores.items()}
        label = "両対照への改善を支持"
    else:
        diffs = {"long_minus_short": v["long"] - v["short"],
                 "short_minus_latent": v["short"] - v["latent"],
                 "long_minus_latent": v["long"] - v["latent"]}
        if mode == "L6":
            diffs["interaction"] = ((v["latent"] - v["one_latent"])
                                    - (v["long"] - v["one_long"]))
        scores = intervals(diffs, sizes)
        checks = {
            "short_deficit": scores["short_minus_latent"]["upper95"] < -0.05,
            "long_improves": scores["long_minus_short"]["lower95"] > 0,
            "long_noninferior": scores["long_minus_latent"]["lower95"] > -0.05,
            "more_tokens": means["long_tokens"] > means["short_tokens"],
            "more_facts": means["long_facts"] > means["short_facts"],
        }
        label = "上限不足を支持"
    return {"mode": mode, "parents": sum(sizes.values()), "strata": sizes,
            "seed": SEED, "draws": DRAWS, "means": means, "differences": scores,
            "checks": checks, "candidate": label if all(checks.values()) else "保留",
            "manual_review_required": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="親事例ごとに対応付けた正答率の差を集計します。")
    parser.add_argument("mode", choices=FIELDS)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as f:
            report = analyse(f, args.mode)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)

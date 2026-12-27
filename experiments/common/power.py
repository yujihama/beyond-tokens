"""Stratified paired bootstrap CIs and dev-split statistical power estimation."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_DRAWS = 10_000
DEFAULT_SEED = 20261227


def _group_by_stratum(
    diffs: Mapping[str, Sequence[float]],
    strata: Sequence[str],
) -> tuple[np.ndarray, list[str], dict[str, int], list[tuple[int, int]]]:
    n = len(strata)
    if n < 2:
        raise ValueError("At least 2 independent parent items are required.")
    order = sorted(range(n), key=lambda i: strata[i])
    sorted_strata = [strata[i] for i in order]
    keys = list(diffs.keys())
    mat = np.column_stack([np.asarray(diffs[k], dtype=np.float64)[order] for k in keys])
    if not np.all(np.isfinite(mat)):
        raise ValueError("Non-finite values in differences.")
    sizes: dict[str, int] = {}
    slices: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_strata[end] == sorted_strata[start]:
            end += 1
        cnt = end - start
        if cnt < 2:
            raise ValueError(f"Stratum {sorted_strata[start]!r} has fewer than 2 items.")
        sizes[sorted_strata[start]] = cnt
        slices.append((start, end))
        start = end
    return mat, keys, sizes, slices


def paired_bootstrap_ci(
    diffs: Mapping[str, Sequence[float]],
    strata: Sequence[str],
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Match scripts/paired_analysis.py stratified percentile bootstrap exactly."""
    mat, keys, sizes, slices = _group_by_stratum(diffs, strata)
    rng = np.random.default_rng(seed)
    n_rows, n_cols = mat.shape
    totals = np.zeros((draws, n_cols), dtype=np.float64)
    for start, end in slices:
        cnt = end - start
        for first in range(0, draws, 128):
            batch = totals[first : first + 128]
            ids = rng.integers(start, end, size=(len(batch), cnt))
            batch += mat[ids].sum(axis=1)
    lo, hi = np.percentile(totals / n_rows, [2.5, 97.5], axis=0, method="linear")
    out = {}
    means = mat.mean(axis=0)
    for idx, key in enumerate(keys):
        out[key] = {
            "mean": round(float(means[idx]), 12),
            "lower95": round(float(lo[idx]), 12),
            "upper95": round(float(hi[idx]), 12),
        }
    return {
        "parents": n_rows,
        "strata": sizes,
        "seed": seed,
        "draws": draws,
        "differences": out,
    }


def estimate_power_g1(
    raw_scores: Sequence[float],
    none_scores: Sequence[float],
    shuffle_scores: Sequence[float],
    strata: Sequence[str],
    candidate_ns: Sequence[int] = (128, 256, 384, 512, 640, 768),
    target_power: float = 0.80,
    assumed_raw_shift: float = 0.0,
    sim_reps: int = 400,
    ci_draws: int = 1000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Estimate statistical power for G1 gate criteria from dev parent-level scores.

    Gate criterion (docs/plan.md):
      mean(raw) >= 0.75,
      mean(raw - none) >= 0.10 and lower95(raw - none) > 0,
      mean(raw - shuffle) >= 0.10 and lower95(raw - shuffle) > 0.
    """
    raw = np.clip(np.asarray(raw_scores, dtype=np.float64) + assumed_raw_shift, 0.0, 1.0)
    none = np.asarray(none_scores, dtype=np.float64)
    shuf = np.asarray(shuffle_scores, dtype=np.float64)
    n_dev = len(strata)
    if not (len(raw) == len(none) == len(shuf) == n_dev):
        raise ValueError("All score arrays and strata must have identical length.")

    unique_strata = sorted(set(strata))
    stratum_indices = {
        s: np.asarray([i for i, v in enumerate(strata) if v == s], dtype=np.int64)
        for s in unique_strata
    }
    raw_diff_none = raw - none
    raw_diff_shuf = raw - shuf
    rng = np.random.default_rng(seed)

    results = []
    recommended_n: int | None = None
    for total_n in candidate_ns:
        # Allocate proportionally to observed dev stratum weights (min 2 per stratum).
        n_strata = len(unique_strata)
        if total_n < 2 * n_strata:
            raise ValueError(
                f"total_n={total_n} is too small for {n_strata} strata (requires >= {2 * n_strata})."
            )
        weights = np.array([len(stratum_indices[s]) / n_dev for s in unique_strata], dtype=np.float64)
        raw_alloc = weights * total_n
        alloc_arr = np.maximum(2, np.floor(raw_alloc).astype(int))
        while int(alloc_arr.sum()) < total_n:
            frac = raw_alloc - alloc_arr
            alloc_arr[int(np.argmax(frac))] += 1
        while int(alloc_arr.sum()) > total_n:
            candidates = np.where(alloc_arr > 2)[0]
            frac = alloc_arr[candidates] - raw_alloc[candidates]
            alloc_arr[candidates[int(np.argmax(frac))]] -= 1
        alloc = {s: int(alloc_arr[idx]) for idx, s in enumerate(unique_strata)}
        passes = 0
        for _ in range(sim_reps):
            picked = np.concatenate(
                [
                    rng.choice(stratum_indices[s], size=alloc[s], replace=True)
                    for s in unique_strata
                ]
            )
            s_raw = raw[picked]
            s_dn = raw_diff_none[picked]
            s_ds = raw_diff_shuf[picked]
            mean_raw = float(s_raw.mean())
            mean_dn = float(s_dn.mean())
            mean_ds = float(s_ds.mean())
            if mean_raw < 0.75 or mean_dn < 0.10 or mean_ds < 0.10:
                continue
            # Vectorized stratified bootstrap lower95 check.
            sum_dn = np.zeros(ci_draws, dtype=np.float64)
            sum_ds = np.zeros(ci_draws, dtype=np.float64)
            offset = 0
            for s in unique_strata:
                k = alloc[s]
                idx_mat = rng.integers(offset, offset + k, size=(ci_draws, k))
                sum_dn += s_dn[idx_mat].sum(axis=1)
                sum_ds += s_ds[idx_mat].sum(axis=1)
                offset += k
            lo_dn = float(np.percentile(sum_dn / total_n, 2.5, method="linear"))
            lo_ds = float(np.percentile(sum_ds / total_n, 2.5, method="linear"))
            if lo_dn > 0.0 and lo_ds > 0.0:
                passes += 1
        power = passes / sim_reps
        results.append({"n_parents": int(total_n), "estimated_power": round(power, 4)})
        if recommended_n is None and power >= target_power:
            recommended_n = int(total_n)

    return {
        "dev_parents": int(n_dev),
        "dev_mean_raw": round(float(raw.mean()), 6),
        "dev_mean_none": round(float(none.mean()), 6),
        "dev_mean_shuffle": round(float(shuf.mean()), 6),
        "assumed_raw_shift": assumed_raw_shift,
        "target_power": target_power,
        "sim_reps": sim_reps,
        "ci_draws": ci_draws,
        "curve": results,
        "recommended_n": recommended_n,
    }

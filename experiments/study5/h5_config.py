"""CPU-side configuration, condition builders, integrity checks, and CSV aggregation for H5."""
from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.common import layer_indices_by_fraction

TRAILING_SLOT_COUNT = 16
# 1-based positions from the 16 trailing fixed slots -> 0-based indices [3, 7, 11, 15].
MAIN_POSITIONS_1BASED: tuple[int, int, int, int] = (4, 8, 12, 16)
MAIN_POSITIONS_0BASED: tuple[int, int, int, int] = tuple(p - 1 for p in MAIN_POSITIONS_1BASED)  # type: ignore[assignment]
LAYER_FRACTIONS: tuple[float, float, float, float] = (0.25, 0.50, 0.75, 1.00)
ALL_CONDITIONS: tuple[str, ...] = ("main", "control1", "control2", "aux_1x4", "aux_1x1")


def build_h5_slot_spec(
    num_layers: int,
    condition: str,
    single_layer: int | None = None,
) -> list[dict[str, int]]:
    """Return ordered list of 16 extraction specs: layer, position (1-based & 0-based), repeat.

    Sorted strictly in ascending order of (layer, position, repeat) per docs/plan.md.
    """
    four_layers = layer_indices_by_fraction(num_layers, LAYER_FRACTIONS)
    if condition == "main":
        spec = [
            {"layer": layer, "slot_0based": pos, "slot_1based": pos + 1, "repeat": 0}
            for layer in four_layers
            for pos in MAIN_POSITIONS_0BASED
        ]
    elif condition == "control2":
        # 4 layers x position 16 repeated 4 times each (16 vectors total).
        last_pos = TRAILING_SLOT_COUNT - 1
        spec = [
            {"layer": layer, "slot_0based": last_pos, "slot_1based": last_pos + 1, "repeat": rep}
            for layer in four_layers
            for rep in range(4)
        ]
    elif condition in ("control1", "aux_1x4", "aux_1x1"):
        if single_layer is None:
            raise ValueError(f"{condition} には dev_basic で選択した単一層番号が必要です。")
        if not (0 <= single_layer < num_layers):
            raise ValueError(f"single_layer={single_layer} が範囲外です (0..{num_layers - 1})。")
        if condition == "control1":
            spec = [
                {"layer": single_layer, "slot_0based": pos, "slot_1based": pos + 1, "repeat": 0}
                for pos in range(TRAILING_SLOT_COUNT)
            ]
        elif condition == "aux_1x4":
            spec = [
                {"layer": single_layer, "slot_0based": pos, "slot_1based": pos + 1, "repeat": rep}
                for pos in MAIN_POSITIONS_0BASED
                for rep in range(4)
            ]
        else:  # aux_1x1
            last_pos = TRAILING_SLOT_COUNT - 1
            spec = [
                {"layer": single_layer, "slot_0based": last_pos, "slot_1based": last_pos + 1, "repeat": rep}
                for rep in range(TRAILING_SLOT_COUNT)
            ]
    else:
        raise ValueError(f"未知の H5 条件です: {condition}")

    spec.sort(key=lambda item: (item["layer"], item["slot_0based"], item["repeat"]))
    if len(spec) != TRAILING_SLOT_COUNT:
        raise AssertionError(f"ベクトル数が {TRAILING_SLOT_COUNT} ではありません: {len(spec)}")
    return spec


def select_single_layer_from_dev_basic(
    layer_records: Sequence[Mapping[str, Any]],
    candidate_layers: Sequence[int] | None = None,
) -> int:
    """Pick single layer maximizing dev_basic 6-question accuracy; ties go to shallower layer.

    Strictly requires explicit split=='dev_basic' and question_type=='basic', forbids
    extra-question or bit-probe selection, and restricts to candidate_layers when given.
    """
    if not layer_records:
        raise ValueError("単一層選択用の dev_basic 記録が空です。")
    allowed = set(int(x) for x in candidate_layers) if candidate_layers is not None else None
    candidates: list[tuple[float, int, int]] = []
    seen_layers: set[int] = set()
    for rec in layer_records:
        if rec.get("split") != "dev_basic":
            raise ValueError(f"単一層選択に使用できる分割は dev_basic のみです: {rec.get('split')!r}")
        if rec.get("question_type") != "basic":
            raise ValueError(f"単一層選択に使用できる質問型は basic のみです: {rec.get('question_type')!r}")
        if rec.get("selection_source") in ("bit_probe", "probe", "extra", "eval"):
            raise ValueError(f"禁止された単一層選択ソースです: {rec.get('selection_source')!r}")
        if rec.get("includes_extra_questions"):
            raise ValueError("追加質問を含む指標は単一層選択に使用できません。")
        if "dev_basic_accuracy" not in rec or "layer" not in rec:
            raise ValueError("単一層選択記録に layer または dev_basic_accuracy が欠落しています。")
        layer = int(rec["layer"])
        if allowed is not None and layer not in allowed:
            raise ValueError(f"候補外層 layer={layer} が単一層選択に指定されています (許可={sorted(allowed)})。")
        if layer in seen_layers:
            raise ValueError(f"単一層選択記録で layer={layer} が重複しています。")
        seen_layers.add(layer)
        acc = float(rec["dev_basic_accuracy"])
        if not (0.0 <= acc <= 1.0):
            raise ValueError(f"dev_basic_accuracy={acc} が範囲外です。")
        candidates.append((-acc, layer, layer))
    candidates.sort()
    return candidates[0][2]


def assert_basic_questions_only(questions: Sequence[Mapping[str, Any]], context: str = "") -> None:
    """Guard against extra-question leakage into adapter training or single-layer selection."""
    for q in questions:
        qtype = q.get("question_type")
        if qtype != "basic":
            raise ValueError(f"非 basic 質問が {context or '学習・選択処理'} に混入しています: {qtype!r}")
        qtxt = str(q.get("question", ""))
        if "2本以上" in qtxt or "二本以上" in qtxt:
            raise ValueError(f"追加質問文が {context or '学習・選択処理'} に混入しています: {qtxt!r}")


def verify_tensor_transfer(
    sent: Any,
    received: Any,
    slot_spec: Sequence[Mapping[str, Any]] | None = None,
    expected_layers: Sequence[int] | None = None,
    expected_positions: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compare shape, dtype, coordinates, finiteness, and exact values of sent vs received tensors.

    Accepts PyTorch tensors or NumPy arrays without forcing torch import on CPU-only checks.
    When `slot_spec` is provided, derives coordinates and ordering directly from the actual spec.
    """
    if slot_spec is not None:
        actual_layers = [int(s["layer"]) for s in slot_spec]
        actual_positions = [int(s["slot_1based"]) for s in slot_spec]
        order_keys = [(int(s["layer"]), int(s["slot_0based"]), int(s["repeat"])) for s in slot_spec]
        is_sorted = order_keys == sorted(order_keys)
        if expected_layers is not None and sorted(set(actual_layers)) != sorted(set(expected_layers)):
            raise ValueError(f"抽出層座標が不一致です: {sorted(set(actual_layers))} != {sorted(set(expected_layers))}")
        if expected_positions is not None and sorted(set(actual_positions)) != sorted(set(expected_positions)):
            raise ValueError(f"抽出位置座標が不一致です: {sorted(set(actual_positions))} != {sorted(set(expected_positions))}")
        if not is_sorted:
            raise ValueError("スロット仕様が (layer, position, repeat) 昇順になっていません。")
        element_order: str | None = f"verified_sorted_{len(slot_spec)}_slots"
        coord_summary: dict[str, Any] | None = {
            "layers": actual_layers,
            "positions_1based": actual_positions,
            "repeats": [int(s["repeat"]) for s in slot_spec],
        }
    else:
        element_order = None
        coord_summary = None

    if hasattr(sent, "detach"):
        s_shape = tuple(sent.shape)
        r_shape = tuple(received.shape)
        s_dtype = str(sent.dtype)
        r_dtype = str(received.dtype)
        if s_shape != r_shape:
            raise ValueError(f"テンソル形状が不一致です: {s_shape} != {r_shape}")
        if s_dtype != r_dtype:
            raise ValueError(f"テンソル型が不一致です: {s_dtype} != {r_dtype}")
        if slot_spec is not None and s_shape[0] != len(slot_spec):
            raise ValueError(f"テンソル先頭次元 {s_shape[0]} がスロット数 {len(slot_spec)} と不一致です。")
        import torch

        if not bool(torch.isfinite(sent.float()).all()) or not bool(torch.isfinite(received.float()).all()):
            raise ValueError("送受信テンソルに非有限値が含まれています。")
        exact_match = bool(torch.equal(sent.detach().cpu(), received.detach().cpu()))
        max_abs = float((sent.detach().cpu().float() - received.detach().cpu().float()).abs().max().item()) if sent.numel() else 0.0
    else:
        import numpy as np

        s_arr = np.asarray(sent)
        r_arr = np.asarray(received)
        s_shape = tuple(s_arr.shape)
        r_shape = tuple(r_arr.shape)
        s_dtype = str(s_arr.dtype)
        r_dtype = str(r_arr.dtype)
        if s_shape != r_shape:
            raise ValueError(f"配列形状が不一致です: {s_shape} != {r_shape}")
        if s_dtype != r_dtype:
            raise ValueError(f"配列型が不一致です: {s_dtype} != {r_dtype}")
        if slot_spec is not None and s_shape[0] != len(slot_spec):
            raise ValueError(f"配列先頭次元 {s_shape[0]} がスロット数 {len(slot_spec)} と不一致です。")
        if not (np.all(np.isfinite(s_arr)) and np.all(np.isfinite(r_arr))):
            raise ValueError("送受信配列に非有限値が含まれています。")
        exact_match = bool(np.array_equal(s_arr, r_arr))
        max_abs = float(np.max(np.abs(s_arr.astype(np.float64) - r_arr.astype(np.float64)))) if s_arr.size else 0.0

    return {
        "shape": list(s_shape),
        "dtype": s_dtype,
        "element_order": element_order,
        "coordinates": coord_summary,
        "exact_match": exact_match,
        "max_abs_diff": max_abs,
    }


def tensor_match_or_null(verification_result: Mapping[str, Any] | None) -> bool | None:
    """Return bool only when a real transfer verification was executed; otherwise None (JSON null)."""
    if verification_result is None:
        return None
    if "exact_match" not in verification_result or verification_result["exact_match"] is None:
        return None
    return bool(verification_result["exact_match"])


def adapter_param_count(hidden_size: int, mode: str = "layernorm_linear") -> int:
    """Compute trainable parameter count of the shared receiver adapter (independent of H5 condition)."""
    if mode == "linear":
        return hidden_size * hidden_size + hidden_size
    if mode == "layernorm_linear":
        # LayerNorm (weight+bias = 2d) + Linear (d*d + d) + optional scalar gate (0 or 1; tracked explicitly)
        return 2 * hidden_size + hidden_size * hidden_size + hidden_size
    if mode == "layernorm_linear_gated":
        return 2 * hidden_size + hidden_size * hidden_size + hidden_size + 1
    if mode == "none":
        return 0
    raise ValueError(f"未知の adapter mode です: {mode}")


def write_h5_paired_csv(
    parent_scores: Sequence[Mapping[str, Any]],
    out_csv: Path,
) -> Path:
    """Write H5 CSV matching scripts/paired_analysis.py H5 schema.

    Each entry requires: parent_id, stratum, main, control1, control2 (values in [0, 1]).
    """
    required = ("parent_id", "stratum", "main", "control1", "control2")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(required)
        seen: set[str] = set()
        for row in sorted(parent_scores, key=lambda r: (str(r["stratum"]), str(r["parent_id"]))):
            pid = str(row["parent_id"])
            if pid in seen:
                raise ValueError(f"H5 CSV の parent_id が重複しています: {pid}")
            seen.add(pid)
            vals = [pid, str(row["stratum"])]
            for key in ("main", "control1", "control2"):
                v = float(row[key])
                if not (0.0 <= v <= 1.0):
                    raise ValueError(f"{pid} の {key}={v} が [0, 1] の範囲外です。")
                vals.append(f"{v:.12f}")
            writer.writerow(vals)
    return out_csv


def aggregate_h5_trials_to_parent_rows(
    records: Sequence[Mapping[str, Any]],
    expected_seeds: Sequence[int] | None = None,
    expected_parents: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate per-trial extra-question correctness into H5 parent rows with strict integrity.

    Enforces:
    - question_type == 'extra' strictly (basic questions rejected).
    - Zero duplicate (parent_id, condition, world_id, seed) records.
    - Exact 2 maps per parent x all expected seeds for each of main, control1, control2.
    - Consistent stratum per parent_id.
    """
    primary_conds = ("main", "control1", "control2")
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    worlds_by_parent_cond: dict[tuple[str, str], set[str]] = defaultdict(set)
    seen_keys: set[tuple[str, str, str, int]] = set()
    seeds_by_parent_cond_world: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    stratum_by_parent: dict[str, str] = {}
    all_seeds: set[int] = set()

    for rec in records:
        cond = str(rec["condition"])
        if cond not in primary_conds:
            continue
        qtype = rec.get("question_type")
        if qtype != "extra":
            raise ValueError(f"H5 主集計に extra 以外の質問型が混入しています: {qtype!r}")
        for req_field in ("parent_id", "stratum", "world_id", "seed", "correct"):
            if req_field not in rec or rec[req_field] is None:
                raise ValueError(f"H5 主集計レコードに必須項目 {req_field} が欠落しています。")
        pid = str(rec["parent_id"])
        stratum = str(rec["stratum"])
        wid = str(rec["world_id"])
        seed = int(rec["seed"])
        if pid in stratum_by_parent and stratum_by_parent[pid] != stratum:
            raise ValueError(f"親事例 {pid} の stratum が矛盾しています: {stratum_by_parent[pid]} vs {stratum}")
        stratum_by_parent[pid] = stratum
        ukey = (pid, cond, wid, seed)
        if ukey in seen_keys:
            raise ValueError(f"H5 主集計レコードが重複しています: {ukey}")
        seen_keys.add(ukey)
        buckets[pid][cond].append(float(bool(rec["correct"])))
        worlds_by_parent_cond[(pid, cond)].add(wid)
        seeds_by_parent_cond_world[(pid, cond, wid)].add(seed)
        all_seeds.add(seed)

    if not buckets:
        raise ValueError("H5 主集計対象の extra 記録が空です。")

    req_seeds = set(int(s) for s in expected_seeds) if expected_seeds is not None else all_seeds
    if not req_seeds:
        raise ValueError("H5 主集計の初期値集合が空です。")
    if expected_parents is not None:
        exp_set = set(str(p) for p in expected_parents)
        if set(buckets.keys()) != exp_set:
            missing = sorted(exp_set - set(buckets.keys()))[:5]
            extra = sorted(set(buckets.keys()) - exp_set)[:5]
            raise ValueError(f"H5 主集計の親事例集合が予定と不一致です (missing={missing}, extra={extra})。")

    out: list[dict[str, Any]] = []
    for pid in sorted(buckets.keys()):
        cond_map = buckets[pid]
        ref_worlds = None
        for cond in primary_conds:
            if not cond_map[cond]:
                raise ValueError(f"親事例 {pid} に条件 {cond} の extra 記録がありません。")
            wset = worlds_by_parent_cond[(pid, cond)]
            if len(wset) != 2:
                raise ValueError(f"親事例 {pid} 条件 {cond} の地図数が2ではありません ({len(wset)})。")
            if ref_worlds is None:
                ref_worlds = wset
            elif wset != ref_worlds:
                raise ValueError(f"親事例 {pid} で条件間の地図集合が不一致です。")
            for wid in wset:
                wseeds = seeds_by_parent_cond_world[(pid, cond, wid)]
                if wseeds != req_seeds:
                    raise ValueError(
                        f"親事例 {pid} 条件 {cond} 地図 {wid} の初期値が不完全です: "
                        f"{sorted(wseeds)} != {sorted(req_seeds)}"
                    )
        out.append({
            "parent_id": pid,
            "stratum": stratum_by_parent[pid],
            "main": sum(cond_map["main"]) / len(cond_map["main"]),
            "control1": sum(cond_map["control1"]) / len(cond_map["control1"]),
            "control2": sum(cond_map["control2"]) / len(cond_map["control2"]),
        })
    return out

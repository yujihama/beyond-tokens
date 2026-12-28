"""Paired bridge-map generator and leakage/integrity audits for H5 and L5 (CPU-only).

Generates five strictly separated splits:
- train: balanced single maps (all 8 three-bit patterns, basic 6 questions only)
- dev_basic: balanced single maps (all 8 three-bit patterns, basic 6 questions only)
- probe_train: paired maps (shared count 1 vs 2 in target district) for linear probes only
- dev_pairs: paired maps for development checks and power estimation
- eval_pairs: paired maps reserved untouched for final H5 and L5 evaluation

No additional question exists in `train` or `dev_basic`, preventing leakage into
adapter training or single-layer selection by construction.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import random
import re
from typing import Any

AREAS: tuple[str, str, str] = ("北", "中央", "南")
AREA_ASCII: tuple[str, str, str] = ("north", "central", "south")
AREA_TO_ASCII = dict(zip(AREAS, AREA_ASCII))
BASIC_QUESTIONS: tuple[str, str] = (
    "橋1つの閉鎖で2経路を同時に止められるか",
    "どの1橋が閉鎖しても少なくとも1経路は残るか",
)
EXTRA_QUESTION_TEMPLATE = "{area}区画の両経路に共通する橋は2本以上あるか"
EXTRA_QUESTION_SET = {EXTRA_QUESTION_TEMPLATE.format(area=a) for a in AREAS}
ROUTE_LENGTHS: tuple[int, int, int] = (3, 4, 5)
UNORDERED_LEN_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (a, b) for a in ROUTE_LENGTHS for b in ROUTE_LENGTHS if a <= b
)
ORDERED_LEN_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (a, b) for a in ROUTE_LENGTHS for b in ROUTE_LENGTHS
)
OTHER_BIT_TUPLES: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
STRATA_SPECS: tuple[tuple[int, tuple[int, int]], ...] = tuple(
    (ti, ob) for ti in range(3) for ob in OTHER_BIT_TUPLES
)
SPLIT_VERSION = "h5_l5_v1"
STUDY5_SEED = 2026122705

ID_PATTERNS = {
    "parent_id": re.compile(r"P[0-9A-F]{8}"),
    "world_id": re.compile(r"W[0-9A-F]{8}"),
    "bridge_id": re.compile(r"B[0-9A-F]{8}"),
    "question_id": re.compile(r"Q[0-9A-F]{8}"),
}
ALLOWED_SENDER_KEYS = frozenset({"world_id", "roads"})
ALLOWED_RECEIVER_KEYS = frozenset({"world_id", "question_id", "area", "question", "buttons", "question_type"})
ALLOWED_BUTTONS = (["いいえ", "はい"], ["はい", "いいえ"])

DEFAULT_SPLIT_CONFIG: dict[str, int] = {
    # Cross-split structural separation is 100% preserved across all 5 splits.
    # Pattern 000 has exactly 6^3=216 unique labeled graphs up to bridge renaming & route swap:
    # dev_basic holds 32 unique 000 graphs; train holds the remaining 184 unique 000 graphs plus
    # 72 fresh-bridge-ID instances drawn strictly from train's own 184-graph pool (never dev_basic).
    "train_per_pattern": 256,       # 8 * 256 = 2,048 single maps (12,288 basic Q&A)
    "dev_basic_per_pattern": 32,    # 8 * 32  =   256 single maps (1,536 basic Q&A)
    "probe_train_pairs": 192,       # 12 * 16 =   192 pairs (384 maps)
    "dev_pairs": 128,               # 4*10 + 8*11 = 128 pairs (256 maps)
    "eval_pairs": 512,              # 4*42 + 8*43 = 512 pairs (1,024 maps)
}


def stratum_name(target_idx: int, other_bits: tuple[int, int]) -> str:
    return f"{AREA_ASCII[target_idx]}_{other_bits[0]}{other_bits[1]}"


def _allocate_strata_counts(total_pairs: int) -> dict[tuple[int, tuple[int, int]], int]:
    """Distribute pairs across the 12 strata; put smaller remainders on (0,0) strata."""
    base, rem = divmod(total_pairs, len(STRATA_SPECS))
    counts = {spec: base for spec in STRATA_SPECS}
    # Put +1 on highest other-bit sum first so pattern 001/010/100 keep headroom.
    high_first = sorted(STRATA_SPECS, key=lambda spec: (-sum(spec[1]), -spec[0], spec[1]))
    for spec in high_first[:rem]:
        counts[spec] += 1
    return counts


def shared_bridge_count(routes: list[list[str]]) -> int:
    return len(set(routes[0]).intersection(routes[1]))


def brute_force_closures(routes: list[list[str]]) -> tuple[tuple[bool, bool], int, int]:
    """Independently remove every distinct bridge and count surviving complete routes.

    Returns ((any_single_stops_both, all_single_leave_one), num_unique_bridges, num_critical_bridges).
    """
    bridges = set(routes[0]).union(routes[1])
    survivors = [sum(all(b != closed for b in route) for route in routes) for closed in bridges]
    num_critical = sum(n == 0 for n in survivors)
    return (num_critical > 0, all(n >= 1 for n in survivors)), len(bridges), num_critical


def canonical_roads_by_area(roads: list[dict[str, Any]]) -> dict[str, list[list[str]]]:
    by_area = {r["area"]: r["routes"] for r in roads}
    if len(roads) != 3 or set(by_area) != set(AREAS):
        raise ValueError("roads は北・中央・南の3区画を1件ずつ含む必要があります。")
    for area in AREAS:
        pair = by_area[area]
        if len(pair) != 2:
            raise ValueError(f"{area}区画の経路数が2ではありません。")
        for route in pair:
            if not (3 <= len(route) <= 5) or len(route) != len(set(route)):
                raise ValueError(f"{area}区画の経路長または経路内重複が不正です。")
            if not all(isinstance(b, str) and ID_PATTERNS["bridge_id"].fullmatch(b) for b in route):
                raise ValueError(f"{area}区画の橋ID形式が不正です。")
    return {area: by_area[area] for area in AREAS}


def _relabel_pair(r0: list[str], r1: list[str]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    mapping: dict[str, int] = {}
    out0 = []
    for b in r0:
        if b not in mapping:
            mapping[b] = len(mapping)
        out0.append(mapping[b])
    out1 = []
    for b in r1:
        if b not in mapping:
            mapping[b] = len(mapping)
        out1.append(mapping[b])
    return tuple(out0), tuple(out1)


def district_canonical_incidence(routes: list[list[str]]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Canonicalize a district's two routes up to bridge renaming, route swap, and reversal."""
    r0, r1 = routes
    variants = []
    for a, b in ((r0, r1), (r1, r0)):
        for da in (a, list(reversed(a))):
            for db in (b, list(reversed(b))):
                variants.append(_relabel_pair(da, db))
    return min(variants)


def coarse_labeled_signature(roads: list[dict[str, Any]]) -> tuple[Any, ...]:
    """Ignore bridge IDs, bridge order, and route order; keep area labels, lengths, shared count."""
    by_area = canonical_roads_by_area(roads)
    return tuple(
        (area, tuple(sorted((len(by_area[area][0]), len(by_area[area][1])))), shared_bridge_count(by_area[area]))
        for area in AREAS
    )


def ordered_length_signature(roads: list[dict[str, Any]]) -> tuple[Any, ...]:
    """Ignore bridge IDs and positions; keep area labels, ordered route lengths, shared count."""
    by_area = canonical_roads_by_area(roads)
    return tuple(
        (area, (len(by_area[area][0]), len(by_area[area][1])), shared_bridge_count(by_area[area]))
        for area in AREAS
    )


def exact_incidence_signature(roads: list[dict[str, Any]]) -> tuple[Any, ...]:
    """Invariant to bridge renaming, route swap, route reversal, and district list ordering."""
    by_area = canonical_roads_by_area(roads)
    return tuple((area, district_canonical_incidence(by_area[area])) for area in AREAS)


def unlabeled_incidence_signature(roads: list[dict[str, Any]]) -> tuple[Any, ...]:
    """Invariant to district permutation, bridge renaming, route swap, and route reversal."""
    by_area = canonical_roads_by_area(roads)
    return tuple(sorted(district_canonical_incidence(by_area[area]) for area in AREAS))


def _other_area_indices(target_idx: int) -> tuple[int, int]:
    return tuple(i for i in range(3) if i != target_idx)  # type: ignore[return-value]


def _pattern_from_spec(target_idx: int, other_bits: tuple[int, int]) -> tuple[int, int, int]:
    bits = [0, 0, 0]
    bits[target_idx] = 1
    oi0, oi1 = _other_area_indices(target_idx)
    bits[oi0], bits[oi1] = other_bits
    return (bits[0], bits[1], bits[2])


def _area_state_to_coarse(area_states: list[tuple[tuple[int, int], int]]) -> tuple[Any, ...]:
    return tuple((AREAS[i], area_states[i][0], area_states[i][1]) for i in range(3))


def _build_routes_with_count(
    rng: random.Random,
    fresh_id,
    len0: int,
    len1: int,
    shared_n: int,
) -> list[list[str]]:
    r0 = [fresh_id("B") for _ in range(len0)]
    r1 = [fresh_id("B") for _ in range(len1)]
    if shared_n > 0:
        chosen_src = rng.sample(r0, shared_n)
        chosen_dst = rng.sample(range(len1), shared_n)
        for src, dst in zip(chosen_src, chosen_dst):
            r1[dst] = src
    return [r0, r1]


def _build_pair_target_routes(
    rng: random.Random,
    fresh_id,
    len0: int,
    len1: int,
    swap_route_idx: int,
) -> tuple[list[list[str]], list[list[str]], dict[str, Any]]:
    """Build target-district routes differing at exactly 1 bridge slot (shared 1 vs 2)."""
    r0 = [fresh_id("B") for _ in range(len0)]
    r1 = [fresh_id("B") for _ in range(len1)]
    routes_m1 = [list(r0), list(r1)]
    keep_idx = 1 - swap_route_idx
    edit_len = len(routes_m1[swap_route_idx])
    keep_bridges = routes_m1[keep_idx]
    # Pick 2 distinct bridges from the kept route and 2 distinct slots in the edited route.
    shared_first, shared_second = rng.sample(keep_bridges, 2)
    slot_keep, slot_swap = rng.sample(range(edit_len), 2)
    routes_m1[swap_route_idx][slot_keep] = shared_first
    # slot_swap retains its unique fresh bridge in member_1 (shared=1).
    routes_m2 = [list(routes_m1[0]), list(routes_m1[1])]
    removed_bridge = routes_m1[swap_route_idx][slot_swap]
    routes_m2[swap_route_idx][slot_swap] = shared_second
    swap_meta = {
        "swap_route_idx": swap_route_idx,
        "swap_slot_idx": slot_swap,
        "member1_bridge": removed_bridge,
        "member2_bridge": shared_second,
    }
    return routes_m1, routes_m2, swap_meta


def _generate_balanced_basic_masks(rng: random.Random, count: int, seed_offset: int) -> list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]:
    """Generate `count` basic-question flip masks balanced across all 6 questions."""
    out: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
    i = 0
    while len(out) < count:
        idx = seed_offset + i
        base_single = (0, 1) if (idx // 2) % 2 == 0 else (1, 0)
        m0 = [(0, 0), (1, 1), base_single]
        rng.shuffle(m0)
        m1 = [(1 - a, 1 - b) for a, b in m0]
        out.append(tuple(m0))  # type: ignore[arg-type]
        if len(out) < count:
            out.append(tuple(m1))  # type: ignore[arg-type]
        i += 2
    return out


def _make_questions_for_map(
    fresh_id,
    world_id: str,
    roads_by_area: dict[str, list[list[str]]],
    basic_mask: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    include_extra_area: str | None = None,
    extra_flip: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create receiver question records and separate evaluator answers."""
    q_rows: list[dict[str, Any]] = []
    a_rows: list[dict[str, Any]] = []
    for ai, area in enumerate(AREAS):
        (crit_any, surv_all), _, _ = brute_force_closures(roads_by_area[area])
        for qi, statement in enumerate(BASIC_QUESTIONS):
            qid = fresh_id("Q")
            labels = ["いいえ", "はい"]
            if basic_mask[ai][qi]:
                labels.reverse()
            yes = crit_any if qi == 0 else surv_all
            button = labels.index("はい" if yes else "いいえ")
            q_rows.append({
                "world_id": world_id,
                "question_id": qid,
                "area": area,
                "question": statement,
                "buttons": labels,
                "question_type": "basic",
            })
            a_rows.append({
                "question_id": qid,
                "area": area,
                "question_type": "basic",
                "yes": yes,
                "button": button,
            })
    if include_extra_area is not None:
        qid = fresh_id("Q")
        labels = ["いいえ", "はい"]
        if extra_flip:
            labels.reverse()
        _, _, num_crit = brute_force_closures(roads_by_area[include_extra_area])
        yes = num_crit >= 2
        button = labels.index("はい" if yes else "いいえ")
        q_rows.append({
            "world_id": world_id,
            "question_id": qid,
            "area": include_extra_area,
            "question": EXTRA_QUESTION_TEMPLATE.format(area=include_extra_area),
            "buttons": labels,
            "question_type": "extra",
        })
        a_rows.append({
            "question_id": qid,
            "area": include_extra_area,
            "question_type": "extra",
            "yes": yes,
            "button": button,
        })
    return q_rows, a_rows


def _bits_string(roads_by_area: dict[str, list[list[str]]]) -> str:
    return "".join(str(int(brute_force_closures(roads_by_area[a])[0][0])) for a in AREAS)


def _sample_single_map_with_constraints(
    rng: random.Random,
    fresh_id,
    area_ordered_lengths: list[tuple[int, int]],
    area_shared_counts: list[int],
    forbidden_exact: set[tuple[Any, ...]],
    forbidden_unlabeled: set[tuple[Any, ...]],
    max_attempts: int = 200,
) -> tuple[list[dict[str, Any]], dict[str, list[list[str]]]]:
    for _ in range(max_attempts):
        roads_by_area: dict[str, list[list[str]]] = {}
        for ai, area in enumerate(AREAS):
            l0, l1 = area_ordered_lengths[ai]
            roads_by_area[area] = _build_routes_with_count(rng, fresh_id, l0, l1, area_shared_counts[ai])
        order = list(AREAS)
        rng.shuffle(order)
        roads = [{"area": a, "routes": roads_by_area[a]} for a in order]
        ex_sig = exact_incidence_signature(roads)
        ul_sig = unlabeled_incidence_signature(roads)
        if ex_sig not in forbidden_exact and ul_sig not in forbidden_unlabeled:
            return roads, roads_by_area
    raise RuntimeError("構造重複のない単一地図の生成試行が上限に達しました。")


def _build_pair_skeleton_pool(
    rng: random.Random,
    target_idx: int,
    other_bits: tuple[int, int],
) -> list[tuple[tuple[int, int], tuple[int, int], int, tuple[int, int], int]]:
    """Enumerate all coarse pair skeletons in one stratum, balanced across other shared counts."""
    by_other_counts: dict[tuple[int, int], list[tuple[tuple[int, int], tuple[int, int], int, tuple[int, int], int]]] = defaultdict(list)
    o0_vals = (0,) if other_bits[0] == 0 else (1, 2)
    o1_vals = (0,) if other_bits[1] == 0 else (1, 2)
    for t_lp in UNORDERED_LEN_PAIRS:
        for o0_lp in UNORDERED_LEN_PAIRS:
            for o0_c in o0_vals:
                for o1_lp in UNORDERED_LEN_PAIRS:
                    for o1_c in o1_vals:
                        by_other_counts[(o0_c, o1_c)].append((t_lp, o0_lp, o0_c, o1_lp, o1_c))
    keys = sorted(by_other_counts)
    for k in keys:
        rng.shuffle(by_other_counts[k])
    rng.shuffle(keys)
    # Round-robin interleave so every prefix is balanced across other-area shared counts.
    interleaved: list[tuple[tuple[int, int], tuple[int, int], int, tuple[int, int], int]] = []
    idx = 0
    while True:
        added = False
        for k in keys:
            bucket = by_other_counts[k]
            if idx < len(bucket):
                interleaved.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return interleaved


def _skeleton_to_coarse_pair(
    target_idx: int,
    skeleton: tuple[tuple[int, int], tuple[int, int], int, tuple[int, int], int],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    t_lp, o0_lp, o0_c, o1_lp, o1_c = skeleton
    oi0, oi1 = _other_area_indices(target_idx)
    states_m1: list[tuple[tuple[int, int], int]] = [((0, 0), 0)] * 3
    states_m1[target_idx] = (t_lp, 1)
    states_m1[oi0] = (o0_lp, o0_c)
    states_m1[oi1] = (o1_lp, o1_c)
    states_m2 = list(states_m1)
    states_m2[target_idx] = (t_lp, 2)
    return _area_state_to_coarse(states_m1), _area_state_to_coarse(states_m2)


def _orient_len_pair(rng: random.Random, lp: tuple[int, int]) -> tuple[int, int]:
    if lp[0] == lp[1]:
        return lp
    return lp if rng.random() < 0.5 else (lp[1], lp[0])


def _coarse_to_unlabeled_coarse(coarse_sig: tuple[Any, ...]) -> tuple[Any, ...]:
    """Drop area labels from coarse_labeled_signature to get multiset of ((min_l, max_l), shared)."""
    return tuple(sorted((lp, shared) for _, lp, shared in coarse_sig))


def _generate_pair_skeletons_for_splits(
    rng: random.Random,
    split_pair_counts: dict[str, dict[tuple[int, tuple[int, int]], int]],
) -> dict[str, dict[tuple[int, tuple[int, int]], list[Any]]]:
    """Allocate non-overlapping coarse skeletons across strata and splits.

    Enforces:
    - Strictly disjoint coarse_labeled_signature (c1, c2) across ALL pairs globally.
    - Strictly disjoint unlabeled_coarse multiset across DIFFERENT splits
      (eval_pairs, dev_pairs, probe_train) so no cross-split map can ever share
      even a district-permuted length/shared-count signature.
    """
    split_names = ("eval_pairs", "dev_pairs", "probe_train")
    skeleton_slices: dict[str, dict[tuple[int, tuple[int, int]], list[Any]]] = {
        s: {spec: [] for spec in STRATA_SPECS} for s in split_names
    }
    specs_by_pattern: dict[tuple[int, int, int], list[tuple[int, tuple[int, int]]]] = defaultdict(list)
    for spec in STRATA_SPECS:
        specs_by_pattern[_pattern_from_spec(*spec)].append(spec)

    bit_pop_groups: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for pat in sorted(specs_by_pattern):
        bit_pop_groups[sum(pat)].append(pat)

    for pop_cnt, pats in sorted(bit_pop_groups.items()):
        all_specs = [sp for pat in pats for sp in specs_by_pattern[pat]]
        pools = {sp: _build_pair_skeleton_pool(rng, sp[0], sp[1]) for sp in all_specs}
        owner: dict[tuple[Any, ...], str] = {}
        used_coarse: set[tuple[Any, ...]] = set()
        remaining = {
            (sname, sp): split_pair_counts[sname][sp]
            for sname in split_names
            for sp in all_specs
        }
        cursors = {sp: 0 for sp in all_specs}

        def pick_for(sname: str, sp: tuple[int, tuple[int, int]]) -> bool:
            pool = pools[sp]
            # Pass 1: reuse unlabeled_coarse already owned by sname to minimize cross-split fragmentation.
            for require_owned in (True, False):
                for idx in range(cursors[sp], len(pool)):
                    skel = pool[idx]
                    c1, c2 = _skeleton_to_coarse_pair(sp[0], skel)
                    if c1 in used_coarse or c2 in used_coarse:
                        continue
                    u1, u2 = _coarse_to_unlabeled_coarse(c1), _coarse_to_unlabeled_coarse(c2)
                    o1, o2 = owner.get(u1), owner.get(u2)
                    if require_owned and not (o1 == sname or o2 == sname):
                        continue
                    if (o1 is None or o1 == sname) and (o2 is None or o2 == sname):
                        owner[u1] = sname
                        owner[u2] = sname
                        used_coarse.add(c1)
                        used_coarse.add(c2)
                        skeleton_slices[sname][sp].append(skel)
                        remaining[(sname, sp)] -= 1
                        pool[idx] = pool[cursors[sp]]
                        pool[cursors[sp]] = skel
                        cursors[sp] += 1
                        return True
            return False

        while any(v > 0 for v in remaining.values()):
            progressed = False
            candidates = [
                (remaining[(sn, sp)] / max(1, split_pair_counts[sn][sp]), rng.random(), sn, sp)
                for sn in split_names
                for sp in all_specs
                if remaining[(sn, sp)] > 0
            ]
            candidates.sort(reverse=True)
            for _, _, sn, sp in candidates:
                if pick_for(sn, sp):
                    progressed = True
                    break
            if not progressed:
                raise ValueError(
                    f"1-bit数={pop_cnt} の群で、分割間で無ラベル構造重複ゼロを満たす対地図骨格が不足しています。"
                )

    for sname in split_names:
        for sp in STRATA_SPECS:
            rng.shuffle(skeleton_slices[sname][sp])
    return skeleton_slices


def generate_dataset(
    seed: int = STUDY5_SEED,
    config: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate all five strictly disjoint H5/L5 dataset splits."""
    cfg = dict(DEFAULT_SPLIT_CONFIG)
    if config:
        cfg.update(config)
    rng = random.Random(seed)
    issued_ids: set[str] = set()

    def fresh_id(prefix: str) -> str:
        while True:
            val = prefix + f"{rng.getrandbits(32):08X}"
            if val not in issued_ids:
                issued_ids.add(val)
                return val

    used_coarse_paired: set[tuple[Any, ...]] = set()
    used_exact_all: set[tuple[Any, ...]] = set()
    used_unlabeled_paired_all: set[tuple[Any, ...]] = set()
    used_unlabeled_by_paired_split: dict[str, set[tuple[Any, ...]]] = {
        "eval_pairs": set(),
        "dev_pairs": set(),
        "probe_train": set(),
    }
    used_ordered_all: set[tuple[Any, ...]] = set()

    split_pair_counts = {
        "eval_pairs": _allocate_strata_counts(cfg["eval_pairs"]),
        "dev_pairs": _allocate_strata_counts(cfg["dev_pairs"]),
        "probe_train": _allocate_strata_counts(cfg["probe_train_pairs"]),
    }

    skeleton_slices = _generate_pair_skeletons_for_splits(rng, split_pair_counts)

    # Track global mask balance across all paired splits.
    paired_splits: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for split_name in ("eval_pairs", "dev_pairs", "probe_train"):
        total_pairs = sum(split_pair_counts[split_name].values())
        basic_masks = _generate_balanced_basic_masks(rng, total_pairs, seed_offset=0)
        # Interleave extra_flip and swap_route_idx balanced across the whole split.
        extra_flips = [0, 1] * (total_pairs // 2) + ([0] if total_pairs % 2 else [])
        swap_routes = [0, 1] * (total_pairs // 2) + ([1] if total_pairs % 2 else [])
        rng.shuffle(extra_flips)
        rng.shuffle(swap_routes)

        # Build flat list of (spec, skeleton) and balance mask assignment.
        items = []
        for spec in STRATA_SPECS:
            for skel in skeleton_slices[split_name][spec]:
                items.append((spec, skel))
        rng.shuffle(items)

        senders: list[dict[str, Any]] = []
        receivers: list[dict[str, Any]] = []
        answers: list[dict[str, Any]] = []
        pairs: list[dict[str, Any]] = []

        for idx, ((ti, ob), skel) in enumerate(items):
            t_lp, o0_lp, o0_c, o1_lp, o1_c = skel
            c1, c2 = _skeleton_to_coarse_pair(ti, skel)
            if c1 in used_coarse_paired or c2 in used_coarse_paired:
                raise RuntimeError("対地図間で粗構造シグネチャが衝突しました。")
            used_coarse_paired.add(c1)
            used_coarse_paired.add(c2)

            target_area = AREAS[ti]
            oi0, oi1 = _other_area_indices(ti)
            swap_route_idx = swap_routes[idx]
            extra_flip = extra_flips[idx]
            basic_mask = basic_masks[idx]

            # Rejection-sample ordered lengths and positions to avoid exact/unlabeled collisions.
            chosen = None
            for _ in range(200):
                t_ol = _orient_len_pair(rng, t_lp)
                o0_ol = _orient_len_pair(rng, o0_lp)
                o1_ol = _orient_len_pair(rng, o1_lp)

                r1_t, r2_t, swap_meta = _build_pair_target_routes(rng, fresh_id, t_ol[0], t_ol[1], swap_route_idx)
                o0_routes = _build_routes_with_count(rng, fresh_id, o0_ol[0], o0_ol[1], o0_c)
                o1_routes = _build_routes_with_count(rng, fresh_id, o1_ol[0], o1_ol[1], o1_c)

                by_area_1: dict[str, list[list[str]]] = {}
                by_area_2: dict[str, list[list[str]]] = {}
                by_area_1[target_area] = r1_t
                by_area_2[target_area] = r2_t
                by_area_1[AREAS[oi0]] = o0_routes
                by_area_2[AREAS[oi0]] = [list(o0_routes[0]), list(o0_routes[1])]
                by_area_1[AREAS[oi1]] = o1_routes
                by_area_2[AREAS[oi1]] = [list(o1_routes[0]), list(o1_routes[1])]

                area_order = list(AREAS)
                rng.shuffle(area_order)
                roads_1 = [{"area": a, "routes": by_area_1[a]} for a in area_order]
                roads_2 = [{"area": a, "routes": by_area_2[a]} for a in area_order]

                ex1, ex2 = exact_incidence_signature(roads_1), exact_incidence_signature(roads_2)
                ul1, ul2 = unlabeled_incidence_signature(roads_1), unlabeled_incidence_signature(roads_2)
                ol1, ol2 = ordered_length_signature(roads_1), ordered_length_signature(roads_2)
                other_paired_ul = set().union(
                    *(s for k, s in used_unlabeled_by_paired_split.items() if k != split_name)
                )
                if (
                    ex1 not in used_exact_all
                    and ex2 not in used_exact_all
                    and ex1 != ex2
                    and ul1 not in other_paired_ul
                    and ul2 not in other_paired_ul
                    and ol1 not in used_ordered_all
                    and ol2 not in used_ordered_all
                    and ol1 != ol2
                ):
                    chosen = (roads_1, roads_2, by_area_1, by_area_2, swap_meta, ex1, ex2, ul1, ul2, ol1, ol2)
                    break
            if chosen is None:
                raise RuntimeError("構造重複のない対地図の生成試行が上限に達しました。")

            roads_1, roads_2, by_area_1, by_area_2, swap_meta, ex1, ex2, ul1, ul2, ol1, ol2 = chosen
            used_exact_all.update((ex1, ex2))
            used_unlabeled_by_paired_split[split_name].update((ul1, ul2))
            used_unlabeled_paired_all.update((ul1, ul2))
            used_ordered_all.update((ol1, ol2))

            pid = fresh_id("P")
            w1 = fresh_id("W")
            w2 = fresh_id("W")
            sname = stratum_name(ti, ob)

            senders.append({"world_id": w1, "roads": roads_1})
            senders.append({"world_id": w2, "roads": roads_2})

            q1, a1 = _make_questions_for_map(fresh_id, w1, by_area_1, basic_mask, target_area, extra_flip)
            q2, a2 = _make_questions_for_map(fresh_id, w2, by_area_2, basic_mask, target_area, extra_flip)
            receivers.extend(q1)
            receivers.extend(q2)

            answers.append({
                "parent_id": pid,
                "stratum": sname,
                "world_id": w1,
                "shared_count_target": 1,
                "target_area": target_area,
                "bits": _bits_string(by_area_1),
                "answers": a1,
            })
            answers.append({
                "parent_id": pid,
                "stratum": sname,
                "world_id": w2,
                "shared_count_target": 2,
                "target_area": target_area,
                "bits": _bits_string(by_area_2),
                "answers": a2,
            })
            pairs.append({
                "parent_id": pid,
                "stratum": sname,
                "target_area": target_area,
                "other_bits": f"{ob[0]}{ob[1]}",
                "member_1_world_id": w1,
                "member_2_world_id": w2,
                "target_route_lengths": [len(by_area_1[target_area][0]), len(by_area_1[target_area][1])],
                "other_shared_counts": {
                    AREAS[oi0]: o0_c,
                    AREAS[oi1]: o1_c,
                },
                "swap_meta": swap_meta,
                "extra_buttons_flipped": bool(extra_flip),
            })

        rng.shuffle(senders)
        rng.shuffle(receivers)
        rng.shuffle(answers)
        rng.shuffle(pairs)
        paired_splits[split_name] = {
            "sender_A": senders,
            "receiver_B": receivers,
            "answer_key": answers,
            "pairs": pairs,
        }

    # Build train and dev_basic single-map splits (strictly basic 6 questions only).
    single_splits: dict[str, dict[str, list[dict[str, Any]]]] = {
        "train": {"sender_A": [], "receiver_B": [], "answer_key": []},
        "dev_basic": {"sender_A": [], "receiver_B": [], "answer_key": []},
    }
    used_coarse_single: set[tuple[Any, ...]] = set()
    used_unlabeled_single: set[tuple[Any, ...]] = set()

    for bits in product((0, 1), repeat=3):
        n_train = cfg["train_per_pattern"]
        n_dev = cfg["dev_basic_per_pattern"]
        n_total = n_train + n_dev

        if bits == (0, 0, 0):
            # Exactly 6^3=216 unique labeled coarse graphs exist for 000.
            # Reserve n_dev exclusively for dev_basic and keep the rest exclusively for train;
            # extra train maps beyond (216 - n_dev) repeat coarse shapes strictly within train only
            # with fresh unique bridge IDs (never touching dev_basic).
            lp_pool = [
                (lp0, lp1, lp2)
                for lp0 in UNORDERED_LEN_PAIRS
                for lp1 in UNORDERED_LEN_PAIRS
                for lp2 in UNORDERED_LEN_PAIRS
            ]
            if n_dev >= len(lp_pool):
                raise ValueError(
                    f"000 パターンの dev_basic 件数 {n_dev} が一意な構造数 {len(lp_pool)} 以上です。"
                )
            rng.shuffle(lp_pool)
            dev_pool = lp_pool[:n_dev]
            train_unique_pool = lp_pool[n_dev:]
            train_specs_lp = list(train_unique_pool[:n_train])
            while len(train_specs_lp) < n_train:
                extra_batch = list(train_unique_pool)
                rng.shuffle(extra_batch)
                train_specs_lp.extend(extra_batch[:n_train - len(train_specs_lp)])
            dev_specs = [
                (
                    ((AREAS[0], lp_tuple[0], 0), (AREAS[1], lp_tuple[1], 0), (AREAS[2], lp_tuple[2], 0)),
                    lp_tuple,
                    (0, 0, 0),
                )
                for lp_tuple in dev_pool
            ]
            train_specs = [
                (
                    ((AREAS[0], lp_tuple[0], 0), (AREAS[1], lp_tuple[1], 0), (AREAS[2], lp_tuple[2], 0)),
                    lp_tuple,
                    (0, 0, 0),
                )
                for lp_tuple in train_specs_lp
            ]
            split_queue = (
                [("dev_basic", s) for s in dev_specs]
                + [("train", s) for s in train_specs]
            )
            use_ordered = False
            fallback_pool: list[Any] = []
            allow_within_train_repeat_000 = True
        else:
            # Filter out coarse labeled signatures reserved by paired splits.
            paired_ul_coarse = {_coarse_to_unlabeled_coarse(c) for c in used_coarse_paired}
            buckets: dict[tuple[int, int, int], list[tuple[Any, ...]]] = defaultdict(list)
            c_choices = [((0,) if b == 0 else (1, 2)) for b in bits]
            for lp0 in UNORDERED_LEN_PAIRS:
                for lp1 in UNORDERED_LEN_PAIRS:
                    for lp2 in UNORDERED_LEN_PAIRS:
                        for c0 in c_choices[0]:
                            for c1 in c_choices[1]:
                                for c2 in c_choices[2]:
                                    coarse = (
                                        (AREAS[0], lp0, c0),
                                        (AREAS[1], lp1, c1),
                                        (AREAS[2], lp2, c2),
                                    )
                                    if coarse not in used_coarse_paired:
                                        buckets[(c0, c1, c2)].append((coarse, (lp0, lp1, lp2), (c0, c1, c2)))
            bkeys = sorted(buckets)
            for k in bkeys:
                # Prefer candidates whose unlabeled_coarse is not owned by paired splits,
                # keeping randomization within each preference tier.
                fresh_ul = [item for item in buckets[k] if _coarse_to_unlabeled_coarse(item[0]) not in paired_ul_coarse]
                shared_ul = [item for item in buckets[k] if _coarse_to_unlabeled_coarse(item[0]) in paired_ul_coarse]
                rng.shuffle(fresh_ul)
                rng.shuffle(shared_ul)
                buckets[k] = fresh_ul + shared_ul
            rng.shuffle(bkeys)
            interleaved = []
            idx = 0
            while True:
                added = False
                for k in bkeys:
                    if idx < len(buckets[k]):
                        interleaved.append(buckets[k][idx])
                        added = True
                if not added:
                    break
                idx += 1
            if len(interleaved) < n_total:
                raise ValueError(
                    f"パターン {''.join(map(str, bits))} の未使用粗構造数が不足しています "
                    f"(必要={n_total}, 利用可能={len(interleaved)})。"
                )
            chosen_items = interleaved[:n_total]
            fallback_pool = interleaved[n_total:]
            rng.shuffle(chosen_items)
            split_queue = (
                [("dev_basic", s) for s in chosen_items[:n_dev]]
                + [("train", s) for s in chosen_items[n_dev:]]
            )
            use_ordered = False
            allow_within_train_repeat_000 = False

        # Generate balanced basic masks per pattern and per split.
        masks_by_split = {
            "dev_basic": _generate_balanced_basic_masks(rng, n_dev, seed_offset=sum(bits) * 2),
            "train": _generate_balanced_basic_masks(rng, n_train, seed_offset=sum(bits) * 2),
        }
        mask_cursor = {"dev_basic": 0, "train": 0}
        fallback_cursor = 0

        for split_name, spec in split_queue:
            sampled = None
            candidate_spec = spec
            while sampled is None:
                if use_ordered:
                    ol_tuple, counts = candidate_spec
                    area_ol = list(ol_tuple)
                    area_counts = list(counts)
                    coarse = None
                else:
                    coarse, lp_tuple, counts = candidate_spec
                    area_ol = [_orient_len_pair(rng, lp) for lp in lp_tuple]
                    area_counts = list(counts)
                try:
                    if allow_within_train_repeat_000 and split_name == "train":
                        roads, by_area = _sample_single_map_with_constraints(
                            rng,
                            fresh_id,
                            area_ol,
                            area_counts,
                            forbidden_exact=set(),
                            forbidden_unlabeled=used_unlabeled_paired_all,
                            max_attempts=60,
                        )
                    else:
                        roads, by_area = _sample_single_map_with_constraints(
                            rng,
                            fresh_id,
                            area_ol,
                            area_counts,
                            forbidden_exact=used_exact_all,
                            forbidden_unlabeled=used_unlabeled_paired_all,
                            max_attempts=60,
                        )
                    sampled = (roads, by_area, coarse)
                except RuntimeError:
                    if use_ordered or fallback_cursor >= len(fallback_pool):
                        raise
                    candidate_spec = fallback_pool[fallback_cursor]
                    fallback_cursor += 1

            roads, by_area, coarse = sampled
            if coarse is not None:
                used_coarse_single.add(coarse)
            ex_sig = exact_incidence_signature(roads)
            ul_sig = unlabeled_incidence_signature(roads)
            ol_sig = ordered_length_signature(roads)
            if use_ordered and ol_sig in used_ordered_all:
                raise RuntimeError("000 パターンで順序付き経路長シグネチャが衝突しました。")
            used_exact_all.add(ex_sig)
            used_unlabeled_single.add(ul_sig)
            used_ordered_all.add(ol_sig)

            pid = fresh_id("P")
            wid = fresh_id("W")
            mask = masks_by_split[split_name][mask_cursor[split_name]]
            mask_cursor[split_name] += 1

            q_rows, a_rows = _make_questions_for_map(fresh_id, wid, by_area, mask, include_extra_area=None)
            single_splits[split_name]["sender_A"].append({"world_id": wid, "roads": roads})
            single_splits[split_name]["receiver_B"].extend(q_rows)
            single_splits[split_name]["answer_key"].append({
                "parent_id": pid,
                "stratum": "bits_" + "".join(map(str, bits)),
                "world_id": wid,
                "bits": _bits_string(by_area),
                "answers": a_rows,
            })

    for split_name in ("train", "dev_basic"):
        for key in ("sender_A", "receiver_B", "answer_key"):
            rng.shuffle(single_splits[split_name][key])

    dataset: dict[str, Any] = {
        "meta": {
            "split_version": SPLIT_VERSION,
            "seed": seed,
            "config": cfg,
            "areas": list(AREAS),
            "basic_questions": list(BASIC_QUESTIONS),
            "extra_question_template": EXTRA_QUESTION_TEMPLATE,
        },
        "splits": {
            "train": single_splits["train"],
            "dev_basic": single_splits["dev_basic"],
            "probe_train": paired_splits["probe_train"],
            "dev_pairs": paired_splits["dev_pairs"],
            "eval_pairs": paired_splits["eval_pairs"],
        },
    }
    return dataset


# ---------------------------------------------------------------------------
# Audit & verification helpers
# ---------------------------------------------------------------------------


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def audit_no_leak_in_sender_record(row: dict[str, Any]) -> None:
    """Verify a sender_A record contains only world_id and roads (no labels/questions/metadata)."""
    _require(set(row.keys()) == ALLOWED_SENDER_KEYS, f"送信側レコードの項目集合が不正です: {sorted(row.keys())}")
    _require(bool(ID_PATTERNS["world_id"].fullmatch(row["world_id"])), f"送信側 world_id 形式が不正です: {row['world_id']}")
    canonical_roads_by_area(row["roads"])


def audit_no_leak_in_sender_prompt(
    prompt: str,
    forbidden_values: list[str] | set[str] | tuple[str, ...] = (),
) -> None:
    """Verify a formatted sender prompt contains no question, button, ID, or answer text."""
    for q in BASIC_QUESTIONS:
        _require(q not in prompt, f"送信側プロンプトに基本質問が混入しています: {q}")
    for q in EXTRA_QUESTION_SET:
        _require(q not in prompt, f"送信側プロンプトに追加質問が混入しています: {q}")
    for marker in ("2本以上", "二本以上", "共通橋", "はい", "いいえ", "question_id", "parent_id", "world_id", "stratum", "buttons"):
        _require(marker not in prompt, f"送信側プロンプトに禁止語が混入しています: {marker}")
    for prefix_pat in (r"\bP[0-9A-F]{8}\b", r"\bW[0-9A-F]{8}\b", r"\bQ[0-9A-F]{8}\b"):
        _require(re.search(prefix_pat, prompt) is None, f"送信側プロンプトに管理用IDが混入しています: {prefix_pat}")
    for val in forbidden_values:
        if val:
            _require(val not in prompt, f"送信側プロンプトに禁止値が混入しています: {val}")


def _verify_map_closures_and_answers(
    sender_row: dict[str, Any],
    q_rows: list[dict[str, Any]],
    key_row: dict[str, Any],
    expect_extra: bool,
) -> tuple[dict[str, list[list[str]]], dict[tuple[str, str], tuple[bool, int, list[str], str]]]:
    audit_no_leak_in_sender_record(sender_row)
    wid = sender_row["world_id"]
    by_area = canonical_roads_by_area(sender_row["roads"])
    area_bridge_sets: list[set[str]] = []
    for area in AREAS:
        pair = by_area[area]
        bset = set(pair[0]).union(pair[1])
        for prev in area_bridge_sets:
            _require(prev.isdisjoint(bset), f"同一地図の別区画で橋IDが共有されています: {wid}")
        area_bridge_sets.append(bset)

    expected_bits = _bits_string(by_area)
    _require(key_row["world_id"] == wid, "answer_key と sender_A の world_id が不一致です。")
    _require(key_row["bits"] == expected_bits, f"全橋閉鎖の3ビット正解と不一致です: {wid}")

    expected_q_count = 7 if expect_extra else 6
    _require(len(q_rows) == expected_q_count, f"質問数が不正です: {wid} ({len(q_rows)} != {expected_q_count})")
    _require(len(key_row["answers"]) == expected_q_count, f"正解数が不正です: {wid}")

    ans_by_qid = {a["question_id"]: a for a in key_row["answers"]}
    _require(len(ans_by_qid) == expected_q_count, f"正解の question_id が重複しています: {wid}")

    seen_basic: set[tuple[str, int]] = set()
    seen_extra = 0
    summary: dict[tuple[str, str], tuple[bool, int, list[str], str]] = {}

    for qr in q_rows:
        _require(set(qr.keys()) == ALLOWED_RECEIVER_KEYS, f"受信側質問レコードの項目集合が不正です: {sorted(qr.keys())}")
        _require(qr["world_id"] == wid, "receiver_B の world_id が不一致です。")
        qid = qr["question_id"]
        _require(bool(ID_PATTERNS["question_id"].fullmatch(qid)), f"question_id 形式が不正です: {qid}")
        _require(qid in ans_by_qid, f"question_id が正解表に見つかりません: {qid}")
        _require(qr["buttons"] in ALLOWED_BUTTONS, f"buttons が不正です: {qr['buttons']}")
        area = qr["area"]
        _require(area in AREAS, f"area が不正です: {area}")
        ans = ans_by_qid[qid]
        _require(type(ans["yes"]) is bool and type(ans["button"]) is int, "正解の型が不正です。")

        (crit_any, surv_all), _, num_crit = brute_force_closures(by_area[area])
        if qr["question_type"] == "basic":
            _require(qr["question"] in BASIC_QUESTIONS, f"基本質問文が不正です: {qr['question']}")
            qi = BASIC_QUESTIONS.index(qr["question"])
            _require((area, qi) not in seen_basic, f"基本質問が重複しています: {wid}, {area}, {qi}")
            seen_basic.add((area, qi))
            yes = crit_any if qi == 0 else surv_all
            button = qr["buttons"].index("はい" if yes else "いいえ")
            _require(ans["yes"] == yes and ans["button"] == button, f"基本質問の再採点が不一致です: {wid}, {qid}")
            summary[(area, f"basic_{qi}")] = (yes, button, list(qr["buttons"]), qr["question"])
        elif qr["question_type"] == "extra":
            _require(expect_extra, f"追加質問が許可されていない分割に混入しています: {wid}")
            _require(qr["question"] == EXTRA_QUESTION_TEMPLATE.format(area=area), f"追加質問文が不正です: {qr['question']}")
            seen_extra += 1
            yes = num_crit >= 2
            button = qr["buttons"].index("はい" if yes else "いいえ")
            _require(ans["yes"] == yes and ans["button"] == button, f"追加質問の再採点が不一致です: {wid}, {qid}")
            summary[(area, "extra")] = (yes, button, list(qr["buttons"]), qr["question"])
        else:
            raise ValueError(f"未知の question_type です: {qr['question_type']}")

    _require(len(seen_basic) == 6, f"基本6問が不足しています: {wid}")
    _require(seen_extra == (1 if expect_extra else 0), f"追加質問件数が不正です: {wid}")
    return by_area, summary


def audit_pair_integrity(
    pair_entry: dict[str, Any],
    sender_by_wid: dict[str, dict[str, Any]],
    q_by_wid: dict[str, list[dict[str, Any]]],
    key_by_wid: dict[str, dict[str, Any]],
) -> tuple[set[str], dict[str, Any]]:
    """Audit a single paired-map parent instance and return all bridge IDs used in the pair."""
    w1 = pair_entry["member_1_world_id"]
    w2 = pair_entry["member_2_world_id"]
    pid = pair_entry["parent_id"]
    target_area = pair_entry["target_area"]
    _require(bool(ID_PATTERNS["parent_id"].fullmatch(pid)), f"parent_id 形式が不正です: {pid}")
    _require(w1 != w2 and w1 in sender_by_wid and w2 in sender_by_wid, f"対地図の world_id 参照が不正です: {pid}")
    _require(target_area in AREAS, f"target_area が不正です: {target_area}")

    s1, s2 = sender_by_wid[w1], sender_by_wid[w2]
    k1, k2 = key_by_wid[w1], key_by_wid[w2]
    _require(k1["parent_id"] == pid and k2["parent_id"] == pid, f"対地図の parent_id が不一致です: {pid}")
    _require(k1["stratum"] == k2["stratum"] == pair_entry["stratum"], f"対地図の stratum が不一致です: {pid}")
    _require(k1["shared_count_target"] == 1 and k2["shared_count_target"] == 2, f"対地図の共通橋ラベルが不正です: {pid}")
    _require(k1["target_area"] == target_area and k2["target_area"] == target_area, f"対地図の target_area が不一致です: {pid}")

    # Exact area order must match within the pair.
    order1 = [r["area"] for r in s1["roads"]]
    order2 = [r["area"] for r in s2["roads"]]
    _require(order1 == order2, f"対地図の区画順が不一致です: {pid}")

    by_area_1, sum1 = _verify_map_closures_and_answers(s1, q_by_wid[w1], k1, expect_extra=True)
    by_area_2, sum2 = _verify_map_closures_and_answers(s2, q_by_wid[w2], k2, expect_extra=True)

    # Check non-target areas identical, target area route lengths identical, exactly 1 bridge slot changed.
    for area in AREAS:
        r1, r2 = by_area_1[area], by_area_2[area]
        _require([len(r1[0]), len(r1[1])] == [len(r2[0]), len(r2[1])], f"対地図の経路長が不一致です: {pid}, {area}")
        if area != target_area:
            _require(r1 == r2, f"他区画の経路が対地図間で異なります: {pid}, {area}")
        else:
            diffs = []
            for ri in (0, 1):
                for bi, (b1, b2) in enumerate(zip(r1[ri], r2[ri])):
                    if b1 != b2:
                        diffs.append((ri, bi, b1, b2))
            _require(len(diffs) == 1, f"対象区画で入れ替わった橋の本数が1ではありません: {pid} ({len(diffs)})")
            c1, c2 = shared_bridge_count(r1), shared_bridge_count(r2)
            _, _, crit1 = brute_force_closures(r1)
            _, _, crit2 = brute_force_closures(r2)
            _require(c1 == 1 and crit1 == 1 and c2 == 2 and crit2 == 2, f"対象区画の共通橋数が 1 vs 2 ではありません: {pid} ({c1},{crit1}) vs ({c2},{crit2})")

    # Basic 6 questions must match identically across pair members (yes, button, buttons, question).
    for area in AREAS:
        for qi in (0, 1):
            key = (area, f"basic_{qi}")
            _require(sum1[key] == sum2[key], f"対地図間で基本質問の正解またはボタンが不一致です: {pid}, {key}")

    # Extra question must share area, wording, buttons, and flip yes/button.
    ekey = (target_area, "extra")
    _require(ekey in sum1 and ekey in sum2, f"追加質問が対象区画にありません: {pid}")
    y1, b1, btns1, qtxt1 = sum1[ekey]
    y2, b2, btns2, qtxt2 = sum2[ekey]
    _require(qtxt1 == qtxt2 and btns1 == btns2, f"対地図間で追加質問文またはボタンが不一致です: {pid}")
    _require((y1 is False) and (y2 is True) and (b1 != b2), f"追加質問の正否が 1本=偽 / 2本=真 ではありません: {pid}")

    # All bridges used in this pair (both members combined).
    pair_bridges: set[str] = set()
    for by_a in (by_area_1, by_area_2):
        for area in AREAS:
            pair_bridges.update(by_a[area][0])
            pair_bridges.update(by_a[area][1])
    meta_info = {
        "target_area": target_area,
        "extra_flipped": btns1[0] == "はい",
        "swap_route_idx": pair_entry["swap_meta"]["swap_route_idx"],
    }
    return pair_bridges, meta_info


def audit_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    """Run full integrity, leakage, structural-disjointness, and balance audits."""
    splits = dataset["splits"]
    expected_splits = ("train", "dev_basic", "probe_train", "dev_pairs", "eval_pairs")
    _require(tuple(splits.keys()) == expected_splits, f"分割名が不正です: {list(splits.keys())}")

    global_parents: dict[str, str] = {}
    global_worlds: dict[str, str] = {}
    global_qids: dict[str, str] = {}
    global_bridges: dict[str, str] = {}  # bridge_id -> (split, parent_id)
    global_exact: dict[tuple[Any, ...], str] = {}
    global_ordered: dict[tuple[Any, ...], str] = {}
    paired_coarse: dict[tuple[Any, ...], str] = {}
    paired_unlabeled: dict[tuple[Any, ...], str] = {}
    single_coarse_nonzero: dict[tuple[Any, ...], str] = {}
    single_unlabeled: dict[tuple[Any, ...], str] = {}

    split_reports: dict[str, Any] = {}

    # Audit single-map splits (no extra question allowed!).
    for sname in ("train", "dev_basic"):
        sp = splits[sname]
        _require("pairs" not in sp, f"{sname} に対地図フィールドが含まれています。")
        senders = sp["sender_A"]
        receivers = sp["receiver_B"]
        keys = sp["answer_key"]
        _require(len(senders) == len(keys), f"{sname}: sender_A と answer_key の件数が不一致です。")
        q_by_wid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for qr in receivers:
            qid = qr["question_id"]
            _require(qid not in global_qids, f"question_id が重複しています: {qid}")
            global_qids[qid] = sname
            q_by_wid[qr["world_id"]].append(qr)
        key_by_wid = {k["world_id"]: k for k in keys}
        _require(len(key_by_wid) == len(keys), f"{sname}: answer_key の world_id が重複しています。")

        pattern_counts: Counter[str] = Counter()
        yes_counts: Counter[bool] = Counter()
        btn_counts: Counter[int] = Counter()
        flip_by_cell: Counter[tuple[str, str, int]] = Counter()
        shared_counts_when_one: dict[str, Counter[int]] = {a: Counter() for a in AREAS}

        for sr in senders:
            wid = sr["world_id"]
            kr = key_by_wid[wid]
            pid = kr["parent_id"]
            _require(bool(ID_PATTERNS["parent_id"].fullmatch(pid)), f"parent_id 形式が不正です: {pid}")
            _require(pid not in global_parents, f"parent_id が重複しています: {pid}")
            _require(wid not in global_worlds, f"world_id が重複しています: {wid}")
            global_parents[pid] = sname
            global_worlds[wid] = sname

            by_area, summary = _verify_map_closures_and_answers(sr, q_by_wid[wid], kr, expect_extra=False)
            bset: set[str] = set()
            for area in AREAS:
                bset.update(by_area[area][0])
                bset.update(by_area[area][1])
                sc = shared_bridge_count(by_area[area])
                if sc > 0:
                    shared_counts_when_one[area][sc] += 1
            for bid in bset:
                _require(bid not in global_bridges, f"橋IDが別の親事例と共有されています: {bid}")
                global_bridges[bid] = f"{sname}:{pid}"

            ex_sig = exact_incidence_signature(sr["roads"])
            ol_sig = ordered_length_signature(sr["roads"])
            cl_sig = coarse_labeled_signature(sr["roads"])
            ul_sig = unlabeled_incidence_signature(sr["roads"])
            _require(ex_sig not in global_exact or global_exact[ex_sig] == sname, f"厳密構造シグネチャが分割間で重複しています: {global_exact.get(ex_sig)} vs {sname}")
            _require(ol_sig not in global_ordered or global_ordered[ol_sig] == sname, f"順序付き経路長シグネチャが分割間で重複しています: {global_ordered.get(ol_sig)} vs {sname}")
            _require(cl_sig not in single_coarse_nonzero or single_coarse_nonzero[cl_sig] == sname, f"単一地図の粗構造シグネチャが分割間で重複しています: {single_coarse_nonzero.get(cl_sig)} vs {sname}")
            if sname == "dev_basic" or kr["bits"] != "000":
                _require(ex_sig not in global_exact, f"厳密構造シグネチャが分割内で重複しています: {sname}")
                _require(cl_sig not in single_coarse_nonzero, f"粗構造シグネチャが分割内で重複しています: {sname}")
            global_exact[ex_sig] = sname
            global_ordered[ol_sig] = sname
            single_coarse_nonzero[cl_sig] = sname
            single_unlabeled[ul_sig] = sname

            pattern_counts[kr["bits"]] += 1
            for (area, qlabel), (yes, btn, btns, _) in summary.items():
                yes_counts[yes] += 1
                btn_counts[btn] += 1
                qi = int(qlabel.split("_")[1])
                flip_by_cell[(kr["bits"], area, qi)] += int(btns[0] == "はい")

        expected_total = len(senders)
        _require(len(pattern_counts) == 8 and len(set(pattern_counts.values())) == 1, f"{sname}: 8パターンの件数が均等ではありません: {pattern_counts}")
        _require(yes_counts[True] == yes_counts[False], f"{sname}: はい/いいえ件数が不均等です: {yes_counts}")
        _require(btn_counts[0] == btn_counts[1], f"{sname}: 正解ボタン0/1件数が不均等です: {btn_counts}")
        per_cell = expected_total // 8 // 2
        _require(all(v == per_cell for v in flip_by_cell.values()) and len(flip_by_cell) == 48, f"{sname}: ボタン反転バランスが不正です。")
        split_reports[sname] = {
            "maps": len(senders),
            "questions": len(receivers),
            "extra_questions": 0,
            "pattern_counts": dict(sorted(pattern_counts.items())),
            "yes_no_counts": {"yes": yes_counts[True], "no": yes_counts[False]},
            "button_counts": {"0": btn_counts[0], "1": btn_counts[1]},
            "shared_counts_when_bit_1": {a: dict(sorted(c.items())) for a, c in shared_counts_when_one.items()},
        }

    # Audit paired splits.
    for sname in ("probe_train", "dev_pairs", "eval_pairs"):
        sp = splits[sname]
        senders = sp["sender_A"]
        receivers = sp["receiver_B"]
        keys = sp["answer_key"]
        pairs = sp["pairs"]
        _require(len(senders) == 2 * len(pairs) and len(keys) == 2 * len(pairs), f"{sname}: 対地図とレコード件数が不一致です。")
        _require(len(receivers) == 14 * len(pairs), f"{sname}: 質問総数が 14*対数 と不一致です。")

        sender_by_wid = {s["world_id"]: s for s in senders}
        key_by_wid = {k["world_id"]: k for k in keys}
        q_by_wid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for qr in receivers:
            qid = qr["question_id"]
            _require(qid not in global_qids, f"question_id が重複しています: {qid}")
            global_qids[qid] = sname
            q_by_wid[qr["world_id"]].append(qr)

        strata_counts: Counter[str] = Counter()
        target_area_counts: Counter[str] = Counter()
        extra_flip_counts: Counter[bool] = Counter()
        swap_route_counts: Counter[int] = Counter()

        for pe in pairs:
            pid = pe["parent_id"]
            _require(pid not in global_parents, f"parent_id が重複しています: {pid}")
            global_parents[pid] = sname
            w1, w2 = pe["member_1_world_id"], pe["member_2_world_id"]
            _require(w1 not in global_worlds and w2 not in global_worlds, f"world_id が重複しています: {pid}")
            global_worlds[w1] = sname
            global_worlds[w2] = sname

            pair_bridges, meta_info = audit_pair_integrity(pe, sender_by_wid, q_by_wid, key_by_wid)
            for bid in pair_bridges:
                _require(bid not in global_bridges, f"橋IDが別の親事例と共有されています: {bid}")
                global_bridges[bid] = f"{sname}:{pid}"

            for wid in (w1, w2):
                roads = sender_by_wid[wid]["roads"]
                ex_sig = exact_incidence_signature(roads)
                ol_sig = ordered_length_signature(roads)
                cl_sig = coarse_labeled_signature(roads)
                ul_sig = unlabeled_incidence_signature(roads)

                _require(ex_sig not in global_exact, f"厳密構造シグネチャが重複しています: {sname}")
                _require(ol_sig not in global_ordered, f"順序付き経路長シグネチャが重複しています: {sname}")
                _require(cl_sig not in paired_coarse, f"対地図の粗構造シグネチャが重複しています: {sname}")
                _require(cl_sig not in single_coarse_nonzero, f"単一地図と対地図の粗構造シグネチャが重複しています: {sname}")
                prev_ul_owner = paired_unlabeled.get(ul_sig)
                _require(prev_ul_owner is None or prev_ul_owner == sname, f"対地図の区画無ラベル構造が分割間で重複しています: {prev_ul_owner} vs {sname}")
                _require(ul_sig not in single_unlabeled, f"単一地図と対地図の区画無ラベル構造が重複しています: {sname}")

                global_exact[ex_sig] = sname
                global_ordered[ol_sig] = sname
                paired_coarse[cl_sig] = sname
                paired_unlabeled[ul_sig] = sname

            strata_counts[pe["stratum"]] += 1
            target_area_counts[meta_info["target_area"]] += 1
            extra_flip_counts[meta_info["extra_flipped"]] += 1
            swap_route_counts[meta_info["swap_route_idx"]] += 1

        _require(len(strata_counts) == 12 and min(strata_counts.values()) >= 2, f"{sname}: 12層の層別件数が不足しています: {strata_counts}")
        _require(extra_flip_counts[True] == extra_flip_counts[False], f"{sname}: 追加質問のボタン反転が不均等です: {extra_flip_counts}")
        _require(swap_route_counts[0] == swap_route_counts[1], f"{sname}: 置換対象経路0/1が不均等です: {swap_route_counts}")

        split_reports[sname] = {
            "pairs": len(pairs),
            "maps": len(senders),
            "questions": len(receivers),
            "strata_counts": dict(sorted(strata_counts.items())),
            "target_area_counts": {a: target_area_counts[a] for a in AREAS},
            "extra_flip_counts": {"flipped": extra_flip_counts[True], "default": extra_flip_counts[False]},
            "swap_route_counts": {"0": swap_route_counts[0], "1": swap_route_counts[1]},
        }

    return {
        "split_version": dataset["meta"]["split_version"],
        "seed": dataset["meta"]["seed"],
        "total_parents": len(global_parents),
        "total_worlds": len(global_worlds),
        "total_questions": len(global_qids),
        "total_unique_bridges": len(global_bridges),
        "checks": {
            "disjoint_ids": True,
            "disjoint_exact_incidence_cross_split": True,
            "disjoint_ordered_lengths_cross_split": True,
            "disjoint_coarse_labeled_cross_split": True,
            "disjoint_unlabeled_incidence_pairs_and_vs_single": True,
            "zero_extra_questions_in_train_and_dev_basic": True,
        },
        "splits": split_reports,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if not text:
        return []
    lines = text.splitlines()
    return [json.loads(line) for line in lines]


def write_dataset(dataset: dict[str, Any], out_dir: Path) -> None:
    """Persist dataset splits as blank-line-free JSONL files plus metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(
        json.dumps(dataset["meta"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for split_name, tables in dataset["splits"].items():
        sdir = out_dir / split_name
        for table_name, rows in tables.items():
            _write_jsonl(sdir / f"{table_name}.jsonl", rows)


def read_dataset(in_dir: Path) -> dict[str, Any]:
    """Load dataset splits persisted by write_dataset."""
    meta = json.loads((in_dir / "meta.json").read_text(encoding="utf-8"))
    splits: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for split_name in ("train", "dev_basic", "probe_train", "dev_pairs", "eval_pairs"):
        sdir = in_dir / split_name
        tables = {
            "sender_A": _read_jsonl(sdir / "sender_A.jsonl"),
            "receiver_B": _read_jsonl(sdir / "receiver_B.jsonl"),
            "answer_key": _read_jsonl(sdir / "answer_key.jsonl"),
        }
        pairs_path = sdir / "pairs.jsonl"
        if pairs_path.is_file():
            tables["pairs"] = _read_jsonl(pairs_path)
        splits[split_name] = tables
    return {"meta": meta, "splits": splits}


def main() -> None:
    ap = argparse.ArgumentParser(description="H5/L5 用の対地図データセットを生成・検査します。")
    ap.add_argument("--seed", type=int, default=STUDY5_SEED)
    ap.add_argument("--out", type=Path, default=None, help="JSONL 出力先ディレクトリ")
    ap.add_argument("--verify", type=Path, default=None, help="既存ディレクトリを読み込んで検査する")
    ap.add_argument("--summary-out", type=Path, default=None, help="検査要約 JSON 出力先")
    args = ap.parse_args()

    if args.verify is not None:
        dataset = read_dataset(args.verify)
    else:
        dataset = generate_dataset(seed=args.seed)
        if args.out is not None:
            write_dataset(dataset, args.out)
    report = audit_dataset(dataset)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

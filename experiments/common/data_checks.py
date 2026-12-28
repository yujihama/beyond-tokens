"""Data integrity, split disjointness, leakage, and oracle checks."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

AREAS = ("北", "中央", "南")
QUESTIONS = (
    "橋1つの閉鎖で2経路を同時に止められるか",
    "どの1橋が閉鎖しても少なくとも1経路は残るか",
)


def oracle_area_overlap_count(routes: Sequence[Sequence[str]]) -> int:
    """Count distinct bridges shared by both routes in an area."""
    if len(routes) != 2:
        raise ValueError(f"Expected 2 routes, got {len(routes)}.")
    return len(set(routes[0]) & set(routes[1]))


def oracle_area_closure(routes: Sequence[Sequence[str]]) -> bool:
    """Return True iff closing some single bridge stops both routes simultaneously."""
    if len(routes) != 2:
        raise ValueError(f"Expected 2 routes, got {len(routes)}.")
    r0, r1 = set(routes[0]), set(routes[1])
    # Explicitly simulate removing every bridge in the area.
    closed_both = False
    for bridge in r0 | r1:
        if bridge in r0 and bridge in r1:
            closed_both = True
            break
    assert closed_both == (len(r0 & r1) >= 1)
    return closed_both


def oracle_world_bits(roads: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical 3-bit closure pattern in (北, 中央, 南) order."""
    by_area = {entry["area"]: entry["routes"] for entry in roads}
    if set(by_area) != set(AREAS):
        raise ValueError(f"Areas mismatch: {sorted(by_area)}")
    bits = []
    for area in AREAS:
        routes = by_area[area]
        closed = oracle_area_closure(routes)
        count = oracle_area_overlap_count(routes)
        if closed != (count >= 1):
            raise AssertionError(f"Oracle disagreement in area {area}.")
        bits.append("1" if closed else "0")
    return "".join(bits)


def _canonical_route_pair_key(routes: Sequence[Sequence[str]]) -> tuple:
    """Canonicalize two bridge sequences invariant to bridge IDs, route order, and reversal."""
    def encode(seq_a: Sequence[str], seq_b: Sequence[str]) -> tuple:
        mapping: dict[str, int] = {}
        out_a, out_b = [], []
        for b in seq_a:
            if b not in mapping:
                mapping[b] = len(mapping)
            out_a.append(mapping[b])
        for b in seq_b:
            if b not in mapping:
                mapping[b] = len(mapping)
            out_b.append(mapping[b])
        return (tuple(out_a), tuple(out_b))

    r0, r1 = list(routes[0]), list(routes[1])
    candidates = [
        encode(r0, r1),
        encode(list(reversed(r0)), r1),
        encode(r0, list(reversed(r1))),
        encode(list(reversed(r0)), list(reversed(r1))),
        encode(r1, r0),
        encode(list(reversed(r1)), r0),
        encode(r1, list(reversed(r0))),
        encode(list(reversed(r1)), list(reversed(r0))),
    ]
    return min(candidates)


def canonical_map_signature(
    roads: Sequence[Mapping[str, Any]],
    include_area_names: bool = False,
) -> str:
    """Return SHA-256 hex digest of a bridge map invariant to ID renaming and shuffling."""
    items = []
    for entry in roads:
        key = _canonical_route_pair_key(entry["routes"])
        if include_area_names:
            items.append((entry["area"], key))
        else:
            items.append(key)
    items.sort()
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_table_signature(
    s: int,
    f: Mapping[int, int] | Sequence[int],
    g: Mapping[int, int] | Sequence[int],
) -> str:
    """Return SHA-256 hex digest of a duplex (s, f, g) instance."""
    f_list = [f[i] for i in range(len(f))] if isinstance(f, Mapping) else list(f)
    g_list = [g[i] for i in range(len(g))] if isinstance(g, Mapping) else list(g)
    payload = json.dumps({"s": int(s), "f": f_list, "g": g_list}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_disjoint_splits(
    splits: Mapping[str, Iterable[str]],
    label: str = "parent_id",
) -> dict[str, Any]:
    """Assert zero overlap of identifiers across named dataset splits."""
    sets: dict[str, set[str]] = {name: set(values) for name, values in splits.items()}
    names = list(sets.keys())
    overlaps: dict[str, int] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = sets[a] & sets[b]
            key = f"{a}__{b}"
            overlaps[key] = len(inter)
            if inter:
                sample = sorted(inter)[:5]
                raise ValueError(
                    f"Split overlap on {label} between {a} and {b}: "
                    f"{len(inter)} items (sample={sample})."
                )
    return {
        "label": label,
        "counts": {name: len(s) for name, s in sets.items()},
        "overlaps": overlaps,
    }


def check_structural_overlap(
    split_signatures: Mapping[str, Iterable[str]],
    label: str = "structure_signature",
) -> dict[str, Any]:
    """Assert zero structural-signature overlap across named splits."""
    return check_disjoint_splits(split_signatures, label=label)


def check_bridge_id_disjointness(
    split_worlds: Mapping[str, Iterable[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Assert bridge IDs do not leak across splits."""
    split_bids: dict[str, set[str]] = {}
    for name, worlds in split_worlds.items():
        bids: set[str] = set()
        for w in worlds:
            for road in w["roads"]:
                for route in road["routes"]:
                    bids.update(route)
        split_bids[name] = bids
    return check_disjoint_splits(split_bids, label="bridge_id")


def check_no_forbidden_substrings(
    text: str,
    forbidden: Iterable[str],
    context: str = "",
) -> None:
    """Raise ValueError if any forbidden substring appears in text."""
    for token in forbidden:
        if token and token in text:
            raise ValueError(
                f"Forbidden substring {token!r} leaked into {context or 'prompt'}."
            )


def check_button_order_balance(b_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize and verify balance of ['いいえ', 'はい'] vs ['はい', 'いいえ']."""
    overall: Counter[tuple[str, ...]] = Counter()
    by_area_q: dict[tuple[str, str], Counter[tuple[str, ...]]] = {}
    for row in b_rows:
        btns = tuple(row["buttons"])
        overall[btns] += 1
        key = (row["area"], row["question"])
        by_area_q.setdefault(key, Counter())[btns] += 1
    return {
        "overall": {"|".join(k): v for k, v in sorted(overall.items())},
        "by_area_question": {
            f"{a}::{q}": {"|".join(k): v for k, v in sorted(c.items())}
            for (a, q), c in sorted(by_area_q.items())
        },
        "balanced_overall": len(set(overall.values())) == 1 and len(overall) == 2,
    }

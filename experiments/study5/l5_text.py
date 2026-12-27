"""Fixed Japanese prompts, deterministic rule texts, and independent recovery for L5 (CPU-only)."""
from __future__ import annotations

import re
from typing import Any

from experiments.study5.data_h5_l5 import (
    AREAS,
    ID_PATTERNS,
    audit_no_leak_in_sender_prompt,
    brute_force_closures,
    canonical_roads_by_area,
    shared_bridge_count,
)

# Exact instructions from protocol/communication.md (no question, no IDs, no token limit stated).
INSTRUCTION_FREE = "この地図を見ていない相手が後で質問に答えられるように、地図の内容を日本語で説明してください。"
INSTRUCTION_SPECIFIED = "各区画について、2本の経路で橋を通る順序と、両方の経路で使う橋を日本語で説明してください。"
INSTRUCTION_LATENT = "以下の道路地図を読み取り、後で任意の区画について質問されても答えられるように内部に保持してください。"

TERMS = {
    "有無": ("なし", "あり"),
    "本数": ("零本", "一本", "二本"),
}
BRIDGE_RE = ID_PATTERNS["bridge_id"]


def format_map_text(roads: list[dict[str, Any]]) -> str:
    """Format sender_A roads deterministically with no IDs, questions, or counts."""
    lines = []
    for entry in roads:
        area = entry["area"]
        for i, route in enumerate(entry["routes"], 1):
            lines.append(f"{area}区画 経路{i}: " + " -> ".join(route))
    return "\n".join(lines)


def build_sender_prompt(roads: list[dict[str, Any]], mode: str) -> str:
    """Build sender prompt for 'free', 'specified', or 'latent' and audit zero leakage."""
    if mode == "free":
        instr = INSTRUCTION_FREE
    elif mode == "specified":
        instr = INSTRUCTION_SPECIFIED
    elif mode == "latent":
        instr = INSTRUCTION_LATENT
    else:
        raise ValueError(f"未知の送信モードです: {mode}")
    prompt = f"{instr}\n\n{format_map_text(roads)}"
    audit_no_leak_in_sender_prompt(prompt)
    return prompt


def build_receiver_question_prompt(
    received_text: str | None,
    area: str,
    question: str,
    buttons: list[str],
) -> str:
    """Build receiver prompt AFTER communication freezes (text mode uses received_text)."""
    body = f"届いた情報:\n{received_text}\n\n" if received_text is not None else ""
    return (
        f"{body}質問: {area}区画について、{question}\n"
        f"選択肢:\n0: {buttons[0]}\n1: {buttons[1]}\n"
        f"回答番号（0 または 1）を1文字だけ出力してください。"
    )


def describe_rule_texts(roads: list[dict[str, Any]]) -> dict[str, str]:
    """Generate deterministic Japanese rule texts ('full', 'presence', 'count') from roads only."""
    layout = canonical_roads_by_area(roads)
    full = "".join(
        f"{area}区画の経路{i}では、" + "、".join("橋" + b for b in route) + "の順に渡ります。"
        for area, pair in layout.items()
        for i, route in enumerate(pair, 1)
    )
    texts = {"full": full}
    for key, field in (("presence", "有無"), ("count", "本数")):
        parts = []
        for area, pair in layout.items():
            n = shared_bridge_count(pair)
            if n > 2:
                raise ValueError("定型要約は共通橋0〜2本を前提とします。")
            word = TERMS[field][int(n > 0) if key == "presence" else n]
            parts.append(f"{area}区画の共通橋の{field}は「{word}」です。")
        texts[key] = "".join(parts)
    return texts


def _split_sentences(text: str, expected: int) -> list[str]:
    parts = text.split("。")
    if len(parts) != expected + 1 or parts[-1] != "":
        raise ValueError(f"文の区切りまたは末尾句点が不正です (期待文数={expected})。")
    return parts[:-1]


def recover_map_from_full_text(text: str) -> dict[str, list[list[str]]]:
    """Independently parse a complete rule text back into {area: [route1, route2]}."""
    lines = _split_sentences(text, 6)
    roads = []
    idx = 0
    for area in AREAS:
        pair = []
        for ri in (1, 2):
            found = re.fullmatch(rf"{area}区画の経路{ri}では、橋(.+)の順に渡ります", lines[idx])
            if not found:
                raise ValueError(f"経路記述を解析できません: {lines[idx]!r}")
            route = found.group(1).split("、橋")
            if not all(BRIDGE_RE.fullmatch(b) for b in route):
                raise ValueError(f"解析した橋IDが不正です: {route}")
            pair.append(route)
            idx += 1
        roads.append({"area": area, "routes": pair})
    return canonical_roads_by_area(roads)


def decode_summary_text(text: str, field: str) -> dict[str, int]:
    """Parse '有無' or '本数' summary text into per-area integer codes."""
    lines = _split_sentences(text, 3)
    out: dict[str, int] = {}
    for area, line in zip(AREAS, lines):
        found = re.fullmatch(rf"{area}区画の共通橋の{field}は「(.+)」です", line)
        if not found or found.group(1) not in TERMS[field]:
            raise ValueError(f"要約記述を解析できません: {line!r}")
        out[area] = TERMS[field].index(found.group(1))
    return out


def extract_route_tuples(roads_by_area: dict[str, list[list[str]]]) -> set[tuple[str, int, int, str]]:
    """Return canonical (area, route_index_1based, order_index_1based, bridge_id) tuples."""
    tuples: set[tuple[str, int, int, str]] = set()
    for area in AREAS:
        for ri, route in enumerate(roads_by_area[area], 1):
            for oi, bid in enumerate(route, 1):
                tuples.add((area, ri, oi, bid))
    return tuples


def score_route_tuples(
    gold_by_area: dict[str, list[list[str]]],
    pred_tuples: set[tuple[str, int, int, str]],
) -> dict[str, int]:
    gold = extract_route_tuples(gold_by_area)
    return {
        "route_tuples_recovered": len(gold.intersection(pred_tuples)),
        "route_tuples_total": len(gold),
        "route_tuples_added": len(pred_tuples.difference(gold)),
    }


_ARROW_SPLIT_RE = re.compile(r"\s*(?:->|→|⇒)\s*")
_PARTIAL_BRIDGE_TAIL_RE = re.compile(r"(?:->|→|⇒)\s*(?:B[0-9A-F]{0,7})?$")


def _extract_complete_arrow_chain(segment: str) -> list[str] | None:
    """Return ordered bridge IDs (>= 3) from a complete arrow chain, rejecting truncated tails."""
    cleaned = segment.strip().strip("「」\"'` ")
    # Strip trailing Japanese punctuation or parenthetical notes only if not truncating a bridge ID.
    cleaned = re.sub(r"[。、.,]+$", "", cleaned).strip()
    if "->" not in cleaned and "→" not in cleaned and "⇒" not in cleaned:
        return None
    if _PARTIAL_BRIDGE_TAIL_RE.search(cleaned):
        return None
    parts = _ARROW_SPLIT_RE.split(cleaned)
    bids: list[str] = []
    for part in parts:
        p = part.strip().strip("「」\"'` ")
        # Take exact leading/standalone bridge ID token; reject truncated B[0-9A-F]{1,7}.
        m = re.match(r"^(B[0-9A-F]{8})(?![0-9A-F])", p)
        if not m:
            if re.match(r"^B[0-9A-F]{1,7}(?![0-9A-F])", p):
                return None
            # Reject non-bridge trailing fragments inside a chain.
            return None
        bids.append(m.group(1))
    if len(bids) < 3:
        return None
    return bids


def parse_complete_routes_by_area(text: str) -> dict[str, dict[int, list[str]]]:
    """Parse ordered complete routes (>= 3 bridges) per area across rule, inline, and multiline formats.

    Supports:
    - Fixed rule format: `{area}区画の経路{1|2}では、橋B...、橋B...の順に渡ります`
    - Inline arrow format: `{area}区画 経路{1|2}: B... ->/→ B...` (with optional quotes)
    - Multiline/bulleted format: area heading line -> `経路{1|2}` line -> `- B... ->/→ B...` line
    Ignores incomplete/truncated tails and 2-bridge edge-explanation sub-bullets.
    """
    routes: dict[str, dict[int, list[str]]] = {a: {} for a in AREAS}

    # Pass 1: fixed deterministic rule format.
    for area in AREAS:
        for ri in (1, 2):
            for m in re.finditer(rf"{area}区画の経路{ri}では、橋([^。\n]+)の順に渡ります", text):
                bids = [b.strip() for b in m.group(1).split("、橋")]
                if len(bids) >= 3 and all(BRIDGE_RE.fullmatch(b) for b in bids):
                    routes[area].setdefault(ri, bids)

    # Pass 2: line-by-line stateful parser for inline and hierarchical arrow formats.
    current_area: str | None = None
    current_route: int | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Strip leading markdown list markers / quotes for header matching.
        norm = re.sub(r"^(?:[-*・•]+|\d+[.)．、])\s*", "", line).strip()
        norm_no_md = norm.replace("**", "").strip("「」\"'` ")

        # Detect district heading or explicit district mention (ignore sentences mentioning >1 district).
        found_areas = [a for a in AREAS if f"{a}区画" in norm_no_md]
        if len(found_areas) == 1:
            new_area = found_areas[0]
            if new_area != current_area:
                current_area = new_area
                current_route = None

        # Detect route marker on this line (e.g. `経路1:`, `**経路2**:`, `中央区画 経路1: ...`).
        rm = re.search(r"経路\s*([12１２])", norm_no_md)
        if rm:
            current_route = 1 if rm.group(1) in ("1", "１") else 2
            after = norm_no_md[rm.end():]
            after = re.sub(r"^\s*[:：]\s*", "", after).strip()
            if current_area is not None and after:
                chain = _extract_complete_arrow_chain(after)
                if chain is not None:
                    routes[current_area].setdefault(current_route, chain)
            continue

        # Continuation bullet/chain line immediately under (current_area, current_route).
        if current_area is not None and current_route is not None:
            if norm_no_md.startswith("B") and ("->" in norm_no_md or "→" in norm_no_md or "⇒" in norm_no_md):
                chain = _extract_complete_arrow_chain(norm_no_md)
                if chain is not None:
                    routes[current_area].setdefault(current_route, chain)

    return routes


def extract_route_tuples_from_text(text: str) -> set[tuple[str, int, int, str]]:
    """Extract (area, route_index_1based, order_index_1based, bridge_id) across supported formats."""
    found_tuples: set[tuple[str, int, int, str]] = set()
    parsed = parse_complete_routes_by_area(text)
    for area in AREAS:
        for ri, bids in parsed[area].items():
            for oi, bid in enumerate(bids, 1):
                found_tuples.add((area, ri, oi, bid))
    return found_tuples


def independent_answer_from_full_text(text: str, area: str, question_kind: str) -> bool:
    """Answer basic_0, basic_1, or extra from full rule text using brute-force closures."""
    layout = recover_map_from_full_text(text)
    (crit_any, surv_all), _, num_crit = brute_force_closures(layout[area])
    if question_kind == "basic_0":
        return crit_any
    if question_kind == "basic_1":
        return surv_all
    if question_kind == "extra":
        return num_crit >= 2
    raise ValueError(f"未知の question_kind です: {question_kind}")


def build_missing_fact_clause(area: str, shared_n: int) -> str:
    word = TERMS["本数"][shared_n]
    return f"補足:{area}区画の共通橋は「{word}」です。"


def build_irrelevant_clause(target_text: str) -> str:
    """Return an irrelevant Japanese filler sentence matching exact UTF-8 byte length of target_text."""
    target_bytes = len(target_text.encode("utf-8"))
    # Build exact UTF-8 byte length using neutral Japanese characters (3 bytes each) + ASCII spaces (1 byte) only if needed.
    prefix = "参考:"
    suffix = "。"
    rem = target_bytes - len(prefix.encode("utf-8")) - len(suffix.encode("utf-8"))
    if rem < 0:
        raise ValueError("無関連追記の目標バイト長が短すぎます。")
    unit = "気温は穏やかです天気は晴れです道路は乾燥しています"
    filler_chars: list[str] = []
    cur = 0
    ui = 0
    while cur + 3 <= rem:
        ch = unit[ui % len(unit)]
        filler_chars.append(ch)
        cur += len(ch.encode("utf-8"))
        ui += 1
    while cur < rem:
        filler_chars.append(" ")
        cur += 1
    out = prefix + "".join(filler_chars) + suffix
    assert len(out.encode("utf-8")) == target_bytes
    return out


def append_fact_and_irrelevant(base_text: str, area: str, shared_n: int) -> tuple[str, str]:
    """Return (with_missing_fact, with_irrelevant_same_bytes) appended to base_text."""
    fact = build_missing_fact_clause(area, shared_n)
    irr = build_irrelevant_clause(fact)
    return base_text + fact, base_text + irr

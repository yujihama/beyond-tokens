"""CPU-side L5 protocol helpers: limits, prefix-truncation check, blind dual fact extractors, CSV aggregation."""
from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from experiments.study5.data_h5_l5 import AREAS, canonical_roads_by_area, shared_bridge_count
from experiments.study5.l5_text import (
    extract_route_tuples_from_text,
    parse_complete_routes_by_area,
    score_route_tuples,
)

L5_TOKEN_LIMITS: tuple[int, int, int, int] = (32, 128, 512, 2048)
L5_DECODING_SETTINGS: dict[str, Any] = {"do_sample": False}

L5_EXTRACTOR_V1 = "l5_auto_blind_v1"
L5_EXTRACTOR_V2 = "l5_auto_blind_v2"
L5_EXTRACTOR_V3 = "l5_auto_blind_v3"
SUPPORTED_EXTRACTOR_VERSIONS: tuple[str, str, str] = (
    L5_EXTRACTOR_V1,
    L5_EXTRACTOR_V2,
    L5_EXTRACTOR_V3,
)

_NUM_MAP = {
    "0": 0, "０": 0, "零": 0, "ゼロ": 0, "なし": 0, "無い": 0, "ない": 0, "ありません": 0,
    "1": 1, "１": 1, "一": 1, "ひとつ": 1, "一つ": 1,
    "2": 2, "２": 2, "二": 2, "ふたつ": 2, "二つ": 2,
}


def check_prefix_truncation_match(
    long_token_ids: Sequence[int],
    short_token_ids: Sequence[int],
    limit: int,
    eos_token_id: int | None = None,
) -> dict[str, Any]:
    """Compare the first `limit` generated tokens of a long run with a short-limit greedy run."""
    long_prefix = list(long_token_ids[:limit])
    short_seq = list(short_token_ids)
    # Strip trailing EOS from both when comparing body tokens up to `limit`.
    if eos_token_id is not None:
        while long_prefix and long_prefix[-1] == eos_token_id:
            long_prefix.pop()
        while short_seq and short_seq[-1] == eos_token_id:
            short_seq.pop()
    exact_match = long_prefix == short_seq
    first_diff = None
    if not exact_match:
        for i in range(min(len(long_prefix), len(short_seq))):
            if long_prefix[i] != short_seq[i]:
                first_diff = i
                break
        if first_diff is None:
            first_diff = min(len(long_prefix), len(short_seq))
    return {
        "limit": limit,
        "long_prefix_len": len(long_prefix),
        "short_len": len(short_seq),
        "exact_match": exact_match,
        "first_diff_index": first_diff,
    }


def _normalize_count_val(raw: str) -> int | str:
    s = raw.strip()
    if s in _NUM_MAP:
        return _NUM_MAP[s]
    return "不明"


def _resolve_candidates(found: list[int]) -> tuple[int | str, str]:
    if not found:
        return "不明", "該当記載なし"
    uniq = sorted(set(found))
    if len(uniq) > 1:
        return "矛盾", f"複数値検出:{uniq}"
    return uniq[0], f"抽出値:{uniq[0]}"


_SHARED_BRIDGE_ANCHOR = (
    r"(?:共通する橋|共通橋|両方の?経路(?:で|に)?(?:使う|通る|共通する)橋|重複する橋|同じ橋)"
    r"(?:の本数|の数|の有無)?"
)
_EXACT_COUNT_SUFFIX = r"(?!以上|未満|以下|超|ほど|程度|前後|ではない|ではありません|じゃありません|じゃない|でない)"
_UNCERTAIN_OR_QUESTION_RE = re.compile(
    r"(?:かもしれません|かもしれない|かも|可能性|でしょうか|ですか|ますか|ですかね|かな[。！？?]?$"
    r"|または|もしくは|あるいは|それとも|どちら|いずれか|推測|おそらく|恐らく|思われ|と思|たぶん|多分"
    r"|とは限らない|とは言えない|[?？]"
    r"|[0-2０-２零一二]\s*本?\s*か\s*[0-2０-２零一二]\s*本"
    r"|[0-2０-２]\s*[〜～\-–—]\s*[0-2０-２]"
    r"|(?:約|およそ|ほぼ)\s*[0-2０-２零一二]\s*本"
    r"|[0-2０-２零一二]\s*本?(?:以上|以下|未満|超|ほど|程度|前後)"
    r"|[0-2０-２零一二]\s*本?(?:ではない|ではありません|じゃありません|じゃない|でない))"
)
_EXPLICIT_NEG_COUNT_RE = re.compile(
    r"(?:[0-2０-２零一二]\s*本?|なし|零本|ゼロ|「[^」]+」)\s*(?:では|じゃ)?(?:ありません|ない)"
)
_BRIDGE_ID_RE = re.compile(r"B[0-9A-F]{8}")


def _split_area_clauses(text: str) -> list[str]:
    """Split text into sentence/line clauses and sub-clauses separated at district transitions."""
    raw_clauses = [c.strip() for c in re.split(r"[。\n]+", text) if c.strip()]
    out: list[str] = []
    area_look = re.compile(r"(?=(?:北|中央|南)区画)")
    for rc in raw_clauses:
        parts = [p.strip() for p in area_look.split(rc) if p.strip()]
        out.extend(parts if parts else [rc])
    return out


def _is_uncertain_or_negated_count_clause(clause: str) -> bool:
    """Return True if a clause expresses negation, range, hedging, disjunction, or a question."""
    if _UNCERTAIN_OR_QUESTION_RE.search(clause):
        return True
    if _EXPLICIT_NEG_COUNT_RE.search(clause):
        return True
    return False


def _extract_shared_bridge_id_list_count(clause: str, *, scope_parentheses: bool = True) -> int | None:
    """Count distinct bridge IDs listed explicitly as shared bridges in a single affirmative clause."""
    if _is_uncertain_or_negated_count_clause(clause):
        return None
    if re.search(r"経路[12１２]|->", clause):
        return None
    am = re.search(_SHARED_BRIDGE_ANCHOR, clause)
    if not am:
        return None
    tail = clause[am.end():].lstrip()
    if not re.match(r"^(?:は|が|:|：)", tail):
        return None
    if scope_parentheses:
        pm = re.match(
            r"^(?:は|が|:|：)\s*(?:「?(?:零|一|二|[0-2０-２])本?」?\s*)?[（(]([^）)]*)[）)]",
            tail,
        )
        if pm is not None:
            bids = _BRIDGE_ID_RE.findall(pm.group(1))
            if not bids:
                return None
            return len(set(bids))
    bids = _BRIDGE_ID_RE.findall(tail)
    if not bids:
        return None
    return len(set(bids))


def _parse_complete_routes_for_area(text: str, area: str) -> dict[int, set[str]]:
    """Extract complete route bridge sets (length >= 3) for `area` across rule, inline, and multiline formats."""
    parsed = parse_complete_routes_by_area(text)
    out: dict[int, set[str]] = {}
    for ri, bids in parsed[area].items():
        if len(bids) >= 3:
            out[ri] = set(bids)
    return out


def _extract_clause_count(clause: str) -> tuple[int | None, str]:
    """Parse an explicit shared-bridge count or explicit zero from a single affirmative clause."""
    if _is_uncertain_or_negated_count_clause(clause):
        return None, ""
    # Skip route-listing clauses to avoid reading route indices/lengths as shared counts.
    if re.search(r"経路[12１２]", clause):
        return None, ""
    anchor_pat = re.compile(_SHARED_BRIDGE_ANCHOR)
    absence_after_pat = re.compile(
        r"^(?:は|が|:|：)\s*(?:「?(?:なし|零本)」?|ゼロ|ありません|存在しません|ない|0本|０本)"
        r"(?!以上|以下|未満|超|では|じゃ)"
    )
    count_after_pat = re.compile(
        rf"^(?:は|が|:|：)?\s*(?:「(零|一|二|0|1|2|０|１|２)本?」|(零|一|二|0|1|2|０|１|２)本){_EXACT_COUNT_SUFFIX}"
    )
    hits: list[int] = []
    evs: list[str] = []
    for am in anchor_pat.finditer(clause):
        tail = clause[am.end():].lstrip()
        if absence_after_pat.match(tail):
            hits.append(0)
            evs.append(clause)
            continue
        cm = count_after_pat.match(tail)
        if cm:
            raw = cm.group(1) or cm.group(2)
            v = _normalize_count_val(raw)
            if isinstance(v, int):
                hits.append(v)
                evs.append(clause)
                continue
        id_cnt = _extract_shared_bridge_id_list_count(clause)
        if id_cnt is not None:
            hits.append(id_cnt)
            evs.append(clause)
    if not hits:
        return None, ""
    if len(set(hits)) > 1:
        return -1, "; ".join(dict.fromkeys(evs))  # sentinel for contradiction
    return hits[0], "; ".join(dict.fromkeys(evs))


def extract_facts_blind_v1(received_text: str) -> tuple[dict[str, int | str], dict[str, str]]:
    """Blind automated extractor #1 (clause-isolated strict regex over explicit count statements).

    Never sees condition, limit, receiver answer, gold answer, or extractor #2.
    Excludes negation, ranges, uncertainty, disjunction, and questions as '不明'.
    Unmentioned districts return '不明' (never assumed 0).
    """
    values: dict[str, int | str] = {}
    evidence: dict[str, str] = {}
    clauses = _split_area_clauses(received_text)
    for area in AREAS:
        hits: list[int] = []
        ev_parts: list[str] = []
        for clause in clauses:
            if f"{area}区画" not in clause:
                continue
            if _is_uncertain_or_negated_count_clause(clause):
                continue
            # Pattern A: fixed rule summary format `{area}区画の共通橋の(?:本数|数|有無)は「{零本|一本|二本|なし}」です。`
            # ('なし' maps to 0 per protocol/communication.md; 'あり' remains '不明'.)
            for m in re.finditer(rf"{area}区画の共通橋の(?:本数|数|有無)は「([^」]+)」", clause):
                token = m.group(1).replace("本", "")
                v = _normalize_count_val(token)
                if isinstance(v, int):
                    hits.append(v)
                    ev_parts.append(m.group(0))
            # Pattern B: free-text count statements anchored directly after a shared-bridge noun phrase.
            for m in re.finditer(
                rf"{area}区画[^。\n]{{0,40}}?{_SHARED_BRIDGE_ANCHOR}[^。\n]{{0,12}}?"
                rf"([0-2０-２零一二])本{_EXACT_COUNT_SUFFIX}",
                clause,
            ):
                if re.search(r"経路[12１２]", m.group(0)):
                    continue
                v = _normalize_count_val(m.group(1))
                if isinstance(v, int):
                    hits.append(v)
                    ev_parts.append(m.group(0))
            # Pattern C: explicit zero statement (never silence!)
            for m in re.finditer(
                rf"{area}区画[^。\n]{{0,40}}?{_SHARED_BRIDGE_ANCHOR}(?:は|が)"
                rf"(?:ありません|存在しません|ない|なし|0本|０本|零本|ゼロ|「なし」|「零本」)",
                clause,
            ):
                hits.append(0)
                ev_parts.append(m.group(0))
        val, status = _resolve_candidates(hits)
        values[area] = val
        evidence[area] = "; ".join(dict.fromkeys(ev_parts)) if ev_parts else status
    return values, evidence


def extract_facts_blind_v2(received_text: str) -> tuple[dict[str, int | str], dict[str, str]]:
    """Blind automated extractor #2 (independent route-set & shared-bridge-ID clause parser).

    Parses clause-by-clause per district: checks complete route bridge lists (rule or arrow
    format, computing intersection ONLY if both complete routes are present), explicit
    shared-bridge ID enumerations, and explicit exact count statements. Rejects negation,
    ranges, uncertainty, disjunction, and questions as '不明'.
    """
    clauses = _split_area_clauses(received_text)
    explicit_hits: dict[str, list[int]] = {a: [] for a in AREAS}
    ev_map: dict[str, list[str]] = {a: [] for a in AREAS}
    conflict_flag: dict[str, bool] = {a: False for a in AREAS}

    for area in AREAS:
        routes = _parse_complete_routes_for_area(received_text, area)
        if 1 in routes and 2 in routes:
            explicit_hits[area].append(len(routes[1].intersection(routes[2])))
            ev_map[area].append(f"{area}区画の完全2経路交差")
        for clause in clauses:
            if f"{area}区画" not in clause:
                continue
            val, ev = _extract_clause_count(clause)
            if val is None:
                continue
            if val == -1:
                conflict_flag[area] = True
                ev_map[area].append(ev)
            else:
                explicit_hits[area].append(val)
                ev_map[area].append(ev)

    values: dict[str, int | str] = {}
    evidence: dict[str, str] = {}
    for area in AREAS:
        if conflict_flag[area]:
            values[area] = "矛盾"
            evidence[area] = "; ".join(dict.fromkeys(ev_map[area]))
            continue
        val, status = _resolve_candidates(explicit_hits[area])
        values[area] = val
        evidence[area] = "; ".join(dict.fromkeys(ev_map[area])) if ev_map[area] else status
    return values, evidence


def _collect_area_statement_hits(
    received_text: str,
    area: str,
    extractor_version: str = L5_EXTRACTOR_V3,
) -> list[tuple[int, str]]:
    """Collect explicit count/absence/shared-bridge-ID-list hits for `area` from affirmative clauses."""
    area_hits: list[tuple[int, str]] = []
    if extractor_version == L5_EXTRACTOR_V2:
        # Legacy Wave 2 rescoring behavior (first match per clause via continue).
        for clause in _split_area_clauses(received_text):
            if f"{area}区画" not in clause:
                continue
            if _is_uncertain_or_negated_count_clause(clause):
                continue
            m = re.search(rf"{area}区画の共通橋の(?:本数|数|有無)は「(零本|一本|二本|なし)」です", clause)
            if m:
                code = {"零本": 0, "なし": 0, "一本": 1, "二本": 2}[m.group(1)]
                area_hits.append((code, f"定型記述で確定:{m.group(0)}"))
                continue
            id_cnt = _extract_shared_bridge_id_list_count(clause, scope_parentheses=False)
            if id_cnt is not None:
                area_hits.append((id_cnt, f"共有橋ID列挙で確定:{clause}"))
                continue
            m_abs = re.search(
                rf"{area}区画[^。\n]{{0,40}}?{_SHARED_BRIDGE_ANCHOR}(?:は|が)"
                rf"(?:ありません|存在しません|ない|なし|ゼロ|「なし」|「零本」|零本|[0０]本)",
                clause,
            )
            if m_abs:
                area_hits.append((0, f"共通橋なし記述で確定:{m_abs.group(0)}"))
                continue
            m2 = re.search(
                rf"{area}区画[^。\n]{{0,40}}?{_SHARED_BRIDGE_ANCHOR}(?:は|が|:|：)"
                rf"「?(零本|一本|二本|[0-2０-２]本)」?{_EXACT_COUNT_SUFFIX}(?:です|である|[。\n]|$)",
                clause,
            )
            if m2:
                val = _normalize_count_val(m2.group(1).replace("本", ""))
                if isinstance(val, int):
                    area_hits.append((val, f"補足本数記述で確定:{m2.group(0)}"))
        return area_hits

    # v3: never skip ID-list extraction after matching an explicit count/absence in the same clause.
    for clause in _split_area_clauses(received_text):
        if f"{area}区画" not in clause:
            continue
        if _is_uncertain_or_negated_count_clause(clause):
            continue
        m = re.search(rf"{area}区画の共通橋の(?:本数|数|有無)は「(零本|一本|二本|なし)」です", clause)
        if m:
            code = {"零本": 0, "なし": 0, "一本": 1, "二本": 2}[m.group(1)]
            area_hits.append((code, f"定型記述で確定:{m.group(0)}"))
        m_abs = re.search(
            rf"{area}区画[^。\n]{{0,40}}?{_SHARED_BRIDGE_ANCHOR}(?:は|が)"
            rf"(?:ありません|存在しません|ない|なし|ゼロ|「なし」|「零本」|零本|[0０]本)",
            clause,
        )
        if m_abs:
            area_hits.append((0, f"共通橋なし記述で確定:{m_abs.group(0)}"))
        m2 = re.search(
            rf"{area}区画[^。\n]{{0,40}}?{_SHARED_BRIDGE_ANCHOR}(?:は|が|:|：)"
            rf"「?(零本|一本|二本|[0-2０-２]本)」?{_EXACT_COUNT_SUFFIX}(?:です|である|[（(、，,。\n]|$)",
            clause,
        )
        if m2:
            val = _normalize_count_val(m2.group(1).replace("本", ""))
            if isinstance(val, int):
                area_hits.append((val, f"補足本数記述で確定:{m2.group(0)}"))
        id_cnt = _extract_shared_bridge_id_list_count(clause)
        if id_cnt is not None:
            area_hits.append((id_cnt, f"共有橋ID列挙で確定:{clause}"))
    return area_hits


def adjudicate_facts_v3(
    received_text: str,
    area: str,
    v1: int | str,
    v2: int | str,
    extractor_version: str = L5_EXTRACTOR_V3,
) -> tuple[int | str, str]:
    """Independent third automated adjudicator invoked on disagreements or bridge/presence cues.

    - extractor_version='l5_auto_blind_v3' (default): contradiction-first precedence; checks
      v1/v2 contradictions and conflicts between route intersection and explicit/enumerated counts
      BEFORE returning the route intersection.
    - extractor_version='l5_auto_blind_v2': preserves Wave 2 rescoring branch for audit reproducibility.
    """
    if extractor_version == L5_EXTRACTOR_V1:
        raise RuntimeError(
            "l5_auto_blind_v1 は主集計記録版のため旧正規表現を保持していません。"
        )
    if extractor_version not in (L5_EXTRACTOR_V2, L5_EXTRACTOR_V3):
        raise ValueError(f"未知の extractor_version です: {extractor_version!r}")

    routes = _parse_complete_routes_for_area(received_text, area)
    derived = len(routes[1].intersection(routes[2])) if (1 in routes and 2 in routes) else None

    if extractor_version == L5_EXTRACTOR_V2:
        # Legacy Wave 2 rescoring behavior (kept solely for reproducibility when explicitly requested).
        if derived is not None:
            if isinstance(v1, int) and v1 != derived:
                return "矛盾", f"完全経路交差({derived})と抽出1({v1})が矛盾"
            if isinstance(v2, int) and v2 != derived:
                return "矛盾", f"完全経路交差({derived})と抽出2({v2})が矛盾"
            return derived, f"完全経路2本の橋ID集合交差で確定:{derived}"
        if v1 == "矛盾" or v2 == "矛盾":
            return "矛盾", f"矛盾検出を優先(v1={v1}, v2={v2})"
        area_hits = _collect_area_statement_hits(received_text, area, extractor_version=L5_EXTRACTOR_V2)
        if not area_hits:
            return "不明", f"第三自動抽出器でも一意確定不可(v1={v1}, v2={v2})"
        uniq_vals = sorted({v for v, _ in area_hits})
        if len(uniq_vals) > 1:
            return "矛盾", f"第三自動抽出器で複数値矛盾:{uniq_vals}"
        return area_hits[0]

    # v3: contradiction-first precedence!
    if v1 == "矛盾" or v2 == "矛盾":
        return "矛盾", f"矛盾検出を優先(v1={v1}, v2={v2})"

    area_hits = _collect_area_statement_hits(received_text, area, extractor_version=L5_EXTRACTOR_V3)
    uniq_vals = sorted({v for v, _ in area_hits})
    if len(uniq_vals) > 1:
        return "矛盾", f"第三自動抽出器で明示・列挙値が複数矛盾:{uniq_vals}"

    if derived is not None:
        if isinstance(v1, int) and v1 != derived:
            return "矛盾", f"完全経路交差({derived})と抽出1({v1})が矛盾"
        if isinstance(v2, int) and v2 != derived:
            return "矛盾", f"完全経路交差({derived})と抽出2({v2})が矛盾"
        if uniq_vals and uniq_vals[0] != derived:
            return "矛盾", f"完全経路交差({derived})と明示・列挙記述({uniq_vals[0]})が矛盾"
        return derived, f"完全経路2本の橋ID集合交差で確定:{derived}"

    if not area_hits:
        return "不明", f"第三自動抽出器でも一意確定不可(v1={v1}, v2={v2})"
    return area_hits[0]


def review_received_text_blind(
    received_text: str,
    gold_roads: Sequence[Mapping[str, Any]] | None = None,
    extractor_version: str = L5_EXTRACTOR_V3,
) -> dict[str, Any]:
    """Run blind dual automated extractors + third adjudicator on received_text only.

    Gold roads are referenced strictly AFTER final_values are frozen!
    """
    if extractor_version == L5_EXTRACTOR_V1:
        raise RuntimeError(
            "l5_auto_blind_v1 は主集計記録版のため旧正規表現を保持していません。"
        )
    if extractor_version not in (L5_EXTRACTOR_V2, L5_EXTRACTOR_V3):
        raise ValueError(f"未知の extractor_version です: {extractor_version!r}")

    r1_vals, r1_ev = extract_facts_blind_v1(received_text)
    r2_vals, r2_ev = extract_facts_blind_v2(received_text)

    targets = list(AREAS)
    disagreements: dict[str, dict[str, Any]] = {}
    adjudicated_values: dict[str, int | str] = {}
    adjudication_reasons: dict[str, str] = {}
    final_values: dict[str, int | str] = {}
    initial_matches = 0

    has_bridge_or_presence = bool(_BRIDGE_ID_RE.search(received_text)) or ("有無は「" in received_text)
    for area in targets:
        v1, v2 = r1_vals[area], r2_vals[area]
        if extractor_version == L5_EXTRACTOR_V3 and v1 == v2:
            initial_matches += 1
            adj_val, adj_reason = adjudicate_facts_v3(
                received_text, area, v1, v2, extractor_version=extractor_version
            )
            if adj_val == "矛盾":
                adjudicated_values[area] = "矛盾"
                adjudication_reasons[area] = adj_reason
                final_values[area] = "矛盾"
            elif isinstance(v1, int) and isinstance(adj_val, int) and adj_val != v1:
                adjudicated_values[area] = "矛盾"
                adjudication_reasons[area] = f"抽出器一致値({v1})と第三自動抽出器({adj_val})が矛盾: {adj_reason}"
                final_values[area] = "矛盾"
            elif v1 == "不明" and adj_val != "不明":
                adjudicated_values[area] = adj_val
                adjudication_reasons[area] = adj_reason
                final_values[area] = adj_val
            else:
                final_values[area] = v1
        elif v1 == v2 and not (v1 == "不明" and has_bridge_or_presence):
            initial_matches += 1
            final_values[area] = v1
        elif v1 == v2 == "不明" and has_bridge_or_presence:
            initial_matches += 1
            adj_val, adj_reason = adjudicate_facts_v3(
                received_text, area, v1, v2, extractor_version=extractor_version
            )
            if adj_val != "不明":
                adjudicated_values[area] = adj_val
                adjudication_reasons[area] = adj_reason
            final_values[area] = adj_val
        else:
            disagreements[area] = {"reviewer_1": v1, "reviewer_2": v2}
            adj_val, adj_reason = adjudicate_facts_v3(
                received_text, area, v1, v2, extractor_version=extractor_version
            )
            adjudicated_values[area] = adj_val
            adjudication_reasons[area] = adj_reason
            final_values[area] = adj_val

    # Freeze complete before scoring against gold_roads.
    correct_after_freeze: int | None = None
    route_stats = {"route_tuples_recovered": None, "route_tuples_total": None, "route_tuples_added": None}
    if gold_roads is not None:
        by_area = canonical_roads_by_area(list(gold_roads))
        correct_after_freeze = sum(
            1 for area in targets
            if isinstance(final_values[area], int) and final_values[area] == shared_bridge_count(by_area[area])
        )
        pred_tuples = extract_route_tuples_from_text(received_text)
        route_stats = score_route_tuples(by_area, pred_tuples)

    return {
        "extractor_version": extractor_version,
        "targets": targets,
        "reviewer_1_values": r1_vals,
        "reviewer_1_evidence": r1_ev,
        "reviewer_2_values": r2_vals,
        "reviewer_2_evidence": r2_ev,
        "initial_matches": initial_matches,
        "disagreements": disagreements or None,
        "adjudicated_values": adjudicated_values or None,
        "adjudication_reasons": adjudication_reasons or None,
        "final_values": final_values,
        "correct_after_freeze": correct_after_freeze,
        "n_facts": len(targets),
        "route_tuples_recovered": route_stats["route_tuples_recovered"],
        "route_tuples_total": route_stats["route_tuples_total"],
        "route_tuples_added": route_stats["route_tuples_added"],
    }


def write_l5_paired_csv(
    parent_rows: Sequence[Mapping[str, Any]],
    out_csv: Path,
) -> Path:
    """Write L5 CSV matching scripts/paired_analysis.py L5 schema."""
    required = (
        "parent_id",
        "stratum",
        "latent",
        "short",
        "long",
        "short_tokens",
        "long_tokens",
        "short_facts",
        "long_facts",
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(required)
        seen: set[str] = set()
        for row in sorted(parent_rows, key=lambda r: (str(r["stratum"]), str(r["parent_id"]))):
            pid = str(row["parent_id"])
            if pid in seen:
                raise ValueError(f"L5 CSV の parent_id が重複しています: {pid}")
            seen.add(pid)
            out_vals: list[str] = [pid, str(row["stratum"])]
            for key in required[2:]:
                v = float(row[key])
                if v < 0.0 or (not key.endswith("_tokens") and v > 1.0):
                    raise ValueError(f"{pid} の {key}={v} が範囲外です。")
                out_vals.append(f"{v:.12f}")
            writer.writerow(out_vals)
    return out_csv

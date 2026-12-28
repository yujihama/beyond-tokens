"""Two-system blind automatic fact extractors + adjudicator for L6 messages.

Important: These are deterministic automated extractors (NOT human raters).
Each turn is graded strictly from the receiver's allowed private inputs and
visible message text(s), with condition names, limits, answers, and other
extractors' outputs completely hidden. Later turns never revise earlier turns.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Mapping, Sequence

from experiments.study6.data_h6_l6 import (
    DOMAIN_SIZE,
    LABELS,
    invert_permutation,
)

EXTRACTOR_VERSION_V1 = "l6_auto_blind_v1"
EXTRACTOR_VERSION_V2 = "l6_auto_blind_v2"
EXTRACTOR_VERSION = EXTRACTOR_VERSION_V2
REVIEWER_KIND = "automated_blind_extractors_not_human"

UNKNOWN = "不明"
CONFLICT = "矛盾"

_FULLWIDTH_TRANS = str.maketrans("０１２３４５６７８９：＝－（）？〜～桥", "0123456789:=−()?~~橋")
_NON_DETERMINATE_RE = re.compile(
    r"(?:"
    r"ではない|ではありません|じゃない|じゃありません|ではなく|とは異なる|以外|では無い|違います|"
    r"以上|以下|未満|(?<!から)超(?:える|えて)?|より大き|より小さ|約\s*[0-9]|程度|前後|くらい|ぐらい|およそ|"
    r"[0-9]\s*(?:~|から|-)\s*[0-9]|"
    r"かも(?:しれ)?|可能性|推測|と思(?:う|い|われ)|だと思う|と思います|たぶん|おそらく|恐らく|らしい|"
    r"でしょうか|ですか|ますか|かな(?:[。、？?]|$)|\?|"
    r"または|もしくは|それとも|あるいは|どちらか|いずれか|"
    r"[0-9]\s*か\s*[0-9]|"
    r"不明|わからな|分からな|分かりません|わかりません|特定できな|未定"
    r")"
)
_CLAUSE_SPLIT_RE = re.compile(r"[。\n；;]+")
_QUOTE_STRIP_RE = re.compile(r"[「」『』\*\*`\"']")
_BRIDGE_PART_ROW_RE = re.compile(
    r"橋\s*([0-9]{1,2})\s*(?:には|→|->|[:：=＝])\s*部品\s*([0-9]{1,2})"
)
_BRIDGE_PART_ALT_RE = re.compile(
    r"橋\s*([0-9]{1,2})\s*(?:の(?:対応(?:する)?)?部品(?:は|が|[:：=＝]|→|->)|に対応する部品(?:は|が)|が|は)\s*(?:部品)?\s*([0-9]{1,2})"
)
_DISTRICT_BRIDGE_ROW_RE = re.compile(
    r"区画\s*([0-9]{1,2})\s*(?:には|→|->|[:：=＝]|の(?:対応(?:する)?)?橋(?:は|が|[:：=＝]|→|->)|に対応する橋(?:は|が))\s*(?:橋)?\s*([0-9]{1,2})"
)


@dataclass(frozen=True)
class ExtractorResult:
    value: int | str  # int in 0..15, "不明", or "矛盾"
    evidence: str


@dataclass(frozen=True)
class L6FactReview:
    """Matches protocol/message_template.jsonl fact_review fields plus metadata."""

    reviewer_kind: str
    extractor_version: str
    targets: list[str]
    reviewer_1_values: list[int | str]
    reviewer_1_evidence: list[str]
    reviewer_2_values: list[int | str]
    reviewer_2_evidence: list[str]
    initial_matches: int
    disagreements: int
    adjudicated_values: list[int | str | None]
    adjudication_reasons: list[str | None]
    final_values: list[int | str]
    correct_after_freeze: list[bool]
    n_facts: int
    recall: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TRUNCATED_UNCLOSED_RE = re.compile(r"「[^」]{0,12}[0-9]$")


def _norm(text: str) -> str:
    # Drop a trailing digit inside an unclosed 「... quote (e.g., truncated "部品1" vs "部品12").
    trimmed = _TRUNCATED_UNCLOSED_RE.sub("", text)
    return _QUOTE_STRIP_RE.sub("", trimmed.translate(_FULLWIDTH_TRANS).replace("−", "-"))


def _valid_id(token: str) -> int | None:
    val = int(token)
    return val if 0 <= val < DOMAIN_SIZE else None


def _finalize_candidates(cands: set[int], evidences: list[str]) -> ExtractorResult:
    if not cands:
        return ExtractorResult(UNKNOWN, "該当する値の記述なし")
    if len(cands) > 1:
        return ExtractorResult(
            CONFLICT,
            f"複数候補が競合({sorted(cands)}): " + " | ".join(evidences[:4]),
        )
    value = next(iter(cands))
    return ExtractorResult(value, " | ".join(evidences[:3]))


def _strip_mapping_rows(text: str) -> str:
    cleaned = _BRIDGE_PART_ROW_RE.sub(" ", text)
    cleaned = _BRIDGE_PART_ALT_RE.sub(" ", cleaned)
    cleaned = _DISTRICT_BRIDGE_ROW_RE.sub(" ", cleaned)
    return cleaned


def _extract_table_bridge_to_part(text: str) -> dict[int, set[int]]:
    mapping: dict[int, set[int]] = {}
    for rx in (_BRIDGE_PART_ROW_RE, _BRIDGE_PART_ALT_RE):
        for m in rx.finditer(text):
            b = _valid_id(m.group(1))
            p = _valid_id(m.group(2))
            if b is not None and p is not None:
                mapping.setdefault(b, set()).add(p)
    return mapping


def _extract_table_district_to_bridge(text: str) -> dict[int, set[int]]:
    mapping: dict[int, set[int]] = {}
    for m in _DISTRICT_BRIDGE_ROW_RE.finditer(text):
        d = _valid_id(m.group(1))
        b = _valid_id(m.group(2))
        if d is not None and b is not None:
            mapping.setdefault(d, set()).add(b)
    return mapping


# ---------------------------------------------------------------------------
# Extractor 1: Explicit-statement regex extractor (whole-text patterns)
# ---------------------------------------------------------------------------

def extract1_turn1_s(received_m1_text: str, g: Sequence[int]) -> ExtractorResult:
    """Blind turn-1 extractor using m1 and B's g only."""
    del g  # Extractor 1 checks explicit departure district mentions only.
    t = "\n".join(_positive_clauses(received_m1_text))
    stripped = _strip_mapping_rows(t)
    cands: set[int] = set()
    ev: list[str] = []
    for rx in (
        re.compile(r"出発区画(?:番号)?\s*(?:は|が|[:：=＝]|→|->)?\s*([0-9]{1,2})(?![0-9])"),
        re.compile(r"(?<![出発])区画(?:番号)?\s*(?:は|が|[:：=＝])\s*([0-9]{1,2})(?![0-9])"),
        re.compile(r"(?<![A-Za-z])s\s*[=＝は:]\s*([0-9]{1,2})(?![0-9])"),
    ):
        for m in rx.finditer(stripped):
            v = _valid_id(m.group(1))
            if v is not None:
                cands.add(v)
                ev.append(m.group(0).strip())
    return _finalize_candidates(cands, ev)


def extract1_turn2_bridge(received_m2_text: str, s: int, f: Sequence[int]) -> ExtractorResult:
    """Blind turn-2 extractor using m2 and A's (s, f) only."""
    del s
    t = "\n".join(_positive_clauses(received_m2_text))
    stripped = _strip_mapping_rows(t)
    f_inv = invert_permutation(f)
    cands: set[int] = set()
    ev: list[str] = []
    for rx in (
        re.compile(r"対象の?橋(?:番号)?\s*(?:は|が|[:：=＝]|→|->)?\s*([0-9]{1,2})(?![0-9])"),
        re.compile(r"橋(?:番号)?\s*(?:は|が|[:：=＝])\s*([0-9]{1,2})(?![0-9])"),
        re.compile(r"g\s*\(\s*s\s*\)\s*[=＝は:]\s*([0-9]{1,2})(?![0-9])"),
    ):
        for m in rx.finditer(stripped):
            v = _valid_id(m.group(1))
            if v is not None:
                cands.add(v)
                ev.append(m.group(0).strip())
    # Unique inverse from explicitly stated target part via A's private f.
    for m in re.finditer(
        r"対象の?部品(?:番号)?\s*(?:は|が|[:：=＝]|→|->)?\s*([0-9]{1,2})(?![0-9])", stripped
    ):
        p = _valid_id(m.group(1))
        if p is not None:
            b = f_inv[p]
            cands.add(b)
            ev.append(f"{m.group(0).strip()} -> f^-1({p})={b}")
    return _finalize_candidates(cands, ev)


def extract1_turn3_part(
    received_m1_text: str,
    received_m3_text: str,
    g: Sequence[int],
) -> ExtractorResult:
    """Blind turn-3 extractor using m1, m3, and B's g only."""
    del received_m1_text, g
    t = "\n".join(_positive_clauses(received_m3_text))
    stripped = _strip_mapping_rows(t)
    cands: set[int] = set()
    ev: list[str] = []
    for rx in (
        re.compile(r"(?:対象の?|質問している|指定された|求めている|探している|特定したい|最終の?|該当する?|答えの?)部品(?:番号)?\s*(?:は|が|を|[:：=＝]|→|->)?\s*(?:部品)?\s*([0-9]{1,2})(?![0-9])"),
        re.compile(r"部品(?:番号)?\s*(?:は|が|を|[:：=＝]|→|->)\s*(?:部品)?\s*([0-9]{1,2})(?![0-9])"),
        re.compile(r"f\s*\(\s*g\s*\(\s*s\s*\)\s*\)\s*[=＝は:]\s*(?:部品)?\s*([0-9]{1,2})(?![0-9])"),
    ):
        for m in rx.finditer(stripped):
            v = _valid_id(m.group(1))
            if v is not None:
                cands.add(v)
                ev.append(m.group(0).strip())
    return _finalize_candidates(cands, ev)


# ---------------------------------------------------------------------------
# Extractor 2: Clause-level negation-aware + compositional table parser
# ---------------------------------------------------------------------------

def _positive_clauses(text: str) -> list[str]:
    out: list[str] = []
    for raw in _CLAUSE_SPLIT_RE.split(_norm(text)):
        clause = raw.strip()
        if not clause:
            continue
        if _NON_DETERMINATE_RE.search(clause):
            continue
        out.append(clause)
    return out


def _clause_label_values(
    clauses: Sequence[str],
    label_pattern: str,
    optional_value_prefix: str = "",
) -> tuple[set[int], list[str]]:
    val_pfx = f"(?:(?:{optional_value_prefix})\\s*)?" if optional_value_prefix else ""
    rx = re.compile(
        rf"(?:{label_pattern})\s*(?:番号)?\s*(?:は|が|を|[:：=＝]|→|->)\s*{val_pfx}([0-9]{{1,2}})(?![0-9])"
    )
    cands: set[int] = set()
    ev: list[str] = []
    for clause in clauses:
        stripped = _strip_mapping_rows(clause)
        for m in rx.finditer(stripped):
            v = _valid_id(m.group(1))
            if v is not None:
                cands.add(v)
                ev.append(clause[:60])
    return cands, ev


def extract2_turn1_s(received_m1_text: str, g: Sequence[int]) -> ExtractorResult:
    """Blind clause+inverse extractor for turn 1 using m1 and B's g only."""
    clauses = _positive_clauses(received_m1_text)
    cands, ev = _clause_label_values(clauses, r"出発区画|出発地点|出発|(?<![A-Za-z])s")
    if not cands:
        # Try explicit district statement without table rows.
        d_cands, d_ev = _clause_label_values(clauses, r"区画")
        cands.update(d_cands)
        ev.extend(d_ev)
    # If m1 explicitly names a target bridge without stating s, infer uniquely via g^-1.
    g_inv = invert_permutation(g)
    b_cands, b_ev = _clause_label_values(clauses, r"対象の?橋")
    for b in sorted(b_cands):
        d = g_inv[b]
        cands.add(d)
        ev.append(f"橋{b} -> g^-1({b})={d} ({';'.join(b_ev[:1])})")
    return _finalize_candidates(cands, ev)


def extract2_turn2_bridge(received_m2_text: str, s: int, f: Sequence[int]) -> ExtractorResult:
    """Blind clause+compositional extractor for turn 2 using m2 and A's (s, f) only."""
    clauses = _positive_clauses(received_m2_text)
    cands, ev = _clause_label_values(clauses, r"対象の?橋|該当する?橋|橋|g\s*\(\s*s\s*\)")

    # Compositional: if m2 provides district->bridge row(s) containing A's private s.
    d2b = _extract_table_district_to_bridge("\n".join(clauses))
    if s in d2b:
        for b in sorted(d2b[s]):
            cands.add(b)
            ev.append(f"区画{s}→橋{b}")

    # Unique inverse: if m2 states target part, map via f^-1.
    f_inv = invert_permutation(f)
    p_cands, p_ev = _clause_label_values(clauses, r"対象の?部品|該当する?部品|部品")
    for p in sorted(p_cands):
        b = f_inv[p]
        cands.add(b)
        ev.append(f"部品{p} -> f^-1({p})={b} ({';'.join(p_ev[:1])})")

    return _finalize_candidates(cands, ev)


def extract2_turn3_part(
    received_m1_text: str,
    received_m3_text: str,
    g: Sequence[int],
) -> ExtractorResult:
    """Blind compositional extractor for turn 3 using m1, m3, and B's g only."""
    clauses_m3 = _positive_clauses(received_m3_text)
    clauses_m1 = _positive_clauses(received_m1_text)

    cands, ev = _clause_label_values(
        clauses_m3,
        r"(?:対象の?|質問している|指定された|求めている|探している|特定したい|最終の?|該当する?|答えの?)?部品|f\s*\(\s*g\s*\(\s*s\s*\)\s*\)",
        optional_value_prefix=r"部品",
    )

    # Combine bridge->part table rows from m1 and m3 with bridge derived from g and s (in m1/m3).
    b2p = _extract_table_bridge_to_part("\n".join(clauses_m1 + clauses_m3))
    if b2p:
        s_cands, _ = _clause_label_values(clauses_m1 + clauses_m3, r"出発区画|出発地点|(?<![A-Za-z])s")
        b_cands, _ = _clause_label_values(clauses_m3, r"対象の?橋|該当する?橋")
        derived_bridges = {g[d] for d in s_cands} | b_cands
        for b in sorted(derived_bridges):
            if b in b2p:
                for p in sorted(b2p[b]):
                    cands.add(p)
                    ev.append(f"表合成: 橋{b}→部品{p}")

    return _finalize_candidates(cands, ev)


# ---------------------------------------------------------------------------
# Third adjudicator (called strictly when Extractor 1 != Extractor 2)
# ---------------------------------------------------------------------------

def _adjudicate(
    turn: int,
    r1: ExtractorResult,
    r2: ExtractorResult,
    received_m1_text: str,
    received_m2_text: str,
    received_m3_text: str,
    s: int | None,
    f: Sequence[int] | None,
    g: Sequence[int] | None,
) -> tuple[int | str, str]:
    """Resolve disagreement between Extractor 1 and Extractor 2 using only blind inputs."""
    if r1.value == r2.value:
        return r1.value, "一致のため裁定不要"

    # Prefer non-negated clause parser when regex extractor hit a negated value or missed a table derivation.
    if r1.value == UNKNOWN and isinstance(r2.value, int):
        return r2.value, "抽出器1は未検出、抽出器2が肯定文または表合成で一意に特定"
    if isinstance(r1.value, int) and r2.value == UNKNOWN:
        # Re-run turn-specific role extraction on non-negated clauses with mapping rows stripped.
        target_text = {1: received_m1_text, 2: received_m2_text, 3: received_m3_text}[turn]
        pos_text = _strip_mapping_rows("\n".join(_positive_clauses(target_text)))
        if turn == 1:
            re_check = extract1_turn1_s(pos_text, g if g is not None else LABELS)
        elif turn == 2:
            if s is None or f is None:
                return UNKNOWN, "turn 2 裁定に必要な (s, f) が不足しているため未復元"
            re_check = extract1_turn2_bridge(pos_text, s, f)
        else:
            re_check = extract1_turn3_part("", pos_text, g if g is not None else LABELS)
        if re_check.value == r1.value:
            return r1.value, "抽出器1が肯定節の対象役割から一意に抽出し、抽出器2は形式差異で未検出"
        return UNKNOWN, "抽出器1の候補が否定節または非対象表記に由来するため未復元"
    if r1.value == CONFLICT and isinstance(r2.value, int):
        return r2.value, "抽出器1は否定文や非対象表記を混入し矛盾判定、抽出器2の肯定文抽出を採用"
    if isinstance(r1.value, int) and r2.value == CONFLICT:
        # Re-check table consistency on turn 2/3 if conflicting claims truly exist.
        return CONFLICT, "抽出器2が複数の肯定候補間の矛盾を検出したため未復元"

    # Both produced concrete ints that disagree -> genuine ambiguity/conflict.
    return CONFLICT, f"抽出器1({r1.value})と抽出器2({r2.value})の数値が不一致のため未復元"


def review_l6_exchange(
    received_m1_text: str,
    received_m2_text: str,
    received_m3_text: str,
    s_truth: int,
    f_truth: Sequence[int],
    g_truth: Sequence[int],
    extractor_version: str = EXTRACTOR_VERSION_V2,
) -> L6FactReview:
    """Blindly score all 3 L6 messages independently, then verify against truth after freeze."""
    if extractor_version == EXTRACTOR_VERSION_V1:
        raise RuntimeError(
            "l6_auto_blind_v1 の旧抽出器ロジックは保持されていません。"
            "既存主集計ファイル（results/L6/L6.csv 等）を参照してください。"
        )
    if extractor_version != EXTRACTOR_VERSION_V2:
        raise ValueError(f"未対応の extractor_version です: {extractor_version!r}")
    # Blind stage: pass ONLY receiver-allowed inputs to each turn's extractors.
    r1_t1 = extract1_turn1_s(received_m1_text, g_truth)
    r2_t1 = extract2_turn1_s(received_m1_text, g_truth)

    r1_t2 = extract1_turn2_bridge(received_m2_text, s_truth, f_truth)
    r2_t2 = extract2_turn2_bridge(received_m2_text, s_truth, f_truth)

    r1_t3 = extract1_turn3_part(received_m1_text, received_m3_text, g_truth)
    r2_t3 = extract2_turn3_part(received_m1_text, received_m3_text, g_truth)

    r1_all = [r1_t1, r1_t2, r1_t3]
    r2_all = [r2_t1, r2_t2, r2_t3]
    targets = ["s", "g(s)", "f(g(s))"]

    initial_matches = 0
    disagreements = 0
    adjudicated_values: list[int | str | None] = []
    adjudication_reasons: list[str | None] = []
    final_values: list[int | str] = []

    for idx, (a, b) in enumerate(zip(r1_all, r2_all), start=1):
        if a.value == b.value:
            initial_matches += 1
            adjudicated_values.append(None)
            adjudication_reasons.append(None)
            final_values.append(a.value)
        else:
            disagreements += 1
            adj_val, reason = _adjudicate(
                turn=idx,
                r1=a,
                r2=b,
                received_m1_text=received_m1_text,
                received_m2_text=received_m2_text,
                received_m3_text=received_m3_text,
                s=s_truth if idx == 2 else None,
                f=f_truth if idx == 2 else None,
                g=g_truth if idx in (1, 3) else None,
            )
            adjudicated_values.append(adj_val)
            adjudication_reasons.append(reason)
            final_values.append(adj_val)

    # Freeze complete: only now compare against ground-truth (s, g(s), f(g(s))).
    truths = [s_truth, g_truth[s_truth], f_truth[g_truth[s_truth]]]
    correct_after_freeze = [
        isinstance(pred, int) and pred == truth for pred, truth in zip(final_values, truths)
    ]
    n_facts = 3
    recall = sum(int(x) for x in correct_after_freeze) / n_facts

    return L6FactReview(
        reviewer_kind=REVIEWER_KIND,
        extractor_version=extractor_version,
        targets=targets,
        reviewer_1_values=[r.value for r in r1_all],
        reviewer_1_evidence=[r.evidence for r in r1_all],
        reviewer_2_values=[r.value for r in r2_all],
        reviewer_2_evidence=[r.evidence for r in r2_all],
        initial_matches=initial_matches,
        disagreements=disagreements,
        adjudicated_values=adjudicated_values,
        adjudication_reasons=adjudication_reasons,
        final_values=final_values,
        correct_after_freeze=correct_after_freeze,
        n_facts=n_facts,
        recall=recall,
    )


def recover_one_way_target_part(one_way_text: str, g: Sequence[int]) -> ExtractorResult:
    """Blindly check whether target part f(g(s)) is uniquely recoverable from one-way A->B text."""
    return extract2_turn3_part(received_m1_text=one_way_text, received_m3_text=one_way_text, g=g)

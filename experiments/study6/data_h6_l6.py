"""Bidirectional task data generator and isolation checks for H6 and L6.

Pure Python standard library module (CPU only). Generates disjoint splits of
parent cases where Agent A holds (s, f) and Agent B holds g, with target part
f(g(s)) and post-communication 8-part subset / complement questions.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
DATA_GENERATOR_VERSION = "study6_data_v1"
PROMPT_VERSION = "h6_l6_prompt_v1"

DOMAIN_SIZE = 16
LABELS = tuple(range(DOMAIN_SIZE))
SUBSET_SIZE = DOMAIN_SIZE // 2
BUTTON_LABELS = ("A", "B")

DEFAULT_SPLIT_SIZES = {
    "train": 2048,
    "dev": 256,
    "eval_h6": 512,
    "eval_l6": 512,
}

# Fixed seeds distinct from pilot/duplex_control.py (613, 907, 1051).
DEFAULT_SEEDS = {
    "train": 260101,
    "dev": 260201,
    "eval_h6": 260301,
    "eval_l6": 260401,
    "question_offset": 10000,
    "donor_offset": 20000,
}

# Exact instruction texts from protocol/communication.md.
L6_INSTRUCTION_TURN1 = (
    "受け手が自分の対応表を使えるように、あなたが持つ出発区画と対応表の情報を日本語で伝えてください。"
)
L6_INSTRUCTION_TURN2 = (
    "届いた説明とあなたの対応表を使い、相手が部品を特定するための情報を日本語で返してください。"
)
L6_INSTRUCTION_TURN2_PRECOMMITTED = (
    "あなたの対応表を使い、相手が部品を特定するための情報を日本語で返してください。"
)
L6_INSTRUCTION_TURN3 = (
    "返信とあなたの入力から分かることを、受け手が対象の部品を特定できるように日本語で伝えてください。"
)

LATENT_ROLE_TURN1 = (
    "あなたは送信側Aです。保持する出発区画と橋から部品への対応表を参照し、通信用状態をまとめてください。"
)
LATENT_ROLE_TURN2 = (
    "あなたは受信側兼返信側Bです。保持する区画から橋への対応表と受信した信号を参照し、返信用状態をまとめてください。"
)
LATENT_ROLE_TURN2_PRECOMMITTED = (
    "あなたは返信側Bです。保持する区画から橋への対応表だけを参照し、返信用状態をまとめてください。"
)
LATENT_ROLE_TURN3 = (
    "あなたは送信側Aです。保持する出発区画と橋から部品への対応表、および受信した返信信号を参照し、最終送信用状態をまとめてください。"
)

TOTAL_TOKEN_LIMITS = (32, 128, 512, 2048)
THREE_TURN_ALLOCATIONS = {
    32: (10, 10, 12),
    128: (42, 42, 44),
    512: (170, 170, 172),
    2048: (682, 682, 684),
}

FORBIDDEN_COMM_KEYWORDS = (
    "質問",
    "問題",
    "選択肢",
    "含まれ",
    "正解",
    "回答",
    "目標部品",
    "答えの部品",
    "部品集合",
    "はい",
    "いいえ",
    "exchange_id",
    "message_id",
    "parent_id",
    "child_id",
    "world_id",
    "stratum",
    "question_id",
    "donor_parent_id",
)

FORBIDDEN_A_TABLE_MARKERS = ("区画から橋", "区画0→橋")
FORBIDDEN_B_TABLE_MARKERS = ("橋から部品", "橋0→部品", "出発区画:")


@dataclass(frozen=True)
class AgentAInput:
    """Private data visible to Agent A only."""

    s: int
    f: tuple[int, ...]  # bridge -> part


@dataclass(frozen=True)
class AgentBInput:
    """Private data visible to Agent B only."""

    g: tuple[int, ...]  # district -> bridge
    t: int  # precommitted district chosen independently before receiving s


@dataclass(frozen=True)
class ParentCase:
    """Independent parent instance separated by (s, f, g)."""

    parent_id: str
    split: str
    stratum: str
    s: int
    f: tuple[int, ...]
    g: tuple[int, ...]
    t: int
    donor_parent_id: str
    donor_bridge: int
    donor_differs_bridge: bool
    donor_differs_part: bool

    def agent_a_input(self) -> AgentAInput:
        return AgentAInput(s=self.s, f=self.f)

    def agent_b_input(self) -> AgentBInput:
        return AgentBInput(g=self.g, t=self.t)


@dataclass(frozen=True)
class PostCommQuestion:
    """Question object constructed/presented strictly after communication ends."""

    question_id: str
    parent_id: str
    kind: str  # "subset" | "complement" | "direct_part"
    subset: tuple[int, ...] | None
    yes_button: str | None
    no_button: str | None
    pair_index: int | None


@dataclass(frozen=True)
class AnswerKey:
    """Scoring-only record never passed to A or B during communication."""

    parent_id: str
    target_bridge: int
    target_part: int
    precommitted_bridge: int
    precommitted_part: int
    zero_part: int
    donor_bridge: int
    donor_part: int
    subset_answer: bool
    complement_answer: bool
    direct_part_answer: int
    inverse_check_subset: bool
    inverse_check_complement: bool
    question_answers: dict[str, bool | int]


@dataclass(frozen=True)
class SplitBundle:
    """All data for one split, keeping parents, questions, and keys separated."""

    split: str
    seed: int
    parents: tuple[ParentCase, ...]
    questions: tuple[PostCommQuestion, ...]
    answer_keys: dict[str, AnswerKey]


def allocate_turn_limits(total_limit: int) -> tuple[int, int, int]:
    """Allocate total token limit across 3 turns with no carryover."""
    if total_limit < 3 or not isinstance(total_limit, int):
        raise ValueError(f"total_limit は3以上の整数が必要です: {total_limit!r}")
    first = total_limit // 3
    second = total_limit // 3
    third = total_limit - first - second
    allocation = (first, second, third)
    if total_limit in THREE_TURN_ALLOCATIONS and allocation != THREE_TURN_ALLOCATIONS[total_limit]:
        raise AssertionError(
            f"配分が仕様と一致しません: {total_limit} -> {allocation} != {THREE_TURN_ALLOCATIONS[total_limit]}"
        )
    return allocation


def invert_permutation(perm: Sequence[int]) -> tuple[int, ...]:
    inv = [0] * len(perm)
    for idx, val in enumerate(perm):
        inv[val] = idx
    return tuple(inv)


def compose_fg(f: Sequence[int], g: Sequence[int]) -> tuple[int, ...]:
    return tuple(f[g[d]] for d in range(len(g)))


def canonical_cyclic_shift(perm: Sequence[int]) -> tuple[int, ...]:
    """Canonical form invariant to cyclic shift of domain and codomain."""
    n = len(perm)
    best: tuple[int, ...] | None = None
    for a in range(n):
        base = perm[a]
        candidate = tuple((perm[(i + a) % n] - base) % n for i in range(n))
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return best


def _load_pilot_exclusions() -> tuple[set[tuple[int, ...]], set[tuple[int, ...]]]:
    """Load read-only pilot/duplex_control.py cases to guarantee zero overlap."""
    pilot_path = ROOT / "pilot" / "duplex_control.py"
    if not pilot_path.is_file():
        raise FileNotFoundError(f"pilot/duplex_control.py が見つかりません: {pilot_path}")
    spec = importlib.util.spec_from_file_location("_pilot_duplex_ro", pilot_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"モジュールを読み込めません: {pilot_path}")
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    pilot_parents = list(mod.parents())
    # Include the walkthrough example from docs/plan.md / pilot.example().
    ex_g, ex_f = list(LABELS), list(LABELS)
    ex_g[2], ex_g[9] = ex_g[9], ex_g[2]
    ex_f[9], ex_f[5] = ex_f[5], ex_f[9]
    ex_parent = mod.Parent(2, tuple(ex_f), tuple(ex_g), 1)
    pilot_parents.append(ex_parent)

    excluded_tables: set[tuple[int, ...]] = set()
    excluded_compositions: set[tuple[int, ...]] = set()
    for p in pilot_parents:
        f_t = tuple(p.f)
        g_t = tuple(p.g)
        excluded_tables.add(f_t)
        excluded_tables.add(g_t)
        excluded_tables.add(invert_permutation(f_t))
        excluded_tables.add(invert_permutation(g_t))
        excluded_tables.add(canonical_cyclic_shift(f_t))
        excluded_tables.add(canonical_cyclic_shift(g_t))
        excluded_compositions.add(compose_fg(f_t, g_t))
    return excluded_tables, excluded_compositions


def inverse_subset_check(s: int, f: Sequence[int], g: Sequence[int], subset: Sequence[int]) -> bool:
    """Compute subset membership independently via inverse image of f and g."""
    subset_set = set(subset)
    if len(subset_set) != SUBSET_SIZE or not subset_set.issubset(LABELS):
        raise ValueError(f"質問集合は0..15の重複なし{SUBSET_SIZE}要素である必要があります。")
    bridges = {b for b, part in enumerate(f) if part in subset_set}
    yes_districts = {d for d, bridge in enumerate(g) if bridge in bridges}
    return s in yes_districts


def direct_subset_answer(s: int, f: Sequence[int], g: Sequence[int], subset: Sequence[int]) -> bool:
    return f[g[s]] in set(subset)


def _parent_digest(s: int, f: Sequence[int], g: Sequence[int]) -> str:
    payload = f"{s}|{','.join(map(str, f))}|{','.join(map(str, g))}".encode("ascii")
    return hashlib.sha256(payload).hexdigest()[:8]


def _make_balanced_subset(
    rng: random.Random, target_part: int, desired_truth: bool
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Sample an 8-part subset with exact desired membership of target_part."""
    others = [p for p in LABELS if p != target_part]
    if desired_truth:
        chosen = [target_part] + rng.sample(others, SUBSET_SIZE - 1)
    else:
        chosen = rng.sample(others, SUBSET_SIZE)
    subset_set = set(chosen)
    complement = tuple(sorted(p for p in LABELS if p not in subset_set))
    subset = tuple(sorted(chosen))
    return subset, complement


def _build_split_cases(
    split: str,
    n_parents: int,
    seed: int,
    used_tables: set[tuple[int, ...]],
    used_compositions: set[tuple[int, ...]],
    used_pairs: set[tuple[tuple[int, ...], tuple[int, ...]]],
    used_triples: set[tuple[int, tuple[int, ...], tuple[int, ...]]],
    used_ids: set[str],
    used_table_canon: set[tuple[int, ...]],
    question_offset: int,
    donor_offset: int,
) -> SplitBundle:
    if n_parents < 2 * DOMAIN_SIZE or n_parents % DOMAIN_SIZE != 0:
        raise ValueError(
            f"{split}: n_parents は16の倍数かつ32以上（各出発区画2件以上）である必要があります: {n_parents}"
        )
    per_stratum = n_parents // DOMAIN_SIZE
    rng = random.Random(seed)
    precommit_rng = random.Random(seed + 7919)
    q_rng = random.Random(seed + question_offset)
    donor_rng = random.Random(seed + donor_offset)

    # Generate balanced departure districts across all 16 strata.
    districts: list[int] = []
    for d in LABELS:
        districts.extend([d] * per_stratum)
    rng.shuffle(districts)

    raw_cases: list[tuple[str, int, tuple[int, ...], tuple[int, ...], int]] = []
    for idx, s in enumerate(districts):
        while True:
            f = tuple(rng.sample(LABELS, DOMAIN_SIZE))
            g = tuple(rng.sample(LABELS, DOMAIN_SIZE))
            if f == g:
                continue
            f_inv = invert_permutation(f)
            g_inv = invert_permutation(g)
            f_canon = canonical_cyclic_shift(f)
            g_canon = canonical_cyclic_shift(g)
            if f_canon == g_canon:
                continue
            h = compose_fg(f, g)
            pair = (f, g)
            triple = (s, f, g)
            if (
                f in used_tables
                or g in used_tables
                or f_inv in used_tables
                or g_inv in used_tables
                or f_canon in used_table_canon
                or g_canon in used_table_canon
                or h in used_compositions
                or pair in used_pairs
                or triple in used_triples
            ):
                continue
            digest = _parent_digest(s, f, g)
            pid = f"h6_{split}_{idx:04d}_{digest}"
            if pid in used_ids:
                continue
            # Register immediately so zero collisions occur within and across splits.
            used_tables.update((f, g, f_inv, g_inv))
            used_table_canon.update((f_canon, g_canon))
            used_compositions.add(h)
            used_pairs.add(pair)
            used_triples.add(triple)
            used_ids.add(pid)
            t = precommit_rng.randrange(DOMAIN_SIZE)
            raw_cases.append((pid, s, f, g, t))
            break

    # Assign donor_parent_id via a random cyclic permutation within this split
    # (preserves unbiased chance accuracy and ensures every donor is used once).
    order = list(range(n_parents))
    donor_rng.shuffle(order)
    donor_map: dict[int, int] = {}
    for pos, cur_idx in enumerate(order):
        donor_map[cur_idx] = order[(pos + 1) % n_parents]

    parents: list[ParentCase] = []
    for idx, (pid, s, f, g, t) in enumerate(raw_cases):
        donor_idx = donor_map[idx]
        d_pid, d_s, _, d_g, _ = raw_cases[donor_idx]
        d_bridge = d_g[d_s]
        target_bridge = g[s]
        target_part = f[target_bridge]
        parents.append(
            ParentCase(
                parent_id=pid,
                split=split,
                stratum=f"s{s:02d}",
                s=s,
                f=f,
                g=g,
                t=t,
                donor_parent_id=d_pid,
                donor_bridge=d_bridge,
                donor_differs_bridge=(d_bridge != target_bridge),
                donor_differs_part=(f[d_bridge] != target_part),
            )
        )

    # All communication parent structures are finalized before building post-comm questions.
    # Within each stratum, balance (q0_truth, q0_yes_button) across 4 cells if divisible by 4,
    # otherwise balance truth 50/50 and buttons 50/50 as closely as possible.
    by_stratum: dict[str, list[ParentCase]] = {}
    for p in parents:
        by_stratum.setdefault(p.stratum, []).append(p)

    q_assignments: dict[str, tuple[bool, str]] = {}
    for stratum, group in sorted(by_stratum.items()):
        combos: list[tuple[bool, str]] = []
        base_combos = [
            (True, BUTTON_LABELS[0]),
            (True, BUTTON_LABELS[1]),
            (False, BUTTON_LABELS[0]),
            (False, BUTTON_LABELS[1]),
        ]
        for k in range(len(group)):
            combos.append(base_combos[k % 4])
        q_rng.shuffle(combos)
        for p, combo in zip(group, combos):
            q_assignments[p.parent_id] = combo

    questions: list[PostCommQuestion] = []
    answer_keys: dict[str, AnswerKey] = {}
    for p in parents:
        desired_truth, yes_btn = q_assignments[p.parent_id]
        no_btn = BUTTON_LABELS[1] if yes_btn == BUTTON_LABELS[0] else BUTTON_LABELS[0]
        target_bridge = p.g[p.s]
        target_part = p.f[target_bridge]
        subset, complement = _make_balanced_subset(q_rng, target_part, desired_truth)

        ans_sub_direct = direct_subset_answer(p.s, p.f, p.g, subset)
        ans_sub_inv = inverse_subset_check(p.s, p.f, p.g, subset)
        ans_cmp_direct = direct_subset_answer(p.s, p.f, p.g, complement)
        ans_cmp_inv = inverse_subset_check(p.s, p.f, p.g, complement)

        if ans_sub_direct != ans_sub_inv or ans_sub_direct != desired_truth:
            raise AssertionError(f"subset逆写像検算が不一致です: {p.parent_id}")
        if ans_cmp_direct != ans_cmp_inv or ans_cmp_direct == ans_sub_direct:
            raise AssertionError(f"complement逆写像検算が不一致です: {p.parent_id}")

        q0_id = f"{p.parent_id}_q0"
        q1_id = f"{p.parent_id}_q1"
        qd_id = f"{p.parent_id}_direct"
        # q0 and q1 share yes_btn so within every parent one correct button is A and one is B.
        questions.append(
            PostCommQuestion(
                question_id=q0_id,
                parent_id=p.parent_id,
                kind="subset",
                subset=subset,
                yes_button=yes_btn,
                no_button=no_btn,
                pair_index=0,
            )
        )
        questions.append(
            PostCommQuestion(
                question_id=q1_id,
                parent_id=p.parent_id,
                kind="complement",
                subset=complement,
                yes_button=yes_btn,
                no_button=no_btn,
                pair_index=1,
            )
        )
        questions.append(
            PostCommQuestion(
                question_id=qd_id,
                parent_id=p.parent_id,
                kind="direct_part",
                subset=None,
                yes_button=None,
                no_button=None,
                pair_index=None,
            )
        )

        answer_keys[p.parent_id] = AnswerKey(
            parent_id=p.parent_id,
            target_bridge=target_bridge,
            target_part=target_part,
            precommitted_bridge=p.g[p.t],
            precommitted_part=p.f[p.g[p.t]],
            zero_part=p.f[0],
            donor_bridge=p.donor_bridge,
            donor_part=p.f[p.donor_bridge],
            subset_answer=ans_sub_inv,
            complement_answer=ans_cmp_inv,
            direct_part_answer=target_part,
            inverse_check_subset=(ans_sub_direct == ans_sub_inv),
            inverse_check_complement=(ans_cmp_direct == ans_cmp_inv),
            question_answers={
                q0_id: ans_sub_inv,
                q1_id: ans_cmp_inv,
                qd_id: target_part,
            },
        )

    return SplitBundle(
        split=split,
        seed=seed,
        parents=tuple(parents),
        questions=tuple(questions),
        answer_keys=answer_keys,
    )


def generate_all_splits(
    split_sizes: Mapping[str, int] | None = None,
    seeds: Mapping[str, int] | None = None,
    exclude_pilot: bool = True,
) -> dict[str, SplitBundle]:
    """Generate disjoint train, dev, eval_h6, and eval_l6 splits."""
    sizes = dict(DEFAULT_SPLIT_SIZES if split_sizes is None else split_sizes)
    cfg_seeds = dict(DEFAULT_SEEDS if seeds is None else seeds)
    q_offset = int(cfg_seeds["question_offset"])
    d_offset = int(cfg_seeds["donor_offset"])

    used_tables: set[tuple[int, ...]] = set()
    used_compositions: set[tuple[int, ...]] = set()
    used_table_canon: set[tuple[int, ...]] = set()
    if exclude_pilot:
        pilot_tables, pilot_comps = _load_pilot_exclusions()
        used_tables.update(pilot_tables)
        used_compositions.update(pilot_comps)
        used_table_canon.update(canonical_cyclic_shift(t) for t in pilot_tables)

    used_pairs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    used_triples: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
    used_ids: set[str] = set()

    bundles: dict[str, SplitBundle] = {}
    for split, n_parents in sizes.items():
        if split not in cfg_seeds:
            raise KeyError(f"シードが未定義の分割名です: {split}")
        bundles[split] = _build_split_cases(
            split=split,
            n_parents=n_parents,
            seed=int(cfg_seeds[split]),
            used_tables=used_tables,
            used_compositions=used_compositions,
            used_pairs=used_pairs,
            used_triples=used_triples,
            used_ids=used_ids,
            used_table_canon=used_table_canon,
            question_offset=q_offset,
            donor_offset=d_offset,
        )
    return bundles


def flip_question_buttons(question: PostCommQuestion) -> PostCommQuestion:
    """Return a copy of a binary question with yes/no button labels swapped."""
    if question.kind not in ("subset", "complement"):
        raise ValueError(f"二択質問のみボタン反転が可能です: {question.kind}")
    return PostCommQuestion(
        question_id=f"{question.question_id}_flipped",
        parent_id=question.parent_id,
        kind=question.kind,
        subset=question.subset,
        yes_button=question.no_button,
        no_button=question.yes_button,
        pair_index=question.pair_index,
    )


# ---------------------------------------------------------------------------
# Prompt formatters and lossless round-trip parsers
# ---------------------------------------------------------------------------

def format_a_private(a_input: AgentAInput) -> str:
    rows = "\n".join(f"橋{b}→部品{part}" for b, part in enumerate(a_input.f))
    return f"出発区画: {a_input.s}\n対応表（橋から部品）:\n{rows}"


def parse_a_private(text: str) -> AgentAInput:
    lines = text.strip().splitlines()
    if len(lines) != DOMAIN_SIZE + 2:
        raise ValueError(f"A入力の行数が一致しません: {len(lines)}")
    m_s = re.fullmatch(r"出発区画: ([0-9]+)", lines[0])
    if not m_s or lines[1] != "対応表（橋から部品）:":
        raise ValueError("A入力の見出し形式が一致しません。")
    s = int(m_s.group(1))
    f: list[int] = []
    for i, line in enumerate(lines[2:]):
        m = re.fullmatch(r"橋([0-9]+)→部品([0-9]+)", line)
        if not m or int(m.group(1)) != i:
            raise ValueError(f"A入力の行形式が一致しません: {line}")
        f.append(int(m.group(2)))
    if s not in LABELS or sorted(f) != list(LABELS):
        raise ValueError("A入力の番号範囲または全単射条件が不正です。")
    return AgentAInput(s=s, f=tuple(f))


def format_b_private(b_input: AgentBInput) -> str:
    rows = "\n".join(f"区画{d}→橋{bridge}" for d, bridge in enumerate(b_input.g))
    return f"対応表（区画から橋）:\n{rows}"


def parse_b_private(text: str) -> tuple[int, ...]:
    lines = text.strip().splitlines()
    if len(lines) != DOMAIN_SIZE + 1:
        raise ValueError(f"B入力の行数が一致しません: {len(lines)}")
    if lines[0] != "対応表（区画から橋）:":
        raise ValueError("B入力の見出し形式が一致しません。")
    g: list[int] = []
    for i, line in enumerate(lines[1:]):
        m = re.fullmatch(r"区画([0-9]+)→橋([0-9]+)", line)
        if not m or int(m.group(1)) != i:
            raise ValueError(f"B入力の行形式が一致しません: {line}")
        g.append(int(m.group(2)))
    if sorted(g) != list(LABELS):
        raise ValueError("B入力の番号範囲または全単射条件が不正です。")
    return tuple(g)


def build_turn1_prompt_a(a_input: AgentAInput, medium: str = "text") -> str:
    if medium not in ("text", "latent"):
        raise ValueError(f"未対応の媒体です: {medium}")
    instruction = L6_INSTRUCTION_TURN1 if medium == "text" else LATENT_ROLE_TURN1
    return f"{instruction}\n\n{format_a_private(a_input)}"


def build_turn2_prompt_b(
    b_input: AgentBInput,
    medium: str = "text",
    received_m1_text: str | None = None,
    precommitted: bool = False,
) -> str:
    if medium not in ("text", "latent"):
        raise ValueError(f"未対応の媒体です: {medium}")
    if precommitted and received_m1_text is not None:
        raise ValueError("事前返信条件では received_m1_text を渡せません。")
    if medium == "text":
        if precommitted:
            return f"{L6_INSTRUCTION_TURN2_PRECOMMITTED}\n\n{format_b_private(b_input)}"
        if received_m1_text is None:
            raise ValueError("自然文返信では received_m1_text が必須です。")
        return (
            f"{L6_INSTRUCTION_TURN2}\n\n"
            f"{format_b_private(b_input)}\n\n"
            f"届いた説明:\n{received_m1_text}"
        )
    instruction = LATENT_ROLE_TURN2_PRECOMMITTED if precommitted else LATENT_ROLE_TURN2
    return f"{instruction}\n\n{format_b_private(b_input)}"


def build_turn3_prompt_a(
    a_input: AgentAInput,
    medium: str = "text",
    received_m2_text: str | None = None,
) -> str:
    if medium not in ("text", "latent"):
        raise ValueError(f"未対応の媒体です: {medium}")
    if medium == "text":
        if received_m2_text is None:
            raise ValueError("自然文最終送信では received_m2_text が必須です。")
        return (
            f"{L6_INSTRUCTION_TURN3}\n\n"
            f"{format_a_private(a_input)}\n\n"
            f"届いた返信:\n{received_m2_text}"
        )
    return f"{LATENT_ROLE_TURN3}\n\n{format_a_private(a_input)}"


def build_one_way_text_prompt_a(a_input: AgentAInput) -> str:
    """One-way text control uses the exact same instruction as Turn 1."""
    return build_turn1_prompt_a(a_input, medium="text")


QUERY_SENTINEL = "__LATENT_RECEIVED_SPAN__"


def format_b_question_block(question: PostCommQuestion) -> str:
    """Shared question text block used identically by H6, L6, and mixed runs."""
    if question.kind in ("subset", "complement"):
        if question.subset is None or question.yes_button is None or question.no_button is None:
            raise ValueError("二択質問の属性が不足しています。")
        subset_str = ", ".join(str(x) for x in question.subset)
        return (
            f"質問: 対象の部品番号は集合 {{{subset_str}}} に含まれますか。\n"
            f"はいなら {question.yes_button}、いいえなら {question.no_button} の1文字だけで答えてください。\n"
            "回答:"
        )
    if question.kind == "direct_part":
        return (
            "質問: 対象の部品番号を0から15の整数だけで答えてください。\n"
            "回答:"
        )
    raise ValueError(f"未対応の質問種別です: {question.kind}")


def build_b_query_token_affixes(
    tokenizer: Any,
    b_input: AgentBInput,
    question: PostCommQuestion,
    use_chat: bool,
) -> tuple[list[int], list[int]]:
    """Return (prefix_ids, suffix_ids) placing table g, latent span, question, and '回答:'
    inside the exact same user role with assistant generation prompt at the tail."""
    user_text = f"{format_b_private(b_input)}\n\n{QUERY_SENTINEL}\n\n{format_b_question_block(question)}"
    if use_chat and getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        rendered = user_text
    count = rendered.count(QUERY_SENTINEL)
    if count != 1:
        raise ValueError(f"QUERY_SENTINEL must appear exactly once, got {count}")
    pre_str, post_str = rendered.split(QUERY_SENTINEL)
    pre_ids = [int(x) for x in tokenizer.encode(pre_str, add_special_tokens=False)]
    post_ids = [int(x) for x in tokenizer.encode(post_str, add_special_tokens=False)]
    return pre_ids, post_ids


def build_b_query_prompt(
    b_input: AgentBInput,
    question: PostCommQuestion,
    received_m1_text: str | None = None,
    received_m3_text: str | None = None,
    one_way_text: str | None = None,
) -> str:
    """Build the post-communication query prompt for Agent B."""
    parts = [format_b_private(b_input)]
    if one_way_text is not None:
        if received_m1_text is not None or received_m3_text is not None:
            raise ValueError("一方向テキストと双方向テキストは併用できません。")
        parts.append(f"届いた説明:\n{one_way_text}")
    else:
        if received_m1_text is not None:
            parts.append(f"初回の説明:\n{received_m1_text}")
        if received_m3_text is not None:
            parts.append(f"最終の説明:\n{received_m3_text}")

    parts.append(format_b_question_block(question))
    return "\n\n".join(parts)


def build_structured_japanese_full_a(a_input: AgentAInput) -> str:
    """Deterministic lossless Japanese description of (s, f) for upper-bound checks."""
    return f"出発区画は{a_input.s}です。" + "".join(
        f"橋{b}には部品{part}が対応します。" for b, part in enumerate(a_input.f)
    )


def build_oracle_message_text(turn: int, value: int) -> str:
    """Oracle fact injection helper (separate condition, never used in main runs)."""
    if value not in LABELS:
        raise ValueError(f"値が0..15の範囲外です: {value}")
    if turn == 1:
        return f"出発区画は{value}です。"
    if turn == 2:
        return f"対象の橋は{value}です。"
    if turn == 3:
        return f"対象の部品は{value}です。"
    raise ValueError(f"turn は1, 2, 3のいずれかが必要です: {turn}")


# ---------------------------------------------------------------------------
# Isolation and integrity verification
# ---------------------------------------------------------------------------

def _contains_subset_literal(text: str, subset: Sequence[int]) -> bool:
    s_sorted = sorted(subset)
    patterns = (
        ", ".join(str(x) for x in s_sorted),
        ",".join(str(x) for x in s_sorted),
        "、".join(str(x) for x in s_sorted),
        "{" + ", ".join(str(x) for x in s_sorted) + "}",
        "{" + ",".join(str(x) for x in s_sorted) + "}",
    )
    return any(pat in text for pat in patterns)


def audit_comm_prompt_isolation(
    prompt: str,
    role: str,
    turn: int,
    parent: ParentCase,
    questions: Sequence[PostCommQuestion],
    received_text: str | None = None,
    precommitted: bool = False,
) -> list[str]:
    """Return a list of leak/isolation violations (empty list means clean)."""
    violations: list[str] = []
    if role not in ("A", "B"):
        violations.append(f"invalid_role:{role}")
        return violations
    if turn not in (1, 2, 3):
        violations.append(f"invalid_turn:{turn}")
        return violations
    if (role == "A" and turn == 2) or (role == "B" and turn in (1, 3)):
        violations.append(f"role_turn_mismatch:{role}:{turn}")

    # Check the entire prompt (including any received text) for management IDs and questions.
    for fid in (parent.parent_id, parent.donor_parent_id):
        if fid in prompt:
            violations.append(f"leaked_id:{fid}")
    for q in questions:
        if q.question_id in prompt:
            violations.append(f"leaked_question_id:{q.question_id}")
        if q.subset is not None and _contains_subset_literal(prompt, q.subset):
            violations.append(f"leaked_subset:{q.question_id}")

    # Strip only the explicitly supplied received message span (preferring the
    # expected turn header + tail position so template text is never stripped).
    own_text = prompt
    if received_text is not None:
        header = "届いた説明:\n" if turn == 2 else ("届いた返信:\n" if turn == 3 else "")
        idx = -1
        if header:
            anchored = f"\n\n{header}{received_text}"
            h_idx = own_text.rfind(anchored)
            if h_idx >= 0:
                idx = h_idx + len(f"\n\n{header}")
        if idx < 0:
            idx = own_text.rfind(received_text)
        if idx >= 0:
            own_text = own_text[:idx] + own_text[idx + len(received_text) :]
        else:
            violations.append("received_text_missing_from_prompt")

    for kw in FORBIDDEN_COMM_KEYWORDS:
        if kw in own_text:
            violations.append(f"forbidden_keyword:{kw}")

    if precommitted:
        if turn != 2 or role != "B":
            violations.append("precommitted_wrong_turn")
        if received_text is not None:
            violations.append("precommitted_has_received_text")
        if "届いた説明" in own_text:
            violations.append("precommitted_mentions_received_text")

    if role == "A":
        if format_b_private(parent.agent_b_input()) in own_text:
            violations.append("a_prompt_contains_full_g_table")
        for marker in FORBIDDEN_A_TABLE_MARKERS:
            if marker in own_text:
                violations.append(f"a_prompt_marker:{marker}")
        g_rows = [f"区画{d}→橋{b}" for d, b in enumerate(parent.g)]
        hits = sum(1 for row in g_rows if row in own_text)
        if hits > 0:
            violations.append(f"a_prompt_contains_g_rows:{hits}")
    else:
        if format_a_private(parent.agent_a_input()) in own_text:
            violations.append("b_prompt_contains_full_f_table")
        for marker in FORBIDDEN_B_TABLE_MARKERS:
            if marker in own_text:
                violations.append(f"b_prompt_marker:{marker}")
        f_rows = [f"橋{b}→部品{part}" for b, part in enumerate(parent.f)]
        hits = sum(1 for row in f_rows if row in own_text)
        if hits > 0:
            violations.append(f"b_prompt_contains_f_rows:{hits}")

    return violations


def verify_all_bundles(
    bundles: Mapping[str, SplitBundle],
    check_pilot_exclusion: bool = True,
) -> dict[str, Any]:
    """Run exhaustive integrity, separation, inverse, balance, and leak audits."""
    pilot_tables: set[tuple[int, ...]] = set()
    pilot_comps: set[tuple[int, ...]] = set()
    pilot_canon: set[tuple[int, ...]] = set()
    if check_pilot_exclusion:
        pilot_tables, pilot_comps = _load_pilot_exclusions()
        pilot_canon = {canonical_cyclic_shift(t) for t in pilot_tables}

    seen_ids: set[str] = set()
    seen_qids: set[str] = set()
    seen_triples: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
    seen_pairs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    seen_tables: set[tuple[int, ...]] = set()
    seen_canon: set[tuple[int, ...]] = set()
    seen_comps: set[tuple[int, ...]] = set()

    split_reports: dict[str, Any] = {}
    total_parents = 0
    total_inverse_checks = 0
    total_roundtrip_checks = 0
    total_isolation_checks = 0

    for split_name, bundle in bundles.items():
        parent_map = {p.parent_id: p for p in bundle.parents}
        q_by_parent: dict[str, list[PostCommQuestion]] = {}
        for q in bundle.questions:
            if q.question_id in seen_qids:
                raise AssertionError(f"question_id が重複しています: {q.question_id}")
            seen_qids.add(q.question_id)
            q_by_parent.setdefault(q.parent_id, []).append(q)

        stratum_counts: dict[str, int] = {}
        cell_counts: dict[tuple[str, bool, str], int] = {}
        bridge_counts = [0] * DOMAIN_SIZE
        part_counts = [0] * DOMAIN_SIZE
        donor_used: set[str] = set()
        donor_diff_bridge = 0
        donor_diff_part = 0
        precommit_diff_bridge = 0
        precommit_yes_match = 0
        donor_yes_match = 0
        zero_yes_match = 0
        q0_yes = 0
        q0_btn_a = 0

        for p in bundle.parents:
            total_parents += 1
            if p.split != split_name:
                raise AssertionError(f"split 不一致: {p.parent_id}")
            if p.parent_id in seen_ids:
                raise AssertionError(f"parent_id 重複: {p.parent_id}")
            seen_ids.add(p.parent_id)

            if p.s not in LABELS or p.t not in LABELS:
                raise AssertionError(f"s または t が範囲外: {p.parent_id}")
            if sorted(p.f) != list(LABELS) or sorted(p.g) != list(LABELS):
                raise AssertionError(f"f または g が全単射ではありません: {p.parent_id}")

            triple = (p.s, p.f, p.g)
            pair = (p.f, p.g)
            f_inv = invert_permutation(p.f)
            g_inv = invert_permutation(p.g)
            f_canon = canonical_cyclic_shift(p.f)
            g_canon = canonical_cyclic_shift(p.g)
            h = compose_fg(p.f, p.g)

            if check_pilot_exclusion:
                for tbl in (p.f, p.g, f_inv, g_inv):
                    if tbl in pilot_tables:
                        raise AssertionError(f"pilot事例の対応表と衝突しました: {p.parent_id}")
                if f_canon in pilot_canon or g_canon in pilot_canon:
                    raise AssertionError(f"pilot事例の巡回正規形と衝突しました: {p.parent_id}")
                if h in pilot_comps:
                    raise AssertionError(f"pilot事例の合成写像と衝突しました: {p.parent_id}")

            if triple in seen_triples or pair in seen_pairs:
                raise AssertionError(f"(s, f, g) または (f, g) が重複しました: {p.parent_id}")
            for tbl in (p.f, p.g, f_inv, g_inv):
                if tbl in seen_tables:
                    raise AssertionError(f"対応表または逆表が重複しました: {p.parent_id}")
            if f_canon in seen_canon or g_canon in seen_canon:
                raise AssertionError(f"巡回正規形が重複しました: {p.parent_id}")
            if h in seen_comps:
                raise AssertionError(f"合成写像 f o g が重複しました: {p.parent_id}")
            if p.f == p.g or f_canon == g_canon:
                raise AssertionError(f"同一事例内で f と g が一致/同値です: {p.parent_id}")

            seen_triples.add(triple)
            seen_pairs.add(pair)
            seen_tables.update((p.f, p.g, f_inv, g_inv))
            seen_canon.update((f_canon, g_canon))
            seen_comps.add(h)

            # Verify donor resides in same split and is distinct.
            if p.donor_parent_id == p.parent_id or p.donor_parent_id not in parent_map:
                raise AssertionError(f"donor_parent_id が不正です: {p.parent_id}")
            donor = parent_map[p.donor_parent_id]
            if donor.g[donor.s] != p.donor_bridge:
                raise AssertionError(f"donor_bridge が不一致です: {p.parent_id}")
            if p.donor_parent_id in donor_used:
                raise AssertionError(f"donor_parent_id が重複利用されました: {p.donor_parent_id}")
            donor_used.add(p.donor_parent_id)
            donor_diff_bridge += int(p.donor_differs_bridge)
            donor_diff_part += int(p.donor_differs_part)

            key = bundle.answer_keys[p.parent_id]
            target_b = p.g[p.s]
            target_part = p.f[target_b]
            if key.target_bridge != target_b or key.target_part != target_part:
                raise AssertionError(f"AnswerKey が不一致です: {p.parent_id}")
            if f_inv[target_part] != target_b or g_inv[target_b] != p.s:
                raise AssertionError(f"逆写像で (s, bridge) を復元できません: {p.parent_id}")
            precommit_diff_bridge += int(p.g[p.t] != target_b)
            bridge_counts[target_b] += 1
            part_counts[target_part] += 1
            stratum_counts[p.stratum] = stratum_counts.get(p.stratum, 0) + 1

            # Verify questions and inverse checks.
            qs = q_by_parent.get(p.parent_id, [])
            by_kind = {q.kind: q for q in qs}
            if len(qs) != 3 or set(by_kind) != {"subset", "complement", "direct_part"}:
                raise AssertionError(f"質問構成が不正です: {p.parent_id}")
            q_sub = by_kind["subset"]
            q_cmp = by_kind["complement"]
            assert q_sub.subset is not None and q_cmp.subset is not None
            assert q_sub.yes_button is not None and q_sub.no_button is not None
            if set(q_sub.subset) | set(q_cmp.subset) != set(LABELS):
                raise AssertionError(f"subsetとcomplementの和集合が全集合ではありません: {p.parent_id}")
            if set(q_sub.subset) & set(q_cmp.subset):
                raise AssertionError(f"subsetとcomplementが交差しています: {p.parent_id}")
            if len(q_sub.subset) != SUBSET_SIZE or len(q_cmp.subset) != SUBSET_SIZE:
                raise AssertionError(f"質問集合のサイズが{SUBSET_SIZE}ではありません: {p.parent_id}")

            sub_direct = direct_subset_answer(p.s, p.f, p.g, q_sub.subset)
            sub_inv = inverse_subset_check(p.s, p.f, p.g, q_sub.subset)
            cmp_direct = direct_subset_answer(p.s, p.f, p.g, q_cmp.subset)
            cmp_inv = inverse_subset_check(p.s, p.f, p.g, q_cmp.subset)
            if sub_direct != sub_inv or cmp_direct != cmp_inv or sub_inv == cmp_inv:
                raise AssertionError(f"逆写像検算が失敗しました: {p.parent_id}")
            if key.subset_answer != sub_inv or key.complement_answer != cmp_inv:
                raise AssertionError(f"AnswerKey の二択正解が不一致です: {p.parent_id}")
            if key.direct_part_answer != target_part:
                raise AssertionError(f"AnswerKey の直接部品正解が不一致です: {p.parent_id}")
            total_inverse_checks += 2

            q0_yes += int(sub_inv)
            q0_btn_a += int(q_sub.yes_button == BUTTON_LABELS[0])
            cell = (p.stratum, sub_inv, q_sub.yes_button)
            cell_counts[cell] = cell_counts.get(cell, 0) + 1

            precommit_yes_match += int((key.precommitted_part in q_sub.subset) == sub_inv)
            donor_yes_match += int((key.donor_part in q_sub.subset) == sub_inv)
            zero_yes_match += int((key.zero_part in q_sub.subset) == sub_inv)

            # Verify structured table round-trips.
            a_in = p.agent_a_input()
            b_in = p.agent_b_input()
            if parse_a_private(format_a_private(a_in)) != a_in:
                raise AssertionError(f"A入力の往復解析が不一致です: {p.parent_id}")
            if parse_b_private(format_b_private(b_in)) != b_in.g:
                raise AssertionError(f"B入力の往復解析が不一致です: {p.parent_id}")
            total_roundtrip_checks += 2

            # Verify prompt isolation for both latent and text modes.
            prompts_to_check = [
                (build_turn1_prompt_a(a_in, "latent"), "A", 1, None, False),
                (build_turn2_prompt_b(b_in, "latent", None, False), "B", 2, None, False),
                (build_turn2_prompt_b(b_in, "latent", None, True), "B", 2, None, True),
                (build_turn3_prompt_a(a_in, "latent", None), "A", 3, None, False),
                (build_turn1_prompt_a(a_in, "text"), "A", 1, None, False),
                (build_one_way_text_prompt_a(a_in), "A", 1, None, False),
                (
                    build_turn2_prompt_b(b_in, "text", "（ダミー受信文1）", False),
                    "B",
                    2,
                    "（ダミー受信文1）",
                    False,
                ),
                (build_turn2_prompt_b(b_in, "text", None, True), "B", 2, None, True),
                (
                    build_turn3_prompt_a(a_in, "text", "（ダミー受信文2）"),
                    "A",
                    3,
                    "（ダミー受信文2）",
                    False,
                ),
            ]
            for prompt, role, turn, rec, pre in prompts_to_check:
                errs = audit_comm_prompt_isolation(prompt, role, turn, p, qs, rec, pre)
                if errs:
                    raise AssertionError(
                        f"通信中の情報混入を検出しました: {p.parent_id} {role}{turn} -> {errs}"
                    )
                total_isolation_checks += 1

        if len(stratum_counts) != DOMAIN_SIZE or min(stratum_counts.values()) < 2:
            raise AssertionError(f"層別件数条件を満たしません: {split_name} {stratum_counts}")

        n = len(bundle.parents)
        split_reports[split_name] = {
            "seed": bundle.seed,
            "parents": n,
            "questions": len(bundle.questions),
            "strata_min": min(stratum_counts.values()),
            "strata_max": max(stratum_counts.values()),
            "q0_yes_count": q0_yes,
            "q0_button_a_count": q0_btn_a,
            "cell_counts_min": min(cell_counts.values()),
            "cell_counts_max": max(cell_counts.values()),
            "target_bridge_min": min(bridge_counts),
            "target_bridge_max": max(bridge_counts),
            "target_part_min": min(part_counts),
            "target_part_max": max(part_counts),
            "donor_differs_bridge_count": donor_diff_bridge,
            "donor_differs_part_count": donor_diff_part,
            "precommitted_differs_bridge_count": precommit_diff_bridge,
            "oracle_rule_precommitted_q0_correct": precommit_yes_match,
            "oracle_rule_donor_q0_correct": donor_yes_match,
            "oracle_rule_zero_q0_correct": zero_yes_match,
        }

    return {
        "data_generator_version": DATA_GENERATOR_VERSION,
        "prompt_version": PROMPT_VERSION,
        "pilot_excluded": check_pilot_exclusion,
        "total_parents": total_parents,
        "total_inverse_checks": total_inverse_checks,
        "total_roundtrip_checks": total_roundtrip_checks,
        "total_isolation_checks": total_isolation_checks,
        "unique_parent_ids": len(seen_ids),
        "unique_tables_including_inverses": len(seen_tables),
        "unique_cyclic_canon_tables": len(seen_canon),
        "unique_compositions": len(seen_comps),
        "splits": split_reports,
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def load_bundle_from_dir(split_dir: Path, split_name: str, seed: int) -> SplitBundle:
    """Reload a previously saved split bundle from JSONL files."""
    parents: list[ParentCase] = []
    with (split_dir / f"{split_name}_parents.jsonl").open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            parents.append(
                ParentCase(
                    parent_id=obj["parent_id"],
                    split=obj["split"],
                    stratum=obj["stratum"],
                    s=int(obj["s"]),
                    f=tuple(int(x) for x in obj["f"]),
                    g=tuple(int(x) for x in obj["g"]),
                    t=int(obj["t"]),
                    donor_parent_id=obj["donor_parent_id"],
                    donor_bridge=int(obj["donor_bridge"]),
                    donor_differs_bridge=bool(obj["donor_differs_bridge"]),
                    donor_differs_part=bool(obj["donor_differs_part"]),
                )
            )
    questions: list[PostCommQuestion] = []
    with (split_dir / f"{split_name}_questions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            questions.append(
                PostCommQuestion(
                    question_id=obj["question_id"],
                    parent_id=obj["parent_id"],
                    kind=obj["kind"],
                    subset=None if obj["subset"] is None else tuple(int(x) for x in obj["subset"]),
                    yes_button=obj["yes_button"],
                    no_button=obj["no_button"],
                    pair_index=obj["pair_index"],
                )
            )
    answer_keys: dict[str, AnswerKey] = {}
    with (split_dir / f"{split_name}_answer_keys.jsonl").open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            answer_keys[obj["parent_id"]] = AnswerKey(
                parent_id=obj["parent_id"],
                target_bridge=int(obj["target_bridge"]),
                target_part=int(obj["target_part"]),
                precommitted_bridge=int(obj["precommitted_bridge"]),
                precommitted_part=int(obj["precommitted_part"]),
                zero_part=int(obj["zero_part"]),
                donor_bridge=int(obj["donor_bridge"]),
                donor_part=int(obj["donor_part"]),
                subset_answer=bool(obj["subset_answer"]),
                complement_answer=bool(obj["complement_answer"]),
                direct_part_answer=int(obj["direct_part_answer"]),
                inverse_check_subset=bool(obj["inverse_check_subset"]),
                inverse_check_complement=bool(obj["inverse_check_complement"]),
                question_answers=dict(obj["question_answers"]),
            )
    return SplitBundle(
        split=split_name,
        seed=seed,
        parents=tuple(parents),
        questions=tuple(questions),
        answer_keys=answer_keys,
    )


def save_bundles(
    bundles: Mapping[str, SplitBundle],
    out_dir: Path,
    report: Mapping[str, Any] | None = None,
) -> Path:
    """Save split bundles (parents, post-comm questions, scoring keys separated) and manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, bundle in bundles.items():
        _write_jsonl(
            out_dir / f"{split_name}_parents.jsonl",
            [asdict(p) for p in bundle.parents],
        )
        _write_jsonl(
            out_dir / f"{split_name}_questions.jsonl",
            [asdict(q) for q in bundle.questions],
        )
        _write_jsonl(
            out_dir / f"{split_name}_answer_keys.jsonl",
            [asdict(bundle.answer_keys[p.parent_id]) for p in bundle.parents],
        )
    manifest = {
        "data_generator_version": DATA_GENERATOR_VERSION,
        "prompt_version": PROMPT_VERSION,
        "domain_size": DOMAIN_SIZE,
        "subset_size": SUBSET_SIZE,
        "button_labels": list(BUTTON_LABELS),
        "token_limits": {str(k): list(v) for k, v in THREE_TURN_ALLOCATIONS.items()},
        "seeds": {k: bundle.seed for k, bundle in bundles.items()},
        "split_sizes": {k: len(bundle.parents) for k, bundle in bundles.items()},
        "verification": report,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="H6/L6双方向課題の分離データセット生成と検証を行います。"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "H6" / "data",
        help="生成データの保存先ディレクトリ（既定: results/H6/data）",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="ファイルを書き込まずに生成と全検査のみ実行します。",
    )
    parser.add_argument(
        "--skip-save-json",
        action="store_true",
        help="検査要約JSONを標準出力のみに表示します。",
    )
    args = parser.parse_args(argv)

    bundles = generate_all_splits()
    report = verify_all_bundles(bundles, check_pilot_exclusion=True)
    if not args.check_only:
        manifest_path = save_bundles(bundles, args.out_dir, report=report)
        report["manifest_path"] = str(manifest_path)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

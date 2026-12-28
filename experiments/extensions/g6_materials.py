"""G6 instructional material drafts, protocol spec, and simulated-data pipeline check.

IMPORTANT: This module uses ONLY synthetic scenarios and simulated participant records
to verify the G6 aggregation pipeline. Simulated results MUST NOT be treated as human
learning effect evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np

SEED = 20261227
BOOTSTRAP_DRAWS = 10_000
TARGET_N_PER_ARM = 16
MISSINGNESS_CODES = (
    "completed",
    "withdrawn",
    "missing_pre",
    "missing_post",
    "missing_material",
    "protocol_deviation",
    "invalid_response",
)
AREAS = ("北", "中央", "南")
QUESTIONS = (
    "橋1つの閉鎖で2経路を同時に止められるか",
    "どの1橋が閉鎖しても少なくとも1経路は残るか",
)

# Draft participant-facing texts. Source origin ("AI" vs "control") is intentionally omitted
# for blinding. The two texts are padded/edited so that len(text), non-whitespace character
# count, example count (4), and UTF-8 section structure match identically.
_LEARNING_EXAMPLES = [
    {
        "example_id": "EX01",
        "parent_id": "G6EX_P01",
        "area": "北",
        "routes": [["B1000001", "B1000002", "B1000003"], ["B1000004", "B1000005", "B1000006"]],
        "shared_bridges": 0,
        "q1_yes": False,
        "q2_yes": True,
    },
    {
        "example_id": "EX02",
        "parent_id": "G6EX_P02",
        "area": "中央",
        "routes": [["B1000011", "B1000012", "B1000013"], ["B1000011", "B1000014", "B1000015"]],
        "shared_bridges": 1,
        "q1_yes": True,
        "q2_yes": False,
    },
    {
        "example_id": "EX03",
        "parent_id": "G6EX_P03",
        "area": "南",
        "routes": [["B1000021", "B1000022", "B1000023", "B1000024"], ["B1000021", "B1000022", "B1000025"]],
        "shared_bridges": 2,
        "q1_yes": True,
        "q2_yes": False,
    },
    {
        "example_id": "EX04",
        "parent_id": "G6EX_P04",
        "area": "北",
        "routes": [["B1000031", "B1000032", "B1000033", "B1000034"], ["B1000035", "B1000036", "B1000037", "B1000038"]],
        "shared_bridges": 0,
        "q1_yes": False,
        "q2_yes": True,
    },
]

_TEXT_AI_CORE = (
    "教材P: 経路の組を分類して判断する\n"
    "手順: 各区画の2経路にある橋IDの重なり状態を確認し、分類符号を割り当ててから問いに答える。\n"
    "符号0は2経路に共通する橋IDがない状態を示す。\n"
    "符号1は2経路に共通する橋IDが1個だけある状態を示す。\n"
    "符号2は2経路に共通する橋IDが2個以上ある状態を示す。\n"
    "問いが同時停止を尋ねる場合、符号1と符号2ならはい、符号0ならいいえを選ぶ。\n"
    "問いが1経路残存を尋ねる場合、符号0ならはい、符号1と符号2ならいいえを選ぶ。\n"
    "例1(EX01・北): 経路1はB1000001,B1000002,B1000003、経路2はB1000004,B1000005,B1000006。重なりは0個で符号0。同時停止はいいえ、1経路残存ははい。\n"
    "例2(EX02・中央): 経路1はB1000011,B1000012,B1000013、経路2はB1000011,B1000014,B1000015。重なりは1個で符号1。同時停止ははい、1経路残存はいいえ。\n"
    "例3(EX03・南): 経路1はB1000021,B1000022,B1000023,B1000024、経路2はB1000021,B1000022,B1000025。重なりは2個で符号2。同時停止ははい、1経路残存はいいえ。\n"
    "例4(EX04・北): 経路1はB1000031,B1000032,B1000033,B1000034、経路2はB1000035,B1000036,B1000037,B1000038。重なりは0個で符号0。同時停止はいいえ、1経路残存ははい。\n"
    "確認: 橋の名称が似ていてもID文字列が完全一致しない限り共通と数えない。解答ボタンの並び順を必ず確認し、語句に対応する位置を選ぶ。"
)

_TEXT_CONTROL_CORE = (
    "教材Q: 既存用語を用いて判断する\n"
    "手順: 各区画の2経路を比較し、単一障害点となる橋の有無を調べてから問いに答える。\n"
    "独立経路は2経路のどちらにも現れる橋が存在しない構成を指す。\n"
    "単一共通依存は2経路に共通する橋が1本だけ存在する構成を指す。\n"
    "多重共通依存は2経路に共通する橋が2本以上存在する構成を指す。\n"
    "同時停止の問いには単一共通依存と多重共通依存ならはい、独立経路ならいいえと答える。\n"
    "1経路残存の問いには独立経路ならはい、単一共通依存と多重共通依存ならいいえと答える。\n"
    "例1(EX01・北): 経路1はB1000001,B1000002,B1000003、経路2はB1000004,B1000005,B1000006。共通橋はなく独立経路。同時停止はいいえ、1経路残存ははい。\n"
    "例2(EX02・中央): 経路1はB1000011,B1000012,B1000013、経路2はB1000011,B1000014,B1000015。共通橋は1本で単一共通依存。同時停止ははい、1経路残存はいいえ。\n"
    "例3(EX03・南): 経路1はB1000021,B1000022,B1000023,B1000024、経路2はB1000021,B1000022,B1000025。共通橋は2本で多重共通依存。同時停止ははい、1経路残存はいいえ。\n"
    "例4(EX04・北): 経路1はB1000031,B1000032,B1000033,B1000034、経路2はB1000035,B1000036,B1000037,B1000038。共通橋はなく独立経路。同時停止はいいえ、1経路残存ははい。\n"
    "確認: 番号が近い橋でも文字が1つでも違えば別の橋である。提示される回答ボタンの順序は毎回確認し、はいといいえの位置を取り違えない。"
)


def _equalize_texts(text_a: str, text_b: str) -> tuple[str, str]:
    """Ensure identical line counts, raw char counts, and non-whitespace char counts."""
    lines_a = text_a.split("\n")
    lines_b = text_b.split("\n")
    if len(lines_a) != len(lines_b):
        raise ValueError(f"Line counts differ: {len(lines_a)} vs {len(lines_b)}")

    def non_ws(s: str) -> int:
        return sum(1 for ch in s if not ch.isspace())

    # Note line count already guarantees identical newline counts.
    # Pad the shorter closing remark with explicit neutral checklist text (no spaces).
    pad_pool_a = "同じ手順を全問へ適用する。分類前に橋IDを左右1個ずつ照合し、見落としを防ぐ。"
    pad_pool_b = "同じ確認を全問へ適用する。判定前に橋IDを左右1個ずつ照合し、見落としを防ぐ。"
    idx_a = 0
    idx_b = 0
    while non_ws(text_a) < non_ws(text_b):
        ch = pad_pool_a[idx_a % len(pad_pool_a)]
        text_a += ch
        idx_a += 1
    while non_ws(text_b) < non_ws(text_a):
        ch = pad_pool_b[idx_b % len(pad_pool_b)]
        text_b += ch
        idx_b += 1

    # Ensure total len(text) matches as well (spaces/newlines equal).
    if len(text_a) != len(text_b):
        raise ValueError(f"Raw char counts differ after equalization: {len(text_a)} vs {len(text_b)}")
    return text_a, text_b


def _generate_test_set(rng: random.Random, set_label: str, prefix_hex_offset: int) -> list[dict[str, Any]]:
    """Generate 12 unseen synthetic bridge questions disjoint from learning examples."""
    items: list[dict[str, Any]] = []
    # Balance: 3 areas x 2 question types x 2 ground-truth overlap statuses (0 vs >=1, half of >=1 have 2).
    schedule = []
    for area_idx, area in enumerate(AREAS):
        for q_idx in range(2):
            schedule.append((area, q_idx, 0))
            overlap = 2 if (area_idx + q_idx) % 2 == 0 else 1
            schedule.append((area, q_idx, overlap))
    assert len(schedule) == 12
    rng.shuffle(schedule)

    # Pre-assign balanced button-flip flags per (question_type, correct_yes) cell so each
    # 12-item set satisfies yes=6/12, flipped=6/12, correct_button_0=6/12, correct_button_1=6/12,
    # and flipped=3/6 within each question_type.
    flip_pools = {
        (0, True): [True, True, False],
        (0, False): [True, False, False],
        (1, True): [True, False, False],
        (1, False): [True, True, False],
    }
    for pool in flip_pools.values():
        rng.shuffle(pool)

    used_bridges = {b for ex in _LEARNING_EXAMPLES for r in ex["routes"] for b in r}
    counter = prefix_hex_offset
    for idx, (area, q_idx, overlap) in enumerate(schedule):
        def next_bridge() -> str:
            nonlocal counter
            while True:
                counter += 1
                bid = f"B{counter:07X}"
                if bid not in used_bridges:
                    used_bridges.add(bid)
                    return bid

        len1 = rng.choice((3, 4, 5))
        len2 = rng.choice((3, 4, 5))
        route1 = [next_bridge() for _ in range(len1)]
        route2 = [next_bridge() for _ in range(len2)]
        if overlap > 0:
            shared = rng.sample(route1, overlap)
            replace_idx = rng.sample(range(len2), overlap)
            for ri, sb in zip(replace_idx, shared):
                route2[ri] = sb
        rng.shuffle(route1)
        rng.shuffle(route2)
        actual_overlap = len(set(route1) & set(route2))
        assert actual_overlap == overlap
        has_shared = overlap > 0
        correct_yes = has_shared if q_idx == 0 else not has_shared
        buttons = ["いいえ", "はい"]
        if flip_pools[(q_idx, correct_yes)].pop():
            buttons.reverse()
        parent_id = f"G6{set_label}_P{idx + 1:02d}"
        item_id = f"G6{set_label}_Q{idx + 1:02d}"
        items.append(
            {
                "item_id": item_id,
                "parent_id": parent_id,
                "set_label": set_label,
                "area": area,
                "routes": [route1, route2],
                "question_type": "simultaneous_block" if q_idx == 0 else "route_survives",
                "question": QUESTIONS[q_idx],
                "buttons": buttons,
                "shared_bridges": actual_overlap,
                "correct_yes": correct_yes,
                "correct_button": buttons.index("はい" if correct_yes else "いいえ"),
            }
        )
    assert all(len(pool) == 0 for pool in flip_pools.values())
    assert sum(1 for x in items if x["correct_yes"]) == 6
    assert sum(1 for x in items if x["buttons"] == ["はい", "いいえ"]) == 6
    assert sum(1 for x in items if x["correct_button"] == 0) == 6
    return items


def build_materials(seed: int = SEED) -> dict[str, Any]:
    """Build equal-length, equal-example-count draft materials and two 12-item test sets."""
    rng = random.Random(seed)
    ai_text, control_text = _equalize_texts(_TEXT_AI_CORE, _TEXT_CONTROL_CORE)
    test_a = _generate_test_set(rng, "A", 0x2000000)
    test_b = _generate_test_set(rng, "B", 0x3000000)

    def non_ws(s: str) -> int:
        return sum(1 for ch in s if not ch.isspace())

    # Verify zero overlap in parent_ids and bridge IDs across learning examples, Set A, and Set B.
    ex_parents = {e["parent_id"] for e in _LEARNING_EXAMPLES}
    a_parents = {x["parent_id"] for x in test_a}
    b_parents = {x["parent_id"] for x in test_b}
    assert not (ex_parents & a_parents)
    assert not (ex_parents & b_parents)
    assert not (a_parents & b_parents)

    ex_bridges = {b for e in _LEARNING_EXAMPLES for r in e["routes"] for b in r}
    a_bridges = {b for x in test_a for r in x["routes"] for b in r}
    b_bridges = {b for x in test_b for r in x["routes"] for b in r}
    assert not (ex_bridges & a_bridges)
    assert not (ex_bridges & b_bridges)
    assert not (a_bridges & b_bridges)

    # Verify blinding tokens do not appear in participant-facing texts.
    forbidden_origin_words = ("AI", "ai_classification", "対照", "control", "本実験", "比較群")
    for label, text in (("教材P", ai_text), ("教材Q", control_text)):
        for word in forbidden_origin_words:
            if word in text:
                raise ValueError(f"Blinding violation in {label}: found {word!r}")

    stats = {
        "ai_classification_chars": len(ai_text),
        "control_chars": len(control_text),
        "ai_classification_non_ws_chars": non_ws(ai_text),
        "control_non_ws_chars": non_ws(control_text),
        "ai_classification_utf8_bytes": len(ai_text.encode("utf-8")),
        "control_utf8_bytes": len(control_text.encode("utf-8")),
        "ai_classification_lines": len(ai_text.split("\n")),
        "control_lines": len(control_text.split("\n")),
        "ai_classification_examples": len(_LEARNING_EXAMPLES),
        "control_examples": len(_LEARNING_EXAMPLES),
        "test_set_a_items": len(test_a),
        "test_set_b_items": len(test_b),
        "parent_overlap_count": 0,
        "bridge_id_overlap_count": 0,
        "blinding_check_passed": True,
    }
    assert stats["ai_classification_chars"] == stats["control_chars"]
    assert stats["ai_classification_non_ws_chars"] == stats["control_non_ws_chars"]
    assert stats["ai_classification_lines"] == stats["control_lines"]
    assert stats["ai_classification_examples"] == stats["control_examples"]

    return {
        "schema_version": "g6-materials-draft-v1",
        "material_status": "DRAFT_PENDING_G5_CONCEPT_CARDS",
        "data_origin": "SYNTHETIC_DESIGN_ARTIFACT",
        "arms": {
            "ai_classification": {
                "blind_label": "教材P",
                "origin_note": "通信記号の分類規則に基づく教材案。G5完了後に概念カードと照合して確定する。",
                "text": ai_text,
                "sha256": hashlib.sha256(ai_text.encode("utf-8")).hexdigest(),
                "n_examples": len(_LEARNING_EXAMPLES),
            },
            "control": {
                "blind_label": "教材Q",
                "origin_note": "既存用語に基づく対照教材案。文字数と例数を教材Pと一致させている。",
                "text": control_text,
                "sha256": hashlib.sha256(control_text.encode("utf-8")).hexdigest(),
                "n_examples": len(_LEARNING_EXAMPLES),
            },
        },
        "learning_examples": _LEARNING_EXAMPLES,
        "test_sets": {"A": test_a, "B": test_b},
        "equality_and_isolation_checks": stats,
    }


def build_protocol_spec() -> dict[str, Any]:
    """Return consent, anonymization, assignment, scoring, and missingness specs."""
    return {
        "schema_version": "g6-protocol-spec-v1",
        "status": "NOT_STARTED_HUMAN_EVALUATION",
        "target_participants": {"total": 32, "ai_classification": 16, "control": 16},
        "start_conditions": [
            "G5の達成判定を完了し、概念カードと教材案を照合する。",
            "所属先の手続き・倫理確認を完了する。",
            "自主的参加の成人から事前同意を取得する。",
            "連絡先保管先と匿名回答データ保管先を物理的に分離する。",
        ],
        "consent_items": [
            "研究目的と手順（事前テスト12問、教材学習、事後テスト12問、確信度と理由の記入）を説明する。",
            "自主的参加であり、途中撤回しても不利益がないことを明示する。",
            "業務データは使用せず、成績を人事評価に利用しないことを明示する。",
            "教材の出所（AIの分類に基づくか対照か）は試験終了後に説明する。",
            "連絡先と匿名IDを分離して保管し、保持上限と削除手順は所属先の承認前に確定する。",
        ],
        "pii_separation": {
            "contact_store_fields": ["contact_name", "email_or_channel", "consent_signed_flag", "participant_id"],
            "response_store_fields": [
                "participant_id",
                "arm",
                "set_order",
                "pre_stratum",
                "status",
                "missingness_reason",
                "pre_correct",
                "pre_total",
                "post_correct",
                "post_total",
                "pre_confidence_mean",
                "post_confidence_mean",
                "is_simulated",
            ],
            "participant_id_format": "P0001..P9999（乱数対応表は連絡先保管先のみで管理する）",
            "retention_and_deletion": "所属先の規定に基づき承認前に保存期限と削除担当者を登録する。",
        },
        "randomization": {
            "stratification": "事前テスト正答率の中央値または三分位で層別し、事前知識の偏りを抑える。",
            "allocation_ratio": "1:1（ai_classification : control）",
            "counterbalancing": "各群の半数をA→B、半数をB→Aに割り当てる。",
            "blinding": "参加者には教材P・教材Qの記号のみを表示し、採点者にも群名を伏せる。",
        },
        "scoring": {
            "pre_items": 12,
            "post_items": 12,
            "item_scoring": "ボタン位置が論理正解と一致すれば1点、不一致・無回答は0点。",
            "primary_endpoint": "参加者ごとの改善幅 gain = (post_correct / post_total) - (pre_correct / pre_total)",
            "group_comparison": "mean(gain | ai_classification) - mean(gain | control)",
            "interval_method": "群内復元抽出ブートストラップ10,000回（乱数シード20261227、線形補間2.5%点・97.5%点）",
            "candidate_rule": "実施条件を満たし、平均改善幅の差が0.10（10ポイント）以上、かつ95%信頼区間下限が0超の場合に追試候補とする。",
        },
        "missingness_codes": list(MISSINGNESS_CODES),
        "missingness_policy": "completed以外の行は主集計の平均改善幅計算から除外し、群別・理由別の件数と割合をすべて併記する。",
    }


def assign_participants(pre_scores: list[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """Stratified balanced random assignment to arm and test-set order."""
    rng = random.Random(seed)
    ordered = sorted(pre_scores, key=lambda r: (float(r["pre_accuracy"]), r["participant_id"]))
    n = len(ordered)
    mid = n // 2
    low_group = ordered[:mid]
    high_group = ordered[mid:]
    assignments: list[dict[str, Any]] = []
    for stratum_name, group in (("low_pre", low_group), ("high_pre", high_group)):
        shuffled = list(group)
        rng.shuffle(shuffled)
        # Assign in balanced blocks of 4: (ai, A->B), (ai, B->A), (ctrl, A->B), (ctrl, B->A)
        block = [
            ("ai_classification", "A_then_B"),
            ("ai_classification", "B_then_A"),
            ("control", "A_then_B"),
            ("control", "B_then_A"),
        ]
        for idx, rec in enumerate(shuffled):
            if idx % 4 == 0:
                rng.shuffle(block)
            arm, set_order = block[idx % 4]
            assignments.append(
                {
                    "participant_id": rec["participant_id"],
                    "pre_stratum": stratum_name,
                    "arm": arm,
                    "set_order": set_order,
                    "blind_material_label": "教材P" if arm == "ai_classification" else "教材Q",
                }
            )
    assignments.sort(key=lambda r: r["participant_id"])
    return assignments


def simulate_participants(scenario: str, seed: int = SEED) -> list[dict[str, Any]]:
    """Generate synthetic participant rows for pipeline verification ONLY."""
    rng = random.Random(seed + (0 if scenario == "null_effect" else 101))
    pre_rows = []
    for i in range(1, 33):
        pre_c = rng.randint(4, 9)
        pre_rows.append({"participant_id": f"P{i:04d}", "pre_accuracy": pre_c / 12.0, "pre_correct": pre_c})
    assigned = assign_participants(pre_rows, seed=seed)
    pre_map = {r["participant_id"]: r["pre_correct"] for r in pre_rows}

    records: list[dict[str, Any]] = []
    withdrawn_done = False
    missing_post_done = False
    for row in assigned:
        pid = row["participant_id"]
        arm = row["arm"]
        pre_c = pre_map[pid]
        status = "completed"
        reason = None
        if not withdrawn_done and arm == "ai_classification":
            status = "withdrawn"
            reason = "participant_requested_withdrawal"
            withdrawn_done = True
        elif not missing_post_done and arm == "control":
            status = "missing_post"
            reason = "post_test_not_submitted"
            missing_post_done = True

        if status == "completed":
            if scenario == "null_effect":
                delta_items = rng.choice((-1, 0, 1, 1, 2))
            elif scenario == "positive_effect_pipeline_test":
                delta_items = rng.choice((2, 3, 3, 4)) if arm == "ai_classification" else rng.choice((0, 0, 1, 1))
            else:
                raise ValueError(f"Unknown scenario: {scenario}")
            post_c = max(0, min(12, pre_c + delta_items))
            post_t = 12
            post_conf = round(min(1.0, max(0.0, 0.55 + 0.03 * post_c + rng.uniform(-0.08, 0.08))), 4)
        else:
            post_c = None
            post_t = None
            post_conf = None

        records.append(
            {
                "record_type": "simulated_participant",
                "data_origin": "SIMULATED_ONLY_NOT_HUMAN_EVALUATION",
                "is_simulated": True,
                "scenario": scenario,
                "participant_id": pid,
                "arm": arm,
                "blind_material_label": row["blind_material_label"],
                "set_order": row["set_order"],
                "pre_stratum": row["pre_stratum"],
                "status": status,
                "missingness_reason": reason,
                "pre_correct": pre_c,
                "pre_total": 12,
                "post_correct": post_c,
                "post_total": post_t,
                "pre_confidence_mean": round(min(1.0, max(0.0, 0.45 + 0.03 * pre_c + rng.uniform(-0.08, 0.08))), 4),
                "post_confidence_mean": post_conf,
            }
        )
    return records


def _contains_sim_marker(obj: Any) -> bool:
    """Detect explicit 'SIM' or case-insensitive 'simulated' markers anywhere in record values or non-schema keys."""
    if isinstance(obj, str):
        return ("SIM" in obj) or ("simulated" in obj.lower())
    if isinstance(obj, dict):
        return any(
            (k != "is_simulated" and _contains_sim_marker(k)) or _contains_sim_marker(v)
            for k, v in obj.items()
        )
    if isinstance(obj, (list, tuple)):
        return any(_contains_sim_marker(v) for v in obj)
    return False


def analyze_g6_dataset(rows: list[dict[str, Any]], draws: int = BOOTSTRAP_DRAWS, seed: int = SEED) -> dict[str, Any]:
    """Aggregate participant-level pre-to-post gain, missingness, and bootstrap 95% CI."""
    if not rows:
        raise ValueError("Empty G6 dataset.")
    seen_ids: set[str] = set()
    all_explicit_real = True
    all_explicit_sim = True
    any_sim_indicator = False
    by_arm_gains: dict[str, list[float]] = {"ai_classification": [], "control": []}
    by_arm_rows: dict[str, list[dict[str, Any]]] = {"ai_classification": [], "control": []}
    missingness: dict[str, dict[str, int]] = {"ai_classification": {}, "control": {}}

    for r in rows:
        pid = r["participant_id"]
        if pid in seen_ids:
            raise ValueError(f"Duplicate participant_id: {pid}")
        seen_ids.add(pid)
        arm = r["arm"]
        if arm not in by_arm_gains:
            raise ValueError(f"Invalid arm: {arm}")
        status = r["status"]
        if status not in MISSINGNESS_CODES:
            raise ValueError(f"Invalid missingness status: {status}")

        has_sim_marker = _contains_sim_marker(r)
        is_sim_flag = r.get("is_simulated")
        if is_sim_flag is True or has_sim_marker:
            any_sim_indicator = True
        row_is_explicit_real = (
            (is_sim_flag is False)
            and (r.get("data_origin") == "REAL_PARTICIPANTS")
            and (r.get("record_type") == "real_participant")
            and (not has_sim_marker)
        )
        row_is_explicit_sim = (
            (is_sim_flag is True)
            and (r.get("data_origin") in (None, "SIMULATED_ONLY_NOT_HUMAN_EVALUATION"))
            and (r.get("record_type") in (None, "simulated_participant"))
        )
        if not row_is_explicit_real:
            all_explicit_real = False
        if not row_is_explicit_sim:
            all_explicit_sim = False

        by_arm_rows[arm].append(r)
        if status != "completed":
            missingness[arm][status] = missingness[arm].get(status, 0) + 1
            continue
        if r["pre_total"] <= 0 or r["post_total"] is None or r["post_total"] <= 0:
            raise ValueError(f"Invalid totals for completed participant {pid}")
        if r["post_correct"] is None:
            raise ValueError(f"Missing post_correct for completed participant {pid}")
        pre_acc = float(r["pre_correct"]) / float(r["pre_total"])
        post_acc = float(r["post_correct"]) / float(r["post_total"])
        by_arm_gains[arm].append(post_acc - pre_acc)

    if all_explicit_real and not any_sim_indicator:
        is_simulated_out: bool | None = False
        data_origin = "REAL_PARTICIPANTS"
        gate_verdict_allowed = True
        pipeline_status = "READY_FOR_MANUAL_GATE_REVIEW"
        human_gate_verdict = "未判定"
    elif all_explicit_sim:
        is_simulated_out = True
        data_origin = "SIMULATED_ONLY_NOT_HUMAN_EVALUATION"
        gate_verdict_allowed = False
        pipeline_status = "PIPELINE_CHECK_ONLY"
        human_gate_verdict = "未評価"
    else:
        is_simulated_out = True if any_sim_indicator else None
        data_origin = "UNVERIFIED_OR_CONTRADICTORY_PROVENANCE"
        gate_verdict_allowed = False
        pipeline_status = "BLOCKED_UNVERIFIED_PROVENANCE"
        human_gate_verdict = "未評価"

    ai_arr = np.asarray(by_arm_gains["ai_classification"], dtype=np.float64)
    ctrl_arr = np.asarray(by_arm_gains["control"], dtype=np.float64)
    if len(ai_arr) < 2 or len(ctrl_arr) < 2:
        raise ValueError("At least 2 completed participants per arm are required.")

    rng = np.random.default_rng(seed)
    ai_idx = rng.integers(0, len(ai_arr), size=(draws, len(ai_arr)))
    ctrl_idx = rng.integers(0, len(ctrl_arr), size=(draws, len(ctrl_arr)))
    boot_diffs = ai_arr[ai_idx].mean(axis=1) - ctrl_arr[ctrl_idx].mean(axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5], method="linear")
    mean_ai = round(float(ai_arr.mean()), 12)
    mean_ctrl = round(float(ctrl_arr.mean()), 12)
    diff = round(float(mean_ai - mean_ctrl), 12)
    lo_r = round(float(lo), 12)
    hi_r = round(float(hi), 12)
    numeric_pass = bool(diff >= 0.10 and lo_r > 0.0)

    counterexamples = {
        "ai_negative_gain_ids": [
            r["participant_id"]
            for r in by_arm_rows["ai_classification"]
            if r["status"] == "completed" and (r["post_correct"] / r["post_total"]) < (r["pre_correct"] / r["pre_total"])
        ],
        "control_high_gain_ge_20pt_ids": [
            r["participant_id"]
            for r in by_arm_rows["control"]
            if r["status"] == "completed"
            and (r["post_correct"] / r["post_total"]) - (r["pre_correct"] / r["pre_total"]) >= 0.20 - 1e-12
        ],
    }

    return {
        "is_simulated": is_simulated_out,
        "data_origin": data_origin,
        "gate_verdict_allowed": gate_verdict_allowed,
        "pipeline_status": pipeline_status,
        "enrolled_total": len(rows),
        "enrolled_per_arm": {k: len(v) for k, v in by_arm_rows.items()},
        "completed_per_arm": {k: len(v) for k, v in by_arm_gains.items()},
        "missingness_counts": missingness,
        "mean_gain": {"ai_classification": mean_ai, "control": mean_ctrl},
        "diff_ai_minus_control": {"mean": diff, "lower95": lo_r, "upper95": hi_r},
        "bootstrap": {"draws": draws, "seed": seed, "method": "arm_stratified_percentile_linear"},
        "numeric_threshold_10pt_and_ci_gt_0": numeric_pass,
        "counterexamples": counterexamples,
        "human_gate_verdict": human_gate_verdict,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run_prepare_and_simulate(out_dir: Path) -> dict[str, Any]:
    """Generate draft G6 materials, protocol spec, and simulated pipeline check outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    materials = build_materials(seed=SEED)
    spec = build_protocol_spec()
    _write_json(out_dir / "materials_draft.json", materials)
    _write_json(out_dir / "protocol_spec.json", spec)

    summaries: dict[str, Any] = {}
    for scenario in ("null_effect", "positive_effect_pipeline_test"):
        sim_rows = simulate_participants(scenario, seed=SEED)
        summary = analyze_g6_dataset(sim_rows, draws=BOOTSTRAP_DRAWS, seed=SEED)
        summary["scenario"] = scenario
        _write_jsonl(out_dir / f"simulated_participants_{scenario}.jsonl", sim_rows)
        _write_json(out_dir / f"simulated_analysis_{scenario}.json", summary)
        summaries[scenario] = summary
    return {"materials_checks": materials["equality_and_isolation_checks"], "simulated_summaries": summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare G6 draft materials and verify pipeline with simulated data.")
    parser.add_argument("--out", type=Path, default=Path("results/G6"))
    args = parser.parse_args()
    result = run_prepare_and_simulate(args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

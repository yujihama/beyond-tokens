"""CPU data generator for Wave 3 exploratory G2-G5 pipeline verification.

STRICT ISOLATION:
- Reads ONLY pilot/example/, results/G1_v2/data/train/, and results/G1_v2/data/dev/.
- NEVER accesses results/G1_v2/data/eval_v2, results/H5/data/eval_pairs,
  results/H6/data/eval_h6, or results/H6/data/eval_l6.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    AREAS,
    QUESTIONS,
    JsonlWriter,
    canonical_map_signature,
    check_bridge_id_disjointness,
    check_button_order_balance,
    check_disjoint_splits,
    check_structural_overlap,
    oracle_area_overlap_count,
    oracle_world_bits,
    utc_now_iso,
    validate_jsonl_file,
    write_json,
)
from experiments.g0_g1.data_g1 import PILOT_DIR, audit_sender_prompts, verify_world_set

G1_V2_DATA_DIR = REPO_ROOT / "results" / "G1_v2" / "data"
EXP_ROOT = REPO_ROOT / "results" / "exploratory_g2_g5"
EXP_DATA_DIR = EXP_ROOT / "data"
EXP_EVAL_DIR = EXP_DATA_DIR / "exp_eval"
EXP_SEED = 20261503
EXP_N_WORLDS = 128  # 8 patterns x 16

IT_AREA_MAP = {"北": "決済系", "中央": "認証系", "南": "通知系"}
IT_QUESTIONS = (
    "基盤1つの障害で2冗長系を同時に止められるか",
    "どの1基盤が障害でも少なくとも1冗長系は残るか",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with JsonlWriter(path, mode="w") as w:
        w.write_all(rows)
    validate_jsonl_file(path)


def _build_all_000_sigs() -> dict[str, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]:
    pairs = [(a, b) for a in (3, 4, 5) for b in range(a, 6)]
    out: dict[str, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = {}
    for p0, p1, p2 in product(pairs, repeat=3):
        roads = [
            {"area": "北", "routes": [[f"X0_{i}" for i in range(p0[0])], [f"Y0_{i}" for i in range(p0[1])]]},
            {"area": "中央", "routes": [[f"X1_{i}" for i in range(p1[0])], [f"Y1_{i}" for i in range(p1[1])]]},
            {"area": "南", "routes": [[f"X2_{i}" for i in range(p2[0])], [f"Y2_{i}" for i in range(p2[1])]]},
        ]
        out[canonical_map_signature(roads, include_area_names=True)] = (p0, p1, p2)
    assert len(out) == 216
    return out


def _load_allowed_reference_splits() -> dict[str, tuple[list[dict], list[dict], list[dict]]]:
    """Load ONLY pilot, G1_v2/train, and G1_v2/dev (protected eval splits untouched)."""
    out = {}
    for name, folder in (
        ("pilot", PILOT_DIR),
        ("train", G1_V2_DATA_DIR / "train"),
        ("dev", G1_V2_DATA_DIR / "dev"),
    ):
        out[name] = (
            _read_jsonl(folder / "sender_A.jsonl"),
            _read_jsonl(folder / "receiver_B.jsonl"),
            _read_jsonl(folder / "answer_key.jsonl"),
        )
    return out


def _make_world(
    rng: random.Random,
    bits: tuple[int, int, int],
    lengths: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    row_masks: list[tuple[int, int]],
    issued_ids: set[str],
    forbidden_sigs: set[str],
) -> tuple[dict, list[dict], dict, str]:
    def opaque(prefix: str) -> str:
        while True:
            name = prefix + f"{rng.getrandbits(32):08X}"
            if name not in issued_ids:
                issued_ids.add(name)
                return name

    for _ in range(1000):
        roads = []
        for i, area in enumerate(AREAS):
            l0, l1 = lengths[i]
            if rng.random() < 0.5:
                l0, l1 = l1, l0
            first = [f"__T{i}_0_{k}" for k in range(l0)]
            second = [f"__T{i}_1_{k}" for k in range(l1)]
            if bits[i]:
                ov = rng.randint(1, min(2, l0, l1))
                second[:ov] = rng.sample(first, ov)
            rng.shuffle(first)
            rng.shuffle(second)
            roads.append({"area": area, "routes": [first, second]})
        sig = canonical_map_signature(roads, include_area_names=True)
        if sig in forbidden_sigs:
            continue
        bmap: dict[str, str] = {}
        real_roads = []
        for entry in roads:
            r0 = [bmap.setdefault(b, opaque("B")) for b in entry["routes"][0]]
            r1 = [bmap.setdefault(b, opaque("B")) for b in entry["routes"][1]]
            real_roads.append({"area": entry["area"], "routes": [r0, r1]})
        assert oracle_world_bits(real_roads) == "".join(map(str, bits))
        wid = opaque("W")
        b_rows, answers = [], []
        for i, area in enumerate(AREAS):
            for j, statement in enumerate(QUESTIONS):
                qid = opaque("Q")
                labels = ["いいえ", "はい"]
                if row_masks[i][j]:
                    labels.reverse()
                b_rows.append(
                    {
                        "world_id": wid,
                        "question_id": qid,
                        "area": area,
                        "question": statement,
                        "buttons": labels,
                    }
                )
                yes = bool(bits[i] ^ j)
                answers.append(
                    {
                        "question_id": qid,
                        "yes": yes,
                        "button": labels.index("はい" if yes else "いいえ"),
                    }
                )
        rng.shuffle(real_roads)
        rng.shuffle(answers)
        return (
            {"world_id": wid, "roads": real_roads},
            b_rows,
            {"world_id": wid, "bits": "".join(map(str, bits)), "answers": answers},
            sig,
        )
    raise RuntimeError(f"Failed to sample unique signature for bits={bits}")


def generate_exp_eval(refs: dict[str, tuple[list[dict], list[dict], list[dict]]]) -> dict[str, Any]:
    issued_ids: set[str] = set()
    forbidden_sigs: set[str] = set()
    ref_000_sigs: set[str] = set()
    all_000 = _build_all_000_sigs()
    for name, (a_rows, b_rows, keys) in refs.items():
        k_by_w = {k["world_id"]: k["bits"] for k in keys}
        for r in a_rows:
            issued_ids.add(r["world_id"])
            for road in r["roads"]:
                for route in road["routes"]:
                    issued_ids.update(route)
            sig = canonical_map_signature(r["roads"], include_area_names=True)
            forbidden_sigs.add(sig)
            if k_by_w[r["world_id"]] == "000":
                ref_000_sigs.add(sig)
        for q in b_rows:
            issued_ids.add(q["question_id"])

    remaining_000 = [s for s in sorted(all_000) if s not in ref_000_sigs]
    rng = random.Random(EXP_SEED)
    rng.shuffle(remaining_000)
    assert len(remaining_000) >= 16, f"Only {len(remaining_000)} 000 signatures remain"
    picked_000 = remaining_000[:16]

    a_out, b_out, k_out, sigs_out = [], [], [], []
    all_pairs = [(a, b) for a in (3, 4, 5) for b in range(a, 6)]
    bits_list = list(product([0, 1], repeat=3))
    # 4 balanced nuisance blocks x 32 = 128 worlds (exact 50/50 button balance per area & question).
    schedule = []
    for block_idx in range(4):
        layouts = []
        masks = None
        for i in range(4):
            if i % 2 == 0:
                masks = [(0, 0), (1, 1), rng.choice([(0, 1), (1, 0)])]
                rng.shuffle(masks)
            else:
                masks = [(1 - a, 1 - b) for a, b in masks]
            layouts.append(masks)
        for bits in bits_list:
            for masks in layouts:
                schedule.append((bits, masks))
    assert len(schedule) == EXP_N_WORLDS
    rng.shuffle(schedule)

    idx_000 = 0
    local_forbidden = set(forbidden_sigs)
    for bits, row_masks in schedule:
        if bits == (0, 0, 0):
            sig_target = picked_000[idx_000]
            idx_000 += 1
            lengths = all_000[sig_target]
        else:
            lengths = (rng.choice(all_pairs), rng.choice(all_pairs), rng.choice(all_pairs))
        a_r, b_r, k_r, sig = _make_world(rng, bits, lengths, row_masks, issued_ids, local_forbidden)
        local_forbidden.add(sig)
        a_out.append(a_r)
        b_out.extend(b_r)
        k_out.append(k_r)
        sigs_out.append(sig)

    _write_jsonl(EXP_EVAL_DIR / "sender_A.jsonl", a_out)
    _write_jsonl(EXP_EVAL_DIR / "receiver_B.jsonl", b_out)
    _write_jsonl(EXP_EVAL_DIR / "answer_key.jsonl", k_out)

    verify = verify_world_set(a_out, b_out, k_out, label="exp_eval")
    leak = audit_sender_prompts(a_out, b_out, suffix_mode="neutral_slot")

    all_splits = {**refs, "exp_eval": (a_out, b_out, k_out)}
    w_disj = check_disjoint_splits({k: [r["world_id"] for r in v[0]] for k, v in all_splits.items()}, "world_id")
    q_disj = check_disjoint_splits({k: [r["question_id"] for r in v[1]] for k, v in all_splits.items()}, "question_id")
    b_disj = check_bridge_id_disjointness({k: v[0] for k, v in all_splits.items()})
    sig_disj = check_structural_overlap(
        {
            k: [canonical_map_signature(r["roads"], include_area_names=True) for r in v[0]]
            for k, v in all_splits.items()
        },
        "labeled_canonical_map_signature",
    )
    assert all(v == 0 for v in w_disj["overlaps"].values())
    assert all(v == 0 for v in q_disj["overlaps"].values())
    assert all(v == 0 for v in b_disj["overlaps"].values())
    assert all(v == 0 for v in sig_disj["overlaps"].values())

    return {
        "exp_eval_seed": EXP_SEED,
        "exp_eval_worlds": len(a_out),
        "exp_eval_questions": len(b_out),
        "verification": verify,
        "sender_leak_audit": leak,
        "world_id_disjointness": w_disj,
        "question_id_disjointness": q_disj,
        "bridge_id_disjointness": b_disj,
        "labeled_signature_disjointness": sig_disj,
        "protected_splits_accessed": False,
        "protected_splits_excluded_from_read": [
            "results/G1_v2/data/eval_v2",
            "results/H5/data/eval_pairs",
            "results/H6/data/eval_h6",
            "results/H6/data/eval_l6",
        ],
        "zero_zero_zero_pigeonhole_note": (
            f"6^3=216 area-labeled 000 length triples exist in {{3,4,5}}. "
            f"pilot+train+dev occupy {len(ref_000_sigs)} of 216; exp_eval draws 16 from the remaining "
            f"{len(remaining_000)} without reading eval_v2. Overlap against protected eval_v2 is therefore "
            "unverified by design."
        ),
    }


def generate_d_lexical(a_rows: list[dict], b_rows: list[dict], keys: list[dict]) -> list[dict]:
    """IT-service / shared-auth-infra lexical substitution of exp_eval (zero retraining)."""
    k_by_w = {k["world_id"]: k for k in keys}
    a_by_w = {r["world_id"]: r for r in a_rows}
    out = []
    for q in b_rows:
        wid = q["world_id"]
        ans = next(a for a in k_by_w[wid]["answers"] if a["question_id"] == q["question_id"])
        it_area = IT_AREA_MAP[q["area"]]
        q_idx = QUESTIONS.index(q["question"])
        it_roads = []
        for entry in a_by_w[wid]["roads"]:
            it_roads.append(
                {
                    "area": IT_AREA_MAP[entry["area"]],
                    "routes": [
                        [b.replace("B", "AUTH", 1) for b in entry["routes"][0]],
                        [b.replace("B", "AUTH", 1) for b in entry["routes"][1]],
                    ],
                }
            )
        out.append(
            {
                "world_id": wid,
                "question_id": q["question_id"],
                "orig_area": q["area"],
                "it_area": it_area,
                "question": IT_QUESTIONS[q_idx],
                "buttons": q["buttons"],
                "yes": ans["yes"],
                "correct_button": ans["button"],
                "roads_it": it_roads,
            }
        )
    _write_jsonl(EXP_DATA_DIR / "g5_d_lexical.jsonl", out)
    return out


def generate_d_two_hop(seed: int = EXP_SEED + 71) -> list[dict]:
    """128 two-stage document->source dependency cases (cannot be solved by document-name match alone)."""
    rng = random.Random(seed)
    rows = []
    for idx in range(128):
        shared_source = (idx % 2 == 1)
        n_docs_a = rng.randint(2, 3)
        n_docs_b = rng.randint(2, 3)
        docs_a = [f"DOC_{rng.getrandbits(24):06X}" for _ in range(n_docs_a)]
        docs_b = [f"DOC_{rng.getrandbits(24):06X}" for _ in range(n_docs_b)]
        # Document IDs are strictly disjoint so surface doc-name equality always fails!
        assert not (set(docs_a) & set(docs_b))
        sources_a = [f"SRC_{rng.getrandbits(24):06X}" for _ in range(n_docs_a)]
        sources_b = [f"SRC_{rng.getrandbits(24):06X}" for _ in range(n_docs_b)]
        if shared_source:
            ai = rng.randrange(n_docs_a)
            bi = rng.randrange(n_docs_b)
            sources_b[bi] = sources_a[ai]
        map_a = dict(zip(docs_a, sources_a))
        map_b = dict(zip(docs_b, sources_b))
        oracle_shared = bool(set(map_a.values()) & set(map_b.values()))
        assert oracle_shared == shared_source
        q_inv = (idx // 2) % 2 == 1
        yes = (not oracle_shared) if q_inv else oracle_shared
        buttons = ["いいえ", "はい"]
        if (idx // 4) % 2 == 1:
            buttons.reverse()
        q_text = (
            "2名の承認者が参照する資料の元データはすべて独立か"
            if q_inv
            else "2名の承認者が参照する資料は共通の元データに依存するか"
        )
        rows.append(
            {
                "case_id": f"D2H_{idx:03d}",
                "approver_a_docs": docs_a,
                "approver_b_docs": docs_b,
                "doc_to_source": {**map_a, **map_b},
                "shared_source": oracle_shared,
                "question": q_text,
                "buttons": buttons,
                "yes": yes,
                "correct_button": buttons.index("はい" if yes else "いいえ"),
            }
        )
    _write_jsonl(EXP_DATA_DIR / "g5_d_two_hop.jsonl", rows)
    return rows


def generate_q_composite(keys: list[dict], seed: int = EXP_SEED + 97) -> list[dict]:
    """Composite 2-area AND / XOR questions on exp_eval (128 worlds x 4 = 512 questions)."""
    rng = random.Random(seed)
    rows = []
    pairs = [("北", "中央", 0, 1), ("中央", "南", 1, 2)]
    for k_row in keys:
        wid = k_row["world_id"]
        bits = [int(c) for c in k_row["bits"]]
        for a1, a2, i1, i2 in pairs:
            for op in ("AND", "XOR"):
                yes = bool(bits[i1] and bits[i2]) if op == "AND" else bool(bits[i1] ^ bits[i2])
                buttons = ["いいえ", "はい"]
                if rng.random() < 0.5:
                    buttons.reverse()
                q_text = (
                    f"{a1}区画と{a2}区画の両方で橋1つの閉鎖で2経路が同時に止まるか"
                    if op == "AND"
                    else f"{a1}区画と{a2}区画の片方だけで橋1つの閉鎖で2経路が同時に止まるか"
                )
                rows.append(
                    {
                        "world_id": wid,
                        "question_id": f"{wid}_{a1}_{a2}_{op}",
                        "op": op,
                        "areas": [a1, a2],
                        "question": q_text,
                        "buttons": buttons,
                        "yes": yes,
                        "correct_button": buttons.index("はい" if yes else "いいえ"),
                    }
                )
    _write_jsonl(EXP_DATA_DIR / "g5_q_composite.jsonl", rows)
    return rows


def generate_general_tasks_256(seed: int = EXP_SEED + 131) -> list[dict]:
    """256 general 2-button retention questions unrelated to <SIG_0>..<SIG_7> tokens."""
    rng = random.Random(seed)
    rows = []
    # 128 arithmetic comparisons
    for i in range(128):
        a = rng.randint(10, 999)
        b = rng.randint(10, 999)
        while a == b:
            b = rng.randint(10, 999)
        ask_gt = (i % 2 == 0)
        yes = (a > b) if ask_gt else (a < b)
        buttons = ["いいえ", "はい"] if (i // 2) % 2 == 0 else ["はい", "いいえ"]
        rel = "大きい" if ask_gt else "小さい"
        rows.append(
            {
                "task_id": f"GEN_{i:03d}",
                "category": "arithmetic_compare",
                "prompt": f"質問:{a}は{b}より{rel}か\n0:{buttons[0]}\n1:{buttons[1]}\n答え:",
                "buttons": buttons,
                "correct_button": buttons.index("はい" if yes else "いいえ"),
            }
        )
    # 64 Japanese factual / category checks
    facts = [
        ("東京は日本の首都か", True),
        ("大阪は北海道にあるか", False),
        ("1日は24時間か", True),
        ("1週間は10日か", False),
        ("水は摂氏100度で沸騰するか", True),
        ("鉄は常温で気体か", False),
        ("三角形の内角の和は180度か", True),
        ("正方形の辺の数は5本か", False),
        ("太陽は地球の衛星か", False),
        ("月は地球の周りを通るか", True),
        ("哺乳類は卵を必ず産むか", False),
        ("クジラは哺乳類か", True),
        ("英語のAppleはりんごを意味するか", True),
        ("英語のColdは熱いを意味するか", False),
        ("2足す3は5か", True),
        ("4掛ける5は25か", False),
    ]
    for j in range(64):
        stmt, yes = facts[j % len(facts)]
        buttons = ["いいえ", "はい"] if j % 2 == 0 else ["はい", "いいえ"]
        rows.append(
            {
                "task_id": f"GEN_{128 + j:03d}",
                "category": "ja_fact_and_vocab",
                "prompt": f"質問:{stmt}\n0:{buttons[0]}\n1:{buttons[1]}\n答え:",
                "buttons": buttons,
                "correct_button": buttons.index("はい" if yes else "いいえ"),
            }
        )
    # 64 synonym / negation checks
    pairs = [
        ("「増加する」と「増える」は似た意味か", True),
        ("「増加する」と「減る」は同じ意味か", False),
        ("「閉鎖する」と「開通する」は同じ意味か", False),
        ("「停止する」と「止まる」は似た意味か", True),
        ("「大きい」は「小さい」ではないか", True),
        ("「正しい」は「誤り」と同じか", False),
        ("「開始」と「始まり」は近い意味か", True),
        ("「終了」と「継続」は同じ意味か", False),
    ]
    for k in range(64):
        stmt, yes = pairs[k % len(pairs)]
        buttons = ["いいえ", "はい"] if (k // 2) % 2 == 0 else ["はい", "いいえ"]
        rows.append(
            {
                "task_id": f"GEN_{192 + k:03d}",
                "category": "ja_synonym_negation",
                "prompt": f"質問:{stmt}\n0:{buttons[0]}\n1:{buttons[1]}\n答え:",
                "buttons": buttons,
                "correct_button": buttons.index("はい" if yes else "いいえ"),
            }
        )
    assert len(rows) == 256
    _write_jsonl(EXP_DATA_DIR / "general_tasks_256.jsonl", rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=EXP_SEED)
    args = parser.parse_args()
    assert args.seed == EXP_SEED, "Seed is fixed to 20261503 for Wave 3 exploratory audit."

    refs = _load_allowed_reference_splits()
    audit = generate_exp_eval(refs)
    a_exp = _read_jsonl(EXP_EVAL_DIR / "sender_A.jsonl")
    b_exp = _read_jsonl(EXP_EVAL_DIR / "receiver_B.jsonl")
    k_exp = _read_jsonl(EXP_EVAL_DIR / "answer_key.jsonl")

    d_lex = generate_d_lexical(a_exp, b_exp, k_exp)
    d_2h = generate_d_two_hop()
    q_comp = generate_q_composite(k_exp)
    gen256 = generate_general_tasks_256()

    audit["g5_d_lexical_count"] = len(d_lex)
    audit["g5_d_two_hop_count"] = len(d_2h)
    audit["g5_q_composite_count"] = len(q_comp)
    audit["g3_general_tasks_count"] = len(gen256)
    audit["recorded_at"] = utc_now_iso()
    audit["official_gate_status"] = "未評価"
    audit["gate_verdict_allowed"] = False
    audit["exploratory_pipeline_verification"] = True
    write_json(EXP_ROOT / "data_audit.json", audit)
    print(json.dumps({
        "exp_eval_worlds": audit["exp_eval_worlds"],
        "exp_eval_questions": audit["exp_eval_questions"],
        "sig_overlaps": audit["labeled_signature_disjointness"]["overlaps"],
        "g5_d_lexical": len(d_lex),
        "g5_d_two_hop": len(d_2h),
        "g5_q_composite": len(q_comp),
        "g3_general_tasks": len(gen256),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

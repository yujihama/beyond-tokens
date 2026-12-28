"""G1 dataset generator, pilot-32 verifier, prompt builders, and leakage audits."""
from __future__ import annotations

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
    check_no_forbidden_substrings,
    oracle_area_overlap_count,
    oracle_world_bits,
    utc_now_iso,
    validate_jsonl_file,
    write_json,
)

PILOT_DIR = REPO_ROOT / "pilot" / "example"
OUT_DATA_DIR = REPO_ROOT / "results" / "G1" / "data"

# Split sizes: multiples of 32 (8 bit patterns x 4 balanced nuisance schedules).
DEFAULT_SPLIT_COUNTS = {
    "train": 2048,
    "dev": 256,
    "eval": 512,
}
SPLIT_SEEDS = {
    "train": 20261301,
    "dev": 20261302,
    "eval": 20261303,
}

# Fixed neutral sender suffix variants (contain zero question words or answer words).
SENDER_SUFFIX_NONE = ""
SENDER_SUFFIX_NEUTRAL_SLOT = "\n【記録終端】"
SENDER_SUFFIX_MAP_STATE = "\n全3区画の経路記録は以上。照合用状態:"

FORBIDDEN_IN_SENDER = (
    QUESTIONS[0],
    QUESTIONS[1],
    "閉鎖",
    "止められる",
    "残るか",
    "2本以上",
    "共通",
    "はい",
    "いいえ",
    "buttons",
    "question_id",
    "world_id",
    "answer",
    "bits",
    "正解",
    "選択番号",
    "ボタン",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify_world_set(
    a_rows: list[dict[str, Any]],
    b_rows: list[dict[str, Any]],
    keys: list[dict[str, Any]],
    label: str = "dataset",
) -> dict[str, Any]:
    """Independently verify single-bridge closure oracle, bits, buttons, and balance."""
    a_by_w = {r["world_id"]: r for r in a_rows}
    k_by_w = {r["world_id"]: r for r in keys}
    assert len(a_by_w) == len(a_rows), f"{label}: duplicate world_id in sender"
    assert len(k_by_w) == len(keys), f"{label}: duplicate world_id in keys"
    assert set(a_by_w) == set(k_by_w), f"{label}: sender/key world_id mismatch"
    assert len(b_rows) == 6 * len(a_rows), f"{label}: expected 6 questions per world"

    b_by_q = {r["question_id"]: r for r in b_rows}
    assert len(b_by_q) == len(b_rows), f"{label}: duplicate question_id"

    pattern_counts: Counter[str] = Counter()
    overlap_counts: Counter[int] = Counter()
    mismatches = 0
    for wid, a_row in a_by_w.items():
        computed_bits = oracle_world_bits(a_row["roads"])
        key_row = k_by_w[wid]
        if computed_bits != key_row["bits"]:
            mismatches += 1
            raise AssertionError(f"{label}: bits mismatch on {wid}: {computed_bits} != {key_row['bits']}")
        pattern_counts[computed_bits] += 1
        by_area = {entry["area"]: entry["routes"] for entry in a_row["roads"]}
        for area in AREAS:
            overlap_counts[oracle_area_overlap_count(by_area[area])] += 1

        ans_by_q = {a["question_id"]: a for a in key_row["answers"]}
        assert len(ans_by_q) == 6
        for qid, ans in ans_by_q.items():
            q_row = b_by_q[qid]
            assert q_row["world_id"] == wid
            area_idx = AREAS.index(q_row["area"])
            q_idx = QUESTIONS.index(q_row["question"])
            expected_yes = bool(int(computed_bits[area_idx]) ^ q_idx)
            expected_btn = q_row["buttons"].index("はい" if expected_yes else "いいえ")
            if ans["yes"] != expected_yes or ans["button"] != expected_btn:
                mismatches += 1
                raise AssertionError(f"{label}: answer mismatch on {wid}/{qid}")

    btn_stats = check_button_order_balance(b_rows)
    return {
        "label": label,
        "worlds": len(a_rows),
        "questions": len(b_rows),
        "oracle_mismatches": mismatches,
        "pattern_counts": dict(sorted(pattern_counts.items())),
        "area_overlap_counts": {str(k): v for k, v in sorted(overlap_counts.items())},
        "button_balance": btn_stats,
    }


def make_worlds(n_worlds: int, seed: int, forbidden_ids: set[str]) -> tuple[list[dict], list[dict], list[dict]]:
    """Generate balanced synthetic bridge worlds following pilot/make_pilot.py logic."""
    if n_worlds % 32 != 0:
        raise ValueError(f"n_worlds must be a multiple of 32, got {n_worlds}.")
    r = random.Random(seed)
    n_blocks = n_worlds // 32
    issued = set(forbidden_ids)

    def opaque(prefix: str) -> str:
        while True:
            name = prefix + f"{r.getrandbits(32):08X}"
            if name not in issued:
                issued.add(name)
                return name

    a_rows: list[dict] = []
    b_rows: list[dict] = []
    keys: list[dict] = []

    for _ in range(n_blocks):
        layouts = []
        masks = None
        for i in range(4):
            lengths = [3, 3, 4, 4, 5, 5]
            r.shuffle(lengths)
            if i % 2 == 0:
                masks = [(0, 0), (1, 1), r.choice([(0, 1), (1, 0)])]
                r.shuffle(masks)
            else:
                masks = [(1 - a, 1 - b) for a, b in masks]
            layouts.append((lengths, masks))
        schedule = [(bits, layout) for bits in product([0, 1], repeat=3) for layout in layouts]
        r.shuffle(schedule)

        for bits, (lengths, row_masks) in schedule:
            wid = opaque("W")
            roads = []
            answers = []
            for i, area in enumerate(AREAS):
                first = [opaque("B") for _ in range(lengths[2 * i])]
                second = [opaque("B") for _ in range(lengths[2 * i + 1])]
                if bits[i]:
                    overlap = r.randint(1, 2)
                    second[:overlap] = r.sample(first, overlap)
                r.shuffle(first)
                r.shuffle(second)
                roads.append({"area": area, "routes": [first, second]})
                for j, statement in enumerate(QUESTIONS):
                    qid = opaque("Q")
                    labels = ["いいえ", "はい"]
                    if row_masks[i][j]:
                        labels.reverse()
                    b_rows.append({
                        "world_id": wid,
                        "question_id": qid,
                        "area": area,
                        "question": statement,
                        "buttons": labels,
                    })
                    yes = bool(bits[i] ^ j)
                    answers.append({
                        "question_id": qid,
                        "yes": yes,
                        "button": labels.index("はい" if yes else "いいえ"),
                    })
            r.shuffle(roads)
            r.shuffle(answers)
            a_rows.append({"world_id": wid, "roads": roads})
            keys.append({"world_id": wid, "bits": "".join(map(str, bits)), "answers": answers})

    for rows in (a_rows, b_rows, keys):
        r.shuffle(rows)
    return a_rows, b_rows, keys


def format_map_body(roads: list[dict[str, Any]]) -> str:
    """Format only the map contents (no world_id, no questions, no answers)."""
    lines = ["以下は3つの区画（北・中央・南）の道路地図です。各区画には経路1と経路2があり、それぞれ通る橋のIDが並びます。"]
    for entry in roads:
        area = entry["area"]
        r0 = " - ".join(entry["routes"][0])
        r1 = " - ".join(entry["routes"][1])
        lines.append(f"[{area}] 経路1: {r0} / 経路2: {r1}")
    return "\n".join(lines)


def format_sender_prompt(roads: list[dict[str, Any]], suffix_mode: str = "map_state") -> str:
    """Build sender A prompt strictly excluding questions, answers, and IDs."""
    body = format_map_body(roads)
    if suffix_mode == "none":
        text = body
    elif suffix_mode == "neutral_slot":
        text = body + SENDER_SUFFIX_NEUTRAL_SLOT
    elif suffix_mode == "map_state":
        text = body + SENDER_SUFFIX_MAP_STATE
    elif suffix_mode == "fixed16":
        # Neutral 16-slot suffix (not used for G1 single-position baseline, reserved for checks).
        text = body + "\n状態スロット:" + "".join(f"<{i:02d}>" for i in range(1, 17))
    else:
        raise ValueError(f"Unknown suffix_mode: {suffix_mode!r}")
    return text


def format_receiver_question(q_row: dict[str, Any]) -> str:
    """Build receiver B question prompt suffix after injected communication slot."""
    btn0, btn1 = q_row["buttons"]
    return (
        f"\n区画:{q_row['area']}\n"
        f"質問:{q_row['question']}\n"
        f"0:{btn0}\n"
        f"1:{btn1}\n"
        f"答え:"
    )


def format_full_prompt(roads: list[dict[str, Any]], q_row: dict[str, Any]) -> str:
    """Build single-model FULL prompt with map and question."""
    return format_map_body(roads) + "\n" + format_receiver_question(q_row)


def format_txt_summary_rule(roads: list[dict[str, Any]]) -> str:
    """Build compact 3-bit natural-language summary (TXT-rule upper baseline)."""
    by_area = {entry["area"]: entry["routes"] for entry in roads}
    parts = []
    for area in AREAS:
        ov = oracle_area_overlap_count(by_area[area])
        parts.append(f"{area}:共通橋{'あり' if ov >= 1 else 'なし'}")
    return "要約: " + "、".join(parts) + "。"


def audit_sender_prompts(
    a_rows: list[dict[str, Any]],
    b_rows: list[dict[str, Any]],
    suffix_mode: str = "map_state",
) -> dict[str, Any]:
    """Check every sender prompt for zero question/answer/metadata leakage."""
    world_ids = {r["world_id"] for r in a_rows}
    question_ids = {r["question_id"] for r in b_rows}
    checked = 0
    for row in a_rows:
        prompt = format_sender_prompt(row["roads"], suffix_mode=suffix_mode)
        check_no_forbidden_substrings(prompt, FORBIDDEN_IN_SENDER, context=f"sender/{row['world_id']}")
        if row["world_id"] in prompt:
            raise ValueError(f"world_id leaked into sender prompt: {row['world_id']}")
        checked += 1
    # Spot check a random sample against full ID sets is redundant since opaque IDs start with W/Q
    # and bridge IDs start with B. Verify no W/Q-prefixed 8-hex IDs exist in prompts.
    import re
    wq_pat = re.compile(r"\b[WQ][0-9A-F]{8}\b")
    for row in a_rows:
        prompt = format_sender_prompt(row["roads"], suffix_mode=suffix_mode)
        hits = wq_pat.findall(prompt)
        if hits:
            raise ValueError(f"Opaque ID leaked into sender prompt: {hits}")
    return {
        "suffix_mode": suffix_mode,
        "prompts_checked": checked,
        "forbidden_terms_checked": list(FORBIDDEN_IN_SENDER),
        "world_ids_in_set": len(world_ids),
        "question_ids_in_set": len(question_ids),
        "leakage_count": 0,
    }


def _write_split(split_dir: Path, a_rows: list[dict], b_rows: list[dict], keys: list[dict]) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("sender_A.jsonl", a_rows),
        ("receiver_B.jsonl", b_rows),
        ("answer_key.jsonl", keys),
    ):
        path = split_dir / name
        with JsonlWriter(path, mode="w") as w:
            w.write_all(rows)
        validate_jsonl_file(path)


def load_split(split_name: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Load generated split ('train', 'dev', 'eval') or 'pilot'."""
    folder = PILOT_DIR if split_name == "pilot" else (OUT_DATA_DIR / split_name)
    return (
        _read_jsonl(folder / "sender_A.jsonl"),
        _read_jsonl(folder / "receiver_B.jsonl"),
        _read_jsonl(folder / "answer_key.jsonl"),
    )


def generate_all(split_counts: dict[str, int] | None = None) -> dict[str, Any]:
    counts = dict(split_counts or DEFAULT_SPLIT_COUNTS)
    # T05: verify pilot/example/ first
    p_a, p_b, p_k = load_split("pilot")
    pilot_report = verify_world_set(p_a, p_b, p_k, label="pilot_32")

    issued_ids: set[str] = set()
    for r in p_a:
        issued_ids.add(r["world_id"])
        for road in r["roads"]:
            for route in road["routes"]:
                issued_ids.update(route)
    for r in p_b:
        issued_ids.add(r["question_id"])

    splits_data: dict[str, tuple[list[dict], list[dict], list[dict]]] = {"pilot": (p_a, p_b, p_k)}
    verifications = {"pilot": pilot_report}
    leak_audits = {"pilot": audit_sender_prompts(p_a, p_b, suffix_mode="map_state")}

    for name in ("train", "dev", "eval"):
        a_rows, b_rows, keys = make_worlds(counts[name], SPLIT_SEEDS[name], issued_ids)
        for r in a_rows:
            issued_ids.add(r["world_id"])
            for road in r["roads"]:
                for route in road["routes"]:
                    issued_ids.update(route)
        for r in b_rows:
            issued_ids.add(r["question_id"])
        _write_split(OUT_DATA_DIR / name, a_rows, b_rows, keys)
        splits_data[name] = (a_rows, b_rows, keys)
        verifications[name] = verify_world_set(a_rows, b_rows, keys, label=name)
        for smode in ("none", "neutral_slot", "map_state"):
            rep = audit_sender_prompts(a_rows, b_rows, suffix_mode=smode)
            if smode == "map_state":
                leak_audits[name] = rep

    # Disjointness audits across pilot + train + dev + eval
    world_disjoint = check_disjoint_splits(
        {k: [r["world_id"] for r in v[0]] for k, v in splits_data.items()},
        label="world_id",
    )
    question_disjoint = check_disjoint_splits(
        {k: [r["question_id"] for r in v[1]] for k, v in splits_data.items()},
        label="question_id",
    )
    bridge_disjoint = check_bridge_id_disjointness(
        {k: v[0] for k, v in splits_data.items()}
    )

    # Measure relabeled topology signature overlap honestly (noting finite 000 class count).
    sig_sets_labeled = {
        k: {canonical_map_signature(r["roads"], include_area_names=True) for r in v[0]}
        for k, v in splits_data.items()
    }
    sig_sets_unlabeled = {
        k: {canonical_map_signature(r["roads"], include_area_names=False) for r in v[0]}
        for k, v in splits_data.items()
    }
    sig_overlap_labeled = {}
    sig_overlap_unlabeled = {}
    names = list(splits_data.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            sig_overlap_labeled[f"{a}__{b}"] = len(sig_sets_labeled[a] & sig_sets_labeled[b])
            sig_overlap_unlabeled[f"{a}__{b}"] = len(sig_sets_unlabeled[a] & sig_sets_unlabeled[b])

    # Overlap breakdown by bits pattern between train/dev/eval
    sig_overlap_by_bits: dict[str, dict[str, int]] = {}
    for bits in ("".join(p) for p in product("01", repeat=3)):
        sets_b = {}
        for name in ("train", "dev", "eval"):
            a_rows, _, keys = splits_data[name]
            k_by_w = {k["world_id"]: k["bits"] for k in keys}
            sets_b[name] = {
                canonical_map_signature(r["roads"], include_area_names=True)
                for r in a_rows if k_by_w[r["world_id"]] == bits
            }
        sig_overlap_by_bits[bits] = {
            "train_unique": len(sets_b["train"]),
            "dev_unique": len(sets_b["dev"]),
            "eval_unique": len(sets_b["eval"]),
            "train__dev": len(sets_b["train"] & sets_b["dev"]),
            "train__eval": len(sets_b["train"] & sets_b["eval"]),
            "dev__eval": len(sets_b["dev"] & sets_b["eval"]),
        }

    report = {
        "recorded_at": utc_now_iso(),
        "split_counts": counts,
        "split_seeds": SPLIT_SEEDS,
        "verifications": verifications,
        "sender_leakage_audits": leak_audits,
        "world_id_disjointness": world_disjoint,
        "question_id_disjointness": question_disjoint,
        "bridge_id_disjointness": bridge_disjoint,
        "relabeled_topology_note": (
            "bits=000 (disjoint routes of lengths [3,3,4,4,5,5]) admits only 21 unordered "
            "area-labeled (90 ordered-route) and 5 unlabeled length-pair classes across all "
            "possible bridge IDs, so relabeled topology overlap is reported transparently rather "
            "than artificially claimed to be zero. world_id, question_id, and bridge_id are strictly "
            "disjoint across pilot/train/dev/eval."
        ),
        "relabeled_signature_counts_labeled": {k: len(v) for k, v in sig_sets_labeled.items()},
        "relabeled_signature_overlaps_labeled": sig_overlap_labeled,
        "relabeled_signature_counts_unlabeled": {k: len(v) for k, v in sig_sets_unlabeled.items()},
        "relabeled_signature_overlaps_unlabeled": sig_overlap_unlabeled,
        "relabeled_signature_overlap_by_bits_labeled": sig_overlap_by_bits,
    }
    write_json(REPO_ROOT / "results" / "G1" / "data_audit.json", report)
    return report


def main() -> None:
    rep = generate_all()
    print(json.dumps({
        "pilot_oracle_mismatches": rep["verifications"]["pilot"]["oracle_mismatches"],
        "split_worlds": {k: rep["verifications"][k]["worlds"] for k in ("train", "dev", "eval")},
        "world_overlaps": rep["world_id_disjointness"]["overlaps"],
        "question_overlaps": rep["question_id_disjointness"]["overlaps"],
        "bridge_overlaps": rep["bridge_id_disjointness"]["overlaps"],
        "leakage_counts": {k: v["leakage_count"] for k, v in rep["sender_leakage_audits"].items()},
        "sig_overlaps_labeled": rep["relabeled_signature_overlaps_labeled"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Development-only synthetic bridge tasks, generated offline with Python 3.10+."""
import argparse
from itertools import product
import json
from pathlib import Path
import random

AREAS = ("北", "中央", "南")
QUESTIONS = (
    "橋1つの閉鎖で2経路を同時に止められるか",
    "どの1橋が閉鎖しても少なくとも1経路は残るか",
)
NAMES = ("sender_A.jsonl", "receiver_B.jsonl", "answer_key.jsonl")
SEED = 20261227


def make(seed=SEED):
    # Replicate the same nuisance schedules across the eight logical patterns.
    # One district sees both questions flipped, one neither, and one just one.
    r = random.Random(seed)
    layouts = []
    for i in range(4):
        lengths = [3, 3, 4, 4, 5, 5]
        r.shuffle(lengths)
        if i % 2 == 0:
            masks = [(0, 0), (1, 1), r.choice([(0, 1), (1, 0)])]
            r.shuffle(masks)
        else:
            masks = [(1-a, 1-b) for a, b in masks]
        layouts.append((lengths, masks))
    schedule = [(bits, layout) for bits in product([0, 1], repeat=3) for layout in layouts]
    r.shuffle(schedule)
    issued = set()

    def opaque(prefix):
        while True:
            name = prefix + f"{r.getrandbits(32):08X}"
            if name not in issued:
                issued.add(name)
                return name

    a_rows, b_rows, keys = [], [], []
    for bits, (lengths, masks) in schedule:
        wid = opaque("W")
        roads, answers = [], []
        for i, area in enumerate(AREAS):
            first = [opaque("B") for _ in range(lengths[2*i])]
            second = [opaque("B") for _ in range(lengths[2*i+1])]
            if bits[i]:
                overlap = r.randint(1, 2)
                second[:overlap] = r.sample(first, overlap)
            r.shuffle(first)
            r.shuffle(second)
            roads.append({"area": area, "routes": [first, second]})
            for j, statement in enumerate(QUESTIONS):
                qid = opaque("Q")
                # The default order is [no, yes]. Reverse the answer buttons only.
                labels = ["いいえ", "はい"]
                if masks[i][j]:
                    labels.reverse()
                b_rows.append({"world_id": wid, "question_id": qid, "area": area,
                               "question": statement, "buttons": labels})
                yes = bool(bits[i] ^ j)
                answers.append({"question_id": qid, "yes": yes,
                                "button": labels.index("はい" if yes else "いいえ")})
        r.shuffle(roads)
        r.shuffle(answers)
        a_rows.append({"world_id": wid, "roads": roads})
        keys.append({"world_id": wid, "bits": "".join(map(str, bits)), "answers": answers})
    for rows in (a_rows, b_rows, keys):
        r.shuffle(rows)
    return a_rows, b_rows, keys


def read(folder):
    return tuple([json.loads(line) for line in (folder / n).read_text(encoding="utf-8").splitlines()]
                 for n in NAMES)


def write(folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / n for n in NAMES]
    if any(p.exists() for p in paths):
        raise FileExistsError("出力先に同名のファイルがあります。別のフォルダーを指定してください。")
    for path, rows in zip(paths, data):
        with path.open("x", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="開発用の地図32件と、各地図に対応する問題を作成します。")
    ap.add_argument("--out", type=Path, default=Path("generated"))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    data = make(args.seed)
    write(args.out, data)
    print(" / ".join(f"{n} {len(rows)}行" for n, rows in zip(NAMES, data)))

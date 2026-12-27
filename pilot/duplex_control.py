"""Verify a three-message lookup protocol using only the standard library."""

import json
import random
import re
from dataclasses import dataclass
from typing import Optional

N = 16
TRIALS = 512
LABELS = tuple(range(N))
SEEDS = {"maps": 613, "precommitted": 907, "question": 1051}
BITS = {
    "duplex": 12,
    "precommitted": 12,
    "zero": 12,
    "replaced": 12,
    "one_way_full": 68,
    "one_way_partial": 12,
    "one_way_japanese": None,
}


@dataclass(frozen=True)
class Parent:
    s: int
    f: tuple[int, ...]   # bridge to part, held by A
    g: tuple[int, ...]   # district to bridge, held by B
    t: int               # chosen by B before receiving s


def parents():
    maps = random.Random(SEEDS["maps"])
    independent = random.Random(SEEDS["precommitted"])
    result = []
    for _ in range(TRIALS):
        f = tuple(maps.sample(LABELS, N))
        g = tuple(maps.sample(LABELS, N))
        t = independent.randrange(N)
        s = maps.randrange(N)
        result.append(Parent(s, f, g, t))
    return result


def japanese(s, f):
    return f"出発区画は{s}です。" + "".join(
        f"橋{i}には部品{part}が対応します。" for i, part in enumerate(f)
    )


def parse_japanese(text):
    start, *rows, end = text.split("。")
    first = re.fullmatch(r"出発区画は([0-9]+)です", start)
    if not first or end or len(rows) != N:
        raise ValueError("日本語の入力形式か橋の件数が一致しません。")
    s = int(first[1])
    f = []
    for i, row in enumerate(rows):
        match = re.fullmatch(r"橋([0-9]+)には部品([0-9]+)が対応します", row)
        if not match or int(match[1]) != i:
            raise ValueError("橋の番号か記述形式が一致しません。")
        f.append(int(match[2]))
    if s not in LABELS or sorted(f) != list(LABELS):
        raise ValueError("区画番号または部品番号が不正です。")
    return s, tuple(f)


def one_way_b(g, message):
    s, *entries = message
    bridge = g[s]
    return entries[bridge] if bridge < len(entries) else None


def b_reply(g, district):
    return g[district]


def a_return(f, reply):
    return f[reply]


def exchange(parent, replacement):
    # No question exists at this point. Each message comprises 4-bit IDs.
    before = b_reply(parent.g, parent.t)
    first = parent.s
    replies = {
        "duplex": b_reply(parent.g, first),
        "precommitted": before,
        "zero": 0,
        "replaced": replacement,
    }
    transcripts = {
        key: (first, reply, a_return(parent.f, reply))
        for key, reply in replies.items()
    }
    predictions = {k: msg[-1] for k, msg in transcripts.items()}
    for mode, entries in [("one_way_full", parent.f), ("one_way_partial", parent.f[:2])]:
        packet = (first, *entries)
        transcripts[mode] = packet
        predictions[mode] = one_way_b(parent.g, packet)
    text = japanese(first, parent.f)
    decoded_s, decoded_f = parse_japanese(text)
    if (decoded_s, decoded_f) != (parent.s, parent.f):
        raise ValueError("日本語から復元した出発区画または対応表が一致しません。")
    predictions["one_way_japanese"] = one_way_b(parent.g, (decoded_s, *decoded_f))
    return transcripts, predictions, len(text.encode("utf-8"))


def reference(parent, subset):
    # Score by the inverse relation, independently of packet decoding.
    bridges = {i for i, part in enumerate(parent.f) if part in subset}
    yes_districts = {j for j, bridge in enumerate(parent.g) if bridge in bridges}
    return parent.s in yes_districts


def classify(part: Optional[int], subset):
    return None if part is None else part in subset


def example():
    g, f = list(LABELS), list(LABELS)
    g[2], g[9] = g[9], g[2]
    f[9], f[5] = f[5], f[9]
    p = Parent(2, tuple(f), tuple(g), 1)
    messages, parts, _ = exchange(p, 7)
    query = tuple(range(8))
    return {
        "counted_in_trials": False, "messages": messages["duplex"],
        "subset": query, "answer": classify(parts["duplex"], query),
    }


def run():
    trials = parents()
    # Cyclic permutation of the truthful replies among different parent trials.
    different = trials[1:] + trials[:1]
    exchanges = [
        exchange(p, b_reply(donor.g, donor.s))
        for p, donor in zip(trials, different)
    ]
    # All channels are closed before the questions are sampled.
    questions = random.Random(SEEDS["question"])
    data = {key: dict(logical_bits=bits, answered=0, correct=0, exact_part=0)
            for key, bits in BITS.items()}
    counts = []
    positive = 0
    for p, (_, predictions, size) in zip(trials, exchanges):
        subset = frozenset(questions.sample(LABELS, N // 2))
        truth = reference(p, subset)
        target = p.f[p.g[p.s]]
        if (target in subset) != truth:
            raise ValueError("直接参照と逆向きの検算で答えが一致しません。")
        positive += truth
        counts.append(size)
        for mode, part in predictions.items():
            result = classify(part, subset)
            data[mode]["answered"] += result is not None
            data[mode]["correct"] += result == truth
            data[mode]["exact_part"] += part == target
    for item in data.values():
        a = item["answered"]
        item["abstained"] = TRIALS - a
        item["coverage"] = a / TRIALS
        item["accuracy_answered"] = item["correct"] / a if a else None
        item["correct_over_all"] = item["correct"] / TRIALS
        item["exact_part_over_all"] = item["exact_part"] / TRIALS
    return {
        "kind": "deterministic_protocol_check_without_models", "seeds": SEEDS,
        "trials": TRIALS, "domain_size": N, "subset_size": N // 2,
        "yes": positive, "no": TRIALS - positive,
        "question_drawn_after_exchange": True, "inverse_checks_passed": TRIALS,
        "japanese_roundtrips": TRIALS,
        "japanese_utf8_bytes": {"min": min(counts), "max": max(counts),
                                "mean": sum(counts) / TRIALS},
        "protocols": data, "example": example(),
    }


def render():
    return json.dumps(run(), indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    print(render(), end="")

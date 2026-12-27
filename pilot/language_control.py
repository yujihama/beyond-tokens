"""Compare what three fixed Japanese descriptions preserve. No model is loaded."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re

from make_pilot import AREAS, QUESTIONS, read

BASE = Path(__file__).resolve().parent
BRIDGE = r"B[0-9A-F]{8}"
TERMS = {"有無": ("なし", "あり"), "本数": ("零本", "一本", "二本")}


def canonical(roads):
    """Keep both route order and the sequence of bridge IDs within each route."""
    by_area = {r["area"]: r["routes"] for r in roads}
    if len(roads) != 3 or set(by_area) != set(AREAS):
        raise ValueError("3区画を1件ずつ指定してください。")
    for pair in by_area.values():
        if len(pair) != 2 or any(
            not 3 <= len(route) <= 5 or len(route) != len(set(route))
            or not all(re.fullmatch(BRIDGE, name) for name in route)
            for route in pair
        ):
            raise ValueError("経路数、経路長、橋の識別子を確認してください。")
    return {area: by_area[area] for area in AREAS}


def shared(pair):
    return len(set(pair[0]).intersection(pair[1]))


def describe(roads):
    """Sender reads routes only. No question, button, world ID, or key is used."""
    layout = canonical(roads)
    full = "".join(
        f"{area}区画の経路{i}では、" + "、".join("橋" + b for b in route) + "の順に渡ります。"
        for area, pair in layout.items() for i, route in enumerate(pair, 1)
    )
    messages = {"full": full}
    for name, field in (("presence", "有無"), ("count", "本数")):
        sentences = []
        for area, pair in layout.items():
            n = shared(pair)
            if n > 2:
                raise ValueError("この対照試験では共通橋を0〜2本に限定します。")
            word = TERMS[field][int(n > 0) if name == "presence" else n]
            sentences.append(f"{area}区画の共通橋の{field}は「{word}」です。")
        messages[name] = "".join(sentences)
    return messages


def sentences(text, expected):
    parts = text.split("。")
    if len(parts) != expected + 1 or parts[-1]:
        raise ValueError("文の数または末尾の句点を確認してください。")
    return parts[:-1]


def recover(text):
    """Receiver gets only the complete Japanese text. Reject missing or extra clauses."""
    lines = iter(sentences(text, 6))
    roads = []
    for area in AREAS:
        pair = []
        for i in (1, 2):
            line = next(lines)
            found = re.fullmatch(rf"{area}区画の経路{i}では、橋(.+)の順に渡ります", line)
            if not found:
                raise ValueError("経路の記述を解析できません。")
            pair.append(found[1].split("、橋"))
        roads.append({"area": area, "routes": pair})
    return canonical(roads)


def decode_summary(text, field):
    values = {}
    for area, line in zip(AREAS, sentences(text, 3)):
        found = re.fullmatch(rf"{area}区画の共通橋の{field}は「(.+)」です", line)
        if not found or found[1] not in TERMS[field]:
            raise ValueError("要約の記述を解析できません。")
        values[area] = TERMS[field].index(found[1])
    return values


def closures(pair):
    # Receiver independently removes every bridge and counts single closures
    # which interrupt both routes. This is independent of the sender's set intersection.
    return sum(all(bridge in route for route in pair) for bridge in set(pair[0] + pair[1]))


def counterexample(layouts, messages):
    # Prefer equal route lengths in the queried district and identical other counts.
    for x, y in combinations(sorted(layouts), 2):
        if messages[x]["presence"] != messages[y]["presence"]:
            continue
        changed = [a for a in AREAS if shared(layouts[x][a]) != shared(layouts[y][a])]
        if len(changed) != 1:
            continue
        area = changed[0]
        lengths = [list(map(len, layouts[w][area])) for w in (x, y)]
        if lengths[0] != lengths[1]:
            continue
        return {
            "same_presence_text": messages[x]["presence"],
            "new_question": f"{area}区画の両経路に共通する橋は2本以上ありますか。",
            "route_lengths": lengths[0],
            "sources_for_audit_only": [
                {"world_id": w, "shared_bridge_count": shared(layouts[w][area]),
                 "new_answer_yes": shared(layouts[w][area]) >= 2}
                for w in sorted((x, y), key=lambda v: shared(layouts[v][area]))
            ],
        }
    raise ValueError("対象区画の経路長が等しい反例の対が見つかりません。")


def measure(data):
    senders, questions, key = data
    messages = {r["world_id"]: describe(r["roads"]) for r in senders}
    decoded = {}
    reconstructed = {}
    for world, text in messages.items():
        layout = recover(text["full"])
        reconstructed[world] = layout
        decoded[world] = {
            "full": {area: closures(pair) for area, pair in layout.items()},
            "presence": decode_summary(text["presence"], "有無"),
            "count": decode_summary(text["count"], "本数"),
        }

    # Only the evaluator combines source IDs, questions, and the separate answer key.
    sources = {r["world_id"]: canonical(r["roads"]) for r in senders}
    answer_key = {(w["world_id"], a["question_id"]): (a["yes"], a["button"])
                  for w in key for a in w["answers"]}
    if len(sources) != 32 or len(senders) != 32 or len(answer_key) != len(questions):
        raise ValueError("地図と設問の件数を確認してください。")
    if len(questions) != 192 or len(key) != len(senders):
        raise ValueError("既存の192問と採点データを指定してください。")
    original = Counter()
    for item in questions:
        w, area = item["world_id"], item["area"]
        expected = answer_key.pop((w, item["question_id"]))
        inverse = QUESTIONS.index(item["question"]) == 1
        for method, measurements in decoded[w].items():
            yes = (measurements[area] > 0) != inverse
            button = item["buttons"].index("はい" if yes else "いいえ")
            original[method] += int((yes, button) == expected)

    # Best possible deterministic answer on this *finite* corpus when the
    # only observable variables are (text, district). No learned accuracy.
    groups = defaultdict(Counter)
    new = Counter()
    for w, layout in sources.items():
        for area, pair in layout.items():
            truth = shared(pair) >= 2
            groups[messages[w]["presence"], area][truth] += 1
            for method in ("full", "count"):
                new[method] += int((decoded[w][method][area] >= 2) == truth)
    sizes = {}
    for method in ("full", "presence", "count"):
        lengths = [len(m[method].encode("utf-8")) for m in messages.values()]
        sizes[method] = {"min": min(lengths), "max": max(lengths), "total": sum(lengths)}
    return {
        "method": "fixed_japanese_grammar_and_rule_decoder",
        "llm_used": False,
        "maps": len(sources),
        "maps_restored_exactly": sum(reconstructed[w] == value for w, value in sources.items()),
        "utf8_bytes_per_map_and_total": sizes,
        "original_questions": {"n": len(questions), "correct_label_and_button": dict(original)},
        "new_question": {
            "predicate": "shared_bridge_count >= 2",
            "n": len(sources) * len(AREAS),
            "positive": sum(c[True] for c in groups.values()),
            "correct": dict(new),
            "presence_text_area_groups": len(groups),
            "presence_groups_with_conflicting_labels": sum(len(c) == 2 for c in groups.values()),
            "presence_oracle_upper_bound_correct": sum(max(c.values()) for c in groups.values()),
        },
        "counterexample": counterexample(sources, messages),
    }


if __name__ == "__main__":
    print(json.dumps(measure(read(BASE / "example")), ensure_ascii=False, indent=2))

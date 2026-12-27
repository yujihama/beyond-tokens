"""Validate the bundled examples and regenerate their ground truth by brute force."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import unittest
from make_pilot import make, read, AREAS, QUESTIONS, SEED


def require(cond, message):
    if not cond:
        raise ValueError(message)


def grade(routes):
    # Remove each distinct bridge, then count complete routes still available.
    bridges = set(routes[0] + routes[1])
    survivors = [sum(all(b != closed for b in route) for route in routes) for closed in bridges]
    return (any(n == 0 for n in survivors), all(n >= 1 for n in survivors)), len(bridges)


def check(data):
    a, b, key = data
    require((len(a), len(b), len(key)) == (32, 192, 32), "行数")
    worlds, routes, bridge_ids, closures = set(), {}, set(), 0
    lengths = {}
    for row in a:
        require(set(row) == {"world_id", "roads"}, "Aの項目")
        w = row["world_id"]
        require(re.fullmatch(r"W[0-9A-F]{8}", w) and w not in worlds, "地図ID")
        worlds.add(w)
        require(len(row["roads"]) == 3 and {s["area"] for s in row["roads"]} == set(AREAS), "区画")
        for s in row["roads"]:
            require(set(s) == {"area", "routes"} and len(s["routes"]) == 2, "道路の項目")
            roads = s["routes"]
            for route in roads:
                require(3 <= len(route) <= 5 and len(route) == len(set(route)), "経路長か経路内の重複")
                require(all(re.fullmatch(r"B[0-9A-F]{8}", u) for u in route), "橋のID")
            ids = set(roads[0] + roads[1])
            require(bridge_ids.isdisjoint(ids), "別の区画・地図での橋のID共有")
            bridge_ids.update(ids)
            pair, count = grade(roads)
            routes[w, s["area"]] = pair
            lengths[w, s["area"]] = tuple(map(len, roads))
            closures += count
    patterns, truth, length_counts = {}, {}, defaultdict(Counter)
    for row in key:
        require(set(row) == {"world_id", "bits", "answers"}, "正解データの項目")
        w = row["world_id"]
        require(w in worlds and w not in patterns and len(row["answers"]) == 6, "地図と正解の対応")
        bits = "".join(str(int(routes[w, area][0])) for area in AREAS)
        require(row["bits"] == bits, "全橋を閉鎖して得た3ビットと不一致")
        patterns[w] = bits
        length_counts[bits][tuple(lengths[w, area] for area in AREAS)] += 1
        for ans in row["answers"]:
            q = ans["question_id"]
            require(set(ans) == {"question_id", "yes", "button"} and q not in truth, "正解の項目・重複")
            require(type(ans["yes"]) is bool and type(ans["button"]) is int, "正解の型")
            truth[q] = (w, ans["yes"], ans["button"])
    require(len(set(patterns.values())) == 8 and set(Counter(patterns.values()).values()) == {4}, "8型×4")
    require(all(c == length_counts["000"] for c in length_counts.values()), "型ごとの経路長分布")
    seen, flips, by_cell, counts, positive = set(), Counter(), Counter(), Counter(), 0
    for row in b:
        require(set(row) == {"world_id","question_id","area","question","buttons"}, "Bの項目")
        w, q, area, buttons = (row[k] for k in ("world_id","question_id","area","buttons"))
        require(w in worlds and area in AREAS and row["question"] in QUESTIONS, "質問の対応")
        require(re.fullmatch(r"Q[0-9A-F]{8}", q) and q in truth, "質問ID")
        j = QUESTIONS.index(row["question"])
        require((w, area, j) not in seen, "重複した質問")
        seen.add((w, area, j))
        require(buttons in (["いいえ","はい"],["はい","いいえ"]), "ボタン")
        yes = routes[w, area][j]
        correct = buttons.index("はい" if yes else "いいえ")
        require(truth.pop(q) == (w, yes, correct), "再採点の不一致")
        positive += int(yes)
        flipped = int(buttons[0] == "はい")
        flips[w] += flipped
        by_cell[patterns[w], area, j] += flipped
        counts[correct] += 1
    require(not truth and len(seen) == 192 and positive == 96, "未採点か正否の偏り")
    require(set(flips.values()) == {3} and len(by_cell) == 48 and set(by_cell.values()) == {2}, "反転の偏り")
    require(counts == {0:96,1:96}, "正解番号の偏り")
    return f"地図32件（8種類×4件）で橋の閉鎖を{closures}件検査しました。192問のうち「はい」は96問で、正解ボタン0と1は各96問です。"


class PilotTests(unittest.TestCase):
    def test_bundled(self):
        data = read(Path(__file__).parent / "example")
        self.assertEqual(data, make(SEED))
        print(check(data))
    def test_other_seeds(self):
        for seed in (0, 77, 999):
            check(make(seed))
    def test_wrong_button(self):
        data = make()
        data[2][0]["answers"][0]["button"] ^= 1
        with self.assertRaisesRegex(ValueError, "再採点"):
            check(data)
    def test_leak(self):
        for i in (0, 1):
            data = make()
            data[i][0]["bits"] = "000"
            with self.assertRaisesRegex(ValueError, "項目"):
                check(data)
    def test_cross_area(self):
        data = make()
        roads = data[0][0]["roads"]
        roads[0]["routes"][0][0] = roads[1]["routes"][0][0]
        with self.assertRaisesRegex(ValueError, "橋のID共有"):
            check(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path)
    args = ap.parse_args()
    if args.folder:
        print(check(read(args.folder)))
    else:
        unittest.main(argv=["test_pilot.py"])

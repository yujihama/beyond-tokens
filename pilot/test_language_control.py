"""Use the bundled fixtures to test language_control.py without an LLM."""
import json
from pathlib import Path
import unittest

from language_control import describe, measure, recover
from make_pilot import read

ROOT = Path(__file__).resolve().parent


class LanguageControlTests(unittest.TestCase):
    def setUp(self):
        self.data = read(ROOT / "example")

    def test_reproduces_report(self):
        result = measure(self.data)
        reference = json.loads((ROOT / "language_control_result.json").read_text(encoding="utf-8"))
        self.assertEqual(result, reference)
        self.assertEqual(result["maps_restored_exactly"], 32)
        self.assertEqual(result["original_questions"]["correct_label_and_button"],
                         {"full": 192, "presence": 192, "count": 192})
        extra = result["new_question"]
        self.assertEqual(extra["correct"], {"full": 96, "count": 96})
        self.assertEqual(extra["presence_oracle_upper_bound_correct"], 83)
        self.assertEqual(extra["presence_groups_with_conflicting_labels"], 10)

    def test_no_control_fields_and_no_hidden_ids(self):
        a, b, _ = self.data
        banned = {x["world_id"] for x in a} | {x["question_id"] for x in b}
        for row in a:
            roads = row["roads"]
            texts = describe(roads)
            payloads = " ".join(texts.values())
            self.assertFalse(any(x in payloads for x in banned))
            self.assertNotIn("はい", payloads)
            self.assertNotIn("いいえ", payloads)
            self.assertNotIn("？", payloads)
            self.assertEqual(texts, describe(list(reversed(roads))))
            self.assertEqual(len(texts["full"].encode()), 660)
            for field in ["count", "presence"]:
                self.assertEqual(len(texts[field].encode()), 165)

    def test_order_and_damage(self):
        roads = self.data[0][0]["roads"]
        text = describe(roads)["full"]
        original = recover(text)
        self.assertEqual(original, {r['area']: r['routes'] for r in roads})
        roads[0]["routes"][0].reverse()
        self.assertNotEqual(original, recover(describe(roads)["full"]))
        for broken in [text[:-1], text + "はい。", text.replace("経路1", "経路2", 1),
                       text.replace("橋B", "橋Q", 1)]:
            with self.assertRaises(ValueError):
                recover(broken)

    def test_pair_has_same_logical_answers(self):
        a, b, key = self.data
        pair = measure(self.data)["counterexample"]["sources_for_audit_only"]
        ids = [item["world_id"] for item in pair]
        answers = {r["question_id"]: r["yes"] for w in key for r in w["answers"]}
        logical = [{(r["area"], r["question"]): answers[r["question_id"]]
                    for r in b if r["world_id"] == ident} for ident in ids]
        self.assertEqual(len(logical[0]), 6)
        self.assertEqual(logical[0], logical[1])
        selected = {r["world_id"]: describe(r["roads"]) for r in a}
        left, right = (selected[w] for w in ids)
        self.assertEqual(left["presence"], right["presence"])
        self.assertNotEqual(left["count"], right["count"])
        self.assertNotEqual(pair[0]["new_answer_yes"], pair[1]["new_answer_yes"])

    def test_corrupted_button_is_detected(self):
        self.data[2][0]["answers"][0]["button"] ^= 1
        scores = measure(self.data)["original_questions"]["correct_label_and_button"]
        self.assertEqual(scores, {"full": 191, "presence": 191, "count": 191})


if __name__ == "__main__":
    unittest.main()

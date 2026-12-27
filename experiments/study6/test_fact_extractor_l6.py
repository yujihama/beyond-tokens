"""CPU unit tests for L6 blind two-system automatic fact extractors."""
from __future__ import annotations

import unittest

from experiments.study6 import data_h6_l6 as d6
from experiments.study6 import fact_extractor_l6 as fe


class FactExtractorL6Tests(unittest.TestCase):
    def setUp(self) -> None:
        bundles = d6.generate_all_splits(split_sizes={"dev": 32})
        self.parent = bundles["dev"].parents[0]
        self.s = self.parent.s
        self.f = self.parent.f
        self.g = self.parent.g
        self.bridge = self.g[self.s]
        self.part = self.f[self.bridge]

    def test_perfect_explicit_messages(self) -> None:
        review = fe.review_l6_exchange(
            received_m1_text=f"出発区画は{self.s}です。",
            received_m2_text=f"対象の橋は{self.bridge}です。",
            received_m3_text=f"対象の部品は{self.part}です。",
            s_truth=self.s,
            f_truth=self.f,
            g_truth=self.g,
        )
        self.assertEqual(review.reviewer_kind, fe.REVIEWER_KIND)
        self.assertEqual(review.initial_matches, 3)
        self.assertEqual(review.disagreements, 0)
        self.assertEqual(review.final_values, [self.s, self.bridge, self.part])
        self.assertEqual(review.correct_after_freeze, [True, True, True])
        self.assertEqual(review.recall, 1.0)

    def test_independent_turn_scoring_partial_two_thirds(self) -> None:
        # Matches protocol/communication.md example: turn 1 unknown, turns 2 and 3 recovered -> 2/3.
        review = fe.review_l6_exchange(
            received_m1_text="情報はありません。",
            received_m2_text=f"対象の橋は{self.bridge}です。",
            received_m3_text=f"対象の部品は{self.part}です。",
            s_truth=self.s,
            f_truth=self.f,
            g_truth=self.g,
        )
        self.assertEqual(review.final_values[0], fe.UNKNOWN)
        self.assertEqual(review.correct_after_freeze, [False, True, True])
        self.assertAlmostEqual(review.recall, 2 / 3)

    def test_conflict_and_negation_adjudication(self) -> None:
        wrong_s = (self.s + 1) % 16
        # Turn 1 has negated wrong value + positive true value; extractor 2 filters negation.
        review = fe.review_l6_exchange(
            received_m1_text=f"出発区画は{wrong_s}ではありません。出発区画は{self.s}です。",
            received_m2_text=f"対象の橋は{self.bridge}です。対象の橋は{(self.bridge + 1) % 16}です。",
            received_m3_text=f"対象の部品は{(self.part + 1) % 16}です。",
            s_truth=self.s,
            f_truth=self.f,
            g_truth=self.g,
        )
        self.assertEqual(review.final_values[0], self.s)
        self.assertEqual(review.final_values[1], fe.CONFLICT)
        self.assertEqual(review.final_values[2], (self.part + 1) % 16)
        self.assertEqual(review.correct_after_freeze, [True, False, False])
        # Both extractors now independently exclude negated clauses before extraction.
        self.assertEqual(review.disagreements, 0)

    def test_compositional_and_inverse_recovery(self) -> None:
        full_a = d6.build_structured_japanese_full_a(self.parent.agent_a_input())
        # Turn 2 gives part only -> unique f^-1 recovery; Turn 3 uses m1 full table + g.
        review = fe.review_l6_exchange(
            received_m1_text=full_a,
            received_m2_text=f"対象の部品は{self.part}です。",
            received_m3_text="",
            s_truth=self.s,
            f_truth=self.f,
            g_truth=self.g,
        )
        self.assertEqual(review.final_values, [self.s, self.bridge, self.part])
        self.assertEqual(review.correct_after_freeze, [True, True, True])
        one_way = fe.recover_one_way_target_part(full_a, self.g)
        self.assertEqual(one_way.value, self.part)

    def test_truncated_full_a_fails_when_bridge_entry_missing(self) -> None:
        full_a = d6.build_structured_japanese_full_a(self.parent.agent_a_input())
        # Keep only departure district prefix (too short for table).
        short = full_a[:12]
        one_way = fe.recover_one_way_target_part(short, self.g)
        self.assertEqual(one_way.value, fe.UNKNOWN)

    def test_adjudicate_rejects_negated_value_appearing_in_mapping_row(self) -> None:
        # Regression test: negated s=2 plus unrelated mapping row 橋2→部品7 must NOT adjudicate to 2.
        wrong_s = 2
        other_s = 5
        f_alt = list(self.f)
        g_alt = list(self.g)
        # Force s_truth = 5 so wrong_s = 2 is definitely incorrect.
        review_t1 = fe.review_l6_exchange(
            received_m1_text=f"出発区画は{wrong_s}ではない。橋{wrong_s}→部品7。",
            received_m2_text=f"対象の橋は{g_alt[other_s]}ではない。区画1→橋{g_alt[other_s]}。",
            received_m3_text=f"対象の部品は{f_alt[g_alt[other_s]]}ではない。橋1→部品{f_alt[g_alt[other_s]]}。",
            s_truth=other_s,
            f_truth=f_alt,
            g_truth=g_alt,
        )
        self.assertEqual(review_t1.reviewer_1_values[0], fe.UNKNOWN)
        self.assertEqual(review_t1.reviewer_2_values[0], fe.UNKNOWN)
        self.assertEqual(review_t1.final_values[0], fe.UNKNOWN)
        self.assertEqual(review_t1.final_values[1], fe.UNKNOWN)
        self.assertEqual(review_t1.final_values[2], fe.UNKNOWN)
        self.assertEqual(review_t1.correct_after_freeze, [False, False, False])

        # Also verify adjudicator directly refuses a synthetic r1=2 disagreement backed only by a mapping row.
        adj_val, _ = fe._adjudicate(
            turn=1,
            r1=fe.ExtractorResult(wrong_s, "synthetic"),
            r2=fe.ExtractorResult(fe.UNKNOWN, "none"),
            received_m1_text=f"出発区画は{wrong_s}ではない。橋{wrong_s}→部品7。",
            received_m2_text="",
            received_m3_text="",
            s=None,
            f=None,
            g=g_alt,
        )
        self.assertEqual(adj_val, fe.UNKNOWN)

        # Positive role statement without particle (matched by v1, missed by v2) must still recover.
        review_pos = fe.review_l6_exchange(
            received_m1_text=f"出発区画{other_s}です。",
            received_m2_text=f"対象の橋{g_alt[other_s]}です。",
            received_m3_text=f"対象の部品{f_alt[g_alt[other_s]]}です。",
            s_truth=other_s,
            f_truth=f_alt,
            g_truth=g_alt,
        )
        self.assertEqual(review_pos.final_values, [other_s, g_alt[other_s], f_alt[g_alt[other_s]]])
        self.assertEqual(review_pos.correct_after_freeze, [True, True, True])

    def test_uncertainty_disjunction_question_range_and_table_phrasing(self) -> None:
        # Regression (Astra #4 / Fable #2): uncertain, disjunctive, interrogative, range, negated
        # statements MUST return "不明" in both extractors and final adjudication.
        ambiguous_cases = [
            "対象の部品は3または4です。",
            "対象の部品は3ですか。",
            "対象の部品は3もしくは4です。",
            "9でしょうか、それとも2ですか。",
            "対象の部品は0以上です。",
            "対象の部品は5以下です。",
            "対象の部品は5未満です。",
            "対象の部品は3ではありません。",
            "対象の部品は3かもしれません。",
            "対象の部品は3の可能性があります。",
        ]
        for txt in ambiguous_cases:
            r = fe.review_l6_exchange(
                received_m1_text=txt.replace("対象の部品", "出発区画"),
                received_m2_text=txt.replace("対象の部品", "橋"),
                received_m3_text=txt,
                s_truth=3,
                f_truth=self.f,
                g_truth=self.g,
            )
            self.assertEqual(r.final_values, [fe.UNKNOWN, fe.UNKNOWN, fe.UNKNOWN], msg=txt)
            self.assertEqual(r.reviewer_1_values, [fe.UNKNOWN, fe.UNKNOWN, fe.UNKNOWN], msg=txt)
            self.assertEqual(r.reviewer_2_values, [fe.UNKNOWN, fe.UNKNOWN, fe.UNKNOWN], msg=txt)
            self.assertEqual(r.correct_after_freeze, [False, False, False], msg=txt)

        # Specific bridge uncertainty counterexample from review.
        rb = fe.review_l6_exchange(
            received_m1_text="",
            received_m2_text="橋は9かもしれません。",
            received_m3_text="",
            s_truth=self.s,
            f_truth=self.f,
            g_truth=self.g,
        )
        self.assertEqual(rb.final_values[1], fe.UNKNOWN)

        # Table-style phrasing "区画dの橋はbです。" / "橋bの部品はpです。" must NOT falsely trigger 矛盾.
        s0 = 0
        g_custom = list(self.g)
        b0 = g_custom[s0]
        f_custom = list(self.f)
        p0 = f_custom[b0]
        other_b = (b0 + 1) % 16
        other_p = (p0 + 1) % 16
        rt = fe.review_l6_exchange(
            received_m1_text=f"出発区画は{s0}です。橋{b0}の部品は{p0}です。橋{other_b}の部品は{other_p}です。",
            received_m2_text=f"区画{s0}の橋は{b0}です。区画1の橋は{other_b}です。",
            received_m3_text=f"橋{b0}の部品は{p0}です。橋{other_b}の部品は{other_p}です。",
            s_truth=s0,
            f_truth=f_custom,
            g_truth=g_custom,
        )
        self.assertEqual(rt.final_values, [s0, b0, p0])
        self.assertEqual(rt.correct_after_freeze, [True, True, True])
        # Unrelated district row must NOT falsely emit a target bridge.
        rt_other = fe.review_l6_exchange(
            received_m1_text="",
            received_m2_text=f"区画0の橋は4です。",
            received_m3_text="",
            s_truth=5,
            f_truth=f_custom,
            g_truth=g_custom,
        )
        self.assertEqual(rt_other.final_values[1], fe.UNKNOWN)

        # Dev spotcheck regression: Qwen2.5 emits 「0」 and simplified Chinese 桥.
        r_dev = fe.review_l6_exchange(
            received_m1_text=f"まず、出発区画は「{s0}」です。\n- 桥{b0} → 部品{p0}",
            received_m2_text=f"対象の橋は「{b0}」です。",
            received_m3_text=f"対象の部品は**「{p0}」**です。",
            s_truth=s0,
            f_truth=f_custom,
            g_truth=g_custom,
        )
        self.assertEqual(r_dev.final_values, [s0, b0, p0])
        self.assertEqual(r_dev.correct_after_freeze, [True, True, True])

    def test_explicit_part_vs_table_derived_conflict(self) -> None:
        # Regression (Astra P1-4): real L6 messages.jsonl lines 396/492/657 cases where m3
        # explicitly claims a wrong part (e.g. 0 or 1) while m1 table derives another (15/12/4).
        g_t = list(range(16))
        # Line 396 pattern: s=0, bridge=9 -> table part=15, explicit m3 says 0.
        g_t[0] = 9
        g_t[9] = 0
        f_t = list(range(16))
        f_t[9] = 15
        f_t[15] = 9
        r_396 = fe.review_l6_exchange(
            received_m1_text="出発区画: 0\n- 橋9 → 部品15",
            received_m2_text="",
            received_m3_text="あなたが質問している部品は「部品0」です。この部品は「橋12」から移動されます。",
            s_truth=0,
            f_truth=f_t,
            g_truth=g_t,
        )
        self.assertEqual(r_396.final_values[2], fe.CONFLICT)
        self.assertFalse(r_396.correct_after_freeze[2])

        # Line 492 pattern: s=4, bridge=1 -> table part=12, explicit m3 says 1.
        g_2 = list(range(16))
        g_2[4] = 1
        g_2[1] = 4
        f_2 = list(range(16))
        f_2[1] = 12
        f_2[12] = 1
        r_492 = fe.review_l6_exchange(
            received_m1_text="出発区画:4\n- 橋1 → 部品12",
            received_m2_text="",
            received_m3_text="あなたが指定された部品は「部品1」です。\n- 桥1 → 部品12",
            s_truth=4,
            f_truth=f_2,
            g_truth=g_2,
        )
        self.assertEqual(r_492.final_values[2], fe.CONFLICT)
        self.assertFalse(r_492.correct_after_freeze[2])

        # Agreeing explicit part and table derivation must still recover cleanly.
        r_ok = fe.review_l6_exchange(
            received_m1_text="出発区画: 0\n- 橋9 → 部品15",
            received_m2_text="",
            received_m3_text="あなたが質問している部品は「部品15」です。",
            s_truth=0,
            f_truth=f_t,
            g_truth=g_t,
        )
        self.assertEqual(r_ok.final_values[2], 15)
        self.assertTrue(r_ok.correct_after_freeze[2])

        # Truncated unclosed corner-bracket quote (real L6 short line pattern) must stay 不明.
        r_trunc = fe.review_l6_exchange(
            received_m1_text="出発区画は「0",
            received_m2_text="対象の橋は「1",
            received_m3_text="あなたが指摘した部品は「部品1",
            s_truth=0,
            f_truth=f_t,
            g_truth=g_t,
        )
        self.assertEqual(r_trunc.final_values, [fe.UNKNOWN, fe.UNKNOWN, fe.UNKNOWN])
        self.assertEqual(r_trunc.correct_after_freeze, [False, False, False])


if __name__ == "__main__":
    unittest.main()

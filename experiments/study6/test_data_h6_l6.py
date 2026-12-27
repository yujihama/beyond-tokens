"""CPU unit tests for H6/L6 bidirectional data generator and isolation checks."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from experiments.study6 import data_h6_l6 as d6


class DataH6L6Tests(unittest.TestCase):
    def test_token_limit_allocations(self) -> None:
        self.assertEqual(d6.TOTAL_TOKEN_LIMITS, (32, 128, 512, 2048))
        for total, expected in d6.THREE_TURN_ALLOCATIONS.items():
            self.assertEqual(d6.allocate_turn_limits(total), expected)
            self.assertEqual(sum(expected), total)
        with self.assertRaises(ValueError):
            d6.allocate_turn_limits(2)

    def test_roundtrip_and_isolation_positive_and_negative(self) -> None:
        small_sizes = {"train": 64, "dev": 32, "eval_h6": 32, "eval_l6": 32}
        bundles = d6.generate_all_splits(split_sizes=small_sizes)
        report = d6.verify_all_bundles(bundles, check_pilot_exclusion=True)
        self.assertEqual(report["total_parents"], 160)
        self.assertEqual(report["total_inverse_checks"], 320)
        self.assertEqual(report["total_roundtrip_checks"], 320)
        self.assertEqual(report["total_isolation_checks"], 160 * 9)

        p = bundles["dev"].parents[0]
        qs = [q for q in bundles["dev"].questions if q.parent_id == p.parent_id]
        q_sub = next(q for q in qs if q.kind == "subset")
        a_in = p.agent_a_input()
        b_in = p.agent_b_input()

        # Exact instruction checks against protocol/communication.md.
        t1 = d6.build_turn1_prompt_a(a_in, "text")
        t2 = d6.build_turn2_prompt_b(b_in, "text", "出発区画は0です。", precommitted=False)
        t2_pre = d6.build_turn2_prompt_b(b_in, "text", None, precommitted=True)
        t3 = d6.build_turn3_prompt_a(a_in, "text", "対象の橋は1です。")
        self.assertIn(d6.L6_INSTRUCTION_TURN1, t1)
        self.assertIn(d6.L6_INSTRUCTION_TURN2, t2)
        self.assertIn(d6.L6_INSTRUCTION_TURN2_PRECOMMITTED, t2_pre)
        self.assertNotIn("届いた説明と", t2_pre)
        self.assertIn(d6.L6_INSTRUCTION_TURN3, t3)
        self.assertEqual(d6.build_one_way_text_prompt_a(a_in), t1)

        # Negative leak tests must trigger violations.
        bad_g_in_a = t1 + "\n" + d6.format_b_private(b_in)
        self.assertTrue(d6.audit_comm_prompt_isolation(bad_g_in_a, "A", 1, p, qs))

        bad_f_in_b = t2_pre + "\n" + d6.format_a_private(a_in)
        self.assertTrue(d6.audit_comm_prompt_isolation(bad_f_in_b, "B", 2, p, qs, precommitted=True))

        assert q_sub.subset is not None
        bad_q_in_a = t1 + f"\n{{{', '.join(str(x) for x in q_sub.subset)}}}"
        self.assertTrue(d6.audit_comm_prompt_isolation(bad_q_in_a, "A", 1, p, qs))

        bad_id_in_t3 = t3 + f"\n{p.parent_id}"
        self.assertTrue(d6.audit_comm_prompt_isolation(bad_id_in_t3, "A", 3, p, qs, "対象の橋は1です。"))

        bad_pre_with_m1 = t2_pre + "\n届いた説明: テスト"
        self.assertTrue(
            d6.audit_comm_prompt_isolation(bad_pre_with_m1, "B", 2, p, qs, precommitted=True)
        )
        # Regression: received text matching a template word must NOT mask a leaked table in own_text.
        received_word = "対応表"
        t2_leak_with_common_word = (
            d6.build_turn2_prompt_b(b_in, "text", received_word, precommitted=False)
            .replace("あなたの対応表", "あなたの対応表 橋0→部品0")
        )
        self.assertTrue(
            d6.audit_comm_prompt_isolation(
                t2_leak_with_common_word, "B", 2, p, qs, received_text=received_word
            )
        )
        t2_clean_with_common_word = d6.build_turn2_prompt_b(
            b_in, "text", received_word, precommitted=False
        )
        self.assertEqual(
            d6.audit_comm_prompt_isolation(
                t2_clean_with_common_word, "B", 2, p, qs, received_text=received_word
            ),
            [],
        )
        with self.assertRaises(ValueError):
            d6.build_turn2_prompt_b(b_in, "text", "漏れた初回", precommitted=True)

        # Pre-communication query separation check.
        flipped = d6.flip_question_buttons(q_sub)
        self.assertEqual(flipped.yes_button, q_sub.no_button)
        self.assertEqual(flipped.no_button, q_sub.yes_button)
        q_prompt = d6.build_b_query_prompt(b_in, q_sub, received_m1_text="m1", received_m3_text="m3")
        self.assertIn("集合 {", q_prompt)
        self.assertIn(f"はいなら {q_sub.yes_button}", q_prompt)

    def test_determinism_and_save_reload_jsonl(self) -> None:
        small_sizes = {"train": 64, "dev": 32}
        b1 = d6.generate_all_splits(split_sizes=small_sizes)
        b2 = d6.generate_all_splits(split_sizes=small_sizes)
        self.assertEqual(b1["train"].parents, b2["train"].parents)
        self.assertEqual(b1["dev"].questions, b2["dev"].questions)
        self.assertEqual(b1["dev"].answer_keys, b2["dev"].answer_keys)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            report = d6.verify_all_bundles(b1, check_pilot_exclusion=True)
            d6.save_bundles(b1, out_dir, report=report)
            for jsonl in out_dir.glob("*.jsonl"):
                lines = jsonl.read_text(encoding="utf-8").splitlines()
                self.assertGreater(len(lines), 0)
                for line in lines:
                    self.assertIsInstance(json.loads(line), dict)
            reloaded = d6.load_bundle_from_dir(out_dir, "dev", b1["dev"].seed)
            self.assertEqual(reloaded, b1["dev"])

    def test_detects_cross_split_leak(self) -> None:
        small_sizes = {"train": 32, "dev": 32}
        bundles = d6.generate_all_splits(split_sizes=small_sizes)
        # Swap a table from train into dev to verify detector catches it.
        p_train = bundles["train"].parents[0]
        p_dev = bundles["dev"].parents[0]
        tampered_dev_p = d6.ParentCase(
            parent_id=p_dev.parent_id,
            split="dev",
            stratum=p_dev.stratum,
            s=p_dev.s,
            f=p_train.f,
            g=p_dev.g,
            t=p_dev.t,
            donor_parent_id=p_dev.donor_parent_id,
            donor_bridge=p_dev.donor_bridge,
            donor_differs_bridge=p_dev.donor_differs_bridge,
            donor_differs_part=p_dev.donor_differs_part,
        )
        tampered_dev = d6.SplitBundle(
            split="dev",
            seed=bundles["dev"].seed,
            parents=(tampered_dev_p,) + bundles["dev"].parents[1:],
            questions=bundles["dev"].questions,
            answer_keys=bundles["dev"].answer_keys,
        )
        with self.assertRaises(AssertionError):
            d6.verify_all_bundles({"train": bundles["train"], "dev": tampered_dev})

    def test_full_scale_balance_and_pilot_exclusion(self) -> None:
        bundles = d6.generate_all_splits()
        report = d6.verify_all_bundles(bundles, check_pilot_exclusion=True)
        self.assertEqual(report["total_parents"], 3328)
        self.assertEqual(report["unique_parent_ids"], 3328)
        self.assertEqual(report["unique_compositions"], 3328)
        for split_name, expected_n in d6.DEFAULT_SPLIT_SIZES.items():
            sr = report["splits"][split_name]
            self.assertEqual(sr["parents"], expected_n)
            self.assertEqual(sr["strata_min"], expected_n // 16)
            self.assertEqual(sr["strata_max"], expected_n // 16)
            self.assertEqual(sr["q0_yes_count"], expected_n // 2)
            self.assertEqual(sr["q0_button_a_count"], expected_n // 2)
            self.assertEqual(sr["cell_counts_min"], expected_n // 64)
            self.assertEqual(sr["cell_counts_max"], expected_n // 64)


if __name__ == "__main__":
    unittest.main()

"""CPU unit tests for Study 6 protocol harness integrated with experiments.common."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.study6 import data_h6_l6 as d6
from experiments.study6 import fact_extractor_l6 as fe
from experiments.study6 import protocol_harness as ph
from scripts import paired_analysis as pa


class ProtocolHarnessTests(unittest.TestCase):
    def test_h6_extraction_specs_qwen_models(self) -> None:
        spec_05 = ph.h6_extraction_spec(24)
        self.assertEqual(spec_05["layers_0based"], [5, 11, 17, 23])
        self.assertEqual(spec_05["main_per_turn"]["vectors_per_turn"], 16)
        self.assertEqual(spec_05["main_per_turn"]["total_vectors_3turns"], 48)
        self.assertEqual(spec_05["control1_oneway_48"]["total_vectors"], 48)
        self.assertEqual(spec_05["aux_oneway_16"]["total_vectors"], 16)

        spec_15 = ph.h6_extraction_spec(28)
        self.assertEqual(spec_15["layers_0based"], [6, 13, 20, 27])
        self.assertEqual(spec_15["main_per_turn"]["positions_0based"], [3, 7, 11, 15])
        self.assertEqual(spec_15["control1_oneway_48"]["positions_0based"], list(range(4, 16)))

    def test_common_split_checks_and_token_accounting(self) -> None:
        bundles = d6.generate_all_splits(split_sizes={"train": 32, "dev": 32})
        checked = ph.verify_splits_with_common(bundles)
        self.assertEqual(checked["parent_id_check"]["overlaps"]["train__dev"], 0)
        self.assertEqual(checked["table_signature_check"]["overlaps"]["train__dev"], 0)

        # Truncation with no carryover.
        res_lim = ph.apply_turn_token_limit(list(range(15)), turn_limit=10, eos_reached=False)
        self.assertEqual(res_lim["generated_tokens"], 15)
        self.assertEqual(res_lim["sent_tokens"], 10)
        self.assertEqual(res_lim["received_tokens"], 10)
        self.assertTrue(res_lim["reached_limit"])
        self.assertFalse(res_lim["receiver_truncated"])

        res_eos = ph.apply_turn_token_limit([1, 2, 3], turn_limit=10, eos_reached=True)
        self.assertEqual(res_eos["stop_reason"], "eos")
        self.assertFalse(res_eos["reached_limit"])

        res_rcap = ph.apply_turn_token_limit(
            list(range(10)), turn_limit=10, eos_reached=False, receiver_context_cap=6
        )
        self.assertEqual(res_rcap["received_tokens"], 6)
        self.assertTrue(res_rcap["receiver_truncated"])

        # Regression (Fable #5): cutting a 50-token EOS-terminated generation at limit 10 MUST set reached_limit=True.
        res_cut_eos = ph.apply_turn_token_limit(list(range(50)), turn_limit=10, eos_reached=True)
        self.assertEqual(res_cut_eos["generated_tokens"], 50)
        self.assertEqual(res_cut_eos["sent_tokens"], 10)
        self.assertEqual(res_cut_eos["received_tokens"], 10)
        self.assertTrue(res_cut_eos["reached_limit"])
        self.assertEqual(res_cut_eos["stop_reason"], "truncated_to_turn_limit")

        # Tensor transfer check (exact match vs mismatch).
        t_a = np.arange(16, dtype=np.float32).reshape(4, 4)
        t_b = t_a.copy()
        t_c = t_a.copy()
        t_c[0, 0] += 1.0
        ok = ph.check_latent_tensor_transfer(t_a, t_b, [4, 4], "float32", "layer_asc,position_asc")
        self.assertTrue(ok["tensor_match"])
        bad = ph.check_latent_tensor_transfer(t_a, t_c, [4, 4], "float32", "layer_asc,position_asc")
        self.assertFalse(bad["tensor_match"])

    def test_template_records_and_paired_analysis_csv_roundtrip(self) -> None:
        bundles = d6.generate_all_splits(split_sizes={"dev": 32})
        dev_parents = bundles["dev"].parents
        p0 = dev_parents[0]
        review = fe.review_l6_exchange(
            f"出発区画は{p0.s}です。",
            f"対象の橋は{p0.g[p0.s]}です。",
            f"対象の部品は{p0.f[p0.g[p0.s]]}です。",
            p0.s,
            p0.f,
            p0.g,
        )
        msg = ph.make_study6_message_record(
            run_id="smoke_cpu",
            experiment="L6",
            parent=p0,
            condition="long",
            exchange_id=f"ex_{p0.parent_id}",
            message_id=f"msg_{p0.parent_id}_1",
            turn=1,
            sender="A",
            receiver="B",
            medium="text",
            model_revision="cpu_smoke_only",
            tokenizer_revision="cpu_smoke_only",
            decoding_settings={"do_sample": False},
            sender_private_inputs=["s", "f"],
            sender_visible_messages=[],
            receiver_private_inputs=["g"],
            receiver_visible_messages=[f"msg_{p0.parent_id}_1"],
            total_token_limit=2048,
            fact_review=review,
        )
        self.assertEqual(msg["record_type"], "message")
        self.assertEqual(msg["turn_token_limit"], 682)
        self.assertIsNone(msg["tensor_match"])
        self.assertEqual(msg["fact_review"]["initial_matches"], 3)

        # Regression (Astra #5): one-way total_token_limit=32 -> turn_token_limit=32 (NOT 10).
        msg_ow = ph.make_study6_message_record(
            run_id="smoke_cpu",
            experiment="L6",
            parent=p0,
            condition="one_short",
            exchange_id=f"ex_{p0.parent_id}_ow",
            message_id=f"msg_{p0.parent_id}_ow1",
            turn=1,
            sender="A",
            receiver="B",
            medium="text",
            model_revision="cpu_smoke_only",
            tokenizer_revision="cpu_smoke_only",
            decoding_settings={"do_sample": False},
            sender_private_inputs=["s", "f"],
            sender_visible_messages=[],
            receiver_private_inputs=["g"],
            receiver_visible_messages=[f"msg_{p0.parent_id}_ow1"],
            total_token_limit=32,
            is_one_way=True,
        )
        self.assertEqual(msg_ow["turn_token_limit"], 32)
        with self.assertRaises(ValueError):
            ph.make_study6_message_record(
                run_id="smoke_cpu",
                experiment="L6",
                parent=p0,
                condition="one_short",
                exchange_id=f"ex_{p0.parent_id}_ow",
                message_id=f"msg_{p0.parent_id}_ow_bad",
                turn=1,
                sender="A",
                receiver="B",
                medium="text",
                model_revision="cpu_smoke_only",
                tokenizer_revision="cpu_smoke_only",
                decoding_settings={"do_sample": False},
                sender_private_inputs=["s", "f"],
                sender_visible_messages=[],
                receiver_private_inputs=["g"],
                receiver_visible_messages=[],
                total_token_limit=32,
                turn_token_limit=10,
                is_one_way=True,
            )
        with self.assertRaises(ValueError):
            ph.make_study6_message_record(
                run_id="smoke_cpu",
                experiment="L6",
                parent=p0,
                condition="short",
                exchange_id=f"ex_{p0.parent_id}_3t",
                message_id=f"msg_{p0.parent_id}_3t_bad",
                turn=1,
                sender="A",
                receiver="B",
                medium="text",
                model_revision="cpu_smoke_only",
                tokenizer_revision="cpu_smoke_only",
                decoding_settings={"do_sample": False},
                sender_private_inputs=["s", "f"],
                sender_visible_messages=[],
                receiver_private_inputs=["g"],
                receiver_visible_messages=[],
                total_token_limit=32,
                turn_token_limit=32,
            )

        trial = ph.make_study6_trial_record(
            run_id="smoke_cpu",
            experiment="H6",
            parent=p0,
            question_id=f"{p0.parent_id}_q0",
            train_seed=0,
            condition="main",
            message_id=f"msg_{p0.parent_id}_3",
            model_revision="cpu_smoke_only",
            yes_button="A",
            predicted_button="A",
            score_yes=1.0,
            score_no=-1.0,
            p_yes=0.88,
            correct_button_after_scoring="A",
        )
        self.assertEqual(trial["record_type"], "trial")
        self.assertEqual(trial["receiver_queries_before_send"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            n = ph.write_and_validate_records(td / "messages.jsonl", [msg])
            self.assertEqual(n, 1)
            n_t = ph.write_and_validate_records(td / "trials.jsonl", [trial])
            self.assertEqual(n_t, 1)

            h6_csv = td / "H6.csv"
            ph.write_h6_csv(
                h6_csv,
                dev_parents,
                {
                    "main": {p.parent_id: 0.9 for p in dev_parents},
                    "control1": {p.parent_id: 0.5 for p in dev_parents},
                    "control2": {p.parent_id: 0.5 for p in dev_parents},
                },
            )
            with h6_csv.open(encoding="utf-8-sig", newline="") as f:
                rep_h6 = pa.analyse(f, "H6")
            self.assertEqual(rep_h6["candidate"], "両対照への改善を支持")

            l6_csv = td / "L6.csv"
            ph.write_l6_csv(
                l6_csv,
                dev_parents,
                {
                    "latent": {p.parent_id: 0.9 for p in dev_parents},
                    "short": {p.parent_id: 0.5 for p in dev_parents},
                    "long": {p.parent_id: 0.9 for p in dev_parents},
                    "short_tokens": {p.parent_id: 32.0 for p in dev_parents},
                    "long_tokens": {p.parent_id: 180.0 for p in dev_parents},
                    "short_facts": {p.parent_id: 0.33 for p in dev_parents},
                    "long_facts": {p.parent_id: 1.0 for p in dev_parents},
                    "one_latent": {p.parent_id: 0.55 for p in dev_parents},
                    "one_long": {p.parent_id: 0.7 for p in dev_parents},
                },
            )
            with l6_csv.open(encoding="utf-8-sig", newline="") as f:
                rep_l6 = pa.analyse(f, "L6")
            self.assertEqual(rep_l6["candidate"], "上限不足を支持")
            self.assertIn("interaction", rep_l6["differences"])

    def test_power_h6_smoke(self) -> None:
        rng = np.random.default_rng(7)
        strata = [f"s{i % 16:02d}" for i in range(64)]
        main = rng.binomial(1, 0.85, size=64).astype(float)
        c1 = rng.binomial(1, 0.50, size=64).astype(float)
        c2 = rng.binomial(1, 0.50, size=64).astype(float)
        res = ph.estimate_power_h6(
            main, c1, c2, strata, candidate_ns=(64, 128), sim_reps=40, ci_draws=100
        )
        self.assertEqual(len(res["curve"]), 2)
        self.assertEqual(res["dev_parents"], 64)

    def test_trial_message_referential_integrity(self) -> None:
        msgs = [{"message_id": "m_1"}, {"message_id": "m_2"}]
        trials_ok = [{"message_id": "m_1"}, {"message_id": "m_2"}]
        rep_ok = ph.check_trial_message_integrity(trials_ok, msgs)
        self.assertTrue(rep_ok["passed"])
        self.assertEqual(rep_ok["missing_count"], 0)
        self.assertEqual(rep_ok["matched"], 2)

        trials_bad = [{"message_id": "m_1"}, {"message_id": "m_missing"}]
        rep_bad = ph.check_trial_message_integrity(trials_bad, msgs)
        self.assertFalse(rep_bad["passed"])
        self.assertEqual(rep_bad["missing_count"], 1)
        self.assertEqual(rep_bad["missing_message_ids_sample"], ["m_missing"])


if __name__ == "__main__":
    unittest.main()

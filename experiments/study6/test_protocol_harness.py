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

    def test_hardened_trial_message_integrity(self) -> None:
        def _mk_msg(
            mid: str,
            pid: str,
            seed: int,
            cond: str,
            turn: int,
            s_vis: list[str],
            r_vis: list[str],
            donor_mid: str | None = None,
            ex_id: str | None = None,
        ) -> dict[str, object]:
            return {
                "message_id": mid,
                "parent_id": pid,
                "seed": seed,
                "condition": cond,
                "exchange_id": ex_id if ex_id is not None else f"ex_{pid}_{cond}_s{seed}",
                "turn": turn,
                "sender_visible_messages": s_vis,
                "receiver_visible_messages": r_vis,
                "donor_message_id": donor_mid,
            }

        def _mk_trial(
            mid: str,
            pid: str,
            seed: int,
            cond: str,
            intervention: str | None = None,
            donor_world_id: str | None = None,
        ) -> dict[str, object]:
            return {
                "message_id": mid,
                "parent_world_id": pid,
                "train_seed": seed,
                "condition": cond,
                "intervention": intervention,
                "donor_world_id": donor_world_id,
            }

        # Valid full 3-turn main + donor + control2 (m2 s_vis=[]) + reply_replaced_recompute
        # + reply_replaced_fixed_m3 (allowed main m2 exception) + one_way_compute_matched.
        valid_msgs = [
            _mk_msg("p1_main_m1", "P1", 0, "main", 1, [], ["p1_main_m1"]),
            _mk_msg("p1_main_m2", "P1", 0, "main", 2, ["p1_main_m1"], ["p1_main_m2"]),
            _mk_msg("p1_main_m3", "P1", 0, "main", 3, ["p1_main_m2"], ["p1_main_m1", "p1_main_m3"]),
            _mk_msg("p2_main_m1", "P2", 0, "main", 1, [], ["p2_main_m1"]),
            _mk_msg("p2_main_m2", "P2", 0, "main", 2, ["p2_main_m1"], ["p2_main_m2"]),
            _mk_msg("p2_main_m3", "P2", 0, "main", 3, ["p2_main_m2"], ["p2_main_m1", "p2_main_m3"]),
            _mk_msg("p1_c2_m1", "P1", 0, "control2", 1, [], ["p1_c2_m1"]),
            _mk_msg("p1_c2_m2", "P1", 0, "control2", 2, [], ["p1_c2_m2"]),
            _mk_msg("p1_c2_m3", "P1", 0, "control2", 3, ["p1_c2_m2"], ["p1_c2_m1", "p1_c2_m3"]),
            _mk_msg("p1_rep_m1", "P1", 0, "reply_replaced_recompute", 1, [], ["p1_rep_m1"]),
            _mk_msg("p1_rep_m2", "P1", 0, "reply_replaced_recompute", 2, ["p1_rep_m1"], ["p1_rep_m2"], donor_mid="p2_main_m2"),
            _mk_msg("p1_rep_m3", "P1", 0, "reply_replaced_recompute", 3, ["p1_rep_m2"], ["p1_rep_m1", "p1_rep_m3"], donor_mid="p2_main_m2"),
            _mk_msg("p1_fix_m1", "P1", 0, "reply_replaced_fixed_m3", 1, [], ["p1_fix_m1"]),
            _mk_msg("p1_fix_m2", "P1", 0, "reply_replaced_fixed_m3", 2, ["p1_fix_m1"], ["p1_fix_m2"], donor_mid="p2_main_m2"),
            _mk_msg("p1_fix_m3", "P1", 0, "reply_replaced_fixed_m3", 3, ["p1_main_m2"], ["p1_fix_m1", "p1_fix_m3"], donor_mid="p2_main_m2"),
            _mk_msg("p1_ow_m1", "P1", 0, "one_way_compute_matched", 1, [], ["p1_ow_m1"]),
        ]
        valid_trials = [
            _mk_trial("p1_main_m3", "P1", 0, "main"),
            _mk_trial("p2_main_m3", "P2", 0, "main"),
            _mk_trial("p1_c2_m3", "P1", 0, "control2", intervention="precommitted_reply"),
            _mk_trial("p1_rep_m3", "P1", 0, "reply_replaced_recompute", intervention="reply_replaced_recompute", donor_world_id="P2"),
            _mk_trial("p1_fix_m3", "P1", 0, "reply_replaced_fixed_m3", intervention="reply_replaced_fixed_m3", donor_world_id="P2"),
            _mk_trial("p1_ow_m1", "P1", 0, "one_way_compute_matched"),
        ]
        ok = ph.check_trial_message_integrity(valid_trials, valid_msgs, require_full_chain=True)
        self.assertTrue(ok["passed"], msg=str(ok))

        # (i) (parent_id, seed, condition) mismatches must fail.
        for bad_trial in (
            _mk_trial("p1_main_m3", "P2", 0, "main"),
            _mk_trial("p1_main_m3", "P1", 1, "main"),
            _mk_trial("p1_main_m3", "P1", 0, "reply_zero"),
        ):
            rep = ph.check_trial_message_integrity([bad_trial], valid_msgs, require_full_chain=True)
            self.assertFalse(rep["passed"])
            self.assertGreater(rep["metadata_mismatch_count"], 0)

        # (ii) m1-only trial on a 3-turn condition must fail.
        rep_m1_only = ph.check_trial_message_integrity(
            [_mk_trial("p1_main_m1", "P1", 0, "main")],
            [_mk_msg("p1_main_m1", "P1", 0, "main", 1, [], ["p1_main_m1"])],
            require_full_chain=True,
        )
        self.assertFalse(rep_m1_only["passed"])
        self.assertGreater(rep_m1_only["chain_error_count"], 0)

        # Cross-parent / cross-seed reference (P2, seed=1) must fail.
        cross_msgs = [
            _mk_msg("p2_s1_m1", "P2", 1, "main", 1, [], ["p2_s1_m1"]),
            _mk_msg("p1_s0_m1", "P1", 0, "main", 1, [], ["p1_s0_m1"]),
            _mk_msg("p1_s0_m2", "P1", 0, "main", 2, ["p2_s1_m1"], ["p1_s0_m2"]),
            _mk_msg("p1_s0_m3", "P1", 0, "main", 3, ["p1_s0_m2"], ["p1_s0_m1", "p1_s0_m3"]),
        ]
        rep_cross = ph.check_trial_message_integrity(
            [_mk_trial("p1_s0_m3", "P1", 0, "main")], cross_msgs, require_full_chain=True
        )
        self.assertFalse(rep_cross["passed"])
        self.assertGreater(rep_cross["chain_error_count"], 0)

        # Cross-exchange receiver_visible reference must fail.
        ex_msgs = [
            _mk_msg("e1_m1", "P1", 0, "main", 1, [], ["e1_m1"], ex_id="exA"),
            _mk_msg("e2_m1", "P1", 0, "main", 1, [], ["e1_m1"], ex_id="exB"),
        ]
        rep_ex = ph.check_trial_message_integrity([], ex_msgs, require_full_chain=True)
        self.assertFalse(rep_ex["passed"])
        self.assertGreater(rep_ex["chain_error_count"], 0)

        # control2 turn-2 with non-empty sender_visible_messages must fail.
        c2_bad = [
            _mk_msg("c_m1", "P1", 0, "control2", 1, [], ["c_m1"]),
            _mk_msg("c_m2", "P1", 0, "control2", 2, ["c_m1"], ["c_m2"]),
            _mk_msg("c_m3", "P1", 0, "control2", 3, ["c_m2"], ["c_m1", "c_m3"]),
        ]
        rep_c2 = ph.check_trial_message_integrity(
            [_mk_trial("c_m3", "P1", 0, "control2", intervention="precommitted_reply")],
            c2_bad,
            require_full_chain=True,
        )
        self.assertFalse(rep_c2["passed"])
        self.assertGreater(rep_c2["chain_error_count"], 0)

        # m3-only without m1/m2 chain must fail; bad turn order must fail.
        m3_only = [_mk_msg("p1_main_m3", "P1", 0, "main", 3, [], ["p1_main_m3"])]
        rep_chain = ph.check_trial_message_integrity(
            [_mk_trial("p1_main_m3", "P1", 0, "main")], m3_only, require_full_chain=True
        )
        self.assertFalse(rep_chain["passed"])
        self.assertGreater(rep_chain["chain_error_count"], 0)

        bad_order_msgs = [
            _mk_msg("x_m1", "P1", 0, "main", 1, ["x_m2"], ["x_m1"]),
            _mk_msg("x_m2", "P1", 0, "main", 2, ["x_m1"], ["x_m2"]),
            _mk_msg("x_m3", "P1", 0, "main", 3, ["x_m2"], ["x_m1", "x_m3"]),
        ]
        rep_ord = ph.check_trial_message_integrity(
            [_mk_trial("x_m3", "P1", 0, "main")], bad_order_msgs, require_full_chain=True
        )
        self.assertFalse(rep_ord["passed"])
        self.assertGreater(rep_ord["chain_error_count"], 0)

        # (iii) Missing donor_message_id, wrong donor_world_id, same-parent donor, wrong donor turn/seed must fail.
        rep_d_miss = ph.check_trial_message_integrity(
            [_mk_trial("p1_main_m3", "P1", 0, "main", intervention="reply_replaced_recompute", donor_world_id="P2")],
            valid_msgs,
            require_full_chain=True,
        )
        self.assertFalse(rep_d_miss["passed"])
        self.assertGreater(rep_d_miss["donor_error_count"], 0)

        rep_d_wrong = ph.check_trial_message_integrity(
            [_mk_trial("p1_rep_m3", "P1", 0, "reply_replaced_recompute", intervention="reply_replaced_recompute", donor_world_id="P999")],
            valid_msgs,
            require_full_chain=True,
        )
        self.assertFalse(rep_d_wrong["passed"])
        self.assertGreater(rep_d_wrong["donor_error_count"], 0)

        bad_donor_msgs = valid_msgs + [
            _mk_msg("p2_s1_dm2", "P2", 1, "main", 2, [], ["p2_s1_dm2"]),
            _mk_msg("p1_bd_m1", "P1", 0, "reply_replaced_recompute", 1, [], ["p1_bd_m1"]),
            _mk_msg("p1_bd_m2", "P1", 0, "reply_replaced_recompute", 2, ["p1_bd_m1"], ["p1_bd_m2"], donor_mid="p2_s1_dm2"),
            _mk_msg("p1_bd_m3", "P1", 0, "reply_replaced_recompute", 3, ["p1_bd_m2"], ["p1_bd_m1", "p1_bd_m3"], donor_mid="p2_s1_dm2"),
        ]
        rep_d_seed = ph.check_trial_message_integrity(
            [_mk_trial("p1_bd_m3", "P1", 0, "reply_replaced_recompute", intervention="reply_replaced_recompute", donor_world_id="P2")],
            bad_donor_msgs,
            require_full_chain=True,
        )
        self.assertFalse(rep_d_seed["passed"])
        self.assertGreater(rep_d_seed["donor_error_count"], 0)

        # (iv) Non-control2 turn-2 MUST reference turn-1 in sender_visible_messages; control2 stays allowed with [].
        main_m2_empty_sv = [
            _mk_msg("m_e_m1", "P1", 0, "main", 1, [], ["m_e_m1"]),
            _mk_msg("m_e_m2", "P1", 0, "main", 2, [], ["m_e_m2"]),
            _mk_msg("m_e_m3", "P1", 0, "main", 3, ["m_e_m2"], ["m_e_m1", "m_e_m3"]),
        ]
        rep_m2_empty = ph.check_trial_message_integrity(
            [_mk_trial("m_e_m3", "P1", 0, "main")], main_m2_empty_sv, require_full_chain=True
        )
        self.assertFalse(rep_m2_empty["passed"])
        self.assertGreater(rep_m2_empty["chain_error_count"], 0)
        self.assertTrue(
            any("turn2_missing_turn1_sender_visible" in e for e in rep_m2_empty["chain_errors_sample"]),
            msg=str(rep_m2_empty),
        )

        # control2 with empty sender_visible_messages on turn-2 must still pass.
        c2_ok_msgs = [
            _mk_msg("c2_ok_m1", "P1", 0, "control2", 1, [], ["c2_ok_m1"]),
            _mk_msg("c2_ok_m2", "P1", 0, "control2", 2, [], ["c2_ok_m2"]),
            _mk_msg("c2_ok_m3", "P1", 0, "control2", 3, ["c2_ok_m2"], ["c2_ok_m1", "c2_ok_m3"]),
        ]
        rep_c2_ok = ph.check_trial_message_integrity(
            [_mk_trial("c2_ok_m3", "P1", 0, "control2")], c2_ok_msgs, require_full_chain=True
        )
        self.assertTrue(rep_c2_ok["passed"], msg=str(rep_c2_ok))

    def test_l6_eval_128_mock_seed_alignment_integrity(self) -> None:
        from experiments.study6.run_l6 import L6_EVAL_SEED

        self.assertEqual(L6_EVAL_SEED, 0)
        bundles = d6.generate_all_splits(split_sizes={"dev": 128})
        parents = bundles["dev"].parents
        msgs: list[dict[str, object]] = []
        trials: list[dict[str, object]] = []
        for p in parents:
            for cname in ("short", "mid128", "mid512", "long"):
                ex_id = f"l6_{p.parent_id}_{cname}"
                for ti, (sender, recv, s_priv, s_vis, r_priv, r_vis) in enumerate(
                    (
                        ("A", "B", ["s", "f"], [], ["g"], [f"{ex_id}_m1"]),
                        ("B", "A", ["g"], [f"{ex_id}_m1"], ["s", "f"], [f"{ex_id}_m2"]),
                        ("A", "B", ["s", "f"], [f"{ex_id}_m2"], ["g"], [f"{ex_id}_m1", f"{ex_id}_m3"]),
                    ),
                    start=1,
                ):
                    msgs.append(
                        ph.make_study6_message_record(
                            run_id="l6_mock_128",
                            experiment="L6",
                            parent=p,
                            condition=cname,
                            exchange_id=ex_id,
                            message_id=f"{ex_id}_m{ti}",
                            turn=ti,
                            sender=sender,
                            receiver=recv,
                            medium="text",
                            model_revision="mock",
                            tokenizer_revision="mock",
                            decoding_settings={"do_sample": False},
                            sender_private_inputs=s_priv,
                            sender_visible_messages=s_vis,
                            receiver_private_inputs=r_priv,
                            receiver_visible_messages=r_vis,
                            seed=L6_EVAL_SEED,
                            total_token_limit=32 if cname == "short" else 2048,
                        )
                    )
                for qi in range(2):
                    trials.append(
                        ph.make_study6_trial_record(
                            run_id="l6_mock_128",
                            experiment="L6",
                            parent=p,
                            question_id=f"{p.parent_id}_q{qi}",
                            train_seed=L6_EVAL_SEED,
                            condition=cname,
                            message_id=f"{ex_id}_m3",
                            model_revision="mock",
                            yes_button="A",
                            predicted_button="A",
                            score_yes=1.0,
                            score_no=-1.0,
                            p_yes=0.7,
                            correct_button_after_scoring="A",
                        )
                    )
            for cname in ("one_short", "one_mid128", "one_mid512", "one_long"):
                ex_id = f"l6_{p.parent_id}_{cname}"
                msgs.append(
                    ph.make_study6_message_record(
                        run_id="l6_mock_128",
                        experiment="L6",
                        parent=p,
                        condition=cname,
                        exchange_id=ex_id,
                        message_id=f"{ex_id}_m1",
                        turn=1,
                        sender="A",
                        receiver="B",
                        medium="text",
                        model_revision="mock",
                        tokenizer_revision="mock",
                        decoding_settings={"do_sample": False},
                        sender_private_inputs=["s", "f"],
                        sender_visible_messages=[],
                        receiver_private_inputs=["g"],
                        receiver_visible_messages=[f"{ex_id}_m1"],
                        seed=L6_EVAL_SEED,
                        total_token_limit=32 if cname == "one_short" else 2048,
                        is_one_way=True,
                    )
                )
                for qi in range(2):
                    trials.append(
                        ph.make_study6_trial_record(
                            run_id="l6_mock_128",
                            experiment="L6",
                            parent=p,
                            question_id=f"{p.parent_id}_ow_q{qi}",
                            train_seed=L6_EVAL_SEED,
                            condition=cname,
                            message_id=f"{ex_id}_m1",
                            model_revision="mock",
                            yes_button="A",
                            predicted_button="A",
                            score_yes=1.0,
                            score_no=-1.0,
                            p_yes=0.7,
                            correct_button_after_scoring="A",
                        )
                    )
        rep = ph.check_trial_message_integrity(trials, msgs, require_full_chain=True)
        self.assertTrue(rep["passed"], msg=str(rep))
        self.assertEqual(rep["metadata_mismatch_count"], 0)
        self.assertEqual(rep["chain_error_count"], 0)
        self.assertEqual(rep["donor_error_count"], 0)
        self.assertEqual(rep["matched"], 128 * 8 * 2)

    def test_iter_parent_subbatches_all_batch_sizes(self) -> None:
        from experiments.study6.run_l6 import iter_parent_subbatches

        for bs in (1, 2, 4, 8):
            expected_sub_bs = max(1, bs // 2)
            for n_parents in (1, 3, 5, 8, 128):
                parents = [f"P{i:03d}" for i in range(n_parents)]
                seen_q: dict[str, int] = {p: 0 for p in parents}
                for st, sub in iter_parent_subbatches(parents, bs):
                    self.assertLessEqual(len(sub), expected_sub_bs)
                    self.assertEqual(sub, parents[st : st + len(sub)])
                    for p in sub:
                        # Simulate scoring both subset & complement questions per parent.
                        seen_q[p] += 2
                self.assertTrue(
                    all(v == 2 for v in seen_q.values()),
                    msg=f"bs={bs} n={n_parents} seen={seen_q}",
                )


if __name__ == "__main__":
    unittest.main()

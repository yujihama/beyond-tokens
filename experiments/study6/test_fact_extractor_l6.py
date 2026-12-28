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

    def test_extractor_version_separation_and_cli_refusals(self) -> None:
        from pathlib import Path
        import tempfile

        from experiments.study6 import run_h6, run_l6

        self.assertEqual(fe.EXTRACTOR_VERSION_V1, "l6_auto_blind_v1")
        self.assertEqual(fe.EXTRACTOR_VERSION_V2, "l6_auto_blind_v2")
        self.assertEqual(fe.EXTRACTOR_VERSION, fe.EXTRACTOR_VERSION_V2)

        with self.assertRaises(RuntimeError):
            fe.review_l6_exchange(
                "出発区画は0です。", "対象の橋は1です。", "対象の部品は2です。",
                self.s, self.f, self.g, extractor_version=fe.EXTRACTOR_VERSION_V1,
            )
        with self.assertRaises(ValueError):
            fe.review_l6_exchange(
                "", "", "", self.s, self.f, self.g, extractor_version="unknown_v999",
            )

        root = Path(__file__).resolve().parents[2]
        prereg_cfg = str(root / "results" / "H6" / "prereg_config.json")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                run_l6.main([
                    "eval",
                    "--prereg-config", prereg_cfg,
                    "--extractor-version", fe.EXTRACTOR_VERSION_V1,
                    "--out-dir", str(Path(tmp) / "fresh_l6"),
                ])
        with self.assertRaises(RuntimeError):
            run_l6.main([
                "eval",
                "--prereg-config", prereg_cfg,
                "--out-dir", str(root / "results" / "L6"),
            ])
        with self.assertRaises(RuntimeError):
            run_h6.main([
                "train-eval",
                "--prereg-config", prereg_cfg,
                "--out-dir", str(root / "results" / "H6"),
            ])

    def test_rescore_separation_and_legacy_h6_migration(self) -> None:
        import json
        from pathlib import Path
        import tempfile

        from experiments.study6 import protocol_harness as ph
        from experiments.study6 import rescore_wave2_cpu as rc

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            p = self.parent
            base_msg = ph.make_study6_message_record(
                run_id="h6_qwen15b_v1",
                experiment="H6",
                parent=p,
                condition="main",
                exchange_id=f"ex_{p.parent_id}",
                message_id=f"msg_{p.parent_id}_1",
                turn=1,
                sender="A",
                receiver="B",
                medium="latent",
                model_revision="test_rev",
                tokenizer_revision="test_rev",
                decoding_settings={},
                sender_private_inputs=["s", "f"],
                sender_visible_messages=[],
                receiver_private_inputs=["g"],
                receiver_visible_messages=[f"msg_{p.parent_id}_1"],
                seed=0,
                tensor_match=True,
            )
            src = td / "h6_messages.jsonl"
            dst = td / "h6_messages_migrated.jsonl"
            src.write_text(json.dumps(base_msg, ensure_ascii=False) + "\n", encoding="utf-8")
            orig_bytes = src.read_bytes()

            # Reject src == dst.
            with self.assertRaises(ValueError):
                rc.migrate_legacy_h6_v1_self_clone_messages(src, src)

            # Reject 2-row file with wrong run_id and true/false tensor_match.
            bad_run = td / "bad_run.jsonl"
            r_true = dict(base_msg, run_id="other_run", tensor_match=True)
            r_false = dict(base_msg, run_id="other_run", tensor_match=False)
            bad_run.write_text(
                json.dumps(r_true, ensure_ascii=False) + "\n" + json.dumps(r_false, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                rc.migrate_legacy_h6_v1_self_clone_messages(bad_run, td / "out_bad1.jsonl")
            self.assertFalse((td / "out_bad1.jsonl").exists())

            # Reject matching run_id with tensor_match=False.
            bad_tm = td / "bad_tm.jsonl"
            bad_tm.write_text(
                json.dumps(dict(base_msg, tensor_match=False), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                rc.migrate_legacy_h6_v1_self_clone_messages(bad_tm, td / "out_bad2.jsonl")
            self.assertFalse((td / "out_bad2.jsonl").exists())

            # Succeed on valid h6_qwen15b_v1 rows and leave src byte-identical.
            res = rc.migrate_legacy_h6_v1_self_clone_messages(src, dst)
            self.assertEqual(res["total_rows"], 1)
            self.assertEqual(res["changed_to_null"], 1)
            self.assertEqual(res["null_count"], 1)
            self.assertEqual(src.read_bytes(), orig_bytes)
            migrated_row = json.loads(dst.read_text(encoding="utf-8").splitlines()[0])
            self.assertIsNone(migrated_row["tensor_match"])

            # Failing rescore calls must leave H6 fixture byte-identical.
            with self.assertRaises(RuntimeError):
                rc.rescore_l6_messages(
                    l6_dir=td,
                    out_dir=td / "v2_out",
                    extractor_version=fe.EXTRACTOR_VERSION_V1,
                )
            with self.assertRaises(RuntimeError):
                rc.rescore_l6_messages(
                    l6_dir=td,
                    out_dir=td,
                    extractor_version=fe.EXTRACTOR_VERSION_V2,
                )
            self.assertEqual(src.read_bytes(), orig_bytes)

            # Protected directories (including v2_rescored) must be rejected before reading inputs.
            for prot in rc.PROTECTED_OUT_DIRS:
                with self.assertRaises(RuntimeError):
                    rc.rescore_l6_messages(l6_dir=td, out_dir=prot, extractor_version=fe.EXTRACTOR_VERSION_V2)

            # Missing H6 trials.jsonl must abort in memory and leave existing output files byte-identical.
            existing_out = td / "existing_v2"
            existing_out.mkdir()
            sentinel_files = {
                "L6_rescored_v2.csv": b"orig_csv\n",
                "paired_analysis_L6_rescored_v2.json": b"{\"orig\":1}\n",
                "l6_rescored_v2_summary.json": b"{\"orig\":2}\n",
            }
            for fname, payload in sentinel_files.items():
                (existing_out / fname).write_bytes(payload)
            with self.assertRaises(RuntimeError):
                rc.rescore_l6_messages(l6_dir=td, out_dir=existing_out, extractor_version=fe.EXTRACTOR_VERSION_V2)
            for fname, payload in sentinel_files.items():
                self.assertEqual((existing_out / fname).read_bytes(), payload)

            # Default unique out_dir generation + missing H6 trials.jsonl failure leaves zero output files.
            import unittest.mock as mock

            fake_l6 = td / "fake_l6"
            fake_h6 = td / "fake_h6_no_trials"
            fake_l6.mkdir()
            fake_h6.mkdir()
            (fake_l6 / "messages.jsonl").write_text("", encoding="utf-8")
            (fake_l6 / "trials.jsonl").write_text("", encoding="utf-8")
            (fake_l6 / "L6.csv").write_text("parent_id\n", encoding="utf-8")
            (fake_h6 / "messages.jsonl").write_text("", encoding="utf-8")
            gen_out = rc._default_unique_rescore_out_dir(fake_l6)
            self.assertNotEqual(gen_out.resolve(), (rc.L6_DIR / "v2_rescored").resolve())
            self.assertFalse(gen_out.exists())
            with mock.patch.object(rc, "H6_DIR", fake_h6), mock.patch.object(
                rc.d6, "load_bundle_from_dir", return_value=d6.generate_all_splits(split_sizes={"eval_h6": 32})["eval_h6"]
            ):
                with self.assertRaises(FileNotFoundError):
                    rc.rescore_l6_messages(l6_dir=fake_l6, out_dir=td / "fresh_fail_out", extractor_version=fe.EXTRACTOR_VERSION_V2)
            self.assertFalse((td / "fresh_fail_out").exists())
            for fname, payload in sentinel_files.items():
                self.assertEqual((existing_out / fname).read_bytes(), payload)

    def test_verify_h6_source_for_l6_and_eval_default(self) -> None:
        import json
        from pathlib import Path
        import tempfile
        import torch

        from experiments.study6 import run_l6

        root = Path(__file__).resolve().parents[2]
        prereg_cfg = str(root / "results" / "H6" / "prereg_config.json")
        # Legacy results/H6 must be refused BEFORE GPU/data load in both eval and aligned-from-text.
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            with self.assertRaises(RuntimeError):
                run_l6.main([
                    "eval",
                    "--prereg-config", prereg_cfg,
                    "--h6-dir", str(root / "results" / "H6"),
                    "--out-dir", str(td / "l6_out1"),
                ])
            with self.assertRaises(RuntimeError):
                run_l6.main([
                    "aligned-from-text",
                    "--prereg-config", prereg_cfg,
                    "--h6-dir", str(root / "results" / "H6"),
                    "--out-dir", str(td / "l6_out2"),
                ])

            # Valid aligned fixture passes; tampered summary/scores/checkpoint rejected.
            good_dir = td / "good_h6"
            (good_dir / "checkpoints").mkdir(parents=True)
            good_summary = {
                "run_id": "h6_qwen15b_v1_aligned",
                "query_role_mode": "aligned",
                "eval_parents_count": 2,
                "arm_means": {"main": 0.5, "control1": 0.5},
                "referential_integrity": {"passed": True},
            }
            good_scores = {
                "eval_parent_ids": ["P1", "P2"],
                "eval_strata": ["s00", "s01"],
                "latent_main": {"P1": 1.0, "P2": 0.0},
                "one_latent_ow48": {"P1": 0.0, "P2": 1.0},
            }
            (good_dir / "h6_summary.json").write_text(json.dumps(good_summary), encoding="utf-8")
            (good_dir / "h6_parent_scores.json").write_text(json.dumps(good_scores), encoding="utf-8")
            (good_dir / "H6.csv").write_text(
                "parent_id,stratum,main,control1\nP1,s00,1.0,0.0\nP2,s01,0.0,1.0\n",
                encoding="utf-8-sig",
            )
            ckpt = good_dir / "checkpoints" / "main_seed0.pt"
            torch.save({"run_id": "h6_qwen15b_v1_aligned", "query_role_mode": "aligned"}, ckpt)
            run_l6.verify_h6_source_for_l6(good_dir, ckpt_path=ckpt)

            # Tampered checkpoint query_role_mode rejected.
            bad_ckpt = td / "bad_role.pt"
            torch.save({"run_id": "h6_qwen15b_v1_aligned", "query_role_mode": "legacy_v1"}, bad_ckpt)
            with self.assertRaises(RuntimeError):
                run_l6.verify_h6_source_for_l6(good_dir, ckpt_path=bad_ckpt)

            # Tampered checkpoint run_id rejected.
            bad_ckpt2 = td / "bad_run.pt"
            torch.save({"run_id": "h6_qwen15b_v1", "query_role_mode": "aligned"}, bad_ckpt2)
            with self.assertRaises(RuntimeError):
                run_l6.verify_h6_source_for_l6(good_dir, ckpt_path=bad_ckpt2)

            # Tampered summary query_role_mode rejected.
            (good_dir / "h6_summary.json").write_text(
                json.dumps(dict(good_summary, query_role_mode="legacy_v1")), encoding="utf-8"
            )
            with self.assertRaises(RuntimeError):
                run_l6.verify_h6_source_for_l6(good_dir, ckpt_path=ckpt)

        # Default --h6-dir on run_l6 must be results/H6_aligned.
        self.assertEqual(run_l6.H6_DIR.resolve(), (root / "results" / "H6_aligned").resolve())
        if (root / "results" / "H6_aligned" / "h6_summary.json").is_file():
            run_l6.verify_h6_source_for_l6(
                root / "results" / "H6_aligned",
                ckpt_path=root / "results" / "H6_aligned" / "checkpoints" / "main_seed0.pt",
            )

    def test_verify_h6_source_rejects_swapped_parent_scores(self) -> None:
        import json
        from pathlib import Path
        import shutil
        import tempfile

        from experiments.study6 import run_l6

        root = Path(__file__).resolve().parents[2]
        al_dir = root / "results" / "H6_aligned"
        old_dir = root / "results" / "H6"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp) / "h6_copy"
            td.mkdir()
            for fname in ("h6_summary.json", "H6.csv", "h6_parent_scores.json"):
                shutil.copy2(al_dir / fname, td / fname)
            # Unmodified copy passes.
            run_l6.verify_h6_source_for_l6(td)

            # Replacing h6_parent_scores.json with legacy H6 file must fail.
            shutil.copy2(old_dir / "h6_parent_scores.json", td / "h6_parent_scores.json")
            with self.assertRaises(RuntimeError):
                run_l6.verify_h6_source_for_l6(td)

            # Replacing both h6_parent_scores.json and H6.csv with legacy H6 files must fail arm_means check.
            shutil.copy2(old_dir / "H6.csv", td / "H6.csv")
            with self.assertRaises(RuntimeError):
                run_l6.verify_h6_source_for_l6(td)

            # Restoring aligned CSV + mean-preserving per-parent perturbation must fail H6.csv cross-check.
            shutil.copy2(al_dir / "H6.csv", td / "H6.csv")
            sc = json.loads((al_dir / "h6_parent_scores.json").read_text(encoding="utf-8"))
            p0, p1 = sc["eval_parent_ids"][0], sc["eval_parent_ids"][1]
            sc["latent_main"][p0] = float(sc["latent_main"][p0]) + 0.05
            sc["latent_main"][p1] = float(sc["latent_main"][p1]) - 0.05
            (td / "h6_parent_scores.json").write_text(json.dumps(sc), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_l6.verify_h6_source_for_l6(td)

    def test_aligned_text_inputs_require_one_row_and_first_message_per_parent(self) -> None:
        import json
        from pathlib import Path
        import tempfile

        from experiments.study6.run_l6 import _load_aligned_text_inputs

        with tempfile.TemporaryDirectory() as tmp:
            text_dir = Path(tmp)
            csv_path = text_dir / "L6_rescored_v2.csv"
            parents = ["p1", "p2"]

            def load(csv_ids, message_ids):
                csv_path.write_text("parent_id\n" + "\n".join(csv_ids) + "\n", encoding="utf-8-sig")
                messages = [
                    {"parent_id": pid, "condition": "long", "turn": 1, "received_text": pid}
                    for pid in message_ids
                ]
                messages.extend([
                    {"parent_id": "p2", "condition": "long", "turn": 2, "received_text": "reply"},
                    {"parent_id": "p2", "condition": "short", "turn": 1, "received_text": "short"},
                ])
                (text_dir / "messages.jsonl").write_text(
                    "\n".join(json.dumps(m) for m in messages), encoding="utf-8"
                )
                return _load_aligned_text_inputs(text_dir, csv_path, parents)

            _, m1 = load(parents, ["p2", "p1"])
            self.assertEqual([msg["received_text"] for msg in m1], parents)
            with self.assertRaisesRegex(ValueError, "CSV.*p1.*重複"):
                load(parents + ["p1"], parents)
            with self.assertRaisesRegex(ValueError, "CSV.*一致しません"):
                load(["p1"], parents)
            with self.assertRaisesRegex(ValueError, "p1.*初回送信.*重複"):
                load(parents, parents + ["p1"])
            with self.assertRaisesRegex(ValueError, "p2.*初回送信.*ありません"):
                load(parents, ["p1"])

    def test_aligned_from_text_selects_explicit_rescored_csv(self) -> None:
        import contextlib
        import csv
        import json
        from pathlib import Path
        import shutil
        import tempfile
        from unittest import mock

        from experiments.study6 import data_h6_l6 as d6
        from experiments.study6 import run_l6

        root = Path(__file__).resolve().parents[2]
        al_dir = root / "results" / "H6_aligned"
        prereg_cfg = str(root / "results" / "H6" / "prereg_config.json")
        prereg_md = str(root / "records" / "preregistration_H6_L6.md")
        h6_scores = json.loads((al_dir / "h6_parent_scores.json").read_text(encoding="utf-8"))
        pids = list(h6_scores["eval_parent_ids"])
        strata = list(h6_scores["eval_strata"])

        fake_parents = [
            d6.ParentCase(
                parent_id=pid,
                split="eval_h6",
                stratum=st,
                s=0,
                f=(0, 1, 2, 3),
                g=(0, 1, 2, 3),
                t=0,
                donor_parent_id=pid,
                donor_bridge=0,
                donor_differs_bridge=False,
                donor_differs_part=False,
            )
            for pid, st in zip(pids, strata)
        ]

        class _FakeBundle:
            def __init__(self):
                self.parents = fake_parents
                self.questions = []
                self.answer_keys = {}

        def _write_l6_csv(path: Path, short_val: float, long_val: float) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            cols = [
                "parent_id", "stratum", "latent", "short", "long",
                "short_tokens", "long_tokens", "short_facts", "long_facts",
                "one_latent", "one_long",
            ]
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for pid, st in zip(pids, strata):
                    w.writerow({
                        "parent_id": pid,
                        "stratum": st,
                        "latent": 0.5,
                        "short": short_val,
                        "long": long_val,
                        "short_tokens": 32.0,
                        "long_tokens": 600.0,
                        "short_facts": 0.0,
                        "long_facts": 0.5 if long_val > 0.5 else 0.0,
                        "one_latent": 0.5,
                        "one_long": 0.5,
                    })

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            text_dir = td / "X"
            text_dir.mkdir()
            (text_dir / "messages.jsonl").write_text(
                "\n".join(
                    json.dumps({"parent_id": pid, "condition": "long", "turn": 1, "received_text": "テスト"})
                    for pid in pids
                )
                + "\n",
                encoding="utf-8",
            )
            old_csv = text_dir / "v2_rescored" / "L6_rescored_v2.csv"
            new_rescore_dir = text_dir / "rescore_v2_20261229T000000Z_abc123"
            new_csv = new_rescore_dir / "L6_rescored_v2.csv"
            _write_l6_csv(old_csv, short_val=0.0, long_val=0.0)
            _write_l6_csv(new_csv, short_val=0.5, long_val=1.0)

            h6_copy = td / "h6_aligned"
            h6_copy.mkdir()
            for fname in ("h6_summary.json", "H6.csv", "h6_parent_scores.json"):
                shutil.copy2(al_dir / fname, h6_copy / fname)

            fake_mixed = {
                "mixed_reply_text": {"accuracy": 0.5, "mean_tokens": 100.0, "parent_scores": {pid: 0.5 for pid in pids}},
                "mixed_reply_latent": {"accuracy": 0.5, "mean_tokens": 100.0, "parent_scores": {pid: 0.5 for pid in pids}},
            }

            class _DummyModel:
                def eval(self):
                    return self

            @contextlib.contextmanager
            def _noop_lock(*_a, **_kw):
                yield

            # Missing messages.jsonl in --reuse-text-dir raises FileNotFoundError before GPU lock.
            with self.assertRaises(FileNotFoundError):
                run_l6.resolve_rescored_csv_path(new_rescore_dir, new_csv)

            for idx, arg_val in enumerate((str(new_rescore_dir), str(new_csv))):
                out_dir = td / f"aligned_out_{idx}"
                with (
                    mock.patch.object(run_l6.d6, "load_bundle_from_dir", return_value=_FakeBundle()),
                    mock.patch.object(run_l6, "gpu_lock", _noop_lock),
                    mock.patch.object(run_l6.torch.cuda, "reset_peak_memory_stats", lambda: None),
                    mock.patch.object(run_l6.torch.cuda, "max_memory_allocated", lambda: 0),
                    mock.patch.object(run_l6, "load_tokenizer", return_value=object()),
                    mock.patch.object(run_l6, "load_causal_lm", return_value=(_DummyModel(), None, {"mock": True})),
                    mock.patch.object(run_l6, "resolve_button_token_ids", return_value=(0, 1)),
                    mock.patch.object(run_l6, "_run_mixed_media_with_aligned_role", return_value=fake_mixed),
                ):
                    rc = run_l6.main([
                        "aligned-from-text",
                        "--prereg-config", prereg_cfg,
                        "--prereg-md", prereg_md,
                        "--h6-dir", str(h6_copy),
                        "--reuse-text-dir", str(text_dir),
                        "--rescored-csv", arg_val,
                        "--out-dir", str(out_dir),
                    ])
                self.assertEqual(rc, 0)
                with (out_dir / "L6_aligned.csv").open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), len(pids))
                self.assertTrue(all(float(r["short"]) == 0.5 and float(r["long"]) == 1.0 for r in rows))
                summary = json.loads((out_dir / "l6_aligned_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(Path(summary["reused_text_source"]).resolve(), new_csv.resolve())
                self.assertEqual(Path(summary["reused_messages_dir"]).resolve(), text_dir.resolve())


if __name__ == "__main__":
    unittest.main()

"""Unit tests for extension experiments (Wave 1-3: G2-G6, exploratory artifacts, tracker)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from experiments.extensions import build_tracker_state, fix_wave3_g4_g5, g4_harness, g6_materials, run_g2_g5_exploratory

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_MD_RE = re.compile(r"第?\d+\s*週|\bW\d{1,2}\b|\b\d{1,2}[wW]\b|20\d\d年\d+月")


class G6Tests(unittest.TestCase):
    def test_materials_equal_length_examples_and_isolation(self):
        m = g6_materials.build_materials()
        ai_text = m["arms"]["ai_classification"]["text"]
        ctrl_text = m["arms"]["control"]["text"]
        self.assertEqual(len(ai_text), len(ctrl_text))
        self.assertEqual(
            sum(1 for c in ai_text if not c.isspace()),
            sum(1 for c in ctrl_text if not c.isspace()),
        )
        self.assertEqual(len(ai_text.splitlines()), len(ctrl_text.splitlines()))
        self.assertEqual(
            m["arms"]["ai_classification"]["n_examples"],
            m["arms"]["control"]["n_examples"],
        )
        self.assertEqual(len(m["test_sets"]["A"]), 12)
        self.assertEqual(len(m["test_sets"]["B"]), 12)
        for label in ("A", "B"):
            items = m["test_sets"][label]
            self.assertEqual(sum(1 for x in items if x["correct_yes"]), 6, label)
            self.assertEqual(sum(1 for x in items if x["buttons"] == ["はい", "いいえ"]), 6, label)
            self.assertEqual(sum(1 for x in items if x["correct_button"] == 0), 6, label)
            for qtype in ("simultaneous_block", "route_survives"):
                sub = [x for x in items if x["question_type"] == qtype]
                self.assertEqual(sum(1 for x in sub if x["buttons"] == ["はい", "いいえ"]), 3, (label, qtype))
        checks = m["equality_and_isolation_checks"]
        self.assertEqual(checks["parent_overlap_count"], 0)
        self.assertEqual(checks["bridge_id_overlap_count"], 0)
        self.assertTrue(checks["blinding_check_passed"])
        for word in ("AI", "ai_classification", "対照", "control"):
            self.assertNotIn(word, ai_text)
            self.assertNotIn(word, ctrl_text)

    def test_stratified_assignment_is_balanced(self):
        pre = [{"participant_id": f"P{i:04d}", "pre_accuracy": (i % 12) / 12.0} for i in range(1, 33)]
        assigned = g6_materials.assign_participants(pre, seed=20261227)
        self.assertEqual(len(assigned), 32)
        ai_rows = [r for r in assigned if r["arm"] == "ai_classification"]
        ctrl_rows = [r for r in assigned if r["arm"] == "control"]
        self.assertEqual(len(ai_rows), 16)
        self.assertEqual(len(ctrl_rows), 16)
        self.assertEqual(sum(1 for r in ai_rows if r["set_order"] == "A_then_B"), 8)
        self.assertEqual(sum(1 for r in ctrl_rows if r["set_order"] == "A_then_B"), 8)

    def test_simulated_pipeline_blocks_real_verdict_and_matches_hand_calc(self):
        rows = [
            {"participant_id": "P1", "arm": "ai_classification", "status": "completed", "pre_correct": 4, "pre_total": 10, "post_correct": 7, "post_total": 10, "is_simulated": True},
            {"participant_id": "P2", "arm": "ai_classification", "status": "completed", "pre_correct": 5, "pre_total": 10, "post_correct": 8, "post_total": 10, "is_simulated": True},
            {"participant_id": "P3", "arm": "ai_classification", "status": "withdrawn", "pre_correct": 3, "pre_total": 10, "post_correct": None, "post_total": None, "is_simulated": True},
            {"participant_id": "P4", "arm": "control", "status": "completed", "pre_correct": 4, "pre_total": 10, "post_correct": 5, "post_total": 10, "is_simulated": True},
            {"participant_id": "P5", "arm": "control", "status": "completed", "pre_correct": 6, "pre_total": 10, "post_correct": 7, "post_total": 10, "is_simulated": True},
        ]
        res = g6_materials.analyze_g6_dataset(rows, draws=500, seed=42)
        self.assertTrue(res["is_simulated"])
        self.assertFalse(res["gate_verdict_allowed"])
        self.assertEqual(res["human_gate_verdict"], "未評価")
        self.assertEqual(res["completed_per_arm"], {"ai_classification": 2, "control": 2})
        self.assertEqual(res["missingness_counts"]["ai_classification"], {"withdrawn": 1})
        self.assertAlmostEqual(res["mean_gain"]["ai_classification"], 0.3, places=10)
        self.assertAlmostEqual(res["mean_gain"]["control"], 0.1, places=10)
        self.assertAlmostEqual(res["diff_ai_minus_control"]["mean"], 0.2, places=10)
        self.assertTrue(res["numeric_threshold_10pt_and_ci_gt_0"])

        null_sim = g6_materials.simulate_participants("null_effect")
        null_res = g6_materials.analyze_g6_dataset(null_sim, draws=500, seed=42)
        self.assertTrue(null_res["is_simulated"])
        self.assertEqual(null_res["human_gate_verdict"], "未評価")
        self.assertEqual(sum(null_res["missingness_counts"]["ai_classification"].values()), 1)
        self.assertEqual(sum(null_res["missingness_counts"]["control"].values()), 1)

    def test_provenance_guards_reject_missing_or_contradictory_real_claims(self):
        # Removing is_simulated from simulated data must block real gate verdicts.
        stripped = g6_materials.simulate_participants("positive_effect_pipeline_test")
        for r in stripped:
            r.pop("is_simulated", None)
        res_stripped = g6_materials.analyze_g6_dataset(stripped, draws=200, seed=7)
        self.assertEqual(res_stripped["data_origin"], "UNVERIFIED_OR_CONTRADICTORY_PROVENANCE")
        self.assertFalse(res_stripped["gate_verdict_allowed"])
        self.assertEqual(res_stripped["human_gate_verdict"], "未評価")

        # Contradictory marker ("SIM") inside a row claiming to be real must be blocked.
        def real_row(pid: str, arm: str, pre_c: int, post_c: int) -> dict:
            return {
                "record_type": "real_participant",
                "data_origin": "REAL_PARTICIPANTS",
                "is_simulated": False,
                "participant_id": pid,
                "arm": arm,
                "status": "completed",
                "pre_correct": pre_c,
                "pre_total": 12,
                "post_correct": post_c,
                "post_total": 12,
            }

        ok_real = [
            real_row("P0001", "ai_classification", 4, 8),
            real_row("P0002", "ai_classification", 5, 9),
            real_row("P0003", "control", 4, 5),
            real_row("P0004", "control", 5, 6),
        ]
        res_real = g6_materials.analyze_g6_dataset(ok_real, draws=200, seed=7)
        self.assertFalse(res_real["is_simulated"])
        self.assertEqual(res_real["data_origin"], "REAL_PARTICIPANTS")
        self.assertTrue(res_real["gate_verdict_allowed"])
        self.assertEqual(res_real["human_gate_verdict"], "未判定")

        bad_marker = list(ok_real)
        bad_marker[0] = dict(bad_marker[0], participant_id="SIM_0001")
        res_marker = g6_materials.analyze_g6_dataset(bad_marker, draws=200, seed=7)
        self.assertEqual(res_marker["data_origin"], "UNVERIFIED_OR_CONTRADICTORY_PROVENANCE")
        self.assertFalse(res_marker["gate_verdict_allowed"])
        self.assertEqual(res_marker["human_gate_verdict"], "未評価")

        mixed = list(ok_real)
        mixed.append(dict(real_row("P0005", "control", 4, 5), is_simulated=True, data_origin="SIMULATED_ONLY_NOT_HUMAN_EVALUATION", record_type="simulated_participant"))
        res_mixed = g6_materials.analyze_g6_dataset(mixed, draws=200, seed=7)
        self.assertEqual(res_mixed["data_origin"], "UNVERIFIED_OR_CONTRADICTORY_PROVENANCE")
        self.assertFalse(res_mixed["gate_verdict_allowed"])
        self.assertEqual(res_mixed["human_gate_verdict"], "未評価")


class G4Tests(unittest.TestCase):
    def test_environment_isolation_and_budget_enforcement(self):
        env = g4_harness.SyntheticCausalEnvironment("ENV00", seed=1234)
        eval_queries = env.public_eval_queries()
        explore_pool = env.public_explore_pool()
        init_obs = env.public_initial_observations()
        self.assertEqual(len(eval_queries), 24)
        self.assertEqual(len(init_obs), g4_harness.N_INITIAL)
        eval_ids = {iv.intervention_id for iv in eval_queries}
        explore_ids = {iv.intervention_id for iv in explore_pool}
        init_ids = {iv.intervention_id for iv, _ in init_obs}
        self.assertFalse(eval_ids & explore_ids)
        self.assertFalse(eval_ids & init_ids)
        self.assertFalse(explore_ids & init_ids)

        with self.assertRaises(PermissionError):
            env.observe_explore(eval_queries[0].intervention_id)

        proxy = g4_harness.ExplorationProxy(env, budget=3)
        with self.assertRaises(PermissionError):
            proxy.query(eval_queries[0].intervention_id)
        with self.assertRaises(ValueError):
            proxy.query([explore_pool[0].intervention_id])  # type: ignore[arg-type]

        val0 = proxy.query(explore_pool[0].intervention_id)
        self.assertTrue(-1.0 <= val0 <= 1.0)
        with self.assertRaises(ValueError):
            proxy.query(explore_pool[0].intervention_id)
        for iv in explore_pool[1:3]:
            val = proxy.query(iv.intervention_id)
            self.assertTrue(-1.0 <= val <= 1.0)
        with self.assertRaises(PermissionError):
            proxy.query(explore_pool[3].intervention_id)

    def test_prediction_lock_tamper_detection_and_scoring(self):
        self.assertEqual(g4_harness.classify_delta(0.10), "up")
        self.assertEqual(g4_harness.classify_delta(0.099), "flat")
        self.assertEqual(g4_harness.classify_delta(-0.10), "down")
        self.assertEqual(g4_harness.classify_delta(-0.099), "flat")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = g4_harness.run_synthetic_harness(out, seed=20261227, n_envs=4, budget=6)
            self.assertEqual(summary["total_exploration_records"], 4 * 3 * 6)
            self.assertEqual(summary["total_locked_predictions"], 4 * 3 * 24)
            self.assertEqual(summary["scoring"]["n_scoring_items_per_condition"], 4 * 24)

            pred_path = out / "harness_predictions_locked.jsonl"
            lock_path = out / "harness_prediction_lock.json"
            original = pred_path.read_text(encoding="utf-8")
            pred_path.write_text(original.replace("up", "down", 1) if "up" in original else original + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                g4_harness.score_locked_predictions(pred_path, lock_path, {})

    def test_freeze_overwrite_and_duplicate_key_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pred_p = out / "preds.jsonl"
            lock_p = out / "lock.json"
            iv = {"intervention_id": "ENV00_IV037", "kind": "change_question", "component": 1, "position": 0, "question_inverted": False, "donor_sign": 0, "magnitude": 1.0}
            base_row = {k: None for k in g4_harness.RESEARCH_AGENT_KEYS}
            base_row.update({
                "record_type": "locked_prediction",
                "environment_id": "ENV00",
                "condition": "ai_c",
                "budget_used": 20,
                "hypotheses": ["h0"],
                "one_intervention": iv,
                "predicted_direction": "flat",
                "probabilities_up_flat_down": [0.2, 0.6, 0.2],
                "rejected_hypotheses": [],
                "trace_location": str(pred_p.as_posix()),
            })
            # Duplicate (condition, environment_id, intervention_id) rejected by freeze_predictions.
            with self.assertRaises(ValueError):
                g4_harness.freeze_predictions([dict(base_row), dict(base_row)], pred_p, lock_p, spec_version="g4_v3")
            # Valid write succeeds once, then overwrite is rejected with FileExistsError.
            g4_harness.freeze_predictions([dict(base_row)], pred_p, lock_p, spec_version="g4_v3")
            with self.assertRaises(FileExistsError):
                g4_harness.freeze_predictions([dict(base_row)], pred_p, lock_p, spec_version="g4_v3")

            # Duplicate row forged directly into a validly hashed lock must be rejected by score_locked_predictions.
            dup_pred_p = out / "dup_preds.jsonl"
            dup_lock_p = out / "dup_lock.json"
            frozen_ts = "2026-12-28T00:00:00.000000+00:00"
            r_dup = dict(base_row, predictions_frozen_at=frozen_ts)
            payload = "\n".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) for x in (r_dup, r_dup)) + "\n"
            dup_pred_p.write_text(payload, encoding="utf-8", newline="\n")
            dup_lock_p.write_text(json.dumps({
                "locked_predictions_file": str(dup_pred_p.as_posix()),
                "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                "record_count": 2,
                "predictions_frozen_at": frozen_ts,
                "conditions": ["ai_c"],
                "environments": ["ENV00"],
                "intervention_spec_version": "g4_v3",
            }), encoding="utf-8", newline="\n")
            gt = {"ENV00": {"ENV00_IV037": {
                "environment_id": "ENV00",
                "intervention_id": "ENV00_IV037",
                "intervention_spec_version": "g4_v3",
                "one_intervention": iv,
                "observed_delta_yes": 0.0,
                "true_class": "flat",
                "record_type": "eval_ground_truth_v3",
            }}}
            with self.assertRaises(ValueError):
                g4_harness.score_locked_predictions(dup_pred_p, dup_lock_p, gt, expected_spec_version="g4_v3")

    def test_exploratory_runner_rejects_existing_or_protected_out_root(self):
        with self.assertRaises(FileExistsError):
            run_g2_g5_exploratory.run_all(out_root=ROOT / "results" / "G4" / "exploratory")
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            g4_v3 = troot / "G4" / "exploratory" / "v3_clean_features_and_position"
            g4_v3.mkdir(parents=True)
            (g4_v3 / "prediction_lock.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_g2_g5_exploratory.run_all(out_root=troot)

    def test_g5_bucket_q_items_and_pretensorize_cpu(self):
        import torch

        class _MockTok:
            def encode(self, text, add_special_tokens=False):
                return [1, 2, 3, 4] if "システム" in text else [1, 2, 3]

        tok = _MockTok()
        emb = torch.nn.Embedding(16, 8)
        dlex_items = run_g2_g5_exploratory.build_g5_bucket_q_items([2], ["\nシステム:決済系\n答え:"], [1], [0])
        qc_items = run_g2_g5_exploratory.build_g5_bucket_q_items([3], ["\n質問:複合\n答え:"], [0], [1])
        bk_d = run_g2_g5_exploratory._pretensorize_q_buckets(tok, dlex_items, emb, torch.float32)
        bk_q = run_g2_g5_exploratory._pretensorize_q_buckets(tok, qc_items, emb, torch.float32)
        self.assertEqual(bk_d[4]["tgt"].tolist(), [1.0])
        self.assertEqual(bk_d[4]["yes_btn"].tolist(), [0])
        self.assertEqual(bk_d[4]["wi"].tolist(), [2])
        self.assertEqual(bk_q[3]["tgt"].tolist(), [0.0])
        self.assertEqual(bk_q[3]["yes_btn"].tolist(), [1])
        self.assertEqual(bk_q[3]["wi"].tolist(), [3])

    def test_audit_g4_v3_cpu_lock_duplicate_and_out_dir(self):
        v3_dir = ROOT / "results/G4/exploratory/v3_clean_features_and_position"
        if not (v3_dir / "prediction_lock.json").is_file():
            self.skipTest("G4 v3 artifacts not present")
        saved_audits = (
            v3_dir / "change_question_polarity_audit.json",
            v3_dir / "environment_independence_audit.json",
        )
        before_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in saved_audits if p.is_file()}

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # (a) Running audit_g4_v3_cpu with custom --out-dir writes only there and records dynamic source_g4_dir.
            custom_dir = td / "custom_v3"
            custom_dir.mkdir()
            for fname in ("predictions_locked.jsonl", "prediction_lock.json", "ground_truth_eval.jsonl"):
                shutil.copy2(v3_dir / fname, custom_dir / fname)
            res = fix_wave3_g4_g5.audit_g4_v3_cpu(custom_dir, write_outputs=True)
            self.assertEqual(res["polarity_audit"]["source_g4_dir"], custom_dir.resolve().as_posix())
            self.assertEqual(res["independence_audit"]["source_g4_dir"], custom_dir.resolve().as_posix())
            self.assertEqual(res["polarity_audit"]["summary_flags"]["pure_polarity_inversion_count"], 10)
            self.assertEqual(res["polarity_audit"]["pure_polarity_inversion_metrics_by_condition"]["ai_c"]["correct"], 7)
            self.assertTrue((custom_dir / "change_question_polarity_audit.json").is_file())
            self.assertTrue((custom_dir / "environment_independence_audit.json").is_file())
            # Repeat call without allow_overwrite must refuse.
            with self.assertRaises(FileExistsError):
                fix_wave3_g4_g5.audit_g4_v3_cpu(custom_dir, write_outputs=True)

            # (b) Duplicate ai_c / ENV01_IV040 row (direction changed up->down) WITHOUT updating lock must raise ValueError.
            dup_unlocked = td / "dup_unlocked"
            dup_unlocked.mkdir()
            for fname in ("predictions_locked.jsonl", "prediction_lock.json", "ground_truth_eval.jsonl"):
                shutil.copy2(v3_dir / fname, dup_unlocked / fname)
            raw_lines = (dup_unlocked / "predictions_locked.jsonl").read_text(encoding="utf-8").splitlines()
            target_row = next(
                json.loads(ln)
                for ln in raw_lines
                if json.loads(ln)["condition"] == "ai_c"
                and json.loads(ln)["one_intervention"]["intervention_id"] == "ENV01_IV040"
            )
            tampered_row = dict(target_row, predicted_direction="down" if target_row["predicted_direction"] != "down" else "up")
            raw_lines.append(json.dumps(tampered_row, ensure_ascii=False, separators=(",", ":")))
            tampered_payload = "\n".join(raw_lines) + "\n"
            (dup_unlocked / "predictions_locked.jsonl").write_text(tampered_payload, encoding="utf-8", newline="\n")
            with self.assertRaises(ValueError):
                fix_wave3_g4_g5.audit_g4_v3_cpu(dup_unlocked, write_outputs=True)
            self.assertFalse((dup_unlocked / "change_question_polarity_audit.json").exists())

            # (c) Even if lock sha256 & record_count are forged to match the duplicate, ValueError is still raised.
            lock_obj = json.loads((dup_unlocked / "prediction_lock.json").read_text(encoding="utf-8"))
            lock_obj["sha256"] = hashlib.sha256(tampered_payload.encode("utf-8")).hexdigest()
            lock_obj["record_count"] = len(raw_lines)
            (dup_unlocked / "prediction_lock.json").write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                fix_wave3_g4_g5.audit_g4_v3_cpu(dup_unlocked, write_outputs=True)
            self.assertFalse((dup_unlocked / "change_question_polarity_audit.json").exists())

        after_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in saved_audits if p.is_file()}
        self.assertEqual(before_hashes, after_hashes)

    def test_g4_archived_replay_requires_original_g2_question_layout(self):
        runner = fix_wave3_g4_g5
        rows = []
        for wi in range(128):
            stratum = f"{wi % 8:03b}"
            for j in range(6):
                rows.append({
                    "world_id": f"W{wi:03d}",
                    "question_id": f"W{wi:03d}_Q{j}",
                    "stratum": stratum,
                    "yes_button": (wi + j) % 2,
                    "recorded_at": "2026-12-27T00:00:00+00:00",
                })
        layout = [[r["world_id"], r["question_id"], r["stratum"], r["yes_button"]] for r in rows]
        synth_sha = hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode("utf-8")).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g4_dir = root / "g4"
            g4_dir.mkdir()
            trials_path = root / "g2_trials.jsonl"
            with patch.object(runner, "EXP_DATA_DIR", root / "exp"), \
                    patch.object(runner, "G2_OUT", root), \
                    patch.object(runner, "G4_OUT", g4_dir), \
                    patch.object(runner, "_ARCHIVED_G2_LAYOUT_SHA256", synth_sha):
                # Different timestamp and JSON formatting must not affect replay.
                varied = [dict(r, recorded_at="2026-12-28T00:00:00+00:00") for r in rows]
                topo = runner._replay_g4_v3_eval_topology(varied)
                self.assertEqual(len(topo["ev_wids"]), 128)
                self.assertEqual(len(topo["eval_specs"]), 32 * 24)
                reordered = rows.copy()
                reordered[1], reordered[2] = reordered[2], reordered[1]
                changed = rows.copy()
                changed[0] = dict(rows[0], yes_button=1 - rows[0]["yes_button"])
                missing_key = rows.copy()
                bad_row = dict(rows[0])
                del bad_row["yes_button"]
                missing_key[0] = bad_row
                for case, data in (("reordered", reordered), ("changed", changed), ("missing_key", missing_key)):
                    with self.subTest(case=case):
                        trials_path.write_text("\n".join(map(json.dumps, data)), encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "G2 question layout"):
                            runner.audit_g4_v3_cpu(g4_dir)
                        self.assertFalse((g4_dir / "change_question_polarity_audit.json").exists())
                        self.assertFalse((g4_dir / "environment_independence_audit.json").exists())

    def test_pure_polarity_helper_and_disjoint_env_partition(self):
        q_n_sim = {"area": "北", "question": "橋1つの閉鎖で2経路を同時に止められるか", "buttons": ["いいえ", "はい"]}
        q_n_sur_same_btn = {"area": "北", "question": "どの1橋が閉鎖しても少なくとも1経路は残るか", "buttons": ["いいえ", "はい"]}
        q_n_sur_flip_btn = {"area": "北", "question": "どの1橋が閉鎖しても少なくとも1経路は残るか", "buttons": ["はい", "いいえ"]}
        q_c_sim_same_btn = {"area": "中央", "question": "橋1つの閉鎖で2経路を同時に止められるか", "buttons": ["いいえ", "はい"]}
        recs = [
            {"id": "pure", "q_before": q_n_sim, "q_after": q_n_sur_same_btn},
            {"id": "pol_btn", "q_before": q_n_sim, "q_after": q_n_sur_flip_btn},
            {"id": "area", "q_before": q_n_sim, "q_after": q_c_sim_same_btn},
        ]
        pure = fix_wave3_g4_g5.extract_pure_polarity_inversions(recs)
        self.assertEqual([r["id"] for r in pure], ["pure"])
        self.assertEqual(fix_wave3_g4_g5.classify_change_question_pair(q_n_sim, q_n_sur_flip_btn), "polarity_and_button_order_change")

        wids = [f"W{i:03d}" for i in range(128)]
        strata_map = {w: f"{i % 8:03b}" for i, w in enumerate(wids)}
        parts = fix_wave3_g4_g5.partition_disjoint_environment_worlds(wids, strata_map, n_envs=32, donors_per_env=3, seed=20261227)
        self.assertEqual(len(parts), 32)
        all_used = []
        for p in parts:
            all_used.append(p["base_world_id"])
            all_used.extend(p["donor_world_ids"])
        self.assertEqual(len(all_used), 128)
        self.assertEqual(len(set(all_used)), 128)
        with self.assertRaises(ValueError):
            fix_wave3_g4_g5.partition_disjoint_environment_worlds(wids[:100], {w: strata_map[w] for w in wids[:100]}, n_envs=32, donors_per_env=3)

    def test_recorded_environment_adapter_schema(self):
        iv_init = g4_harness.Intervention("E0_I0", "E0", "suppress_component", 0, 0, False, 0, 1.0)
        iv_exp = g4_harness.Intervention("E0_X0", "E0", "swap_signal", 0, 0, False, 1, 1.0)
        eval_items = {
            f"E0_E{i}": (g4_harness.Intervention(f"E0_E{i}", "E0", "change_question", i % 4, i % 3, False, 1, 1.0), 0.15 if i % 2 == 0 else 0.0)
            for i in range(24)
        }
        rec_env = g4_harness.RecordedInterventionEnvironment("E0", [(iv_init, 0.0)], {"E0_X0": (iv_exp, 0.2)}, eval_items)
        logs, _, stats = g4_harness.run_exploration_condition(rec_env, "ai_c", seed=1, budget=1)
        self.assertEqual(stats["observations_used"], 1)
        template_keys = tuple(json.loads((ROOT / "protocol/research_agent.jsonl").read_text(encoding="utf-8").splitlines()[0]).keys())
        self.assertEqual(tuple(logs[0].keys()), template_keys)

        with self.assertRaises(ValueError):
            g4_harness.RecordedInterventionEnvironment(
                "E0", [(eval_items["E0_E0"][0], 0.0)], {"E0_X0": (iv_exp, 0.2)}, eval_items
            )
        with self.assertRaises(ValueError):
            g4_harness.RecordedInterventionEnvironment(
                "E0", [(iv_exp, 0.0)], {"E0_X0": (iv_exp, 0.2)}, eval_items
            )
        with self.assertRaises(ValueError):
            g4_harness.RecordedInterventionEnvironment(
                "E0", [(iv_init, 0.0)], {"E0_E0": (eval_items["E0_E0"][0], 0.2)}, eval_items
            )


class Wave3ExploratoryTests(unittest.TestCase):
    def test_exploratory_isolation_and_prereg_hashes(self):
        audit_path = ROOT / "results/exploratory_g2_g5/data_audit.json"
        if not audit_path.is_file():
            self.skipTest("Wave 3 exploratory data not present")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertFalse(audit["protected_splits_accessed"])
        self.assertEqual(audit["exp_eval_worlds"], 128)
        self.assertEqual(audit["exp_eval_questions"], 768)
        for key in ("world_id_disjointness", "question_id_disjointness", "bridge_id_disjointness", "labeled_signature_disjointness"):
            self.assertTrue(all(v == 0 for v in audit[key]["overlaps"].values()), key)

        md_sha = hashlib.sha256((ROOT / "records/preregistration_G2_G5.md").read_bytes()).hexdigest()
        cfg_sha = hashlib.sha256((ROOT / "results/exploratory_g2_g5/prereg_config.json").read_bytes()).hexdigest()
        for rel in (
            "results/exploratory_g2_g5/raw_exploratory_summary.json",
            "results/G2/exploratory/g2_summary.json",
            "results/G3/exploratory/g3_summary.json",
            "results/G4/exploratory/g4_real_summary.json",
            "results/G5/exploratory/g5_summary.json",
        ):
            p = ROOT / rel
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(d["official_gate_status"], "未評価", rel)
            self.assertFalse(d["gate_verdict_allowed"], rel)
            self.assertTrue(d["exploratory_pipeline_verification"], rel)
            self.assertEqual(d["prereg_md_sha256"], md_sha, rel)
            self.assertEqual(d["prereg_config_sha256"], cfg_sha, rel)

    def test_g3_g4_g5_safeguards(self):
        g3_p = ROOT / "results/G3/exploratory/g3_summary.json"
        if g3_p.is_file():
            g3 = json.loads(g3_p.read_text(encoding="utf-8"))
            self.assertEqual(g3["immutability"]["embed_existing_max_abs_diff"], 0.0)
            self.assertEqual(g3["immutability"]["lm_head_existing_max_abs_diff"], 0.0)
            self.assertFalse(g3["tie_word_embeddings_loaded"])
            self.assertLessEqual(g3["existing_general_tasks_256"]["acc_drop"], 0.02)
            self.assertEqual(g3["save_reload_exactness"]["embed_weight_max_abs_diff"], 0.0)
            self.assertEqual(g3["save_reload_exactness"]["lm_head_weight_max_abs_diff"], 0.0)
            self.assertEqual(g3["save_reload_exactness"]["sample32_single_forward_max_logit_diff"], 0.0)
            self.assertTrue(g3["save_reload_exactness"]["temp_weights_deleted"])

        g4_p = ROOT / "results/G4/exploratory/g4_real_summary.json"
        if g4_p.is_file():
            g4 = json.loads(g4_p.read_text(encoding="utf-8"))
            lock = json.loads((ROOT / "results/G4/exploratory/prediction_lock.json").read_text(encoding="utf-8"))
            self.assertEqual(lock["official_gate_status"], "未評価")
            self.assertFalse(lock["gate_verdict_allowed"])
            self.assertTrue(lock["exploratory_pipeline_verification"])
            raw_pred = (ROOT / "results/G4/exploratory/predictions_locked.jsonl").read_text(encoding="utf-8")
            self.assertEqual(hashlib.sha256(raw_pred.encode("utf-8")).hexdigest(), lock["sha256"])
            self.assertEqual(g4["total_exploration_records"], 1920)
            self.assertEqual(g4["total_locked_predictions"], 2304)
            tkeys = tuple(json.loads((ROOT / "protocol/research_agent.jsonl").read_text(encoding="utf-8").splitlines()[0]).keys())
            trace_rows = [json.loads(l) for l in (ROOT / "results/G4/exploratory/research_agent.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(trace_rows), 1920)
            self.assertEqual(tuple(trace_rows[0].keys()), tkeys)

            gt_v1_p = ROOT / "results/G4/exploratory/ground_truth_eval_v1.jsonl"
            gt_v1_by_env: dict[str, dict[str, dict]] = {}
            if gt_v1_p.is_file():
                for line in gt_v1_p.read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    gt_v1_by_env.setdefault(r["environment_id"], {})[r["intervention_id"]] = r
                repro = g4_harness.score_locked_predictions(
                    ROOT / "results/G4/exploratory/predictions_locked.jsonl",
                    ROOT / "results/G4/exploratory/prediction_lock.json",
                    gt_v1_by_env,
                    draws=10_000,
                    seed=20261227,
                    expected_spec_version="g4_v1",
                )
                self.assertEqual(repro["class_distribution"], g4["scoring"]["class_distribution"])
                self.assertAlmostEqual(repro["metrics_by_condition"]["ai_c"]["accuracy"], 0.381510, places=6)
                for cond in ("ai_c", "fixed", "random"):
                    self.assertEqual(
                        repro["metrics_by_condition"][cond]["accuracy"],
                        g4["scoring"]["metrics_by_condition"][cond]["accuracy"],
                    )

        v2_dir = ROOT / "results/G4/exploratory/v2_clean_question_change"
        gt_v2_by_env: dict[str, dict[str, dict]] = {}
        if (v2_dir / "g4_real_v2_summary.json").is_file():
            v2 = json.loads((v2_dir / "g4_real_v2_summary.json").read_text(encoding="utf-8"))
            v2_lock = json.loads((v2_dir / "prediction_lock.json").read_text(encoding="utf-8"))
            for obj in (v2, v2_lock, v2["lock_manifest"]):
                self.assertEqual(obj["official_gate_status"], "未評価")
                self.assertFalse(obj["gate_verdict_allowed"])
                self.assertTrue(obj["exploratory_pipeline_verification"])
            raw_v2 = (v2_dir / "predictions_locked.jsonl").read_text(encoding="utf-8")
            self.assertEqual(hashlib.sha256(raw_v2.encode("utf-8")).hexdigest(), v2_lock["sha256"])
            self.assertEqual(v2["self_q0_comparisons_count"], 0)
            for line in (v2_dir / "ground_truth_eval.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                gt_v2_by_env.setdefault(r["environment_id"], {})[r["intervention_id"]] = r
            repro_v2 = g4_harness.score_locked_predictions(
                v2_dir / "predictions_locked.jsonl",
                v2_dir / "prediction_lock.json",
                gt_v2_by_env,
                draws=10_000,
                seed=20261227,
                expected_spec_version="g4_v2",
            )
            self.assertAlmostEqual(repro_v2["metrics_by_condition"]["ai_c"]["accuracy"], 0.404948, places=6)
            for cond in ("ai_c", "fixed", "random"):
                self.assertEqual(
                    repro_v2["metrics_by_condition"][cond]["accuracy"],
                    v2["scoring"]["metrics_by_condition"][cond]["accuracy"],
                )
            # Cross-version scoring (v2 predictions vs v1 ground truth, and vice versa) must be rejected.
            if gt_v1_by_env:
                with self.assertRaises(ValueError):
                    g4_harness.score_locked_predictions(
                        v2_dir / "predictions_locked.jsonl",
                        v2_dir / "prediction_lock.json",
                        gt_v1_by_env,
                    )
                with self.assertRaises(ValueError):
                    g4_harness.score_locked_predictions(
                        ROOT / "results/G4/exploratory/predictions_locked.jsonl",
                        ROOT / "results/G4/exploratory/prediction_lock.json",
                        gt_v2_by_env,
                    )
                # Missing one_intervention must be rejected.
                stripped_gt = {
                    eid: {iid: {k: v for k, v in rec.items() if k != "one_intervention"} for iid, rec in m.items()}
                    for eid, m in gt_v2_by_env.items()
                }
                with self.assertRaises(ValueError):
                    g4_harness.score_locked_predictions(
                        v2_dir / "predictions_locked.jsonl",
                        v2_dir / "prediction_lock.json",
                        stripped_gt,
                    )

        # G4 v3 checks: 23-dim features, 0->2 vs 1->2 distinction, token-level position insertion, overwrite refusal.
        q_b0 = {"area_idx": 0, "q_idx": 0}
        q_b1 = {"area_idx": 0, "q_idx": 1}
        q_a2 = {"area_idx": 1, "q_idx": 0}
        z_ctx = [0.2, -0.3, 0.5]
        f_0_to_2 = g4_harness.build_g4_v3_feature("change_question", 1, 0, z_ctx, q_b0, q_a2)
        f_1_to_2 = g4_harness.build_g4_v3_feature("change_question", 1, 0, z_ctx, q_b1, q_a2)
        self.assertEqual(f_0_to_2.shape, (23,))
        self.assertEqual(f_1_to_2.shape, (23,))
        self.assertFalse((f_0_to_2 == f_1_to_2).all())

        # Token-level position insertion preserves base_token_ids identically across pos_mode 0/1/2.
        sample_pieces = ["\n", "区", "画", ":", "北", "\n", "質", "問", ":", "橋", "\n", "0", ":", "いいえ", "\n", "1", ":", "はい", "\n", "答え", ":"]
        sample_ids = list(range(100, 100 + len(sample_pieces)))
        splits = [g4_harness.split_token_ids_for_position(sample_ids, sample_pieces, pm) for pm in (0, 1, 2)]
        self.assertEqual([len(pre) for pre, _ in splits], [0, 6, 11])
        for pre, post in splits:
            self.assertEqual(pre + post, sample_ids)

        v3_dir = ROOT / "results/G4/exploratory/v3_clean_features_and_position"
        if (v3_dir / "g4_real_v3_summary.json").is_file():
            v3 = json.loads((v3_dir / "g4_real_v3_summary.json").read_text(encoding="utf-8"))
            v3_lock = json.loads((v3_dir / "prediction_lock.json").read_text(encoding="utf-8"))
            for obj in (v3, v3_lock, v3["lock_manifest"]):
                self.assertEqual(obj["official_gate_status"], "未評価")
                self.assertFalse(obj["gate_verdict_allowed"])
                self.assertTrue(obj["exploratory_pipeline_verification"])
                self.assertEqual(obj["intervention_spec_version"], "g4_v3")
            self.assertEqual(v3["feature_dim"], 23)
            self.assertEqual(v3["position_insertion_mode"], "same_base_token_ids_no_added_text")
            dist = v3["env11_iv041_vs_iv045_distinction"]
            self.assertGreater(dist["feature_l2_diff"], 0.0)
            for cond in ("ai_c", "fixed", "random"):
                p41 = dist["predicted_probs_by_condition"][cond]["ENV11_IV041"]
                p45 = dist["predicted_probs_by_condition"][cond]["ENV11_IV045"]
                self.assertNotEqual(p41, p45, cond)
            gt_v3_by_env: dict[str, dict[str, dict]] = {}
            for line in (v3_dir / "ground_truth_eval.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                gt_v3_by_env.setdefault(r["environment_id"], {})[r["intervention_id"]] = r
            repro_v3 = g4_harness.score_locked_predictions(
                v3_dir / "predictions_locked.jsonl",
                v3_dir / "prediction_lock.json",
                gt_v3_by_env,
                draws=10_000,
                seed=20261227,
                expected_spec_version="g4_v3",
            )
            for cond in ("ai_c", "fixed", "random"):
                self.assertEqual(
                    repro_v3["metrics_by_condition"][cond]["accuracy"],
                    v3["scoring"]["metrics_by_condition"][cond]["accuracy"],
                )
            # v3 lock vs v2 ground truth AND v2 lock vs v3 ground truth must both be rejected.
            if gt_v2_by_env:
                with self.assertRaises(ValueError):
                    g4_harness.score_locked_predictions(
                        v3_dir / "predictions_locked.jsonl",
                        v3_dir / "prediction_lock.json",
                        gt_v2_by_env,
                    )
                with self.assertRaises(ValueError):
                    g4_harness.score_locked_predictions(
                        v2_dir / "predictions_locked.jsonl",
                        v2_dir / "prediction_lock.json",
                        gt_v3_by_env,
                    )
            # Overwriting an existing locked v3 dir must raise FileExistsError.
            with self.assertRaises(FileExistsError):
                fix_wave3_g4_g5.run_g4_v3_clean(v3_dir)

        # Verify freeze_predictions extra_manifest support on synthetic payload.
        with tempfile.TemporaryDirectory() as tmp:
            t_pred = Path(tmp) / "p.jsonl"
            t_lock = Path(tmp) / "l.json"
            sample_row = {k: None for k in g4_harness.RESEARCH_AGENT_KEYS}
            sample_row.update({"environment_id": "E0", "condition": "ai_c", "one_intervention": {"intervention_id": "I0"}})
            mf = g4_harness.freeze_predictions(
                [sample_row],
                t_pred,
                t_lock,
                extra_manifest={"official_gate_status": "未評価", "gate_verdict_allowed": False, "exploratory_pipeline_verification": True},
            )
            disk_mf = json.loads(t_lock.read_text(encoding="utf-8"))
            self.assertEqual(disk_mf["official_gate_status"], "未評価")
            self.assertFalse(disk_mf["gate_verdict_allowed"])
            self.assertTrue(disk_mf["exploratory_pipeline_verification"])
            self.assertEqual(mf["sha256"], disk_mf["sha256"])

        g5_p = ROOT / "results/G5/exploratory/g5_summary.json"
        if g5_p.is_file():
            g5 = json.loads(g5_p.read_text(encoding="utf-8"))
            for key in ("M_fewshot_2", "M_fewshot_8"):
                self.assertEqual(g5["M_group_QWEN15B_to_QWEN05B"][key]["embed_existing_max_abs_diff"], 0.0)
                self.assertEqual(g5["M_group_QWEN15B_to_QWEN05B"][key]["lm_head_max_abs_diff"], 0.0)
            self.assertTrue(g5["embedding_restore_fix_audit"]["restored_with_row_by_row_torch_equal"])
            for cond in ("TOKEN", "NONE", "FULL"):
                d2 = g5["D_group_zero_retraining"]["D_two_hop_128"][cond]
                for k in ("agree_const_0", "agree_const_1", "agree_with_none"):
                    self.assertIn(k, d2)
            for cond in ("TOKEN", "RAW_exploratory", "NONE", "FULL"):
                qc = g5["Q_group_composite_512_zero_retraining"][cond]
                c0_key = "agree_with_const_0" if cond == "TOKEN" else "agree_const_0"
                c1_key = "agree_with_const_1" if cond == "TOKEN" else "agree_const_1"
                for k in (c0_key, c1_key, "agree_with_none"):
                    self.assertIn(k, qc)
            g5_trials = [json.loads(l) for l in (ROOT / "results/G5/exploratory/g5_trials.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(g5_trials), 2048)
            for cond_name, expected_acc in (
                ("M_fewshot_8", g5["M_group_QWEN15B_to_QWEN05B"]["M_fewshot_8"]["accuracy"]),
                ("D_lex_TOKEN", g5["D_group_zero_retraining"]["D_lexical_768"]["TOKEN"]["accuracy"]),
                ("Q_TOKEN", g5["Q_group_composite_512_zero_retraining"]["TOKEN"]["overall_acc"]),
            ):
                sub = [r for r in g5_trials if r["condition"] == cond_name]
                acc = round(sum(1 for r in sub if r["predicted_button"] == r["correct_button_after_scoring"]) / len(sub), 6)
                self.assertEqual(acc, expected_acc, cond_name)

        # Row-by-row copy regression check for torch embedding restoration (skipped if torch unavailable).
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None:
            from experiments.extensions.fix_wave3_g4_g5 import restore_sig_rows_verified
            emb_w = torch.zeros((16, 4), dtype=torch.float32)
            sig_ids = [10, 12, 14]
            saved = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]])
            delta = restore_sig_rows_verified(emb_w, sig_ids, saved)
            self.assertGreater(delta, 0.0)
            for i, tid in enumerate(sig_ids):
                self.assertTrue(torch.equal(emb_w[tid], saved[i]))

    def test_tracker_state_and_csv_validate_via_node(self):
        state_p = ROOT / "results/Signal_Tracker_state.json"
        csv_p = ROOT / "results/Signal_Tracker_export.csv"
        if not state_p.is_file() or not csv_p.is_file():
            self.skipTest("Tracker state/csv not present")
        script = (
            "const fs=require('node:fs'),vm=require('node:vm'),a=require('node:assert/strict');"
            "const html=fs.readFileSync('Signal_Tracker.html','utf8');"
            "const st=JSON.parse(fs.readFileSync('results/Signal_Tracker_state.json','utf8'));"
            "const tm=new Map();for(const m of html.matchAll(/id=\"([^\"]+)\">([^<]*)</g))"
            "tm.set(m[1],m[2].replaceAll('&amp;','&').replaceAll('&lt;','<').replaceAll('&gt;','>').replaceAll('&quot;','\"').replaceAll('&#x27;',\"'\"));"
            "const ns=new Map();for(const m of html.matchAll(/<[^>]*?\\sid=\"([^\"]+)\"[^>]*>/g))"
            "ns.set(m[1],{id:m[1],textContent:tm.get(m[1])??m[1],dataset:{},classList:{toggle(){}},addEventListener(){},setAttribute(){}});"
            "const ctx=vm.createContext({document:{getElementById:id=>ns.get(id),querySelectorAll:()=>[],documentElement:{classList:{add(){}}}},localStorage:{getItem:()=>null,setItem(){}},confirm:()=>true});"
            "vm.runInContext(html.match(/<script>([\\s\\S]+?)<\\/script>/)[1],ctx);ctx.st=st;"
            "const v=vm.runInContext('validate(st)',ctx);const csv=vm.runInContext('makeCSV(validate(st))',ctx);"
            "a.equal(v.tasks.length,80);a.equal(v.gates.length,11);"
            "const gm=Object.fromEntries(v.gates.map(g=>[g.id,g.status]));"
            "a.equal(gm.G0,'達成');a.equal(gm.G1,'未達');"
            "for(const k of ['H5','L5','H6','L6'])a.equal(gm[k],'保留');"
            "for(const k of ['G2','G3','G4','G5','G6'])a.equal(gm[k],'未評価');"
            "a.equal(csv.trim().split('\\r\\n').length,81);"
            "a.equal(fs.readFileSync('results/Signal_Tracker_export.csv','utf8'),csv);"
        )
        proc = subprocess.run(["node", "-e", script], cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_tracker_strict_verify_empty_dir_and_run_id_mismatch(self):
        # Empty directory: strict=True raises; strict=False marks all tasks unverified and gates 未評価 with empty who.
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp)
            with self.assertRaises((FileNotFoundError, ValueError)):
                build_tracker_state.build_state(empty, strict_campaign_verify=True)
            unverified = build_tracker_state.build_state(empty, strict_campaign_verify=False)
            self.assertTrue(all(not t["done"] for t in unverified["tasks"]))
            self.assertTrue(all(g["status"] == "未評価" and g["who"] == "" for g in unverified["gates"]))

        # run_id mismatch on H6 summary must fail strict=True and downgrade H6 in strict=False.
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            (troot / "Signal_Tracker.html").write_text((ROOT / "Signal_Tracker.html").read_text(encoding="utf-8"), encoding="utf-8")
            (troot / "protocol").mkdir()
            (troot / "protocol" / "roadmap.json").write_text((ROOT / "protocol" / "roadmap.json").read_text(encoding="utf-8"), encoding="utf-8")
            (troot / "results" / "H6" / "data").mkdir(parents=True)
            (troot / "records").mkdir()
            (troot / "results" / "H6" / "data" / "manifest.json").write_text("{}", encoding="utf-8")
            (troot / "results" / "H6" / "paired_analysis_H6.json").write_text("{}", encoding="utf-8")
            (troot / "results" / "H6" / "h6_summary.json").write_text(json.dumps({"run_id": "WRONG_RUN_ID"}), encoding="utf-8")
            (troot / "records" / "gate_H6.md").write_text("# H6\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_tracker_state.build_state(troot, strict_campaign_verify=True)
            partial = build_tracker_state.build_state(troot, strict_campaign_verify=False)
            h6_gate = [g for g in partial["gates"] if g["id"] == "H6"][0]
            self.assertEqual(h6_gate["status"], "未評価")
            self.assertEqual(h6_gate["who"], "")
            h6_tasks = [t for t in partial["tasks"] if 29 <= int(t["id"][1:]) <= 36]
            self.assertTrue(all(not t["done"] for t in h6_tasks))

    def test_tracker_rejects_zero_byte_logs_and_missing_revised_dirs(self):
        # Verify real-campaign behavior when git-ignored logs are 0-byte and 4 revised dirs are absent.
        req_check = ROOT / "results/H6_aligned/h6_summary.json"
        if not req_check.is_file():
            self.skipTest("Revised campaign outputs not present in this checkout")
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            for rel in (
                "Signal_Tracker.html",
                "protocol/roadmap.json",
                "records",
                "results/G0",
                "results/G1",
                "results/G1_v2/data_audit.json",
                "results/H5",
                "results/L5",
                "results/H6",
                "results/L6",
                "results/G2/exploratory",
                "results/G3/exploratory",
                "results/G4/exploratory",
                "results/G5/exploratory",
                "results/G6",
            ):
                src = ROOT / rel
                dst = troot / rel
                if src.is_dir():
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.pt", "*.safetensors", "cache", "eval_v2", "eval_pairs", "eval_h6*", "eval_l6*", "v3_contradiction_first", "v2_rescored"))
                elif src.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            # Zero out the 4 git-ignored logs and ensure the 4 revised dirs are absent.
            for log_rel in (
                "results/L5/messages.jsonl",
                "results/L5/trials.jsonl",
                "results/H6/data/manifest.json",
                "results/L6/messages.jsonl",
            ):
                lp = troot / log_rel
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_bytes(b"")
            for rev_dir in (
                "results/L5/v3_contradiction_first",
                "results/H6_aligned",
                "results/L6/v2_rescored",
                "results/L6_aligned",
            ):
                shutil.rmtree(troot / rev_dir, ignore_errors=True)

            with self.assertRaises(ValueError):
                build_tracker_state.build_state(troot, strict_campaign_verify=True)
            partial = build_tracker_state.build_state(troot, strict_campaign_verify=False)
            serialized = json.dumps(partial, ensure_ascii=False)
            self.assertNotIn("0.485677", serialized)
            gmap = {g["id"]: g for g in partial["gates"]}
            for gid in ("L5", "H6", "L6"):
                self.assertEqual(gmap[gid]["status"], "未評価", gid)
                self.assertEqual(gmap[gid]["who"], "", gid)
            for t in partial["tasks"]:
                num = int(t["id"][1:])
                if 21 <= num <= 44:
                    self.assertFalse(t["done"], t["id"])


class ArtifactFormatTests(unittest.TestCase):
    def test_owned_markdown_and_jsonl_conventions(self):
        for p in (ROOT / "records").rglob("*.md"):
            txt = p.read_text(encoding="utf-8")
            self.assertNotRegex(txt, FORBIDDEN_MD_RE, str(p))
            for url in re.findall(r"\]\(([^)]+)\)", txt):
                if "://" not in url:
                    self.assertNotIn("#", url, f"Anchor forbidden in {p}: {url}")
                    self.assertTrue((p.parent / url).is_file(), f"Missing link target in {p}: {url}")
        for folder in (
            ROOT / "results/G2",
            ROOT / "results/G3",
            ROOT / "results/G4",
            ROOT / "results/G5",
            ROOT / "results/G6",
            ROOT / "results/exploratory_g2_g5",
        ):
            if folder.is_dir():
                for jf in folder.rglob("*.jsonl"):
                    lines = jf.read_text(encoding="utf-8").splitlines()
                    self.assertTrue(len(lines) > 0, f"Empty jsonl: {jf}")
                    for line in lines:
                        self.assertIsInstance(json.loads(line), dict)


if __name__ == "__main__":
    unittest.main()

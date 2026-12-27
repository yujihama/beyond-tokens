"""Unit tests for extension experiments (Wave 1-3: G2-G6, exploratory artifacts, tracker)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from experiments.extensions import g4_harness, g6_materials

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
            if gt_v1_p.is_file():
                gt_by_env: dict[str, dict[str, dict]] = {}
                for line in gt_v1_p.read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    gt_by_env.setdefault(r["environment_id"], {})[r["intervention_id"]] = r
                repro = g4_harness.score_locked_predictions(
                    ROOT / "results/G4/exploratory/predictions_locked.jsonl",
                    ROOT / "results/G4/exploratory/prediction_lock.json",
                    gt_by_env,
                    draws=10_000,
                    seed=20261227,
                )
                self.assertEqual(repro["class_distribution"], g4["scoring"]["class_distribution"])
                for cond in ("ai_c", "fixed", "random"):
                    self.assertEqual(
                        repro["metrics_by_condition"][cond]["accuracy"],
                        g4["scoring"]["metrics_by_condition"][cond]["accuracy"],
                    )

        v2_dir = ROOT / "results/G4/exploratory/v2_clean_question_change"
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
            gt_v2_by_env: dict[str, dict[str, dict]] = {}
            for line in (v2_dir / "ground_truth_eval.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                gt_v2_by_env.setdefault(r["environment_id"], {})[r["intervention_id"]] = r
            repro_v2 = g4_harness.score_locked_predictions(
                v2_dir / "predictions_locked.jsonl",
                v2_dir / "prediction_lock.json",
                gt_v2_by_env,
                draws=10_000,
                seed=20261227,
            )
            for cond in ("ai_c", "fixed", "random"):
                self.assertEqual(
                    repro_v2["metrics_by_condition"][cond]["accuracy"],
                    v2["scoring"]["metrics_by_condition"][cond]["accuracy"],
                )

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

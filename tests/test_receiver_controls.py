"""Check counterfactuals, scoring and the development boundary without a GPU."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.model_screening import cases, controls as ctl


def simulated(c):
    pred = c.correct
    if c.arm.startswith("h5_none"):
        pred = 1  # Always the same symbol.
    elif c.arm.startswith("h5_full"):
        pred = int("_01_" in c.arm)  # Always the second line.
    elif c.arm.startswith(("h6_11_", "h6_none", "h6_full")):
        pred = c.yes_button
    elif "_other_" in c.arm and c.other_changes_truth:
        pred = 1 - pred
    return dict(model="fake", arm=c.arm, study=c.study, parent=c.parent, question=c.question,
                true_is_yes=c.true_is_yes, yes_button=c.yes_button, correct_button=c.correct,
                tokens=128, predicted=pred, logits=[1 - pred, pred])


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms, cls.strata = ctl.build_controls()
        cls.rows = [simulated(c) for arm in cls.arms.values() for c in arm]

    def test_check_is_development_only(self):
        with patch.object(cases.d5, "generate_dataset", wraps=cases.d5.generate_dataset) as h5, \
                patch.object(cases.d6, "generate_all_splits", wraps=cases.d6.generate_all_splits) as h6, \
                patch.object(ctl, "run") as gpu, redirect_stdout(io.StringIO()) as out:
            ctl.main(["--check"])
        self.assertEqual(h5.call_args.kwargs["config"]["eval_pairs"], 0)
        self.assertEqual(h6.call_args.kwargs["split_sizes"], {"dev": 128})
        gpu.assert_not_called()
        desc = json.loads(out.getvalue())
        self.assertFalse(desc["gate_verdict_allowed"])
        self.assertEqual(desc["batch_size"], 1)
        self.assertEqual(desc["prompts_per_model"], 9216)
        self.assertEqual(len(set(desc["arm_sha256"].values())), 36)
        self.assertEqual(desc["arm_sha256"], {k: cases.case_digest(v) for k, v in self.arms.items()})
        for study in ctl.SEEDS:
            self.assertNotEqual(ctl.SEEDS[study], cases.SEEDS[study])

    def test_bridge_options_and_number_format(self):
        for kind in cases.CONDITIONS:
            stem = "h5_" + kind
            source = [c for c in cases._bridge_cases(ctl.SEEDS["H5"]) if c.condition == kind]
            for i, c in enumerate(source):
                a = self.arms[stem + "_01_original"][i]
                b = self.arms[stem + "_10_original"][i]
                d = self.arms[stem + "_10_swapped"][i]
                self.assertEqual((a.prompt, a.correct), (c.prompt, c.correct))
                lines = a.prompt.splitlines()
                lines[-3], lines[-2] = lines[-2], lines[-3]
                self.assertEqual(b.prompt.splitlines(), lines)
                self.assertEqual((b.correct, d.correct), (a.correct, 1 - a.correct))
                self.assertEqual(a.true_is_yes, d.true_is_yes)
                self.assertEqual(d.prompt.splitlines()[-3][3:], a.prompt.splitlines()[-3][3:])
                if kind == "explicit":
                    numeric = self.arms["h5_arabic_01_original"][i].prompt
                    self.assertEqual(len(re.findall("「[012]本」", numeric)), 3)
                    self.assertEqual(numeric.split("質問:")[1], a.prompt.split("質問:")[1])

    def test_part_controls_preserve_questions_and_answer_key(self):
        seen = {}
        for i, a in enumerate(self.arms["h6_11_true_original"]):
            table, first, last, question = a.prompt.split("\n\n")
            self.assertTrue(table.startswith("対応表"))
            self.assertTrue(first.startswith("初回の説明"))
            for ctx in ctl.CONTEXTS:
                for fact in ("true", "other"):
                    c = self.arms[f"h6_{ctx}_{fact}_original"][i]
                    prompt = c.prompt.split("\n\n")
                    self.assertEqual(prompt[:-2], [s for s, bit in zip((table, first), ctx) if bit == "1"])
                    self.assertEqual((prompt[-1], c.correct), (question, a.correct))
                    self.assertEqual(prompt[-2] == last, fact == "true")
                    if fact == "other":
                        other = int(re.search(r"部品は(\d+)", prompt[-2]).group(1))
                        self.assertEqual(seen.setdefault(a.parent, other), other)
                        subset = {int(n) for n in re.findall(r"\d+", question.split("}")[0])}
                        self.assertEqual(c.other_changes_truth, (other in subset) != a.true_is_yes)
        self.assertEqual(len(seen), 128)

    def test_separate_symbol_line_and_information_effects(self):
        report = ctl.summarize(self.rows[::-1], self.arms, self.strata)
        self.assertEqual(report["h5_sensitivity"]["none"], {
            "symbol_only_flip_rate": 1,
            "line_only_flip_rate": 0,
            "symbol_only_paired_accuracy": 0.5,
            "line_only_paired_accuracy": 0.5,
            "four_way_margin_accuracy": 0.5,
        })
        self.assertEqual(report["h5_sensitivity"]["full"], {
            "symbol_only_flip_rate": 0,
            "line_only_flip_rate": 1,
            "symbol_only_paired_accuracy": 0.5,
            "line_only_paired_accuracy": 0.5,
            "four_way_margin_accuracy": 0.5,
        })
        self.assertEqual(report["h5_sensitivity"]["explicit"]["four_way_margin_accuracy"], 1.0)
        self.assertEqual(report["h5_sensitivity"]["arabic"]["four_way_margin_accuracy"], 1.0)
        h5_diff = report["h5_contrasts"]["differences"]
        self.assertEqual(h5_diff["explicit_minus_none"]["mean"], 0.5)
        for key in ("full_10_minus_none_10", "explicit_10_minus_none_10",
                    "arabic_10_minus_none_10", "arabic_minus_kanji_10"):
            self.assertIn(key, h5_diff)
        self.assertEqual(h5_diff["explicit_10_minus_none_10"]["mean"], 0.5)
        self.assertEqual(h5_diff["arabic_minus_kanji_10"]["mean"], 0.0)
        diff = report["h6_contrasts"]["differences"]
        self.assertEqual(diff["table_added_first_1"]["mean"], -0.5)
        self.assertEqual(diff["first_added_table_0"]["mean"], 0)
        self.assertEqual(diff["true_minus_other_11"]["mean"], 0)
        groups = report["h6_subgroups"]
        self.assertEqual(groups["membership_changed"]["true_minus_other"]["00"], 1)
        self.assertEqual(groups["membership_changed"]["true_minus_other_ci"]["ci_method"],
                         "unstratified_paired_bootstrap_singleton_fallback")
        self.assertEqual(groups["membership_changed"]["true_minus_other_ci"]["singleton_strata"], ["s10"])
        self.assertEqual(groups["membership_changed"]["true_minus_other_ci"]["differences"]["00"],
                         {"mean": 1.0, "lower95": 1.0, "upper95": 1.0})
        self.assertEqual(groups["membership_changed"]["true_higher_rate"]["00"], 1.0)
        self.assertEqual(groups["membership_changed"]["other_higher_rate"]["00"], 0.0)
        self.assertEqual(groups["membership_changed"]["unchanged_rate"]["00"], 0.0)
        self.assertEqual(groups["membership_unchanged"]["true_minus_other"]["00"], 0)
        self.assertEqual(groups["membership_unchanged"]["true_minus_other_ci"]["ci_method"],
                         "stratified_paired_bootstrap")
        self.assertEqual(groups["membership_unchanged"]["true_minus_other_ci"]["singleton_strata"], [])
        self.assertEqual(groups["membership_unchanged"]["true_minus_other_ci"]["differences"]["00"],
                         {"mean": 0.0, "lower95": 0.0, "upper95": 0.0})
        self.assertEqual(groups["membership_unchanged"]["unchanged_rate"]["00"], 1.0)
        self.assertEqual(groups["membership_changed"]["decision_change_rate"]["00"], 1)
        self.assertEqual(groups["membership_unchanged"]["decision_change_rate"]["00"], 0)
        self.assertEqual(groups["membership_changed"]["parents"], 63)
        self.assertEqual(groups["membership_unchanged"]["parents"], 65)

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors")),
                         "Requires local inference dependencies")
    def test_cli_publication_with_simulated_inference(self):
        def diagnose(model, root, calibration, arms, batch_size):
            self.assertEqual((calibration, batch_size), ({}, 1))
            return {}, [dict(r, model=model) for r in self.rows]

        with tempfile.TemporaryDirectory() as temp, patch.object(ctl, "gpu_lock"), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.is_bf16_supported", return_value=True), \
                patch("torch.cuda.get_device_name", return_value="mock"), \
                patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=16 * 2**30)), \
                patch("torch.cuda.empty_cache"), patch.object(ctl.diag, "_diagnose_single_model", diagnose):
            out = Path(temp) / "report.json"
            args = ["--baseline", "a", "--qwen4b", "b", "--out", str(out)]
            with redirect_stdout(io.StringIO()):
                ctl.main(args)
            info = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(set(info["models"]), {"baseline", "4b"})
            self.assertFalse(info["gate_verdict_allowed"])
            raw_json = out.read_bytes()
            raw_rows = (out.parent / info["rows_jsonl"]).read_bytes()
            self.assertNotIn(b"\r", raw_json)
            self.assertNotIn(b"\r", raw_rows)
            rows = raw_rows.decode("utf-8")
            self.assertEqual(len(rows.splitlines()), 18432)
            with redirect_stdout(io.StringIO()) as verify_out:
                ctl.main(["--verify", str(out)])
            verified = json.loads(verify_out.getvalue())
            self.assertTrue(verified["verified"])
            self.assertFalse(verified["has_crlf"])
            self.assertEqual(verified["rows"], 18432)
            # Verify accepts CRLF-converted copy while hashing LF-normalized bytes
            crlf_dir = Path(temp) / "crlf"
            crlf_dir.mkdir()
            (crlf_dir / out.name).write_bytes(raw_json.replace(b"\n", b"\r\n"))
            (crlf_dir / info["rows_jsonl"]).write_bytes(raw_rows.replace(b"\n", b"\r\n"))
            crlf_verified = ctl.verify_saved_controls(crlf_dir / out.name)
            self.assertTrue(crlf_verified["has_crlf"])
            self.assertEqual(crlf_verified["rows_sha256"], verified["rows_sha256"])
            # Tampered rows fail verification
            (crlf_dir / info["rows_jsonl"]).write_bytes(raw_rows.replace(b"128", b"129", 1))
            with self.assertRaisesRegex(ValueError, "rows_sha256"):
                ctl.verify_saved_controls(crlf_dir / out.name)
            with self.assertRaises(FileExistsError):
                ctl.main(args)

    def test_guards_and_cli_mutual_exclusion(self):
        with tempfile.TemporaryDirectory() as temp:
            same = Path(temp) / "summary.json"
            with patch.object(ctl.diag, "_default_rows_out", return_value=same), \
                    patch.object(ctl, "gpu_lock") as lock:
                with self.assertRaisesRegex(ValueError, "must differ"):
                    ctl.run({"baseline": Path("a"), "4b": Path("b")}, same, self.arms, self.strata, {})
                lock.assert_not_called()
        for bad_args in (
            ["--check", "--verify", "x.json"],
            ["--verify", "x.json", "--baseline", "a"],
            ["--verify", "x.json", "--out", "o.json"],
        ):
            with self.assertRaises(SystemExit):
                ctl.main(bad_args)

    def test_reject_unmatched_rows_or_token_lengths(self):
        for rows in (self.rows[1:], self.rows + self.rows[:1],
                     [*self.rows[:-1], dict(self.rows[-1], tokens=129)]):
            with self.assertRaises(ValueError):
                ctl.summarize(rows, self.arms, self.strata)

    def test_replay_committed_controls_summary_lf(self):
        summary_path = (
            Path(__file__).resolve().parents[1]
            / "results" / "model_screening" / "receiver_controls_v1" / "summary.json"
        )
        if not summary_path.is_file():
            self.skipTest("receiver_controls_v1 summary not present")
        rows_path = summary_path.parent / "summary_rows.jsonl"
        self.assertNotIn(b"\r", summary_path.read_bytes())
        self.assertNotIn(b"\r", rows_path.read_bytes())
        verified = ctl.verify_saved_controls(summary_path)
        self.assertTrue(verified["verified"])
        self.assertFalse(verified["gate_verdict_allowed"])
        self.assertFalse(verified["has_crlf"])
        self.assertEqual(verified["rows"], 18432)
        self.assertEqual(verified["models"], ["baseline", "4b"])
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["batch_size"], 1)
        self.assertEqual(saved["seeds"], ctl.SEEDS)
        for model in ("baseline", "4b"):
            info = saved["models"][model]
            self.assertLessEqual(info["peak_reserved_bytes"], 0.85 * info["total_vram_bytes"])
            sub = info["controls"]["h6_subgroups"]
            self.assertEqual(sub["membership_changed"]["parents"], 63)
            self.assertEqual(sub["membership_unchanged"]["parents"], 65)
            self.assertEqual(sub["membership_changed"]["true_minus_other_ci"]["singleton_strata"], ["s10"])
            self.assertEqual(sub["membership_unchanged"]["true_minus_other_ci"]["singleton_strata"], [])
        self.assertEqual(saved["models"]["4b"]["controls"]["h5_sensitivity"]["arabic"]["four_way_margin_accuracy"], 1.0)
        self.assertEqual(saved["models"]["4b"]["controls"]["h6_contrasts"]["differences"]["true_minus_other_11"]["mean"], 0.0)
        self.assertEqual(saved["models"]["baseline"]["controls"]["h6_contrasts"]["differences"]["true_minus_other_11"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()

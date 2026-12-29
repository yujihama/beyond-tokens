"""Check fresh dev-only paired recheck prompts, eligibility rules, and verification without a GPU."""
from contextlib import redirect_stdout
import errno
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.model_screening import cases, controls as ctl, recheck
from tests.test_receiver_controls import MOCK_BUTTON_IDS, mock_model_report


def simulated_row(c, model: str, mode: str):
    if mode == "good":
        pred = c.correct if "_none_" not in c.arm else 0
    elif mode == "constant":
        pred = 0
    elif mode == "explicit_only":
        pred = c.correct if "_explicit_" in c.arm else 0
    elif mode == "swap_sensitive":
        # Always correct on original, wrong on swapped -> averaged margin cancels to tie (0.5).
        pred = c.correct if c.arm.endswith("_original") else 1 - c.correct
    else:
        raise ValueError(mode)
    valid_ids = MOCK_BUTTON_IDS[c.study]
    return dict(
        model=model,
        arm=c.arm,
        study=c.study,
        parent=c.parent,
        question=c.question,
        tokens=96,
        true_is_yes=c.true_is_yes,
        yes_button=c.yes_button,
        correct_button=c.correct,
        predicted=pred,
        logits=[1 - pred, pred],
        full_vocab_valid_mass=0.9,
        full_vocab_top1_id=valid_ids[pred],
        full_vocab_top1_is_valid=True,
        full_vocab_btn_logits=[1 - pred, pred],
        full_vocab_btn_pred=pred,
    )


class RecheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms, cls.strata = recheck.build_recheck()

    def test_check_is_development_only_and_seeds_distinct(self):
        with patch.object(cases.d5, "generate_dataset", wraps=cases.d5.generate_dataset) as h5, \
                patch.object(recheck.d6, "generate_all_splits", wraps=recheck.d6.generate_all_splits) as h6, \
                patch.object(recheck, "run") as gpu, redirect_stdout(io.StringIO()) as out:
            recheck.main(["--check"])
        self.assertEqual(h5.call_args.kwargs["config"]["eval_pairs"], 0)
        self.assertEqual(h6.call_args.kwargs["split_sizes"], {"dev": 128})
        gpu.assert_not_called()
        desc = json.loads(out.getvalue())
        self.assertFalse(desc["gate_verdict_allowed"])
        self.assertEqual(desc["batch_size"], 1)
        self.assertEqual(desc["prompts_per_model"], 3072)
        self.assertEqual(desc["total_rows_two_models"], 6144)
        self.assertEqual(len(desc["arm_sha256"]), 12)
        self.assertEqual(len(set(desc["arm_sha256"].values())), 12)
        self.assertEqual(desc["arm_sha256"], {k: cases.case_digest(v) for k, v in self.arms.items()})
        for study in ("H5", "H6"):
            self.assertNotEqual(recheck.SEEDS[study], cases.SEEDS[study])
            self.assertNotEqual(recheck.SEEDS[study], ctl.SEEDS[study])

    def test_prompt_swap_symmetry_and_alignment(self):
        for cond in cases.CONDITIONS:
            src5 = [c for c in cases._bridge_cases(recheck.SEEDS["H5"]) if c.condition == cond]
            orig5 = self.arms[f"h5_{cond}_original"]
            swap5 = self.arms[f"h5_{cond}_swapped"]
            for c, o, s in zip(src5, orig5, swap5):
                self.assertEqual((o.prompt, o.correct), (c.prompt, c.correct))
                self.assertEqual(s.correct, 1 - o.correct)
                self.assertEqual(s.yes_button, 1 - o.yes_button)
                self.assertEqual(s.true_is_yes, o.true_is_yes)
                o_lines = o.prompt.splitlines()
                s_lines = s.prompt.splitlines()
                self.assertEqual(o_lines[:-3], s_lines[:-3])
                self.assertEqual(o_lines[-3][3:], s_lines[-2][3:])
                self.assertEqual(o_lines[-2][3:], s_lines[-3][3:])
            orig6 = self.arms[f"h6_{cond}_original"]
            swap6 = self.arms[f"h6_{cond}_swapped"]
            for o, s in zip(orig6, swap6):
                self.assertEqual((o.parent, o.question, o.true_is_yes), (s.parent, s.question, s.true_is_yes))
                self.assertEqual(s.correct, 1 - o.correct)
                self.assertEqual(s.yes_button, 1 - o.yes_button)
                self.assertEqual(o.prompt.split("\n\n")[:-1], s.prompt.split("\n\n")[:-1])

    def test_compare_recheck_criteria_and_eligibility(self):
        def build_scores(base_mode, four_mode):
            scores = {}
            for name, mode in (("baseline", base_mode), ("4b", four_mode)):
                rows = [simulated_row(c, name, mode) for arm in self.arms.values() for c in arm]
                _, scores[name] = recheck.summarize_model(rows, self.arms, self.strata)
            return scores

        # Constant baseline, good 4b -> 4b passes and is eligible
        res = recheck.compare_recheck(build_scores("constant", "good"), self.strata)
        for study in ("H5", "H6"):
            self.assertFalse(res[study]["models"]["baseline"]["passes_task_criteria"])
            self.assertFalse(res[study]["models"]["baseline"]["eligible"])
            self.assertTrue(res[study]["models"]["4b"]["passes_task_criteria"])
            self.assertTrue(res[study]["models"]["4b"]["eligible"])
            self.assertEqual(res[study]["candidate_for_retest"], "4b")

        # Good baseline and good 4b -> both pass task criteria, neither beats baseline -> no candidate
        tied = recheck.compare_recheck(build_scores("good", "good"), self.strata)
        for study in ("H5", "H6"):
            self.assertTrue(tied[study]["models"]["baseline"]["passes_task_criteria"])
            self.assertFalse(tied[study]["models"]["baseline"]["eligible"])
            self.assertTrue(tied[study]["models"]["4b"]["passes_task_criteria"])
            self.assertFalse(tied[study]["models"]["4b"]["eligible"])
            self.assertIsNone(tied[study]["candidate_for_retest"])

        # Explicit-only and swap-cancelling models fail task criteria
        for mode in ("explicit_only", "swap_sensitive"):
            failed = recheck.compare_recheck(build_scores("constant", mode), self.strata)
            for study in ("H5", "H6"):
                self.assertFalse(failed[study]["models"]["4b"]["passes_task_criteria"])
                self.assertIsNone(failed[study]["candidate_for_retest"])

    def test_reject_mismatched_rows_and_token_lengths(self):
        rows = [simulated_row(c, "baseline", "constant") for arm in self.arms.values() for c in arm]
        for bad in (rows[1:], rows + rows[:1], [*rows[:-1], dict(rows[-1], tokens=97)]):
            with self.assertRaises(ValueError):
                recheck.summarize_model(bad, self.arms, self.strata)

    def test_guards_and_cli_mutual_exclusion(self):
        with tempfile.TemporaryDirectory() as temp:
            same = Path(temp) / "summary.json"
            with patch.object(recheck.diag, "_default_rows_out", return_value=same), \
                    patch.object(recheck, "gpu_lock") as lock:
                with self.assertRaisesRegex(ValueError, "must differ"):
                    recheck.run({"baseline": Path("a"), "4b": Path("b")}, same, self.arms, self.strata, {})
                lock.assert_not_called()
            if all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors")):
                out = Path(temp) / "ok.json"
                with patch("torch.cuda.is_available", return_value=True), \
                        patch("torch.cuda.is_bf16_supported", return_value=True), \
                        patch.object(recheck.diag.os, "link",
                                     side_effect=OSError(errno.ENOTSUP, "unsupported")), \
                        patch.object(recheck, "gpu_lock") as lock:
                    with self.assertRaisesRegex(OSError, "hard links"):
                        recheck.run({"baseline": Path("a"), "4b": Path("b")}, out, self.arms, self.strata, {})
                    lock.assert_not_called()
        for bad_args in (
            ["--check", "--verify", "x.json"],
            ["--verify", "x.json", "--baseline", "a"],
            ["--verify", "x.json", "--out", "o.json"],
        ):
            with self.assertRaises(SystemExit):
                recheck.main(bad_args)

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors")),
                         "Requires local inference dependencies")
    def test_cli_publication_and_verify(self):
        def diagnose(model, root, calibration, arms, batch_size):
            self.assertEqual((calibration, batch_size), ({}, 1))
            model_rows = [simulated_row(c, model, "constant") for arm in arms.values() for c in arm]
            return mock_model_report(model, arms, model_rows), model_rows

        with tempfile.TemporaryDirectory() as temp, patch.object(recheck, "gpu_lock"), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.is_bf16_supported", return_value=True), \
                patch("torch.cuda.get_device_name", return_value="mock"), \
                patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=16 * 2**30)), \
                patch("torch.cuda.empty_cache"), patch.object(recheck.diag, "_diagnose_single_model", diagnose):
            out = Path(temp) / "summary.json"
            args = ["--baseline", "a", "--qwen4b", "b", "--out", str(out)]
            with redirect_stdout(io.StringIO()):
                recheck.main(args)
            info = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(info["gate_verdict_allowed"])
            raw_json = out.read_bytes()
            raw_rows = (out.parent / info["rows_jsonl"]).read_bytes()
            self.assertNotIn(b"\r", raw_json)
            self.assertNotIn(b"\r", raw_rows)
            self.assertEqual(len(raw_rows.splitlines()), 6144)
            with redirect_stdout(io.StringIO()) as verify_out:
                recheck.main(["--verify", str(out)])
            verified = json.loads(verify_out.getvalue())
            self.assertTrue(verified["verified"])
            self.assertFalse(verified["has_crlf"])
            self.assertEqual(verified["rows"], 6144)
            self.assertEqual(verified["candidate_for_retest"], {"H5": None, "H6": None})
            # CRLF copy still passes LF-normalized verification
            crlf_dir = Path(temp) / "crlf"
            crlf_dir.mkdir()
            (crlf_dir / out.name).write_bytes(raw_json.replace(b"\n", b"\r\n"))
            (crlf_dir / info["rows_jsonl"]).write_bytes(raw_rows.replace(b"\n", b"\r\n"))
            crlf_verified = recheck.verify_saved_recheck(crlf_dir / out.name)
            self.assertTrue(crlf_verified["has_crlf"])
            self.assertEqual(crlf_verified["rows_sha256"], verified["rows_sha256"])
            # Tampered total_rows_two_models fails verification
            bad_total = json.loads(raw_json.decode("utf-8"))
            bad_total["total_rows_two_models"] = 3072
            bad_total_path = crlf_dir / "bad_total.json"
            bad_total_path.write_text(json.dumps(bad_total, ensure_ascii=False), encoding="utf-8", newline="\n")
            with self.assertRaisesRegex(ValueError, "total_rows_two_models"):
                recheck.verify_saved_recheck(bad_total_path)
            # Inferior valid button top1_id contradicting full_vocab_btn_logits fails verification
            from collections import Counter
            import hashlib
            bad_top_meta = json.loads(raw_json.decode("utf-8"))
            bad_top_rows = [json.loads(ln) for ln in raw_rows.splitlines()]
            tgt = bad_top_rows[0]
            valid_ids = MOCK_BUTTON_IDS[tgt["study"]]
            tgt["full_vocab_top1_id"] = valid_ids[1 - tgt["full_vocab_btn_pred"]]
            tgt["full_vocab_top1_is_valid"] = True
            arm_rows = [r for r in bad_top_rows if r["model"] == tgt["model"] and r["arm"] == tgt["arm"]]
            bad_top_meta["models"][tgt["model"]]["arms"][tgt["arm"]]["full_vocab_calibration"]["top_tokens"] = [
                {"token_id": tid, "text": str(tid), "count": cnt}
                for tid, cnt in Counter(r["full_vocab_top1_id"] for r in arm_rows).most_common(5)
            ]
            bad_payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in bad_top_rows)
            bad_top_meta["rows_sha256"] = hashlib.sha256(bad_payload.encode("utf-8")).hexdigest()
            bad_top_dir = Path(temp) / "bad_top1"
            bad_top_dir.mkdir()
            bad_top_out = bad_top_dir / out.name
            bad_top_out.write_text(json.dumps(bad_top_meta, ensure_ascii=False), encoding="utf-8", newline="\n")
            (bad_top_dir / info["rows_jsonl"]).write_bytes(bad_payload.encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "contradicts full_vocab_btn_logits"):
                recheck.verify_saved_recheck(bad_top_out)
            # Tampered rows fail verification
            (crlf_dir / info["rows_jsonl"]).write_bytes(raw_rows.replace(b"96", b"97", 1))
            with self.assertRaisesRegex(ValueError, "rows_sha256"):
                recheck.verify_saved_recheck(crlf_dir / out.name)
            with self.assertRaises(FileExistsError):
                recheck.main(args)

    def test_replay_committed_recheck_summary_lf(self):
        summary_path = (
            Path(__file__).resolve().parents[1]
            / "results" / "model_screening" / "receiver_recheck_v1" / "summary.json"
        )
        if not summary_path.is_file():
            self.skipTest("receiver_recheck_v1 summary not present")
        rows_path = summary_path.parent / "summary_rows.jsonl"
        self.assertNotIn(b"\r", summary_path.read_bytes())
        self.assertNotIn(b"\r", rows_path.read_bytes())
        verified = recheck.verify_saved_recheck(summary_path)
        self.assertTrue(verified["verified"])
        self.assertFalse(verified["gate_verdict_allowed"])
        self.assertFalse(verified["has_crlf"])
        self.assertEqual(verified["rows"], 6144)
        self.assertEqual(verified["models"], ["baseline", "4b"])
        self.assertEqual(verified["candidate_for_retest"], {"H5": None, "H6": None})
        self.assertEqual(verified["passes_task_criteria"], {
            "H5": {"baseline": False, "4b": False},
            "H6": {"baseline": False, "4b": False},
        })
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["batch_size"], 1)
        self.assertEqual(saved["seeds"], recheck.SEEDS)
        for model in ("baseline", "4b"):
            info = saved["models"][model]
            self.assertLessEqual(info["peak_reserved_bytes"], 0.85 * info["total_vram_bytes"])
        self.assertEqual(saved["results"]["H5"]["models"]["4b"]["accuracy"]["full"], 0.6171875)
        self.assertEqual(saved["results"]["H5"]["models"]["4b"]["accuracy"]["explicit"], 0.9609375)
        self.assertEqual(saved["results"]["H6"]["models"]["4b"]["accuracy"]["explicit"], 0.5)


if __name__ == "__main__":
    unittest.main()

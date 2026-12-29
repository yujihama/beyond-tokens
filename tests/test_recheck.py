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

        # area_contrast_scores requires non-empty pairs >= 0.5 on BOTH "full" and "explicit"
        good_scores = build_scores("constant", "good")
        pass_both = recheck.compare_recheck(
            good_scores, self.strata,
            area_contrast_scores={
                "baseline": {"full": [0.0], "explicit": [0.0]},
                "4b": {"full": [0.5, 1.0], "explicit": [0.5]},
            },
        )
        self.assertTrue(pass_both["H5"]["models"]["4b"]["passes_task_criteria"])
        self.assertTrue(pass_both["H5"]["models"]["4b"]["eligible"])
        self.assertEqual(pass_both["H5"]["models"]["4b"]["area_contrast_pairs"], {"full": 2, "explicit": 1})
        self.assertEqual(pass_both["H5"]["models"]["4b"]["area_contrast_mean"], {"full": 0.75, "explicit": 0.5})
        self.assertEqual(pass_both["H5"]["candidate_for_retest"], "4b")
        for area_4b, expected_pairs, expected_means in (
            ({"full": [0.49], "explicit": [1.0]}, {"full": 1, "explicit": 1}, {"full": 0.49, "explicit": 1.0}),
            ({"full": [1.0], "explicit": [0.49]}, {"full": 1, "explicit": 1}, {"full": 1.0, "explicit": 0.49}),
            ({"explicit": [1.0]}, {"full": 0, "explicit": 1}, {"full": None, "explicit": 1.0}),
            ({"full": [], "explicit": [1.0]}, {"full": 0, "explicit": 1}, {"full": None, "explicit": 1.0}),
            ({"full": (), "explicit": [1.0]}, {"full": 0, "explicit": 1}, {"full": None, "explicit": 1.0}),
            ({}, {"full": 0, "explicit": 0}, {"full": None, "explicit": None}),
        ):
            fail_one = recheck.compare_recheck(
                good_scores, self.strata,
                area_contrast_scores={"baseline": {"full": [0.0], "explicit": [0.0]}, "4b": area_4b},
            )
            self.assertFalse(fail_one["H5"]["models"]["4b"]["passes_task_criteria"])
            self.assertFalse(fail_one["H5"]["models"]["4b"]["eligible"])
            self.assertEqual(fail_one["H5"]["models"]["4b"]["area_contrast_pairs"], expected_pairs)
            self.assertEqual(fail_one["H5"]["models"]["4b"]["area_contrast_mean"], expected_means)
            self.assertIsNone(fail_one["H5"]["candidate_for_retest"])
        for bad_area in (
            None,
            [],
            {"unknown": [1.0]},
            {"explicit": [True]},
            {"full": [1.0], "explicit": ["1.0"]},
            {"full": [float("nan")], "explicit": [1.0]},
            {"full": [float("inf")], "explicit": [1.0]},
            {"full": [None], "explicit": [1.0]},
            {"full": "1.0", "explicit": [1.0]},
        ):
            with self.assertRaises(ValueError):
                recheck.compare_recheck(
                    good_scores, self.strata,
                    area_contrast_scores={"baseline": {"explicit": [0.0]}, "4b": bad_area},
                )
        for bad_min in (True, 0.0, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                recheck.compare_recheck(
                    good_scores, self.strata,
                    area_contrast_scores={"baseline": {"full": [0.0], "explicit": [0.0]},
                                          "4b": {"full": [1.0], "explicit": [1.0]}},
                    min_area_contrast=bad_min,
                )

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
                with patch.object(ctl, "_preflight_model_artifacts"), \
                        patch("torch.cuda.is_available", return_value=True), \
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

    def test_preflight_model_artifact_sha256_and_header_validation(self):
        import hashlib
        from experiments.common.models import compute_model_artifact_sha256

        with tempfile.TemporaryDirectory() as temp:
            base_dir = Path(temp) / "baseline"
            four_dir = Path(temp) / "4b"
            pinned = {}
            expected_art = {}
            for name, d in (("baseline", base_dir), ("4b", four_dir)):
                d.mkdir()
                cfg = d / "config.json"
                cfg.write_text('{"model_type": "qwen"}\n', encoding="utf-8", newline="\n")
                wt = d / "model.safetensors"
                wt.write_bytes(name.encode("utf-8"))
                pinned[name] = {
                    "sha256": {
                        "config.json": hashlib.sha256(cfg.read_bytes()).hexdigest(),
                        "model.safetensors": hashlib.sha256(wt.read_bytes()).hexdigest(),
                    },
                    "repo": ctl.INFERENCE_MODELS[name]["repo"],
                    "revision": ctl.INFERENCE_MODELS[name]["revision"],
                    "bf16_weight_bytes": ctl.INFERENCE_MODELS[name]["bf16_weight_bytes"],
                }
                expected_art[name] = compute_model_artifact_sha256(d)
            out = Path(temp) / "summary.json"
            rows_path = recheck.diag._default_rows_out(out)
            (four_dir / "generation_config.json").write_text('{"temperature": 0.7}\n', encoding="utf-8", newline="\n")
            with patch.object(ctl, "INFERENCE_MODELS", pinned), \
                    patch.object(ctl, "EXPECTED_MODEL_ARTIFACT_SHA256", expected_art):
                ctl.verify_files(four_dir, pinned["4b"]["sha256"])
                with patch.object(recheck, "gpu_lock") as lock, \
                        patch.object(recheck.diag, "_diagnose_single_model") as diagnose:
                    with self.assertRaisesRegex(ValueError, "model_artifact_sha256"):
                        recheck.run({"baseline": base_dir, "4b": four_dir}, out, self.arms, self.strata, {})
                    lock.assert_not_called()
                    diagnose.assert_not_called()
                self.assertFalse(out.exists())
                self.assertFalse(rows_path.exists())

            if all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors")):
                def bad_diagnose(model, root, calibration, arms, batch_size):
                    model_rows = [simulated_row(c, model, "constant") for arm in arms.values() for c in arm]
                    info = mock_model_report(model, arms, model_rows)
                    if model == "4b":
                        info["model_artifact_sha256"] = "f" * 64
                    return info, model_rows

                with patch.object(ctl, "_preflight_model_artifacts"), \
                        patch.object(recheck, "gpu_lock"), \
                        patch("torch.cuda.is_available", return_value=True), \
                        patch("torch.cuda.is_bf16_supported", return_value=True), \
                        patch("torch.cuda.get_device_name", return_value="mock"), \
                        patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=16 * 2**30)), \
                        patch("torch.cuda.empty_cache"), \
                        patch.object(recheck.diag, "_diagnose_single_model", bad_diagnose):
                    with self.assertRaisesRegex(ValueError, "model_artifact_sha256"):
                        recheck.run({"baseline": Path("a"), "4b": Path("b")}, out, self.arms, self.strata, {"batch_size": 1})
                self.assertFalse(out.exists())
                self.assertFalse(rows_path.exists())

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors")),
                         "Requires local inference dependencies")
    def test_cli_publication_and_verify(self):
        def diagnose(model, root, calibration, arms, batch_size):
            self.assertEqual((calibration, batch_size), ({}, 1))
            model_rows = [simulated_row(c, model, "constant") for arm in arms.values() for c in arm]
            return mock_model_report(model, arms, model_rows), model_rows

        with tempfile.TemporaryDirectory() as temp, patch.object(recheck, "gpu_lock"), \
                patch.object(ctl, "_preflight_model_artifacts"), \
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
            for model in ("baseline", "4b"):
                h5_m = info["results"]["H5"]["models"][model]
                self.assertEqual(h5_m["area_contrast_pairs"], {"full": 0, "explicit": 18})
                self.assertIsNone(h5_m["area_contrast_mean"]["full"])
                self.assertEqual(h5_m["min_area_contrast"], 0.5)
                self.assertFalse(h5_m["passes_task_criteria"])
                self.assertFalse(h5_m["eligible"])
            self.assertEqual(
                {s: info["results"][s]["candidate_for_retest"] for s in ("H5", "H6")},
                {"H5": None, "H6": None},
            )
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
            # Item 5: swapped template_sha256 / model_artifact_sha256 rejected by recheck --verify
            for field, table in (
                ("template_sha256", ctl.EXPECTED_TEMPLATE_SHA256),
                ("model_artifact_sha256", ctl.EXPECTED_MODEL_ARTIFACT_SHA256),
            ):
                swapped = json.loads(raw_json.decode("utf-8"))
                swapped["models"]["baseline"][field] = table["4b"]
                swapped["models"]["4b"][field] = table["baseline"]
                swapped_path = crlf_dir / f"swapped_{field}.json"
                swapped_path.write_text(json.dumps(swapped, ensure_ascii=False), encoding="utf-8", newline="\n")
                with self.assertRaisesRegex(ValueError, field):
                    recheck.verify_saved_recheck(swapped_path)
            # Inconsistent area_contrast_mean presence across models fails verification
            mixed_area = json.loads(raw_json.decode("utf-8"))
            mixed_area["results"]["H5"]["models"]["4b"].pop("area_contrast_mean")
            mixed_area_path = crlf_dir / "mixed_area.json"
            mixed_area_path.write_text(json.dumps(mixed_area, ensure_ascii=False), encoding="utf-8", newline="\n")
            with self.assertRaisesRegex(ValueError, "Inconsistent area_contrast_mean"):
                recheck.verify_saved_recheck(mixed_area_path)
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

        # Item 1: area-blind rule audit, token equivalence, 18 deduplicated pairs, and gating
        audit = recheck.audit_area_blind_shortcut_and_pairs(summary_path)
        self.assertEqual(audit["rule_correct_counts"]["full"], 202)
        self.assertEqual(audit["rule_correct_counts"]["explicit"], 202)
        self.assertTrue(audit["explicit_token_length_equivalence"]["baseline"]["exact_match_no_one_bridge"])
        self.assertEqual(audit["explicit_token_length_equivalence"]["baseline"]["target_tokens"], 149)
        self.assertTrue(audit["explicit_token_length_equivalence"]["4b"]["exact_match_no_one_bridge"])
        self.assertEqual(audit["explicit_token_length_equivalence"]["4b"]["target_tokens"], 128)
        self.assertEqual(audit["unique_full_body_count"], 256)
        self.assertEqual(audit["same_full_map_pair_count"], 0)
        self.assertEqual(audit["dedup_pair_count"], 18)
        self.assertEqual(audit["pair_both_correct"], {"baseline": 11, "4b": 16, "rule": 0})
        ungated_4b = audit["ungated_h5"]["models"]["4b"]
        self.assertTrue(ungated_4b["eligible"])
        self.assertEqual(audit["ungated_h5"]["candidate_for_retest"], "4b")
        for key in ("full_minus_baseline", "full_minus_none", "explicit_minus_none"):
            self.assertEqual(
                ungated_4b["bootstrap"]["differences"][key],
                {"mean": 0.2890625, "lower95": 0.25390625, "upper95": 0.32421875},
            )
        gated_4b = audit["gated_h5"]["models"]["4b"]
        self.assertEqual(gated_4b["area_contrast_pairs"], {"full": 0, "explicit": 18})
        self.assertEqual(gated_4b["area_contrast_mean"], {"full": None, "explicit": 0.0})
        self.assertFalse(gated_4b["passes_task_criteria"])
        self.assertFalse(gated_4b["eligible"])
        self.assertIsNone(audit["gated_h5"]["candidate_for_retest"])
        fo = audit["full_only_area_blind_4b"]
        self.assertEqual(fo["ungated"]["models"]["4b"]["accuracy"]["full"], 202 / 256)
        self.assertEqual(fo["ungated"]["models"]["4b"]["accuracy"]["explicit"], 246 / 256)
        self.assertTrue(fo["ungated"]["models"]["4b"]["eligible"])
        self.assertEqual(fo["ungated"]["candidate_for_retest"], "4b")
        fo_exp = fo["explicit_only_gated"]["models"]["4b"]
        self.assertEqual(fo_exp["area_contrast_pairs"], {"full": 0, "explicit": 18})
        self.assertEqual(fo_exp["area_contrast_mean"], {"full": None, "explicit": 16 / 18})
        self.assertFalse(fo_exp["passes_task_criteria"])
        self.assertFalse(fo_exp["eligible"])
        self.assertIsNone(fo["explicit_only_gated"]["candidate_for_retest"])
        fo_full = fo["full_failed_gated"]["models"]["4b"]
        self.assertEqual(fo_full["area_contrast_pairs"], {"full": 1, "explicit": 18})
        self.assertEqual(fo_full["area_contrast_mean"], {"full": 0.0, "explicit": 16 / 18})
        self.assertFalse(fo_full["passes_task_criteria"])
        self.assertFalse(fo_full["eligible"])
        self.assertIsNone(fo["full_failed_gated"]["candidate_for_retest"])

        # Item 2: H5 structural signatures (unlabeled_incidence_signature & coarse_labeled_signature)
        from experiments.model_screening.paired import averaged_score
        from experiments.study5 import data_h5_l5 as d5

        def h5_worlds(seed):
            cfg = dict(train_per_pattern=0, dev_basic_per_pattern=0, probe_train_pairs=0,
                       dev_pairs=cases.N_PARENTS, eval_pairs=0)
            sp = d5.generate_dataset(seed=seed, config=cfg)["splits"]["dev_pairs"]
            roads = {s["world_id"]: s["roads"] for s in sp["sender_A"]}
            keys = {k["world_id"]: k for k in sp["answer_key"]}
            out = []
            for q in sp["receiver_B"]:
                if q["question_type"] == "extra":
                    k = keys[q["world_id"]]
                    out.append((k["parent_id"], q["question_id"], roads[q["world_id"]]))
            return out

        w_re = h5_worlds(recheck.SEEDS["H5"])
        w_pr2 = h5_worlds(cases.SEEDS["H5"])
        w_ctl = h5_worlds(ctl.SEEDS["H5"])
        pr2_unlab = {}
        for pid, _, w in w_pr2:
            pr2_unlab.setdefault(d5.unlabeled_incidence_signature(w), set()).add(pid)
        re_pr2_unlab = [(pid, pr2_unlab[d5.unlabeled_incidence_signature(w)])
                        for pid, _, w in w_re if d5.unlabeled_incidence_signature(w) in pr2_unlab]
        self.assertEqual(len(re_pr2_unlab), 2)
        self.assertTrue(any(pid == "PC8DECAC6" and "PB44151B9" in hits for pid, hits in re_pr2_unlab))
        ctl_unlab = {d5.unlabeled_incidence_signature(w) for _, _, w in w_ctl}
        self.assertEqual(sum(d5.unlabeled_incidence_signature(w) in ctl_unlab for _, _, w in w_re), 0)
        pr2_coarse = {d5.coarse_labeled_signature(w) for _, _, w in w_pr2}
        coarse_parents = {pid for pid, _, w in w_re if d5.coarse_labeled_signature(w) in pr2_coarse}
        self.assertEqual(len(coarse_parents), 12)
        rr_rows = [json.loads(ln) for ln in rows_path.read_text(encoding="utf-8").splitlines()]
        rr_idx = {(r["model"], r["arm"], r["parent"], r["question"]): r for r in rr_rows}
        excl_scores = [
            averaged_score(
                rr_idx["4b", "h5_full_original", c.parent, c.question],
                rr_idx["4b", "h5_full_swapped", c.parent, c.question],
            )
            for c in self.arms["h5_full_original"] if c.parent not in coarse_parents
        ]
        self.assertEqual(len(excl_scores), 232)
        self.assertEqual(sum(excl_scores), 144.0)
        self.assertAlmostEqual(sum(excl_scores) / len(excl_scores), 144 / 232, places=6)

        # Item 4: full_vocab_btn_logits ties and 0 non-tie disagreements
        expected_ties = {"baseline": (5, 5), "4b": (10, 6)}
        for model, (exp_t, exp_d) in expected_ties.items():
            mr = [r for r in rr_rows if r["model"] == model]
            ties = sum(r["full_vocab_btn_logits"][0] == r["full_vocab_btn_logits"][1] for r in mr)
            dis = sum(r["predicted"] != r["full_vocab_btn_pred"] for r in mr)
            nontie_dis = sum(
                r["predicted"] != r["full_vocab_btn_pred"]
                and r["full_vocab_btn_logits"][0] != r["full_vocab_btn_logits"][1]
                for r in mr
            )
            self.assertEqual((ties, dis, nontie_dis), (exp_t, exp_d, 0))

        # Item 6: H6 recheck 256/256 paired "はい" across all 3 conditions x 2 models
        for model in ("baseline", "4b"):
            for cond in cases.CONDITIONS:
                yes_cnt = 0
                for c in self.arms[f"h6_{cond}_original"]:
                    a = rr_idx[model, f"h6_{cond}_original", c.parent, c.question]
                    b = rr_idx[model, f"h6_{cond}_swapped", c.parent, c.question]
                    comb = ((a["logits"][a["yes_button"]] - a["logits"][1 - a["yes_button"]])
                            + (b["logits"][b["yes_button"]] - b["logits"][1 - b["yes_button"]])) / 2
                    if comb > 0:
                        yes_cnt += 1
                self.assertEqual(yes_cnt, 256)


if __name__ == "__main__":
    unittest.main()

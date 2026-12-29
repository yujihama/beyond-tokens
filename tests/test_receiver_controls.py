"""Check counterfactuals, scoring and the development boundary without a GPU."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import errno
import hashlib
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
from experiments.model_screening.inference import MODELS as INFERENCE_MODELS


MOCK_BUTTON_IDS = {"H5": [15, 16], "H6": [32, 33]}
MOCK_HEX = "0" * 64


def simulated(c, *, include_full_vocab: bool = False):
    pred = c.correct
    if c.arm.startswith("h5_none"):
        pred = 1  # Always the same symbol.
    elif c.arm.startswith("h5_full"):
        pred = int("_01_" in c.arm)  # Always the second line.
    elif c.arm.startswith(("h6_11_", "h6_none", "h6_full")):
        pred = c.yes_button
    elif "_other_" in c.arm and c.other_changes_truth:
        pred = 1 - pred
    row = dict(model="fake", arm=c.arm, study=c.study, parent=c.parent, question=c.question,
               true_is_yes=c.true_is_yes, yes_button=c.yes_button, correct_button=c.correct,
               tokens=128, predicted=pred, logits=[1 - pred, pred])
    if include_full_vocab:
        valid_ids = MOCK_BUTTON_IDS[c.study]
        row.update(
            full_vocab_valid_mass=0.9,
            full_vocab_top1_id=valid_ids[pred],
            full_vocab_top1_is_valid=True,
            full_vocab_btn_logits=[1 - pred, pred],
            full_vocab_btn_pred=pred,
        )
    return row


def mock_model_report(model: str, arms: dict, rows: list[dict]) -> dict:
    spec = INFERENCE_MODELS[model]
    total_vram = 16 * 2**30
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    arm_summaries = {}
    for arm_name, items in arms.items():
        arm_rows = by_arm[arm_name]
        n = len(arm_rows)
        study = items[0].study
        valid_ids = MOCK_BUTTON_IDS[study]
        yes_rows = [r for r in arm_rows if r["true_is_yes"]]
        no_rows = [r for r in arm_rows if not r["true_is_yes"]]
        yes_corr = sum(r["predicted"] == r["correct_button"] for r in yes_rows)
        no_corr = sum(r["predicted"] == r["correct_button"] for r in no_rows)
        by_yb = {}
        for yb in (0, 1):
            for ty in (False, True):
                sub = [r for r in arm_rows if r["yes_button"] == yb and r["true_is_yes"] == ty]
                corr = sum(r["predicted"] == r["correct_button"] for r in sub)
                by_yb[f"yes_at_{yb}_true_{'yes' if ty else 'no'}"] = {
                    "correct": corr, "total": len(sub), "accuracy": (corr / len(sub)) if sub else None
                }
        by_parent = defaultdict(list)
        for r in arm_rows:
            by_parent[r["parent"]].append(r["predicted"] == r["correct_button"])
        pat = {str(k): v for k, v in sorted(Counter(tuple(sorted(v)) for v in by_parent.values()).items())}
        sorted_mass = sorted(r["full_vocab_valid_mass"] for r in arm_rows)
        mid = sorted_mass[n // 2] if n % 2 else 0.5 * (sorted_mass[n // 2 - 1] + sorted_mass[n // 2])
        top1_ids = [r["full_vocab_top1_id"] for r in arm_rows]
        disagree = sum(r["predicted"] != r["full_vocab_btn_pred"] for r in arm_rows)
        arm_summaries[arm_name] = {
            "prompts": n,
            "unique_prompts": len({c.prompt for c in items}),
            "accuracy": sum(r["predicted"] == r["correct_button"] for r in arm_rows) / n,
            "yes_acc": yes_corr / len(yes_rows),
            "no_acc": no_corr / len(no_rows),
            "yes_correct_count": yes_corr,
            "no_correct_count": no_corr,
            "btn0_or_A_rate": sum(r["predicted"] == 0 for r in arm_rows) / n,
            "picked_yes_rate": sum(r["predicted"] == r["yes_button"] for r in arm_rows) / n,
            "by_yes_button": by_yb,
            "parent_correct_patterns": pat,
            "mean_logits": [sum(r["logits"][0] for r in arm_rows) / n,
                            sum(r["logits"][1] for r in arm_rows) / n],
            "full_vocab_calibration": {
                "prompts": n,
                "valid_button_ids": list(valid_ids),
                "valid_button_texts": ["0", "1"] if study == "H5" else ["A", "B"],
                "mean_valid_button_prob_mass": sum(sorted_mass) / n,
                "median_valid_button_prob_mass": mid,
                "min_valid_button_prob_mass": sorted_mass[0],
                "max_valid_button_prob_mass": sorted_mass[-1],
                "top1_in_valid_buttons_rate": sum(t in set(valid_ids) for t in top1_ids) / n,
                "top_tokens": [{"token_id": tid, "text": str(tid), "count": cnt}
                               for tid, cnt in Counter(top1_ids).most_common(5)],
                "two_button_vs_full_vocab_disagree_count": disagree,
            },
            "two_button_vs_full_vocab_disagree_count": disagree,
        }
    return {
        "repo": spec["repo"],
        "revision": spec["revision"],
        "model_artifact_sha256": ctl.EXPECTED_MODEL_ARTIFACT_SHA256[model],
        "template_sha256": ctl.EXPECTED_TEMPLATE_SHA256[model],
        "button_ids": {k: list(v) for k, v in MOCK_BUTTON_IDS.items()},
        "pad_token_id": 0,
        "calibration": {},
        "greedy": {},
        "arms": arm_summaries,
        "total_vram_bytes": total_vram,
        "peak_reserved_bytes": spec["bf16_weight_bytes"],
        "elapsed_seconds": 1.0,
    }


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
        full_rows = [simulated(c, include_full_vocab=True) for arm in self.arms.values() for c in arm]

        def diagnose(model, root, calibration, arms, batch_size):
            self.assertEqual((calibration, batch_size), ({}, 1))
            model_rows = [dict(r, model=model) for r in full_rows]
            return mock_model_report(model, arms, model_rows), model_rows

        with tempfile.TemporaryDirectory() as temp, patch.object(ctl, "gpu_lock"), \
                patch.object(ctl, "_preflight_model_artifacts"), \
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

            # Negative verification checks for header, arm summaries, calibration, and full_vocab_* fields
            def flip_top1_to_inferior(m, rlist):
                target = rlist[0]
                valid_ids = MOCK_BUTTON_IDS[target["study"]]
                target["full_vocab_top1_id"] = valid_ids[1 - target["full_vocab_btn_pred"]]
                target["full_vocab_top1_is_valid"] = True
                arm_rows = [r for r in rlist if r["model"] == target["model"] and r["arm"] == target["arm"]]
                m["models"][target["model"]]["arms"][target["arm"]]["full_vocab_calibration"]["top_tokens"] = [
                    {"token_id": tid, "text": str(tid), "count": cnt}
                    for tid, cnt in Counter(r["full_vocab_top1_id"] for r in arm_rows).most_common(5)
                ]

            def write_mutated(mutate_meta=None, mutate_row=None, mutate_both=None):
                m = json.loads(raw_json.decode("utf-8"))
                rlist = [json.loads(ln) for ln in raw_rows.splitlines()]
                if mutate_row:
                    mutate_row(rlist[0])
                if mutate_both:
                    mutate_both(m, rlist)
                payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rlist)
                m["rows_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
                if mutate_meta:
                    mutate_meta(m)
                bad_dir = Path(tempfile.mkdtemp(dir=temp))
                bad_out = bad_dir / out.name
                bad_out.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8", newline="\n")
                (bad_dir / info["rows_jsonl"]).write_bytes(payload.encode("utf-8"))
                return bad_out

            cases_bad = [
                ("accuracy", lambda m: m["models"]["baseline"]["arms"]["h5_none_01_original"].__setitem__("accuracy", 0.99), None, None),
                ("calibration", lambda m: m["models"]["baseline"]["arms"]["h5_none_01_original"]["full_vocab_calibration"].__setitem__("mean_valid_button_prob_mass", 0.1), None, None),
                ("top_tokens", lambda m: m["models"]["baseline"]["arms"]["h5_none_01_original"]["full_vocab_calibration"].__setitem__("top_tokens", []), None, None),
                ("missing_arms", lambda m: m["models"]["baseline"].pop("arms"), None, None),
                ("repo", lambda m: m["models"]["baseline"].__setitem__("repo", "other/repo"), None, None),
                ("revision", lambda m: m["models"]["4b"].__setitem__("revision", "deadbeef"), None, None),
                ("peak_vram_low", lambda m: m["models"]["baseline"].__setitem__("peak_reserved_bytes", 1024), None, None),
                ("peak_vram_high", lambda m: m["models"]["4b"].__setitem__("peak_reserved_bytes", m["models"]["4b"]["total_vram_bytes"]), None, None),
                ("missing_fv", None, lambda r: r.pop("full_vocab_valid_mass"), None),
                ("bad_top1_valid", None, lambda r: r.__setitem__("full_vocab_top1_is_valid", False), None),
                ("inferior_top1_id", None, None, flip_top1_to_inferior),
                ("swapped_template_sha256", lambda m: (
                    m["models"]["baseline"].__setitem__("template_sha256", ctl.EXPECTED_TEMPLATE_SHA256["4b"]),
                    m["models"]["4b"].__setitem__("template_sha256", ctl.EXPECTED_TEMPLATE_SHA256["baseline"]),
                ), None, None),
                ("swapped_model_artifact_sha256", lambda m: (
                    m["models"]["baseline"].__setitem__("model_artifact_sha256", ctl.EXPECTED_MODEL_ARTIFACT_SHA256["4b"]),
                    m["models"]["4b"].__setitem__("model_artifact_sha256", ctl.EXPECTED_MODEL_ARTIFACT_SHA256["baseline"]),
                ), None, None),
            ]
            for label, mm, mr, mb in cases_bad:
                with self.subTest(case=label), self.assertRaises(ValueError):
                    ctl.verify_saved_controls(write_mutated(mm, mr, mb))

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
            if all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors")):
                out = Path(temp) / "ok.json"
                with patch.object(ctl, "_preflight_model_artifacts"), \
                        patch("torch.cuda.is_available", return_value=True), \
                        patch("torch.cuda.is_bf16_supported", return_value=True), \
                        patch.object(ctl.diag.os, "link",
                                     side_effect=OSError(errno.ENOTSUP, "unsupported")), \
                        patch.object(ctl, "gpu_lock") as lock:
                    with self.assertRaisesRegex(OSError, "hard links"):
                        ctl.run({"baseline": Path("a"), "4b": Path("b")}, out, self.arms, self.strata, {})
                    lock.assert_not_called()
        for bad_args in (
            ["--check", "--verify", "x.json"],
            ["--verify", "x.json", "--baseline", "a"],
            ["--verify", "x.json", "--out", "o.json"],
        ):
            with self.assertRaises(SystemExit):
                ctl.main(bad_args)

    def test_preflight_model_artifact_sha256_and_header_validation(self):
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
                    "repo": INFERENCE_MODELS[name]["repo"],
                    "revision": INFERENCE_MODELS[name]["revision"],
                    "bf16_weight_bytes": INFERENCE_MODELS[name]["bf16_weight_bytes"],
                }
                expected_art[name] = compute_model_artifact_sha256(d)
            out = Path(temp) / "summary.json"
            rows_path = ctl.diag._default_rows_out(out)
            with patch.object(ctl, "INFERENCE_MODELS", pinned), \
                    patch.object(ctl, "EXPECTED_MODEL_ARTIFACT_SHA256", expected_art):
                ctl._preflight_model_artifacts({"baseline": base_dir, "4b": four_dir})
                # Extra generation_config.json passes verify_files but changes model_artifact_sha256.
                (four_dir / "generation_config.json").write_text('{"temperature": 0.7}\n', encoding="utf-8", newline="\n")
                ctl.verify_files(four_dir, pinned["4b"]["sha256"])
                with self.assertRaisesRegex(ValueError, "model_artifact_sha256"):
                    ctl._preflight_model_artifacts({"baseline": base_dir, "4b": four_dir})
                with patch.object(ctl, "gpu_lock") as lock, \
                        patch.object(ctl.diag, "_diagnose_single_model") as diagnose:
                    with self.assertRaisesRegex(ValueError, "model_artifact_sha256"):
                        ctl.run({"baseline": base_dir, "4b": four_dir}, out, self.arms, self.strata, {})
                    lock.assert_not_called()
                    diagnose.assert_not_called()
                self.assertFalse(out.exists())
                self.assertFalse(rows_path.exists())

            if all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors")):
                full_rows = [simulated(c, include_full_vocab=True) for arm in self.arms.values() for c in arm]

                def bad_diagnose(model, root, calibration, arms, batch_size):
                    model_rows = [dict(r, model=model) for r in full_rows]
                    info = mock_model_report(model, arms, model_rows)
                    if model == "4b":
                        info["model_artifact_sha256"] = "f" * 64
                    return info, model_rows

                with patch.object(ctl, "_preflight_model_artifacts"), \
                        patch.object(ctl, "gpu_lock"), \
                        patch("torch.cuda.is_available", return_value=True), \
                        patch("torch.cuda.is_bf16_supported", return_value=True), \
                        patch("torch.cuda.get_device_name", return_value="mock"), \
                        patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=16 * 2**30)), \
                        patch("torch.cuda.empty_cache"), \
                        patch.object(ctl.diag, "_diagnose_single_model", bad_diagnose):
                    with self.assertRaisesRegex(ValueError, "model_artifact_sha256"):
                        ctl.run({"baseline": Path("a"), "4b": Path("b")}, out, self.arms, self.strata, {"batch_size": 1})
                self.assertFalse(out.exists())
                self.assertFalse(rows_path.exists())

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

        # Item 3: H6 other presented-part consistency (4 contexts x 2 models + 126 changed questions)
        from experiments.model_screening.paired import averaged_score
        rc_rows = [json.loads(ln) for ln in rows_path.read_text(encoding="utf-8").splitlines()]
        rc_idx = {(r["model"], r["arm"], r["parent"], r["question"]): r for r in rc_rows}
        expected_pres = {
            "baseline": {"00": (234, 7, 119), "01": (202, 23, 103), "10": (128, 63, 63), "11": (128, 63, 63)},
            "4b": {"00": (143, 59, 67), "01": (175, 44, 82), "10": (129, 62, 64), "11": (128, 63, 63)},
        }
        for model, by_ctx in expected_pres.items():
            for ctx, (exp_pres, exp_chg_orig, exp_chg_pres) in by_ctx.items():
                pres = chg_orig = chg_pres = chg_n = 0.0
                for c in self.arms[f"h6_{ctx}_other_original"]:
                    sc = averaged_score(
                        rc_idx[model, f"h6_{ctx}_other_original", c.parent, c.question],
                        rc_idx[model, f"h6_{ctx}_other_swapped", c.parent, c.question],
                    )
                    p_sc = (1.0 - sc) if c.other_changes_truth else sc
                    pres += p_sc
                    if c.other_changes_truth:
                        chg_n += 1
                        chg_orig += sc
                        chg_pres += p_sc
                self.assertEqual((pres, chg_n, chg_orig, chg_pres),
                                 (exp_pres, 126, exp_chg_orig, exp_chg_pres))

        # Item 4: full_vocab_btn_logits ties and 0 non-tie disagreements
        expected_ties = {"baseline": (158, 89), "4b": (29, 10)}
        for model, (exp_t, exp_d) in expected_ties.items():
            mr = [r for r in rc_rows if r["model"] == model]
            ties = sum(r["full_vocab_btn_logits"][0] == r["full_vocab_btn_logits"][1] for r in mr)
            dis = sum(r["predicted"] != r["full_vocab_btn_pred"] for r in mr)
            nontie_dis = sum(
                r["predicted"] != r["full_vocab_btn_pred"]
                and r["full_vocab_btn_logits"][0] != r["full_vocab_btn_logits"][1]
                for r in mr
            )
            self.assertEqual((ties, dis, nontie_dis), (exp_t, exp_d, 0))


if __name__ == "__main__":
    unittest.main()

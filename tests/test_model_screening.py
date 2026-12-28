"""Receiver selection tests; no evaluation files or downloaded weights required."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.model_screening import cases, inference
from experiments.model_screening import __main__ as cli

HAS_TORCH = importlib.util.find_spec("torch") is not None


class ScreeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = cases.build_cases()

    def test_only_dev_and_matched_prompts(self):
        with patch.object(cases.d5, "generate_dataset", wraps=cases.d5.generate_dataset) as make5, \
                patch.object(cases.d6, "generate_all_splits", wraps=cases.d6.generate_all_splits) as make6:
            items = cases.build_cases()
        self.assertEqual(make5.call_args.kwargs["config"]["eval_pairs"], 0)
        self.assertEqual(make6.call_args.kwargs["split_sizes"], {"dev": 128})
        self.assertEqual(len(items), 1536)
        self.assertEqual(cases.case_digest(items), cases.case_digest(self.items))
        for i in range(0, len(items), 3):
            none, full, explicit = items[i:i+3]
            self.assertEqual(len({(c.parent, c.question, c.correct) for c in items[i:i+3]}), 1)
            self.assertEqual(len({c.prompt for c in items[i:i+3]}), 3)
            if none.study == "H5":
                self.assertNotIn("届いた情報", none.prompt)
                self.assertIn("共通橋の本数", explicit.prompt)
            else:
                self.assertNotIn("出発区画は", none.prompt)
                self.assertIn("出発区画は", full.prompt)
                self.assertIn("対象の部品は", explicit.prompt)

    def test_independent_gates_and_constant_answer(self):
        constant = [1] * len(self.items)
        part = [c.correct if c.study == "H6" and c.condition != "none" else 1 for c in self.items]
        report = cases.compare(self.items, {"baseline": constant, "4b": part})
        self.assertIsNone(report["H5"]["candidate_for_retest"])
        self.assertEqual(report["H6"]["candidate_for_retest"], "4b")
        self.assertEqual(report["H6"]["models"]["4b"]["bootstrap"]["parents"], 128)
        self.assertEqual(report["H5"]["models"]["baseline"]["accuracy"]["full"], 0.5)
        with self.assertRaises(ValueError):
            cases.compare(self.items, {"baseline": constant, "4b": part[:-1]})

    def test_no_pick_for_explicit_only_or_tie_with_baseline(self):
        good = [c.correct if c.condition != "none" else 0 for c in self.items]
        fact_only = [c.correct if c.condition == "explicit" else 0 for c in self.items]
        for baseline, candidate in [([0] * len(good), fact_only), (good, good)]:
            results = cases.compare(self.items, {"baseline": baseline, "4b": candidate})
            for study in results.values():
                self.assertIsNone(study["candidate_for_retest"])

    def test_snapshot_checks_content_and_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            f = folder / "model.safetensors"
            expected = {f.name: hashlib.sha256(b"a").hexdigest()}
            f.write_bytes(b"a")
            inference.verify_files(folder, expected)
            f.write_bytes(b"b")
            with self.assertRaises(ValueError):
                inference.verify_files(folder, expected)
            f.write_bytes(b"a")
            (folder / "chat_template.jinja").touch()
            with self.assertRaises(ValueError):
                inference.verify_files(folder, expected)

    def test_weight_budget_before_running_the_baseline(self):
        cli.check_capacity(["baseline", "4b"], 16 * 2**30)
        with self.assertRaisesRegex(RuntimeError, "8b weights"):
            cli.check_capacity(["baseline", "4b", "8b"], 16 * 2**30)
        cli.check_capacity(["baseline", "4b", "8b"], 24 * 2**30)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for the decoder test")
    def test_two_button_scores_use_last_real_position_and_correct_head_rows(self):
        import torch

        class Tokenizer:
            pad_token_id = 0

            def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, enable_thinking):
                if enable_thinking or tokenize or not add_generation_prompt or messages[0]["role"] != "user":
                    raise AssertionError("Wrong chat template settings")
                return messages[0]["content"]

            def encode(self, text, *, add_special_tokens):
                if text in ("0", "1", "A", "B"):
                    return ["01AB".index(text)]
                return [int(t) for t in text]

        def base(input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

        head = SimpleNamespace(weight=torch.tensor([[1.], [2.], [4.], [3.]]), bias=None)
        model = SimpleNamespace(model=base, get_output_embeddings=lambda: head,
                                config=SimpleNamespace(max_position_embeddings=8))
        batch = [cases.Case(s, "p", "s", str(i), "none", text, 0)
                 for i, (s, text) in enumerate([("H5", "3"), ("H6", "12"), ("H5", "1234"), ("H6", "1")])]
        for size in (1, 2, 3, 4):
            rows = inference.score(model, Tokenizer(), batch, size)
            self.assertEqual([r["logits"] for r in rows], [[3, 6], [8, 6], [4, 8], [4, 3]])
            self.assertEqual([r["predicted"] for r in rows], [1, 0, 1, 0])

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for the CLI test")
    def test_failure_cannot_publish_partial_results_or_overwrite(self):
        from contextlib import nullcontext
        with tempfile.TemporaryDirectory() as td, patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.is_bf16_supported", return_value=True), patch("torch.cuda.empty_cache"), \
                patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=16 * 2**30)), \
                patch.object(cli, "gpu_lock", return_value=nullcontext()), patch.object(cli, "run_model") as run:
            out = Path(td) / "report"
            run.side_effect = [([{"predicted": 1}], {}), ValueError("broken candidate")]
            with self.assertRaisesRegex(ValueError, "broken candidate"):
                cli.run({"baseline": None, "4b": None}, out, 1, self.items, {})
            self.assertFalse(list(Path(td).iterdir()))
            constant = [{"predicted": 0} for _ in self.items]
            run.side_effect = [(constant, {}), (constant, {})]
            report = cli.run({"baseline": None, "4b": None}, out, 1, self.items, {})
            self.assertIsNone(report["results"]["H6"]["candidate_for_retest"])
            self.assertEqual({p.name for p in out.iterdir()}, {"summary.json", "4b.jsonl", "baseline.jsonl"})
            with self.assertRaises(FileExistsError):
                cli.run({}, out, 1, self.items, {})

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
            (folder / "chat_template.jinja").unlink()
            # Missing pinned file raises ValueError
            with self.assertRaisesRegex(ValueError, "Missing pinned"):
                inference.verify_files(folder, dict(expected, **{"config.json": "0" * 64}))
            # Unexpected *.bin, nested *.safetensors, or unpinned index file fail
            for rel in ("pytorch_model.bin", "sub/extra.safetensors", "model.safetensors.index.json"):
                target = folder / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
                with self.assertRaises(ValueError):
                    inference.verify_files(folder, expected)
                target.unlink()

    def test_compare_rejects_bool_and_breaks_4b_8b_ties(self):
        good = [c.correct if c.condition != "none" else 0 for c in self.items]
        almost = list(good)
        for study in ("H5", "H6"):
            idx = next(i for i, c in enumerate(self.items) if c.study == study and c.condition == "full")
            almost[idx] = 1 - almost[idx]
        with self.assertRaises(ValueError):
            cases.compare(self.items, {"baseline": [0] * len(good), "4b": [bool(x) for x in good]})
        # Tie between 8b and 4b picks 4b even when 8b appears first
        tied = cases.compare(self.items, {"baseline": [0] * len(good), "8b": good, "4b": good})
        for study in ("H5", "H6"):
            self.assertEqual(tied[study]["candidate_for_retest"], "4b")
        # Strictly higher 8b beats 4b
        higher = cases.compare(self.items, {"baseline": [0] * len(good), "4b": almost, "8b": good})
        for study in ("H5", "H6"):
            self.assertEqual(higher[study]["candidate_for_retest"], "8b")

    def test_cli_rejects_empty_path_args(self):
        with self.assertRaises(SystemExit):
            cli.main(["--baseline", "", "--qwen4b", "b", "--out-dir", "c"])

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

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for the score guards test")
    def test_score_guards_and_tie_break(self):
        import torch

        class Tok:
            pad_token_id = 0
            eos_token_id = None

            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"]

            def encode(self, text, **kwargs):
                return ["01AB".index(text)] if text in "01AB" else [int(t) for t in text]

        def make_model(weight, bias=None, max_pos=8, hidden_fn=None):
            fn = hidden_fn or (lambda input_ids, **kw: SimpleNamespace(
                last_hidden_state=input_ids.float().unsqueeze(-1)))
            head = SimpleNamespace(weight=weight, bias=bias)
            return SimpleNamespace(model=fn, get_output_embeddings=lambda: head,
                                   config=SimpleNamespace(max_position_embeddings=max_pos))

        one = [cases.Case("H5", "p", "s", "0", "none", "1", 0)]
        # Tie break: equal logits -> 0
        tied = inference.score(make_model(torch.tensor([[2.], [2.], [0.], [0.]])), Tok(), one, 1)
        self.assertEqual(tied[0]["predicted"], 0)
        # Non-int pad token
        for bad_pad, bad_eos in ((None, None), (None, [1, 2]), (True, 1)):
            tok = Tok()
            tok.pad_token_id = bad_pad
            tok.eos_token_id = bad_eos
            with self.assertRaisesRegex(ValueError, "integer pad_token_id"):
                inference.score(make_model(torch.tensor([[1.], [2.], [0.], [0.]])), tok, one, 1)
        # Bias present
        with self.assertRaisesRegex(ValueError, "bias-free"):
            inference.score(make_model(torch.tensor([[1.], [2.], [0.], [0.]]), bias=torch.zeros(4)), Tok(), one, 1)
        # Exceeds max_position_embeddings
        with self.assertRaisesRegex(ValueError, "truncated"):
            inference.score(make_model(torch.tensor([[1.], [2.], [0.], [0.]]), max_pos=2),
                            Tok(), [cases.Case("H5", "p", "s", "0", "none", "123", 0)], 1)
        # Non-finite logits
        nan_fn = lambda input_ids, **kw: SimpleNamespace(
            last_hidden_state=torch.full((*input_ids.shape, 1), float("nan")))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            inference.score(make_model(torch.tensor([[1.], [2.], [0.], [0.]]), hidden_fn=nan_fn), Tok(), one, 1)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for the run_model guards test")
    def test_run_model_guards_template_dtype_and_vram(self):
        import torch

        def make_tok(tpl):
            return SimpleNamespace(
                chat_template=tpl, pad_token_id=0, eos_token_id=1,
                encode=lambda text, **kw: ["01AB".index(text)] if text in "01AB" else [1],
                apply_chat_template=lambda msgs, **kw: msgs[0]["content"],
            )

        with patch.object(inference, "verify_files"), \
                patch("torch.cuda.reset_peak_memory_stats"), \
                patch("torch.cuda.synchronize"), \
                patch("torch.cuda.get_device_name", return_value="fake"), \
                patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=100)):
            # Invalid chat_template fails BEFORE load_causal_lm
            for bad_tpl in (None, {"default": "x"}, ""):
                with patch.object(inference, "load_tokenizer", return_value=make_tok(bad_tpl)), \
                        patch.object(inference, "load_causal_lm") as load_lm:
                    with self.assertRaisesRegex(ValueError, "chat_template"):
                        inference.run_model("baseline", Path("."), [], 1)
                    load_lm.assert_not_called()

            # Non-BF16 parameter (even when first parameter is BF16) fails
            p1 = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
            p2 = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
            head = SimpleNamespace(weight=torch.zeros((4, 1), dtype=torch.bfloat16), bias=None)
            bad_model = SimpleNamespace(parameters=lambda: iter([p1, p2]),
                                        get_output_embeddings=lambda: head)
            with patch.object(inference, "load_tokenizer", return_value=make_tok("tpl")), \
                    patch.object(inference, "load_causal_lm",
                                 return_value=(bad_model, None, {"model_artifact_sha256": "x", "dtype": "bfloat16"})):
                with self.assertRaisesRegex(ValueError, "BF16"):
                    inference.run_model("baseline", Path("."), [], 1)

            # Peak reserved VRAM > 85% fails
            good_model = SimpleNamespace(
                parameters=lambda: iter([torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))]),
                get_output_embeddings=lambda: head,
            )
            with patch.object(inference, "load_tokenizer", return_value=make_tok("tpl")), \
                    patch.object(inference, "load_causal_lm",
                                 return_value=(good_model, None, {"model_artifact_sha256": "x", "dtype": "bfloat16"})), \
                    patch.object(inference, "score", return_value=[]), \
                    patch("torch.cuda.max_memory_reserved", return_value=86):
                with self.assertRaisesRegex(RuntimeError, "85%"):
                    inference.run_model("baseline", Path("."), [], 1)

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
            # Broken symlink check via Path.is_symlink
            sym_out = Path(td) / "broken_link"
            with patch.object(Path, "is_symlink", autospec=True,
                              side_effect=lambda p: p == sym_out):
                with self.assertRaises(FileExistsError):
                    cli.run({}, sym_out, 1, self.items, {})

    def test_diagnostic_arms_balance_swap_and_isolation(self):
        from collections import Counter
        from experiments.model_screening import diagnostics

        with patch.object(diagnostics.d5, "generate_dataset", wraps=diagnostics.d5.generate_dataset) as make5, \
                patch.object(diagnostics.d6, "generate_all_splits", wraps=diagnostics.d6.generate_all_splits) as make6:
            arms, digests = diagnostics.build_diagnostic_arms()
        self.assertEqual(make5.call_args.kwargs["config"]["eval_pairs"], 0)
        self.assertEqual(make6.call_args.kwargs["split_sizes"], {"dev": 128})
        expected_arms = {
            "h5_explicit_isolated", "h5_explicit_swapped", "h5_full_swapped", "h5_explicit_arabic",
            "h5_single_route_presence", "h5_route1_vs_route2_exclusive", "h5_single_bridge_shared",
            "h6_explicit_swapped", "h6_explicit_clause_order_swapped", "h6_full_swapped",
            "h6_explicit_isolated_membership", "h6_explicit_isolated_membership_swapped",
            "h6_one_hop_b_lookup", "h6_one_hop_a_lookup", "h6_mid_bridge_plus_f_membership",
        }
        self.assertEqual(set(arms), expected_arms)
        self.assertEqual(set(digests), expected_arms)
        # Swap symmetry on isolated H6 membership
        for orig, sw in zip(arms["h6_explicit_isolated_membership"],
                            arms["h6_explicit_isolated_membership_swapped"]):
            self.assertEqual((orig.parent, orig.question, orig.true_is_yes),
                             (sw.parent, sw.question, sw.true_is_yes))
            self.assertEqual(orig.correct, 1 - sw.correct)
            self.assertEqual(orig.yes_button, 1 - sw.yes_button)
            self.assertNotIn("対応表（区画から橋）", orig.prompt)
            self.assertNotIn("初回の説明", orig.prompt)
            self.assertIn("最終の説明:", orig.prompt)
        # Clause-order swap changes only instruction clause order while preserving answers/buttons
        h6_explicit = [c for c in self.items if c.study == "H6" and c.condition == "explicit"]
        for orig, cl in zip(h6_explicit, arms["h6_explicit_clause_order_swapped"]):
            self.assertEqual((orig.parent, orig.question, orig.correct),
                             (cl.parent, cl.question, cl.correct))
            self.assertNotEqual(orig.prompt, cl.prompt)
            self.assertIn("いいえなら ", cl.prompt)
            self.assertLess(cl.prompt.index("いいえなら "), cl.prompt.index("はいなら "))
        # Isolated H5 explicit keeps only 1 area sentence
        for c in arms["h5_explicit_isolated"]:
            self.assertEqual(c.prompt.count("区画の共通橋の本数は"), 1)
        for c in arms["h5_explicit_arabic"]:
            self.assertEqual(c.prompt.count("区画の共通橋の本数は「"), 1)
            self.assertTrue(any(d in c.prompt for d in ("「0本」", "「1本」", "「2本」")))
        # Swapped H5 explicit flips buttons relative to base cases
        h5_explicit = [c for c in self.items if c.study == "H5" and c.condition == "explicit"]
        for orig, sw in zip(h5_explicit, arms["h5_explicit_swapped"]):
            self.assertEqual((orig.parent, orig.question), (sw.parent, sw.question))
            self.assertEqual(orig.correct, 1 - sw.correct)
        # Within-area route1 vs route2 exclusive negatives actually appear in route 2 of same area
        for c in arms["h5_route1_vs_route2_exclusive"]:
            self.assertIn("経路1に橋", c.prompt)
        # (idx // 2) % 2 balances (shared=1 vs 2) x (yes_button=0 vs 1) at 32/32/32/32 per parent
        for arm_name in ("h5_single_route_presence", "h5_route1_vs_route2_exclusive", "h5_single_bridge_shared"):
            by_parent = {}
            for c in arms[arm_name]:
                by_parent.setdefault(c.parent, []).append(c)
            # Determine shared count bucket from the parent's prompt in h5_single_route_presence
            combo = Counter()
            for pid, grp in by_parent.items():
                area = grp[0].prompt.split("質問: ")[1].split("区画について")[0]
                lines = {ln.split(": ")[0]: set(ln.split(": ")[1].split(" -> "))
                         for ln in grp[0].prompt.split("届いた情報:\n")[1].split("\n\n")[0].splitlines()}
                n_shared = len(lines[f"{area}区画 経路1"] & lines[f"{area}区画 経路2"])
                combo[(n_shared, grp[0].yes_button)] += 1
            self.assertEqual(combo, {(1, 0): 32, (1, 1): 32, (2, 0): 32, (2, 1): 32})
        # H6 1-hop arms balance yes_button 4/4 inside every stratum (s00..s15)
        data6 = diagnostics.d6.generate_all_splits(
            split_sizes={"dev": diagnostics.N_PARENTS},
            seeds=dict(diagnostics.d6.DEFAULT_SEEDS, dev=diagnostics.SEEDS["H6"]),
        )["dev"]
        strata6 = {p.parent_id: p.stratum for p in data6.parents}
        for arm_name in ("h6_one_hop_b_lookup", "h6_one_hop_a_lookup"):
            seen_p = {}
            sc = Counter()
            for c in arms[arm_name]:
                if c.parent in seen_p:
                    continue
                seen_p[c.parent] = c.yes_button
                sc[(strata6[c.parent], c.yes_button)] += 1
            self.assertEqual(len(sc), 32)
            self.assertEqual(set(sc.values()), {4})

    def test_diagnostic_publication_rolls_back_and_retries(self):
        import errno
        import json
        from experiments.model_screening import diagnostics

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "summary.json"
            rows = Path(td) / "other" / "rows.jsonl"
            rows.parent.mkdir()
            publish = diagnostics._publish_diagnostics
            link = diagnostics.os.link

            def fail_summary(source, target):
                if target == out:
                    self.assertTrue(rows.is_file())
                    raise OSError(errno.ENOTSUP, "unsupported")
                link(source, target)

            with patch.object(diagnostics.os, "link", fail_summary):
                with self.assertRaisesRegex(OSError, "hard links"):
                    publish({}, [{}], out, rows)
            self.assertEqual(list(Path(td).rglob("*")), [rows.parent])
            publish({"ok": True}, [{"x": 1}], out, rows)
            self.assertEqual(json.loads(out.read_text()), {"ok": True})
            self.assertEqual(json.loads(rows.read_text()), {"x": 1})

            # Neither a newly occupied target nor a replacement belongs to us.
            out.unlink()
            with self.assertRaises(FileExistsError):
                publish({}, [], out, rows)
            self.assertEqual(json.loads(rows.read_text()), {"x": 1})
            self.assertFalse(out.exists())
            rows.unlink()
            out.write_text("earlier")
            with self.assertRaises(FileExistsError):
                publish({}, [], out, rows)
            self.assertEqual(out.read_text(), "earlier")
            self.assertFalse(rows.exists())

            def replace_rows_before_failure(source, target):
                if target == out:
                    rows.unlink()
                    rows.write_text("replacement")
                link(source, target)

            with patch.object(diagnostics.os, "link", replace_rows_before_failure):
                with self.assertRaises(FileExistsError):
                    publish({}, [], out, rows)
            self.assertEqual(rows.read_text(), "replacement")

    def test_publish_interrupt_locking_and_hardlink_preflight(self):
        import errno
        import json
        import threading
        import time
        from experiments.model_screening import diagnostics

        # (a) KeyboardInterrupt right after out_path is linked preserves both files.
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "summary.json"
            rows = Path(td) / "rows.jsonl"
            real_link = diagnostics.os.link

            def interrupt_after_summary(source, target):
                real_link(source, target)
                if target == out:
                    raise KeyboardInterrupt("after summary link")

            with patch.object(diagnostics.os, "link", interrupt_after_summary):
                with self.assertRaises(KeyboardInterrupt):
                    diagnostics._publish_diagnostics({"ok": True}, [{"x": 1}], out, rows)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), {"ok": True})
            self.assertEqual(json.loads(rows.read_text(encoding="utf-8")), {"x": 1})

        # (b) KeyboardInterrupt before out_path is linked removes our rows file.
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "summary.json"
            rows = Path(td) / "rows.jsonl"
            real_link = diagnostics.os.link

            def interrupt_before_summary(source, target):
                if target == out:
                    self.assertTrue(rows.is_file())
                    raise KeyboardInterrupt("before summary link")
                real_link(source, target)

            with patch.object(diagnostics.os, "link", interrupt_before_summary):
                with self.assertRaises(KeyboardInterrupt):
                    diagnostics._publish_diagnostics({"ok": True}, [{"x": 1}], out, rows)
            self.assertFalse(out.exists())
            self.assertFalse(rows.exists())

        # (b2) KeyboardInterrupt right after rows_path is linked removes our rows file.
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "summary.json"
            rows = Path(td) / "rows.jsonl"
            real_link = diagnostics.os.link

            def interrupt_after_rows(source, target):
                real_link(source, target)
                if target == rows:
                    raise KeyboardInterrupt("after rows link")

            with patch.object(diagnostics.os, "link", interrupt_after_rows):
                with self.assertRaises(KeyboardInterrupt):
                    diagnostics._publish_diagnostics({"ok": True}, [{"x": 1}], out, rows)
            self.assertFalse(out.exists())
            self.assertFalse(rows.exists())

        # (c) Concurrent calls to _publish_diagnostics are serialized and place no lockfile in output dir.
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "summary.json"
            rows = Path(td) / "rows.jsonl"
            real_link = diagnostics.os.link
            state_lock = threading.Lock()
            active = 0
            max_active = 0
            outcomes = []

            def serialized_link(source, target):
                nonlocal active, max_active
                with state_lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.05)
                    real_link(source, target)
                finally:
                    with state_lock:
                        active -= 1

            def worker(idx):
                try:
                    diagnostics._publish_diagnostics({"worker": idx}, [{"w": idx}], out, rows)
                    outcomes.append("ok")
                except FileExistsError:
                    outcomes.append("exists")

            with patch.object(diagnostics.os, "link", serialized_link):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            self.assertEqual(max_active, 1)
            self.assertEqual(sorted(outcomes), ["exists", "ok"])
            self.assertEqual({p.name for p in Path(td).iterdir()}, {"summary.json", "rows.jsonl"})

        # (d) Hard-link preflight failure stops run_diagnostics before gpu_lock.
        if HAS_TORCH:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "diag.json"
                rows = Path(td) / "diag_rows.jsonl"
                with patch("torch.cuda.is_available", return_value=True), \
                        patch("torch.cuda.is_bf16_supported", return_value=True), \
                        patch.object(diagnostics.os, "link",
                                     side_effect=OSError(errno.ENOTSUP, "unsupported")), \
                        patch.object(diagnostics, "gpu_lock") as lock:
                    with self.assertRaisesRegex(OSError, "hard links"):
                        diagnostics.run_diagnostics({"baseline": Path(".")}, out, 1, rows_out_path=rows)
                    lock.assert_not_called()

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for calibration stats test")
    def test_diagnostic_calibration_stats_and_guards(self):
        import gc
        import weakref
        import torch
        from contextlib import nullcontext
        from experiments.model_screening import diagnostics

        class DummyTok:
            pad_token_id = 0
            eos_token_id = 0
            chat_template = "tpl"

            def decode(self, ids, skip_special_tokens=False):
                return {0: "0", 1: "1", 2: "X", 3: "Y"}[ids[0]]

            def apply_chat_template(self, msgs, **kw):
                return msgs[0]["content"]

            def encode(self, text, **kw):
                return ["01AB".index(text)] if text in "01AB" else [1]

        logits = torch.tensor([[10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 10.0, 0.0]])
        stats = diagnostics.compute_calibration_stats(logits, [0, 1], DummyTok(), top_k=3)
        self.assertEqual(stats["prompts"], 2)
        self.assertAlmostEqual(stats["top1_in_valid_buttons_rate"], 0.5)
        self.assertGreater(stats["max_valid_button_prob_mass"], 0.99)
        self.assertLess(stats["min_valid_button_prob_mass"], 0.01)
        self.assertEqual({t["text"] for t in stats["top_tokens"]}, {"0", "X"})

        # Same resolved --out and --rows-out fails with ValueError BEFORE acquiring gpu_lock
        with tempfile.TemporaryDirectory() as td:
            same = Path(td) / "diag.json"
            with patch.object(diagnostics, "gpu_lock") as lock:
                with self.assertRaisesRegex(ValueError, "must differ"):
                    diagnostics.run_diagnostics({"baseline": Path(".")}, same, 1, rows_out_path=same)
                lock.assert_not_called()

        # Existing --out or --rows-out fails BEFORE acquiring gpu_lock
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "diag.json"
            rows = Path(td) / "diag_rows.jsonl"
            out.write_text("{}", encoding="utf-8")
            with patch.object(diagnostics, "gpu_lock") as lock:
                with self.assertRaises(FileExistsError):
                    diagnostics.run_diagnostics({"baseline": Path(".")}, out, 1, rows_out_path=rows)
                lock.assert_not_called()
            out.unlink()
            rows.write_text("", encoding="utf-8")
            with patch.object(diagnostics, "gpu_lock") as lock:
                with self.assertRaises(FileExistsError):
                    diagnostics.run_diagnostics({"baseline": Path(".")}, out, 1, rows_out_path=rows)
                lock.assert_not_called()

        # Verify by_yes_button, unique_prompts, and two_button_vs_full_vocab_disagree_count
        class FakeHead(torch.nn.Module):
            def __init__(self, w):
                super().__init__()
                self.weight = torch.nn.Parameter(w)
                self.bias = None

            def forward(self, x):
                # Force opposite tie-break between dot-product and full-vocab call on item 0
                out = x @ self.weight.t()
                out = out.clone()
                out[0, 0] = -1.0
                out[0, 1] = 1.0
                return out

        fake_head = FakeHead(torch.tensor([[1.0], [1.0], [0.0], [0.0]]))
        fake_model = SimpleNamespace(
            model=lambda input_ids, **kw: SimpleNamespace(
                last_hidden_state=torch.ones((*input_ids.shape, 1))
            ),
            get_output_embeddings=lambda: fake_head,
            config=SimpleNamespace(max_position_embeddings=8),
            parameters=lambda: iter([fake_head.weight]),
        )
        items = [
            diagnostics.DiagCase("a", "H5", "p0", "q0", "same", 0, 0, True),
            diagnostics.DiagCase("a", "H5", "p0", "q1", "same", 1, 0, False),
        ]
        summ, _, ser = diagnostics._score_diag_batch(fake_model, DummyTok(), items, 2, "baseline")
        self.assertEqual(summ["unique_prompts"], 1)
        self.assertEqual(summ["two_button_vs_full_vocab_disagree_count"], 1)
        self.assertEqual(summ["by_yes_button"]["yes_at_0_true_yes"], {"correct": 1, "total": 1, "accuracy": 1.0})
        self.assertEqual(summ["by_yes_button"]["yes_at_0_true_no"], {"correct": 0, "total": 1, "accuracy": 0.0})
        self.assertEqual(len(ser), 2)
        self.assertEqual(ser[0]["predicted"], 0)
        self.assertEqual(ser[0]["full_vocab_btn_pred"], 1)

        # Verify compute_calibration_stats uses supplied per-row valid_masses directly
        supplied = diagnostics.compute_calibration_stats(logits, [0, 1], DummyTok(), top_k=3, valid_masses=[0.25, 0.75])
        self.assertEqual(supplied["min_valid_button_prob_mass"], 0.25)
        self.assertEqual(supplied["max_valid_button_prob_mass"], 0.75)
        self.assertEqual(supplied["mean_valid_button_prob_mass"], 0.5)
        self.assertEqual(supplied["median_valid_button_prob_mass"], 0.5)

        # Explicit GenerationConfig empty lists override GenerationMixin defaults via _prepare_generation_config
        from transformers import GenerationConfig, GenerationMixin
        captured = {}
        class GenModel(GenerationMixin):
            def __init__(self):
                self.generation_config = GenerationConfig(
                    repetition_penalty=1.1, suppress_tokens=[1, 2],
                    begin_suppress_tokens=[3], do_sample=True,
                )
                self.config = SimpleNamespace(is_encoder_decoder=False)
            def get_output_embeddings(self):
                return SimpleNamespace(weight=torch.zeros((4, 1)))
            def generate(self, **kwargs):
                captured.update(kwargs)
                return torch.cat([kwargs["input_ids"], torch.tensor([[2]])], dim=1)
        sample_c = diagnostics.DiagCase("h", "H6", "p0", "q0", "x", 0, 0, True)
        gr = diagnostics._run_greedy_sample(GenModel(), DummyTok(), [sample_c], [(sample_c, 0, [1.0, 0.0])], 16)
        cfg = captured["generation_config"]
        self.assertEqual(cfg.repetition_penalty, 1.0)
        self.assertEqual(cfg.suppress_tokens, [])
        self.assertEqual(cfg.begin_suppress_tokens, [])
        self.assertFalse(cfg.do_sample)
        self.assertEqual(gr["generation_config"]["repetition_penalty"], 1.0)
        self.assertEqual(gr["generation_config"]["suppress_tokens"], [])
        self.assertEqual(gr["generation_config"]["begin_suppress_tokens"], [])

        # Simulate both generation APIs regardless of the installed version.
        class LegacyDefaults(GenModel):
            def _prepare_generation_config(self, config, use_model_defaults=None):
                return (config if use_model_defaults is False else self.generation_config), {}

        class CurrentDefaults(GenModel):
            def _prepare_generation_config(self, config):
                return config, {}

        for model_cls in (LegacyDefaults, CurrentDefaults):
            captured.clear()
            result = diagnostics._run_greedy_sample(
                model_cls(), DummyTok(), [sample_c], [(sample_c, 0, [1.0, 0.0])], 16
            )
            self.assertFalse(result["generation_config"]["do_sample"])
            if model_cls is LegacyDefaults:
                self.assertIs(captured["use_model_defaults"], False)
            else:
                self.assertNotIn("use_model_defaults", captured)

        # _diagnose_single_model releases head/model on return (weakref check)
        holder = []
        def make_lm(*args, **kw):
            h = FakeHead(torch.zeros((4, 1), dtype=torch.bfloat16))
            m = SimpleNamespace(
                model=lambda input_ids, **kw: SimpleNamespace(
                    last_hidden_state=torch.zeros((*input_ids.shape, 1), dtype=torch.bfloat16)
                ),
                get_output_embeddings=lambda: h,
                config=SimpleNamespace(max_position_embeddings=8),
                parameters=lambda: iter([h.weight]),
            )
            holder.append(weakref.ref(h))
            return m, None, {"model_artifact_sha256": "x", "dtype": "bfloat16"}
        with patch.object(diagnostics, "verify_files"), \
                patch.object(diagnostics, "load_tokenizer", return_value=DummyTok()), \
                patch.object(diagnostics, "load_causal_lm", side_effect=make_lm), \
                patch("torch.cuda.reset_peak_memory_stats"), \
                patch("torch.cuda.synchronize"), \
                patch("torch.cuda.max_memory_reserved", return_value=1), \
                patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=100)):
            diagnostics._diagnose_single_model("baseline", Path("."), {}, {}, 1)
        gc.collect()
        self.assertIsNone(holder[0]())

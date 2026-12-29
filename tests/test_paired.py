"""Development-only replay and button-mapping checks without a model."""
from pathlib import Path
import tempfile
import unittest

from experiments.model_screening import paired


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.left, self.right = [], []
        for parent in ("p", "q"):
            for truth in (False, True):
                for yes, target in enumerate((self.left, self.right)):
                    correct = yes if truth else 1 - yes
                    # Both runs predict 0. Only p has a larger margin on the correct side.
                    strength = 2 if parent == "p" and correct == 0 else 1
                    target.append(dict(study="H5", parent=parent, question=str(truth),
                                       true_is_yes=truth, yes_button=yes, correct_button=correct,
                                       predicted=0, logits=[strength, 0]))

    def test_join_ignores_order_and_keeps_parent_pairs(self):
        result = paired.analyze_pair(self.left, self.right[::-1])
        self.assertEqual(result["parents"], 2)
        self.assertEqual(result["semantic_agreement"], 0)
        self.assertEqual(result["ties"], 2)
        self.assertEqual(result["averaged_margin_accuracy"], 0.75)
        self.assertEqual(result["delta_vs_mean"], {"mean": 0.25, "lower95": 0, "upper95": 0.5})

    def test_rejects_mismatched_or_invalid_pairs(self):
        for invalid in (self.left, self.right[:-1], self.right + self.right[:1]):
            with self.assertRaises(ValueError):
                paired.analyze_pair(self.left, invalid)
        for change in (dict(logits=[float("inf"), 0]), dict(logits=[0, 1]),
                       dict(correct_button=False), dict(true_is_yes=True),
                       dict(study="H6"), dict(question="missing")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                paired.analyze_pair(self.left, [dict(self.right[0], **change), *self.right[1:]])

    def test_rejects_altered_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "diagnostics_v2_rows.jsonl").write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "diagnostics rows"):
                paired.replay(root)

    def test_rejects_altered_diagnostic_arm_digest(self):
        from unittest.mock import patch

        arms, hashes = paired.build_diagnostic_arms()
        bad_hashes = dict(hashes)
        first_key = next(iter(bad_hashes))
        bad_hashes[first_key] = "0" * 64
        with patch.object(paired, "build_diagnostic_arms", return_value=(arms, bad_hashes)):
            with self.assertRaisesRegex(ValueError, "Diagnostic arm digest mismatch"):
                paired.replay()

    def test_replay_committed_rows_with_windows_line_endings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            name = "diagnostics_v2_rows.jsonl"
            data = (paired.SOURCE / name).read_bytes().replace(b"\r\n", b"\n")
            (root / name).write_bytes(data.replace(b"\n", b"\r\n"))
            report = paired.replay(root)
        self.assertFalse(report["gate_verdict_allowed"])
        self.assertEqual(report["rows"], 9728)
        for model in ("baseline", "4b"):
            for pair in paired.PAIRS:
                stats = report["models"][model][pair]
                self.assertEqual((stats["questions"], stats["parents"], stats["ties"]), (256, 128, 0))
        four = report["models"]["4b"]
        self.assertEqual(four["h5_full"]["semantic_agreement"], 51 / 256)
        self.assertEqual(four["h5_full"]["both_correct"], 38 / 256)
        self.assertEqual(four["h5_explicit"]["averaged_margin_accuracy"], 246 / 256)
        self.assertEqual(four["h6_explicit"]["averaged_margin_accuracy"], 0.5)
        self.assertLess(four["h6_explicit_isolated_membership"]["delta_vs_mean"]["upper95"], 0)


if __name__ == "__main__":
    unittest.main()

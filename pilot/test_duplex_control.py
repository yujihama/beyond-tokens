"""Tests for the deterministic three-message control."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import duplex_control as dc
else:
    import duplex_control as dc


class DuplexTests(unittest.TestCase):
    def test_seed_and_distributions(self):
        cases = dc.parents()
        self.assertEqual(len(cases), 512)
        self.assertEqual(cases, dc.parents())
        for p in cases:
            self.assertEqual(sorted(p.f), list(dc.LABELS))
            self.assertEqual(sorted(p.g), list(dc.LABELS))
            self.assertIn(p.s, dc.LABELS)
            self.assertIn(p.t, dc.LABELS)

    def test_example_and_payloads(self):
        example = dc.example()
        self.assertEqual(example["messages"], (2, 9, 5))
        self.assertIs(example["answer"], True)
        self.assertIs(example["counted_in_trials"], False)
        trials = dc.parents()
        for p, donor in zip(trials, trials[1:] + trials[:1]):
            replacement = donor.g[donor.s]
            packets, parts, _ = dc.exchange(p, replacement)
            for name, payload in packets.items():
                self.assertEqual(4 * len(payload), dc.BITS[name])
                self.assertTrue(all(0 <= v < 16 for v in payload))
            for name, reply in (("duplex", p.g[p.s]), ("precommitted", p.g[p.t]),
                                ("zero", 0), ("replaced", replacement)):
                self.assertEqual(packets[name], (p.s, reply, p.f[reply]))
                self.assertEqual(parts[name], p.f[reply])
            for name in ("one_way_japanese", "one_way_full"):
                self.assertEqual(parts[name], p.f[p.g[p.s]])
            self.assertEqual(packets["one_way_partial"], (p.s, p.f[0], p.f[1]))
            expected = p.f[p.g[p.s]] if p.g[p.s] < 2 else None
            self.assertEqual(parts["one_way_partial"], expected)

    def test_answer_unknown(self):
        self.assertIsNone(dc.classify(None, {0, 1}))
        self.assertIs(dc.classify(0, {0, 1}), True)
        self.assertIs(dc.classify(2, {0, 1}), False)
        summary = dc.run()["protocols"]["one_way_partial"]
        self.assertEqual(summary["answered"], 66)
        self.assertEqual(summary["abstained"], 446)
        self.assertEqual(summary["accuracy_answered"], 1.0)

    def test_all_messages_precede_questions(self):
        observed = []
        send, score, sample = dc.exchange, dc.reference, dc.random.Random.sample

        def log_exchange(*args):
            observed.append("exchange")
            return send(*args)

        def log_sample(rng, population, k):
            if k == dc.N // 2:
                observed.append("question")
            return sample(rng, population, k)

        def log_score(p, subset):
            self.assertEqual(len(subset), 8)
            self.assertEqual(score(p, subset), p.f[p.g[p.s]] in subset)
            return score(p, subset)

        with patch.object(dc, "exchange", log_exchange), \
             patch.object(dc.random.Random, "sample", log_sample), \
             patch.object(dc, "reference", log_score), \
             patch.object(dc, "example", lambda: None):
            dc.run()
        self.assertEqual(observed, ["exchange"] * 512 + ["question"] * 512)

    def test_reject_broken_japanese(self):
        f = dc.LABELS
        text = dc.japanese(2, f)
        self.assertEqual(dc.parse_japanese(text), (2, f))
        for bad in (text[:-1], text.replace("橋1に", "橋2に"),
                    text.replace("部品1が", "部品2が"), text + "追加です。"):
            with self.assertRaises(ValueError):
                dc.parse_japanese(bad)

    def test_reproducible_summary(self):
        path = Path(__file__).with_name("duplex_results.json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved, json.loads(dc.render()))
        for name in ("duplex", "one_way_full", "one_way_japanese"):
            self.assertEqual(saved["protocols"][name]["correct"], 512)
            self.assertEqual(saved["protocols"][name]["exact_part"], 512)
        self.assertEqual(saved["inverse_checks_passed"], 512)
        self.assertEqual(saved["japanese_roundtrips"], 512)


if __name__ == "__main__":
    unittest.main()

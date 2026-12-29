"""CPU-only unit tests for V5-03 through V5-05 helpers and summary verification."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from experiments.vision import v5_study as v5

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _mk_oracle(r: str, b: str, c: str, d: str) -> dict:
    vals_map = {"top_left": 0.9, "top_right": 0.4, "bottom_left": 0.2, "bottom_right": 0.1}
    out = {}
    for feat, win in zip(v5.FEATURES, (r, b, c, d)):
        vals = {q: (vals_map["top_left"] if q == win else 0.15) for q in v5.QUADRANTS}
        out[feat] = {"values": vals, "argmax": win, "tie": False, "top1_minus_top2": 0.75}
    return out


class VisionV5Tests(unittest.TestCase):
    def test_cyclic_four_option_debiasing_and_ties(self):
        # Unanimous semantic winner top_left across all 4 cyclic shifts.
        # At shift p, top_left sits at symbol index (0 - p) % 4.
        vecs = []
        for p in range(4):
            v = [0.0, 0.0, 0.0, 0.0]
            v[(0 - p) % 4] = 5.0
            vecs.append(v)
        res = v5.score_cyclic_shifts(vecs, "top_left")
        self.assertEqual(res["score"], 1.0)
        self.assertEqual(res["p0_score"], 1.0)
        self.assertEqual(res["flip_rate"], 0.0)
        self.assertEqual(res["pred_quadrant"], "top_left")
        self.assertFalse(res["tied"])

        # Symbol-locked A bias cancels to exact 4-way tie (score = 1/4).
        bias = v5.score_cyclic_shifts([[3.0, 0.0, 0.0, 0.0]] * 4, "top_right")
        self.assertEqual(bias["score"], 0.25)
        self.assertTrue(bias["tied"])
        self.assertIsNone(bias["pred_quadrant"])
        self.assertEqual(bias["flip_rate"], 1.0)

        # Prompt format check.
        prompt, sym_map = v5.build_feature_question("redness", 1)
        self.assertTrue(prompt.endswith(v5.ANSWER_INSTRUCTION))
        self.assertEqual(sym_map, {"A": "top_right", "B": "bottom_left", "C": "bottom_right", "D": "top_left"})

    def test_utf8_byte_boundary_truncation(self):
        text = "あいうえおabc"  # each JP char is 3 bytes
        out, n_bytes = v5.truncate_utf8_bytes(text, 7)
        self.assertEqual(out, "あい")
        self.assertEqual(n_bytes, 6)
        self.assertLessEqual(n_bytes, 7)
        full, full_b = v5.truncate_utf8_bytes(text, 520)
        self.assertEqual(full, text)
        self.assertEqual(full_b, len(text.encode("utf-8")))
        with self.assertRaises(ValueError):
            v5.truncate_utf8_bytes(text, -1)

    def test_audit_japanese_text_facts(self):
        oracle = _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")
        good = (
            "最も赤みが大きいのは左上です。"
            "右上は最も明るいです。"
            "左下は明暗差が0.90あります。"
        )
        res = v5.audit_japanese_text_facts(good, oracle)
        self.assertEqual(res["reader"], "automated_rule_reader_not_human")
        self.assertFalse(res["unparseable"])
        self.assertEqual(res["comparative_claims"], 2)
        self.assertEqual(res["comparative_correct"], 2)
        self.assertEqual(res["numeric_claims"], 1)
        self.assertEqual(res["numeric_correct"], 1)
        self.assertEqual(res["fact_recovery_rate"], 0.75)

        empty = v5.audit_japanese_text_facts("穏やかな風景の写真です。", oracle)
        self.assertTrue(empty["unparseable"])
        self.assertEqual(empty["extracted_claims"], 0)
        self.assertEqual(empty["fact_recovery_rate"], 0.0)

        # Bare "1" in counters like "1枚" / "1つ" must not be misread as numeric estimate 1.0.
        counters = v5.audit_japanese_text_facts("左上の赤みが強い1枚の写真で、1つ建物があります。", oracle)
        self.assertEqual(counters["numeric_claims"], 0)

    def test_build_slot_receiver_ids_uses_chat_template(self):
        from types import SimpleNamespace

        class FakeTok:
            def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True):
                return f"<|user|>{chat[0]['content']}<|end|><|assistant|>"

            def encode(self, text, add_special_tokens=False):
                return [ord(ch) % 50 + 10 for ch in text]

        cfg = SimpleNamespace(image_token_id=999, video_token_id=998)
        ids, s0, s1 = v5._build_slot_receiver_ids(FakeTok(), cfg, 77, 16, "質問")
        self.assertEqual(s1 - s0, 16)
        self.assertEqual(ids[s0:s1], [77] * 16)
        self.assertNotIn(999, ids)
        self.assertNotIn(998, ids)
        self.assertEqual(ids.count(77), 16)
        with self.assertRaisesRegex(ValueError, "SLOT_MARKER"):
            v5._build_slot_receiver_ids(FakeTok(), cfg, 77, 16, f"質問 {v5.SLOT_MARKER}")

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch required")
    def test_extend_mm_token_type_ids(self):
        import torch

        mm = torch.tensor([[0, 1, 1, 0]], dtype=torch.long)
        ext = v5._extend_mm_token_type_ids(mm, 7)
        self.assertEqual(tuple(ext.shape), (1, 7))
        self.assertEqual(ext.tolist(), [[0, 1, 1, 0, 0, 0, 0]])
        with self.assertRaises(ValueError):
            v5._extend_mm_token_type_ids(mm, 3)

    def test_parent_disjointness_and_donor_map(self):
        o = _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")
        entries = [
            {"child_id": "p1_0", "parent_id": "p1", "split": "train", "stratum": "indoor", "oracles": o, "srgb_448_sha256": "a", "raw_file_sha256": "r1", "wikimedia_pageid": 1},
            {"child_id": "p1_1", "parent_id": "p1", "split": "train", "stratum": "indoor", "oracles": o, "srgb_448_sha256": "b", "raw_file_sha256": "r1", "wikimedia_pageid": 1},
            {"child_id": "p2_0", "parent_id": "p2", "split": "train", "stratum": "street", "oracles": o, "srgb_448_sha256": "c", "raw_file_sha256": "r2", "wikimedia_pageid": 2},
            {"child_id": "p3_0", "parent_id": "p3", "split": "dev", "stratum": "nature", "oracles": o, "srgb_448_sha256": "d", "raw_file_sha256": "r3", "wikimedia_pageid": 3},
        ]
        info = v5.validate_parent_disjointness(entries)
        self.assertEqual(info["parents_by_split"], {"dev": 1, "train": 2})
        self.assertTrue(all(c == 0 for c in info["cross_split_overlaps"].values()))

        donors = v5.build_cross_parent_donor_map([e for e in entries if e["split"] == "train"])
        self.assertEqual(donors["p1_0"], "p2_0")
        self.assertEqual(donors["p1_1"], "p2_0")
        self.assertIn(donors["p2_0"], {"p1_0", "p1_1"})

        # Cross-split parent_id leak rejected.
        bad = list(entries) + [dict(entries[0], child_id="p1_leak", split="dev", srgb_448_sha256="z", raw_file_sha256="rz", wikimedia_pageid=99)]
        with self.assertRaisesRegex(ValueError, "parent_id"):
            v5.validate_parent_disjointness(bad)

        # Cross-split raw_file_sha256 leak rejected.
        bad_sha = list(entries) + [dict(entries[0], child_id="p9_0", parent_id="p9", split="dev", srgb_448_sha256="z", wikimedia_pageid=99)]
        with self.assertRaisesRegex(ValueError, "raw_file_sha256"):
            v5.validate_parent_disjointness(bad_sha)

    def test_progressive_greedy_equivalence_mock(self):
        target = list(range(1, 700)) + [999]  # EOS=999 at token 700 (hits in stage 2: 2048)

        def step_fn(state, delta, eos_ids):
            pos = 0 if state is None else state
            chunk = target[pos:pos + delta]
            if 999 in chunk:
                chunk = chunk[:chunk.index(999) + 1]
                return pos + len(chunk), chunk, "eos"
            return pos + len(chunk), chunk, "max_new_tokens"

        got, stop, calls = v5.progressive_greedy_generate(
            step_fn, None, stages=(512, 2048, 8192), eos_token_ids=(999,)
        )
        self.assertEqual(got, target)
        self.assertEqual(stop, "eos")
        self.assertEqual(calls, 2)

    @unittest.skipUnless(HAS_NUMPY, "NumPy required for PCA/quantization and verify tests")
    def test_train_only_pca_quant_exact_bytes(self):
        import numpy as np

        rng = np.random.default_rng(7)
        train_vecs = rng.normal(size=(24, 16, 160)).astype(np.float32)
        test_vecs = rng.normal(size=(4, 16, 160)).astype(np.float32)
        for k_dim, exp_bytes in ((32, 520), (128, 2056)):
            codec = v5.fit_train_pca_quant_codec(train_vecs, k_dim)
            _, _, pkts, stats = v5.apply_pca_quant_codec(test_vecs, codec)
            self.assertEqual(len(pkts), 4)
            self.assertTrue(all(len(p) == exp_bytes for p in pkts))
            self.assertGreater(stats["mean_cosine"], 0.4 if k_dim == 32 else 0.7)
            deq = v5.dequantize_uint8_packet(pkts[0])
            self.assertEqual(deq.shape, (16, k_dim))
            with self.assertRaises(ValueError):
                v5.dequantize_uint8_packet(pkts[0][:-1])

    @unittest.skipUnless(HAS_NUMPY, "NumPy required for bootstrap verify fixture")
    def test_verify_v5_summary_round_trip_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            td = Path(temp)
            models = json.loads((Path(__file__).resolve().parents[1] / "experiments" / "vision" / "models.json").read_text(encoding="utf-8"))
            rows = []
            arms = [
                "none_text", "decoder_1layer_4x4_linear", "decoder_1layer_4x4_swapped",
                "vision_merger_4x4_linear", "free_ja_32", "free_ja_256", "free_ja_8192",
                "free_ja_256_embed_linear", "free_ja_bytes_520", "free_ja_bytes_2056",
                "structured_ja_bytes_520", "structured_ja_bytes_2056",
                "quant_32_linear", "quant_128_linear",
            ]
            strata_names = ("indoor", "street", "nature")
            for i in range(12):
                r = {"parent_id": f"P{i:02}", "stratum": strata_names[i % 3]}
                for a in arms:
                    val = (1.0 / 3.0) if (i == 0 and a == "none_text") else (
                        0.85 if a in ("decoder_1layer_4x4_linear", "quant_128_linear") else 0.25
                    )
                    r[a] = repr(float(val))
                rows.append(r)
            csv_path = td / "v5_eval_parents.csv"
            csv_sha = v5._write_csv_lf(csv_path, ["parent_id", "stratum", *arms], rows)
            col = lambda name: [float(r[name]) for r in rows]
            strata = [r["stratum"] for r in rows]
            diffs = {
                "best_decoder_minus_none": [a - b for a, b in zip(col("decoder_1layer_4x4_linear"), col("none_text"))],
                "best_decoder_minus_swapped": [a - b for a, b in zip(col("decoder_1layer_4x4_linear"), col("decoder_1layer_4x4_swapped"))],
                "best_decoder_minus_best_ja": [a - b for a, b in zip(col("decoder_1layer_4x4_linear"), col("free_ja_256"))],
                "best_decoder_minus_vision_merger_linear": [a - b for a, b in zip(col("decoder_1layer_4x4_linear"), col("vision_merger_4x4_linear"))],
                "best_decoder_minus_best_ja_embed_linear": [a - b for a, b in zip(col("decoder_1layer_4x4_linear"), col("free_ja_256_embed_linear"))],
                "free_ja_8192_minus_32": [a - b for a, b in zip(col("free_ja_8192"), col("free_ja_32"))],
                "quant_32_minus_free_ja_bytes_520": [a - b for a, b in zip(col("quant_32_linear"), col("free_ja_bytes_520"))],
                "quant_128_minus_free_ja_bytes_2056": [a - b for a, b in zip(col("quant_128_linear"), col("free_ja_bytes_2056"))],
                "quant_32_minus_structured_ja_bytes_520": [a - b for a, b in zip(col("quant_32_linear"), col("structured_ja_bytes_520"))],
                "quant_128_minus_structured_ja_bytes_2056": [a - b for a, b in zip(col("quant_128_linear"), col("structured_ja_bytes_2056"))],
            }
            boot = v5.stratified_paired_bootstrap_bonferroni(
                diffs, strata,
                primary_keys=("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"),
                draws=v5.BOOTSTRAP_DRAWS, seed=v5.BOOTSTRAP_SEED, m_bonferroni=3,
            )
            summary = {
                "protocol": "v5_study_v1",
                "gate_verdict_allowed": False,
                "model_key": "2b",
                "model_sha256": models["2b"]["sha256"],
                "manifest_sha256": "0" * 64,
                "prereg_path": "",
                "prereg_sha256": None,
                "best_decoder_arm": "decoder_1layer_4x4_linear",
                "best_decoder_swapped_arm": "decoder_1layer_4x4_swapped",
                "best_ja_arm": "free_ja_256",
                "best_ja_embed_arm": "free_ja_256_embed_linear",
                "parents_csv": csv_path.name,
                "parents_csv_sha256": csv_sha,
                "quant_stats": {
                    "quant_32_linear": {"packet_bytes": 520, "wire_bits": 4160},
                    "quant_128_linear": {"packet_bytes": 2056, "wire_bits": 16448},
                },
                "bootstrap": boot,
                "peak_reserved_bytes": 1000,
                "limit_bytes": 2000,
            }
            s_path = td / "v5_summary.json"
            v5._write_json_lf(s_path, summary)
            ok = v5.verify_v5_summary(s_path)
            self.assertTrue(ok["verified"])
            self.assertFalse(ok["gate_verdict_allowed"])
            self.assertEqual(ok["parents"], 12)

            # Tampered packet_bytes rejected.
            bad_q = json.loads(s_path.read_text(encoding="utf-8"))
            bad_q["quant_stats"]["quant_32_linear"]["packet_bytes"] = 519
            bad_q_path = td / "bad_q.json"
            v5._write_json_lf(bad_q_path, bad_q)
            with self.assertRaisesRegex(ValueError, "quant_32_linear"):
                v5.verify_v5_summary(bad_q_path)

            # Tampered gate_verdict_allowed rejected.
            bad_g = json.loads(s_path.read_text(encoding="utf-8"))
            bad_g["gate_verdict_allowed"] = True
            bad_g_path = td / "bad_g.json"
            v5._write_json_lf(bad_g_path, bad_g)
            with self.assertRaisesRegex(ValueError, "gate_verdict_allowed"):
                v5.verify_v5_summary(bad_g_path)

            # Missing prereg_path rejected when recorded in summary.
            bad_p = json.loads(s_path.read_text(encoding="utf-8"))
            bad_p["prereg_path"] = (td / "missing_prereg.md").as_posix()
            bad_p["prereg_sha256"] = "1" * 64
            bad_p_path = td / "bad_p.json"
            v5._write_json_lf(bad_p_path, bad_p)
            with self.assertRaisesRegex(ValueError, "prereg_path missing"):
                v5.verify_v5_summary(bad_p_path)

            # Non-int VRAM bound rejected.
            bad_v = json.loads(s_path.read_text(encoding="utf-8"))
            bad_v["peak_reserved_bytes"] = 1000.0
            bad_v_path = td / "bad_v.json"
            v5._write_json_lf(bad_v_path, bad_v)
            with self.assertRaisesRegex(ValueError, "peak_reserved_bytes"):
                v5.verify_v5_summary(bad_v_path)

    def test_numeric_table_v2_quartiles_variant_and_selection(self):
        oracle = _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")
        tbl = v5.build_numeric_table_text(oracle)
        self.assertIn("以下は画像を中央で4分割した各領域の画素特徴量（正確な測定値、値が大きいほどその特徴が強い）です:", tbl)
        self.assertIn("赤み（R−B平均）=+0.900000", tbl)
        self.assertTrue("明るい" not in tbl and "明るさ（輝度平均）=+0.900000" in tbl)
        self.assertIsNone(v5._message_variant(None, None, token_limit=32))

        entries_by_id = {}
        recs = []
        for idx, margin in enumerate((0.1, 0.2, 0.3, 0.4)):
            cid = f"c{idx}"
            o = _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")
            for f in v5.FEATURES:
                o[f]["top1_minus_top2"] = margin
            entries_by_id[cid] = {"oracles": o, "is_derived": (idx >= 2)}
            recs.append({
                "child_id": cid, "parent_id": f"p{idx}", "stratum": "indoor",
                "feature": "redness", "gold_quadrant": "top_left",
                "score": 1.0 if idx >= 2 else 0.0,
                "p0_score": 1.0 if idx >= 2 else 0.0,
                "mean_shift_score": 1.0 if idx >= 2 else 0.0,
                "flip_rate": 0.0,
                "pred_quadrant": "top_left" if idx >= 2 else "top_right",
                "full_vocab_top1_is_valid": True,
                "full_vocab_valid_mass": 0.99,
            })
        if HAS_NUMPY:
            quarts = v5._feature_difficulty_quartiles(list(entries_by_id.values()))
            meds = {f: quarts[f]["p50"] for f in v5.FEATURES}
            # Include all 4 features so evaluate_same_image_feature_contrasts passes.
            full_recs = []
            for r in recs:
                for f in v5.FEATURES:
                    full_recs.append(dict(r, feature=f))
            summ = v5._summarize_arm_records(full_recs, entries_by_id, meds, quarts)
            self.assertEqual(summ["by_variant_accuracy"], {"base_child0": 0.0, "derived_child1": 1.0})
            self.assertEqual(summ["per_margin_quartile_accuracy"], {
                "q1_narrowest": 0.0, "q2": 0.0, "q3": 1.0, "q4_widest": 1.0,
            })

        # Model selection tie-break branches
        def run_sel(ok2, ok4, dm, dl, nm, nl):
            return v5.select_start_check_model(
                {"2b": {"start_conditions_met": ok2}, "4b": {"start_conditions_met": ok4}},
                {"differences": {
                    "4b_minus_2b_direct": {"mean": dm, "lower95": dl},
                    "4b_minus_2b_numeric": {"mean": nm, "lower95": nl},
                }},
            )

        self.assertEqual(run_sel(False, True, 0.0, 0.0, 0.0, 0.0), ("4b", "4b_met_full_start_conditions"))
        self.assertEqual(run_sel(True, False, 0.0, 0.0, 0.0, 0.0), ("2b", "2b_met_full_start_conditions"))
        self.assertEqual(run_sel(False, False, 0.06, 0.01, 0.0, 0.0), ("4b", "4b_direct_exceeded_2b_by_5pt"))
        self.assertEqual(
            run_sel(False, False, 0.02, -0.01, 0.25, 0.15),
            ("4b", "neither_met_direct_75_selected_4b_for_receiver_numeric_comprehension"),
        )
        self.assertEqual(run_sel(False, False, 0.02, -0.01, 0.05, -0.02), ("2b", "default_2b_within_5pt"))

    def test_tiered_gen_schedule_caps_4b_pass2(self):
        self.assertEqual(v5._tiered_gen_schedule("4b", 8), [(8, 512, 1), (8, 2048, 2), (1, 8192, 3)])
        self.assertEqual(
            v5._tiered_gen_schedule("4b", 8, prompt_kind="structured_ja", split_mode="v5_eval"),
            [(8, 2048, 2), (1, 8192, 3)],
        )
        self.assertEqual(
            v5._tiered_gen_schedule("4b", 8, prompt_kind="free_ja", split_mode="v5_eval"),
            [(8, 512, 1), (8, 2048, 2), (1, 8192, 3)],
        )
        self.assertEqual(v5._tiered_gen_schedule("2b", 16), [(16, 512, 1), (8, 2048, 2), (1, 8192, 3)])

    def test_chunk_indices_by_token_budget(self):
        lengths = [100, 120, 1500, 1450, 8260, 110]
        chunks = v5._chunk_indices_by_token_budget(lengths, max_batch_size=16, max_batch_tokens=3072)
        self.assertEqual(sorted(i for c in chunks for i in c), list(range(len(lengths))))
        self.assertEqual(chunks, [[0, 5, 1], [3, 2], [4]])

    @unittest.skipUnless(HAS_NUMPY, "NumPy required for committed v5 summary verification")
    def test_committed_v5_summary_integrity(self):
        repo_root = Path(__file__).resolve().parents[1]
        summary_path = repo_root / "results" / "vision" / "v5_study" / "v5_summary.json"
        manifest_path = repo_root / "experiments" / "vision" / "v5_manifest.json"
        self.assertTrue(summary_path.is_file(), f"Missing {summary_path}")
        res = v5.verify_v5_summary(summary_path, manifest_path=manifest_path)
        self.assertTrue(res["verified"])
        self.assertFalse(res["gate_verdict_allowed"])
        self.assertEqual(res["parents"], 96)
        self.assertFalse(res["has_crlf"])
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(
            summary["prereg_sha256"],
            hashlib.sha256((repo_root / "records" / "preregistration_V5.md").read_bytes()).hexdigest(),
        )
        self.assertLessEqual(summary["peak_reserved_bytes"], summary["limit_bytes"])


if __name__ == "__main__":
    unittest.main()

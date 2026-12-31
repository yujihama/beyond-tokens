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
                "best_1layer_key": "decoder_layer12_4x4",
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
            dev_sel = {
                "protocol": "v5_dev_selection_v1",
                "gate_verdict_allowed": False,
                "model_key": "2b",
                "manifest_sha256": "0" * 64,
                "best_1layer_key": "decoder_layer12_4x4",
                "best_decoder_arm": "decoder_1layer_4x4_linear",
                "best_ja_arm": "free_ja_256",
                "arm_summaries_dev": {
                    "free_ja_256_embed_linear": {"accuracy": 0.40},
                    "structured_ja_256_embed_linear": {"accuracy": 0.25},
                },
            }
            dev_sel_path = td / "dev_selection.json"
            dev_sel_sha = v5._write_json_lf(dev_sel_path, dev_sel)
            prereg_path = td / "prereg.md"
            prereg_text = (
                f"# Frozen Test Prereg\n"
                f"- dev_selection.json: `{dev_sel_sha}`\n"
                f"- best_1layer_key: `decoder_layer12_4x4`\n"
                f"- best_decoder_arm: `decoder_1layer_4x4_linear`\n"
                f"- best_decoder_swapped_arm: `decoder_1layer_4x4_swapped`\n"
                f"- best_ja_arm: `free_ja_256`\n"
                f"- best_ja_embed_arm: `free_ja_256_embed_linear`\n"
            )
            prereg_raw = prereg_text.encode("utf-8")
            prereg_path.write_bytes(prereg_raw)
            summary["prereg_path"] = prereg_path.as_posix()
            summary["prereg_sha256"] = hashlib.sha256(prereg_raw).hexdigest()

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

            # prereg_path=None and prereg_path="" must be rejected.
            for label_p, bad_val in (("none", None), ("empty", "")):
                bad_np = json.loads(s_path.read_text(encoding="utf-8"))
                bad_np["prereg_path"] = bad_val
                bad_np["prereg_sha256"] = None
                p_np = td / f"bad_prereg_{label_p}.json"
                v5._write_json_lf(p_np, bad_np)
                with self.assertRaisesRegex(ValueError, "prereg_path"):
                    v5.verify_v5_summary(p_np)

            # Swapping best_ja_arm to structured_ja_bytes_520 even WITH recomputed bootstrap must fail.
            bad_swap_ja = json.loads(s_path.read_text(encoding="utf-8"))
            bad_swap_ja["best_ja_arm"] = "structured_ja_bytes_520"
            diffs_swap = dict(diffs)
            diffs_swap["best_decoder_minus_best_ja"] = [
                a - b for a, b in zip(col("decoder_1layer_4x4_linear"), col("structured_ja_bytes_520"))
            ]
            bad_swap_ja["bootstrap"] = v5.stratified_paired_bootstrap_bonferroni(
                diffs_swap, strata,
                primary_keys=("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"),
                draws=v5.BOOTSTRAP_DRAWS, seed=v5.BOOTSTRAP_SEED, m_bonferroni=3,
            )
            p_swap = td / "bad_swap_ja.json"
            v5._write_json_lf(p_swap, bad_swap_ja)
            with self.assertRaisesRegex(ValueError, "best_ja_arm mismatch"):
                v5.verify_v5_summary(p_swap)

            # Non-int VRAM bound rejected.
            bad_v = json.loads(s_path.read_text(encoding="utf-8"))
            bad_v["peak_reserved_bytes"] = 1000.0
            bad_v_path = td / "bad_v.json"
            v5._write_json_lf(bad_v_path, bad_v)
            with self.assertRaisesRegex(ValueError, "peak_reserved_bytes"):
                v5.verify_v5_summary(bad_v_path)

            # Missing manifest path raises FileNotFoundError (both direct and via CLI --verify).
            with self.assertRaises(FileNotFoundError):
                v5.verify_v5_summary(s_path, manifest_path=td / "no_such_manifest.json")
            with self.assertRaises(FileNotFoundError):
                v5.main(["--verify", str(s_path), "--manifest", str(td / "no_such_manifest.json")])

            # Duplicate parent_id in CSV rejected.
            dup_rows = list(rows)
            dup_rows[1] = dict(dup_rows[0])
            dup_csv = td / "dup_parents.csv"
            dup_csv_sha = v5._write_csv_lf(dup_csv, ["parent_id", "stratum", *arms], dup_rows)
            bad_dup = json.loads(s_path.read_text(encoding="utf-8"))
            bad_dup["parents_csv"] = dup_csv.name
            bad_dup["parents_csv_sha256"] = dup_csv_sha
            bad_dup_path = td / "bad_dup.json"
            v5._write_json_lf(bad_dup_path, bad_dup)
            with self.assertRaisesRegex(ValueError, "Duplicate parent_id"):
                v5.verify_v5_summary(bad_dup_path)

            # Tampered stratum & parent_id mismatch against manifest rejected.
            m_v5_entries = [
                {
                    "child_id": f"P{i:02}_c0", "parent_id": f"P{i:02}", "split": "v5_eval",
                    "stratum": strata_names[i % 3], "image_filename": f"P{i:02}.png",
                    "srgb_448_sha256": f"{i:064x}", "raw_file_sha256": f"{i + 100:064x}",
                    "wikimedia_pageid": i + 1,
                    "oracles": _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right"),
                }
                for i in range(12)
            ]
            m_v5_path = td / "v5_check_manifest.json"
            m_v5_sha = v5._write_json_lf(m_v5_path, {"protocol": "v5_manifest_v1", "entries": m_v5_entries})
            ds_m5 = dict(dev_sel, manifest_sha256=m_v5_sha)
            ds_m5_sha = v5._write_json_lf(dev_sel_path, ds_m5)
            prereg_m5 = prereg_text.replace(dev_sel_sha, ds_m5_sha).encode("utf-8")
            prereg_path.write_bytes(prereg_m5)
            base_m5 = dict(summary, manifest_sha256=m_v5_sha, prereg_sha256=hashlib.sha256(prereg_m5).hexdigest())
            p_m5 = td / "ok_m5.json"
            v5._write_json_lf(p_m5, base_m5)
            self.assertTrue(v5.verify_v5_summary(p_m5, manifest_path=m_v5_path)["verified"])
            # Tampered stratum with updated CSV SHA & recomputed bootstrap
            bad_st_rows = [dict(r) for r in rows]
            bad_st_rows[0]["stratum"] = "nature"
            bad_st_csv = td / "bad_st.csv"
            bad_st_sha = v5._write_csv_lf(bad_st_csv, ["parent_id", "stratum", *arms], bad_st_rows)
            bad_st_boot = v5.stratified_paired_bootstrap_bonferroni(
                diffs, [r["stratum"] for r in bad_st_rows],
                primary_keys=("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"),
                draws=v5.BOOTSTRAP_DRAWS, seed=v5.BOOTSTRAP_SEED, m_bonferroni=3,
            )
            p_bad_st = td / "bad_st.json"
            v5._write_json_lf(p_bad_st, dict(base_m5, parents_csv=bad_st_csv.name, parents_csv_sha256=bad_st_sha, bootstrap=bad_st_boot))
            with self.assertRaisesRegex(ValueError, "stratum mismatch"):
                v5.verify_v5_summary(p_bad_st, manifest_path=m_v5_path)
            # Swapped parent_id (P00 -> P_DEV_00) with updated CSV SHA
            bad_pid_rows = [dict(r) for r in rows]
            bad_pid_rows[0]["parent_id"] = "P_DEV_00"
            bad_pid_csv = td / "bad_pid.csv"
            bad_pid_sha = v5._write_csv_lf(bad_pid_csv, ["parent_id", "stratum", *arms], bad_pid_rows)
            p_bad_pid = td / "bad_pid.json"
            v5._write_json_lf(p_bad_pid, dict(base_m5, parents_csv=bad_pid_csv.name, parents_csv_sha256=bad_pid_sha))
            with self.assertRaisesRegex(ValueError, "parent_id set mismatch"):
                v5.verify_v5_summary(p_bad_pid, manifest_path=m_v5_path)
            # Restore dev_sel/prereg for subsequent assertions.
            v5._write_json_lf(dev_sel_path, dev_sel)
            prereg_path.write_bytes(prereg_raw)

            # Tampered dev_selection.json SHA-256 rejected against frozen prereg markdown.
            tampered_ds = dict(dev_sel, best_ja_arm="structured_ja_bytes_520")
            v5._write_json_lf(dev_sel_path, tampered_ds)
            with self.assertRaisesRegex(ValueError, "dev_selection.json SHA-256"):
                v5.verify_v5_summary(s_path)

            # Tampered adapters_4b.pt rejected before gpu_lock in _run_train_and_eval(split="v5_eval").
            from types import SimpleNamespace
            from unittest import mock

            v5._write_json_lf(dev_sel_path, dev_sel)
            m_entries = [
                {"child_id": f"e{i}", "parent_id": f"p{i}", "split": sp, "stratum": "indoor",
                 "image_filename": f"e{i}.png", "srgb_448_sha256": f"{i:064x}",
                 "raw_file_sha256": f"{i+100:064x}", "wikimedia_pageid": i + 1,
                 "oracles": _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")}
                for i, sp in enumerate(("train", "train", "dev", "dev", "v5_eval", "v5_eval"))
            ]
            m_path = td / "manifest.json"
            m_sha = v5._write_json_lf(m_path, {"protocol": "v5_manifest_v1", "entries": m_entries})
            ds_eval = dict(dev_sel, model_key="4b", manifest_sha256=m_sha)
            ds_eval_sha = v5._write_json_lf(dev_sel_path, ds_eval)
            cache_dir = td / "cache"
            gen_dir = cache_dir / "4b" / "generations"
            gen_dir.mkdir(parents=True)
            gen_lines = []
            for e in m_entries:
                if e["split"] == "v5_eval":
                    gen_lines.append(json.dumps({
                        "gen_format_version": v5.GEN_FORMAT_VERSION,
                        "child_id": e["child_id"], "parent_id": e["parent_id"], "split": "v5_eval",
                        "srgb_448_sha256": e["srgb_448_sha256"], "model_key": "4b",
                        "revision": models["4b"]["revision"],
                    }))
            (gen_dir / "messages.jsonl").write_text("\n".join(gen_lines) + "\n", encoding="utf-8")
            ad_path = cache_dir / "4b" / "adapters_4b.pt"
            ad_path.write_bytes(b"tampered-adapter-bytes")
            fake_ad_sha = "f" * 64
            prereg_eval = td / "prereg_eval.md"
            prereg_eval.write_text(
                f"dev_sel={ds_eval_sha}\nadapters={fake_ad_sha}\n", encoding="utf-8"
            )
            args_eval = SimpleNamespace(
                manifest=m_path, image_dir=td, out_dir=td, cache_dir=cache_dir,
                model_key="4b", model_dir=None, split="v5_eval", prereg_path=prereg_eval,
            )
            with mock.patch.object(v5, "gpu_lock", side_effect=AssertionError("gpu_lock entered")):
                with self.assertRaisesRegex(ValueError, "adapters_4b.pt SHA-256"):
                    v5._run_train_and_eval(args_eval)

            # Tampered dev_selection.json SHA-256 also rejected before gpu_lock in _run_train_and_eval.
            prereg_eval.write_text(f"dev_sel={'a'*64}\nadapters={fake_ad_sha}\n", encoding="utf-8")
            with mock.patch.object(v5, "gpu_lock", side_effect=AssertionError("gpu_lock entered")):
                with self.assertRaisesRegex(ValueError, "dev_selection.json SHA-256"):
                    v5._run_train_and_eval(args_eval)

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
        self.assertIn("strict_valid_bootstrap", summary)
        for pk in ("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"):
            self.assertEqual(
                summary["strict_valid_bootstrap"]["differences"][pk],
                summary["bootstrap"]["differences"][pk],
            )
        msg_path = repo_root / "results" / "vision" / "v5_study" / "v5_message_stats.json"
        msg_raw = msg_path.read_bytes()
        self.assertNotIn(b"\r", msg_raw)
        msg_doc = json.loads(msg_raw.decode("utf-8"))
        for info in msg_doc["message_stats"].values():
            self.assertIn("eos_stop_rate", info)
            self.assertIn("limit_stop_rate", info)
        self.assertAlmostEqual(msg_doc["message_stats"]["free_ja_regen_32"]["eos_stop_rate"], 29 / 128)
        self.assertAlmostEqual(msg_doc["message_stats"]["free_ja_regen_32"]["truncated_rate"], 99 / 128)

    def test_extract_and_generate_defaults_and_v5_eval_guards(self):
        from types import SimpleNamespace
        from unittest import mock

        with tempfile.TemporaryDirectory() as temp:
            td = Path(temp)
            o = _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")
            manifest = {
                "protocol": "v5_manifest_v1",
                "entries": [
                    {"child_id": "tr0", "parent_id": "ptr", "split": "train", "stratum": "indoor", "image_filename": "tr0.png", "srgb_448_sha256": "a" * 64, "raw_file_sha256": "1" * 64, "wikimedia_pageid": 1, "oracles": o},
                    {"child_id": "dv0", "parent_id": "pdv", "split": "dev", "stratum": "indoor", "image_filename": "dv0.png", "srgb_448_sha256": "b" * 64, "raw_file_sha256": "2" * 64, "wikimedia_pageid": 2, "oracles": o},
                    {"child_id": "ev0", "parent_id": "pev", "split": "v5_eval", "stratum": "indoor", "image_filename": "ev0.png", "srgb_448_sha256": "c" * 64, "raw_file_sha256": "3" * 64, "wikimedia_pageid": 3, "oracles": o},
                ],
            }
            m_path = td / "manifest.json"
            m_sha = v5._write_json_lf(m_path, manifest)
            prereg = td / "prereg.md"
            prereg.write_text("# frozen\n", encoding="utf-8")
            out_dir = td / "out"
            out_dir.mkdir()
            cache_dir = td / "cache"

            def _make_args(**over):
                base = dict(
                    manifest=m_path, image_dir=td, out_dir=out_dir, cache_dir=cache_dir,
                    model_key="4b", model_dir=None, splits=None, prereg_path=None,
                )
                base.update(over)
                return SimpleNamespace(**base)

            # Without --prereg-path, v5_eval must fail before acquiring gpu_lock.
            with mock.patch.object(v5, "gpu_lock", side_effect=AssertionError("gpu_lock entered")):
                with self.assertRaisesRegex(ValueError, "--prereg-path"):
                    v5._run_extract_and_generate(_make_args(splits=["v5_eval"]))

            # With --prereg-path but missing dev_selection.json, must fail before gpu_lock.
            with mock.patch.object(v5, "gpu_lock", side_effect=AssertionError("gpu_lock entered")):
                with self.assertRaises(FileNotFoundError):
                    v5._run_extract_and_generate(_make_args(splits=["v5_eval"], prereg_path=prereg))

            # Mismatched dev_selection.json model_key must fail before gpu_lock.
            v5._write_json_lf(out_dir / "dev_selection.json", {"manifest_sha256": m_sha, "model_key": "2b"})
            with mock.patch.object(v5, "gpu_lock", side_effect=AssertionError("gpu_lock entered")):
                with self.assertRaisesRegex(ValueError, "model_key"):
                    v5._run_extract_and_generate(_make_args(splits=["v5_eval"], prereg_path=prereg))

            # Default splits (splits=None) must exclude v5_eval (no prereg required) and enter gpu_lock.
            class StopBeforeModel(RuntimeError):
                pass

            with mock.patch.object(v5, "gpu_lock", side_effect=StopBeforeModel("reached_lock")):
                with self.assertRaises(StopBeforeModel):
                    v5._run_extract_and_generate(_make_args(splits=None, prereg_path=None))

            # With valid dev_selection.json + prereg_path, v5_eval reaches gpu_lock.
            v5._write_json_lf(out_dir / "dev_selection.json", {"manifest_sha256": m_sha, "model_key": "4b"})
            with mock.patch.object(v5, "gpu_lock", side_effect=StopBeforeModel("reached_lock")):
                with self.assertRaises(StopBeforeModel):
                    v5._run_extract_and_generate(_make_args(splits=["v5_eval"], prereg_path=prereg))

            # _validate_gen_row_meta requires metadata by default (allow_legacy_missing=False).
            entry = dict(manifest["entries"][2], srgb_448_sha256="a" * 64)
            with self.assertRaisesRegex(ValueError, "missing required metadata 'srgb_448_sha256'"):
                v5._validate_gen_row_meta({"child_id": "ev0"}, entry, "4b", "rev1")
            changed_entry = dict(entry, srgb_448_sha256="b" * 64)
            with self.assertRaisesRegex(ValueError, "missing required metadata 'srgb_448_sha256'"):
                v5._validate_gen_row_meta({"child_id": "ev0"}, changed_entry, "4b", "rev1")
            # Missing child_id or mismatch is always rejected even with allow_legacy_missing=True.
            with self.assertRaisesRegex(ValueError, "child_id"):
                v5._validate_gen_row_meta({}, entry, "4b", "rev1", allow_legacy_missing=True)
            # allow_legacy_missing=True permits legacy rows lacking extra metadata but still rejects mismatches.
            v5._validate_gen_row_meta({"child_id": "ev0"}, entry, "4b", "rev1", allow_legacy_missing=True)
            good_row = {"child_id": "ev0", "srgb_448_sha256": "a" * 64, "model_key": "4b", "revision": "rev1"}
            v5._validate_gen_row_meta(good_row, entry, "4b", "rev1")
            for field, bad_val in (
                ("srgb_448_sha256", "f" * 64),
                ("model_key", "2b"),
                ("revision", "other"),
            ):
                missing_row = {k: v for k, v in good_row.items() if k != field}
                with self.assertRaisesRegex(ValueError, f"missing required metadata '{field}'"):
                    v5._validate_gen_row_meta(missing_row, entry, "4b", "rev1", allow_legacy_missing=False)
                bad_row = dict(good_row, **{field: bad_val})
                with self.assertRaisesRegex(ValueError, field):
                    v5._validate_gen_row_meta(bad_row, entry, "4b", "rev1", allow_legacy_missing=False)
                with self.assertRaisesRegex(ValueError, field):
                    v5._validate_gen_row_meta(bad_row, entry, "4b", "rev1", allow_legacy_missing=True)

    def test_recompute_atomic_verify_does_not_overwrite_on_failure(self):
        import shutil
        from unittest import mock

        repo_root = Path(__file__).resolve().parents[1]
        src_out = repo_root / "results" / "vision" / "v5_study"
        cache_dir = Path(r"C:\Users\nyham\.cache\beyond-tokens-vision-data\run_cache")
        if not (cache_dir / "4b" / "arm_ckpts_v5_eval").is_dir():
            self.skipTest("Cached v5_eval checkpoints not available")
        with tempfile.TemporaryDirectory() as temp:
            td = Path(temp)
            shutil.copy2(src_out / "v5_summary.json", td / "v5_summary.json")
            shutil.copy2(src_out / "v5_message_stats.json", td / "v5_message_stats.json")
            shutil.copy2(src_out / "v5_eval_parents.csv", td / "v5_eval_parents.csv")
            shutil.copy2(src_out / "dev_selection.json", td / "dev_selection.json")
            orig_sum = (td / "v5_summary.json").read_bytes()
            orig_msg = (td / "v5_message_stats.json").read_bytes()
            with mock.patch.object(v5, "verify_v5_summary", side_effect=ValueError("forced verify failure")):
                with self.assertRaisesRegex(ValueError, "forced verify failure"):
                    v5.recompute_cached_eval_summaries(
                        model_key="4b",
                        manifest_path=repo_root / "experiments" / "vision" / "v5_manifest.json",
                        cache_dir=cache_dir,
                        out_dir=td,
                    )
            self.assertEqual((td / "v5_summary.json").read_bytes(), orig_sum)
            self.assertEqual((td / "v5_message_stats.json").read_bytes(), orig_msg)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch required")
    def test_load_and_validate_signal_pt_metadata_checks(self):
        import torch

        layer_idx = [1, 2, 3, 4]
        entry = {"child_id": "c0", "srgb_448_sha256": "a" * 64}
        exp_meta = v5._expected_signal_meta(entry, "4b", "revA", layer_idx, tail_token_ids=[10, 11, 12, 13])
        self.assertEqual(exp_meta["tail_extraction_mode"], "prompt_matched_v2")
        self.assertEqual(exp_meta["tail_token_ids"], [10, 11, 12, 13])
        good_sigs = {k: torch.zeros(16, 8, dtype=torch.bfloat16) for k in v5._expected_signal_keys(layer_idx)}
        with tempfile.TemporaryDirectory() as temp:
            td = Path(temp)
            pt_ok = td / "ok.pt"
            torch.save({"_meta": exp_meta, **good_sigs}, pt_ok)
            loaded = v5._load_and_validate_signal_pt(pt_ok, exp_meta, expected_d_dim=8)
            self.assertNotIn("_meta", loaded)
            self.assertEqual(set(loaded), set(good_sigs))

            pt_nometa = td / "nometa.pt"
            torch.save(good_sigs, pt_nometa)
            with self.assertRaisesRegex(ValueError, "_meta"):
                v5._load_and_validate_signal_pt(pt_nometa, exp_meta, expected_d_dim=8)

            pt_badmeta = td / "badmeta.pt"
            torch.save({"_meta": dict(exp_meta, revision="revB"), **good_sigs}, pt_badmeta)
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                v5._load_and_validate_signal_pt(pt_badmeta, exp_meta, expected_d_dim=8)

            legacy_meta = {k: v for k, v in exp_meta.items() if k not in ("tail_extraction_mode", "tail_token_ids")}
            pt_legacy = td / "legacy.pt"
            torch.save({"_meta": legacy_meta, **good_sigs}, pt_legacy)
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                v5._load_and_validate_signal_pt(pt_legacy, exp_meta, expected_d_dim=8)

            pt_badtail = td / "badtail.pt"
            torch.save({"_meta": dict(exp_meta, tail_token_ids=[198, 151644, 77091, 198]), **good_sigs}, pt_badtail)
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                v5._load_and_validate_signal_pt(pt_badtail, exp_meta, expected_d_dim=8)

            bad_nan = dict(good_sigs)
            bad_nan["vision_merger_4x4"] = bad_nan["vision_merger_4x4"].clone()
            bad_nan["vision_merger_4x4"][0, 0] = float("nan")
            pt_nan = td / "nan.pt"
            torch.save({"_meta": exp_meta, **bad_nan}, pt_nan)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                v5._load_and_validate_signal_pt(pt_nan, exp_meta, expected_d_dim=8)

            bad_shape = dict(good_sigs)
            bad_shape["vision_merger_4x4"] = torch.zeros(15, 8)
            pt_shape = td / "shape.pt"
            torch.save({"_meta": exp_meta, **bad_shape}, pt_shape)
            with self.assertRaisesRegex(ValueError, "invalid shape"):
                v5._load_and_validate_signal_pt(pt_shape, exp_meta, expected_d_dim=8)

    def test_strict_valid_scoring_and_verify_tamper(self):
        vecs = []
        for p in range(4):
            v = [0.0, 0.0, 0.0, 0.0]
            v[(0 - p) % 4] = 5.0
            vecs.append(v)
        res = v5.score_cyclic_shifts(vecs, "top_left", shift_top1_valid=[True, False, True, True])
        self.assertEqual(res["score"], 1.0)
        self.assertEqual(res["strict_valid_score"], 0.0)
        self.assertEqual(res["strict_mean_shift_score"], 0.75)

        res_ok = v5.score_cyclic_shifts(vecs, "top_left", shift_top1_valid=[True, True, True, True])
        self.assertEqual(res_ok["strict_valid_score"], 1.0)
        self.assertEqual(res_ok["strict_mean_shift_score"], 1.0)

        with self.assertRaisesRegex(ValueError, "shift_top1_valid"):
            v5.score_cyclic_shifts(vecs, "top_left", shift_top1_valid=[True, True])

        # Legacy record fallback via full_vocab_top1_is_valid.
        self.assertEqual(v5._record_strict_valid_score({"score": 1.0, "full_vocab_top1_is_valid": False}), 0.0)
        self.assertEqual(v5._record_strict_valid_score({"score": 0.5, "full_vocab_top1_is_valid": True}), 0.5)

        if HAS_NUMPY:
            repo_root = Path(__file__).resolve().parents[1]
            s_path = repo_root / "results" / "vision" / "v5_study" / "v5_summary.json"
            m_path = repo_root / "experiments" / "vision" / "v5_manifest.json"
            orig = json.loads(s_path.read_text(encoding="utf-8"))
            with tempfile.TemporaryDirectory() as temp:
                td = Path(temp)
                # Copy referenced CSV and dev_selection.json so verify_v5_summary reads them in temp dir.
                csv_name = orig["parents_csv"]
                (td / csv_name).write_bytes((s_path.parent / csv_name).read_bytes())
                (td / "dev_selection.json").write_bytes((s_path.parent / "dev_selection.json").read_bytes())

                bad_missing = dict(orig)
                bad_missing.pop("strict_valid_bootstrap")
                p_miss = td / "miss.json"
                v5._write_json_lf(p_miss, bad_missing)
                with self.assertRaisesRegex(ValueError, "strict_valid_bootstrap"):
                    v5.verify_v5_summary(p_miss, manifest_path=m_path)

                bad_acc = json.loads(json.dumps(orig))
                bad_acc["arms"]["none_text"]["strict_valid_accuracy"] = 0.0
                p_acc = td / "acc.json"
                v5._write_json_lf(p_acc, bad_acc)
                with self.assertRaisesRegex(ValueError, "strict_valid_accuracy"):
                    v5.verify_v5_summary(p_acc, manifest_path=m_path)

                bad_prim = json.loads(json.dumps(orig))
                bad_prim["strict_valid_bootstrap"]["differences"]["best_decoder_minus_none"]["mean"] = 0.99
                p_prim = td / "prim.json"
                v5._write_json_lf(p_prim, bad_prim)
                with self.assertRaisesRegex(ValueError, "primary contrast mismatch"):
                    v5.verify_v5_summary(p_prim, manifest_path=m_path)

    def test_message_variant_eos_at_limit_vs_truncation(self):
        class FakeTok:
            def decode(self, ids, skip_special_tokens=True):
                return "x" * len(ids)

            def encode(self, text, add_special_tokens=False):
                return [1] * len(text.encode("utf-8"))

        tok = FakeTok()
        # Exact token limit + EOS -> NOT truncated, reached_limit=True, stop_reason=eos.
        eos_at_lim = v5._message_variant(
            tok, {"token_ids": [1] * 32, "text": "x" * 32, "generated_tokens": 32, "stop_reason": "eos", "sender_forward_calls": 2},
            token_limit=32,
        )
        self.assertFalse(eos_at_lim["receiver_truncated"])
        self.assertFalse(eos_at_lim["hit_generation_limit"])
        self.assertFalse(eos_at_lim["sender_body_stripped"])
        self.assertFalse(eos_at_lim["wire_bytes_truncated"])
        self.assertTrue(eos_at_lim["reached_limit"])
        self.assertEqual(eos_at_lim["stop_reason"], "eos")

        # Exact token limit + non-EOS -> hit generation limit, NOT stripped on delivery.
        hit_at_lim = v5._message_variant(
            tok, {"token_ids": [1] * 32, "text": "x" * 32, "generated_tokens": 32, "stop_reason": "max_new_tokens", "sender_forward_calls": 2},
            token_limit=32,
        )
        self.assertTrue(hit_at_lim["receiver_truncated"])
        self.assertTrue(hit_at_lim["hit_generation_limit"])
        self.assertFalse(hit_at_lim["sender_body_stripped"])
        self.assertFalse(hit_at_lim["wire_bytes_truncated"])
        self.assertTrue(hit_at_lim["reached_limit"])
        self.assertEqual(hit_at_lim["stop_reason"], "max_new_tokens")

        # Longer than token limit -> stripped on delivery even if source hit EOS later.
        over_lim = v5._message_variant(
            tok, {"token_ids": [1] * 40, "text": "x" * 40, "generated_tokens": 40, "stop_reason": "eos", "sender_forward_calls": 1},
            token_limit=32,
        )
        self.assertTrue(over_lim["receiver_truncated"])
        self.assertFalse(over_lim["hit_generation_limit"])
        self.assertTrue(over_lim["sender_body_stripped"])
        self.assertFalse(over_lim["wire_bytes_truncated"])
        self.assertTrue(over_lim["reached_limit"])
        self.assertEqual(over_lim["stop_reason"], "max_new_tokens")

        # 32 body IDs + trailing EOS token (33 raw IDs) with limit=32 -> NOT stripped (Astra R2 #5).
        body32_eos = v5._message_variant(
            tok, {"token_ids": [1] * 32 + [99], "text": "x" * 32, "generated_tokens": 33, "stop_reason": "eos", "sender_forward_calls": 1},
            token_limit=32, eos_token_ids=[99],
        )
        self.assertFalse(body32_eos["sender_body_stripped"])
        self.assertFalse(body32_eos["hit_generation_limit"])
        self.assertFalse(body32_eos["wire_bytes_truncated"])

        # Byte limit exact boundary vs overflow.
        exact_b = v5._message_variant(
            tok, {"token_ids": [1] * 10, "text": "a" * 10, "generated_tokens": 10, "stop_reason": "eos", "sender_forward_calls": 1},
            byte_limit=10,
        )
        self.assertFalse(exact_b["receiver_truncated"])
        self.assertFalse(exact_b["sender_body_stripped"])
        self.assertFalse(exact_b["wire_bytes_truncated"])
        self.assertTrue(exact_b["reached_limit"])
        self.assertEqual(exact_b["stop_reason"], "eos")

        over_b = v5._message_variant(
            tok, {"token_ids": [1] * 11, "text": "a" * 11, "generated_tokens": 11, "stop_reason": "eos", "sender_forward_calls": 1},
            byte_limit=10,
        )
        self.assertTrue(over_b["receiver_truncated"])
        self.assertFalse(over_b["hit_generation_limit"])
        self.assertTrue(over_b["sender_body_stripped"])
        self.assertTrue(over_b["wire_bytes_truncated"])
        self.assertTrue(over_b["reached_limit"])
        self.assertEqual(over_b["stop_reason"], "byte_limit")

    @unittest.skipUnless(HAS_NUMPY, "NumPy required for bootstrap Bonferroni test")
    def test_bootstrap_bonferroni_m_keys(self):
        diffs = {"a_minus_b": [0.1, 0.2, 0.0, 0.3, 0.1, 0.2]}
        strata = ["indoor", "indoor", "street", "street", "nature", "nature"]

        b1 = v5.stratified_paired_bootstrap_bonferroni(diffs, strata, draws=200, seed=1, m_bonferroni=1)
        self.assertEqual(set(b1["differences"]["a_minus_b"]), {"mean", "lower95", "upper95"})

        b2 = v5.stratified_paired_bootstrap_bonferroni(diffs, strata, draws=200, seed=1, m_bonferroni=2)
        self.assertEqual(set(b2["differences"]["a_minus_b"]), {"mean", "lower95", "upper95", "lower97_5", "upper97_5"})

        b3 = v5.stratified_paired_bootstrap_bonferroni(diffs, strata, draws=200, seed=1, m_bonferroni=3)
        self.assertEqual(set(b3["differences"]["a_minus_b"]), {"mean", "lower95", "upper95", "lower98_33", "upper98_33"})

        with self.assertRaisesRegex(ValueError, "m_bonferroni"):
            v5.stratified_paired_bootstrap_bonferroni(diffs, strata, draws=200, seed=1, m_bonferroni=0)

    def test_audit_japanese_text_facts_multiline_examples(self):
        repo_root = Path(__file__).resolve().parents[1]
        _, m_entries, _ = v5.load_manifest(repo_root / "experiments" / "vision" / "v5_manifest.json")
        by_id = {e["child_id"]: e for e in m_entries}
        examples = json.loads((repo_root / "results" / "vision" / "v5_study" / "v5_examples.json").read_text(encoding="utf-8"))["examples"]
        expected_claims = {
            "P_v5_eval_indoor_000_c0": 3,
            "P_v5_eval_indoor_001_c0": 3,
            "P_v5_eval_indoor_002_c0": 4,
            "P_v5_eval_indoor_002_c1": 5,
        }
        for ex in examples:
            cid = ex["child_id"]
            res_s = v5.audit_japanese_text_facts(ex["structured_ja_256"], by_id[cid]["oracles"])
            self.assertFalse(res_s["unparseable"], cid)
            self.assertEqual(res_s["numeric_claims"], expected_claims[cid], cid)
            res_f = v5.audit_japanese_text_facts(ex["free_ja_256"], by_id[cid]["oracles"])
            self.assertTrue(res_f["unparseable"], cid)

        # Multi-quadrant intro line must reset active_quad so subsequent unlabelled bullets are NOT mis-attributed.
        oracle = _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")
        intro_only = (
            "左上・右上・左下・右下の位置ごとに説明します。\n"
            "- **色調（赤み）**：0.9\n"
            "### **まとめ**\n"
            "- **明るさ**：0.9\n"
        )
        self.assertTrue(v5.audit_japanese_text_facts(intro_only, oracle)["unparseable"])

        # Conflicting quadrant mention inside ### 左上 must NOT fall back to top_left.
        conflict_text = (
            "### **左上**\n"
            "- **赤み**：右上の領域と比較して非常に印象的な特徴を示しており0.90\n"
            "- **明るさ**：右上は0.90で、非常に明るいです。\n"
        )
        res_c = v5.audit_japanese_text_facts(conflict_text, oracle)
        # First line has conflicting quadrant >16 chars away (blocked by no_conflict -> 0 claims).
        # Second line matches inline 右上=0.90 (brightness at top_right is 0.90 -> 1/1 correct).
        self.assertEqual(res_c["numeric_claims"], 1)
        self.assertEqual(res_c["numeric_correct"], 1)

    def test_resolve_post_image_tail_indices_qwen4b(self):
        model_dir = v5.DEFAULT_MODEL_DIRS["4b"]
        if not model_dir.is_dir() or importlib.util.find_spec("transformers") is None or importlib.util.find_spec("PIL") is None:
            self.skipTest("Cached Qwen3-VL-4B processor or PIL not available")
        from PIL import Image
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        tok = proc.tokenizer
        img_id = tok.convert_tokens_to_ids("<|image_pad|>")
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": v5.POST_IMAGE_TAIL_PROMPT}]}]
        rendered = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        dummy = Image.new("RGB", (448, 448), (128, 128, 128))
        batch = proc(text=[rendered], images=[dummy], return_tensors="pt")
        ids = batch["input_ids"][0].tolist()

        tail_idx = v5.resolve_post_image_tail_indices(ids, tok, img_id, v5.POST_IMAGE_TAIL_PROMPT, n_tail=4)
        self.assertEqual(tail_idx, [235, 236, 237, 238])
        self.assertEqual(tok.decode([ids[i] for i in tail_idx], skip_special_tokens=False), "を把握してください。")
        self.assertEqual(tok.decode(ids[240:244], skip_special_tokens=False), "\n<|im_start|>assistant\n")
        self.assertNotEqual(tail_idx, [240, 241, 242, 243])
        exp_tids = v5.resolve_expected_tail_token_ids(tok, v5.POST_IMAGE_TAIL_PROMPT, n_tail=4)
        self.assertEqual([ids[i] for i in tail_idx], exp_tids)

        # Reject missing image_token_id, assistant-only tail, and <think>/<|channel> tokens before prompt.
        with self.assertRaises(ValueError):
            v5.resolve_post_image_tail_indices(ids[200:], tok, img_id)
        assistant_only = [img_id, tok.convert_tokens_to_ids("<|vision_end|>"), tok.convert_tokens_to_ids("<|im_end|>"), *ids[240:244]]
        with self.assertRaises(ValueError):
            v5.resolve_post_image_tail_indices(assistant_only, tok, img_id)
        think_ids = tok.encode("<think>", add_special_tokens=False)
        with_think = [img_id, *think_ids, *tok.encode(v5.POST_IMAGE_TAIL_PROMPT, add_special_tokens=False), tok.convert_tokens_to_ids("<|im_end|>")]
        with self.assertRaises(ValueError):
            v5.resolve_post_image_tail_indices(with_think, tok, img_id)
        chan_ids = tok.encode("<|channel>", add_special_tokens=False)
        with_chan = [img_id, *chan_ids, *tok.encode(v5.POST_IMAGE_TAIL_PROMPT, add_special_tokens=False), tok.convert_tokens_to_ids("<|im_end|>")]
        with self.assertRaises(ValueError):
            v5.resolve_post_image_tail_indices(with_chan, tok, img_id)

    def test_signed_redness_and_unique_winner_recovery(self):
        repo_root = Path(__file__).resolve().parents[1]
        _, m_entries, _ = v5.load_manifest(repo_root / "experiments" / "vision" / "v5_manifest.json")
        by_id = {e["child_id"]: e for e in m_entries}
        oracle_034 = by_id["P_v5_eval_nature_034_c0"]["oracles"]
        for sign_ch in ("-", "\uff0d", "\u2212", "\ufe63"):
            res = v5.audit_japanese_text_facts(f"左下の赤みは{sign_ch}0.352703。", oracle_034)
            self.assertEqual(res["numeric_claims"], 1, repr(sign_ch))
            self.assertEqual(res["numeric_correct"], 1, repr(sign_ch))
            self.assertLess(res["numeric_mean_abs_error"], 1e-6, repr(sign_ch))

        # Optional +/＋ accepted for valid range; negative rejected for non-redness features.
        pos_o = _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")
        for plus_ch in ("+", "\uff0b"):
            r_p = v5.audit_japanese_text_facts(f"左上の赤みは{plus_ch}0.900000。", pos_o)
            self.assertEqual(r_p["numeric_claims"], 1)
            self.assertEqual(r_p["numeric_correct"], 1)
        for non_red in ("明るさ", "明暗差", "細かい濃淡"):
            r_neg = v5.audit_japanese_text_facts(f"左下の{non_red}は-0.350000。", oracle_034)
            self.assertEqual(r_neg["numeric_claims"], 0, non_red)

        # Constant median template across all 4 quadrants must have 0 identifiable unique winners and 1.0 tied.
        median_tpl = "\n".join([
            "### 左上", "- 赤み: 0.047", "- 明るさ: 0.456", "- 明暗差: 0.193", "- 細かい濃淡: 0.045",
            "### 右上", "- 赤み: 0.047", "- 明るさ: 0.456", "- 明暗差: 0.193", "- 細かい濃淡: 0.045",
            "### 左下", "- 赤み: 0.047", "- 明るさ: 0.456", "- 明暗差: 0.193", "- 細かい濃淡: 0.045",
            "### 右下", "- 赤み: 0.047", "- 明るさ: 0.456", "- 明暗差: 0.193", "- 細かい濃淡: 0.045",
        ])
        w_med = v5.audit_japanese_text_winner_recovery(median_tpl, pos_o)
        self.assertEqual(w_med["unique_winner_identifiable_rate"], 0.0)
        self.assertEqual(w_med["unique_winner_accuracy"], 0.0)
        self.assertEqual(w_med["tied_winner_rate"], 1.0)
        self.assertEqual(w_med["missing_winner_rate"], 0.0)
        self.assertEqual(w_med["contradictory_winner_rate"], 0.0)
        # Reference-free call (oracle=None) produces identical classification.
        w_med_noref = v5.audit_japanese_text_winner_recovery(median_tpl, None)
        self.assertEqual(w_med_noref["unique_winner_identifiable_rate"], 0.0)
        self.assertEqual(w_med_noref["tied_winner_rate"], 1.0)
        self.assertIsNone(w_med_noref["unique_winner_accuracy"])

        # Mixed status coverage: unique, contradictory (prose vs num), missing (<4 quadrants), tied.
        mixed = "\n".join([
            "最も赤みが大きいのは左上です。",
            "最も明るさが大きいのは右上です。",
            "### 左上\n- 明るさ: 0.8\n### 右上\n- 明るさ: 0.2\n### 左下\n- 明るさ: 0.2\n### 右下\n- 明るさ: 0.2",
            "### 左上\n- 明暗差: 0.5\n### 右上\n- 明暗差: 0.2",
            "### 左上\n- 細かい濃淡: 0.3\n### 右上\n- 細かい濃淡: 0.3\n### 左下\n- 細かい濃淡: 0.3\n### 右下\n- 細かい濃淡: 0.3",
        ])
        w_mix = v5.audit_japanese_text_winner_recovery(mixed, pos_o)
        self.assertEqual(w_mix["per_feature"]["redness"]["status"], "unique_winner")
        self.assertEqual(w_mix["per_feature"]["redness"]["correct"], True)
        self.assertEqual(w_mix["per_feature"]["brightness"]["status"], "contradictory_winner")
        self.assertEqual(w_mix["per_feature"]["contrast"]["status"], "missing_winner")
        self.assertEqual(w_mix["per_feature"]["detail"]["status"], "tied_winner")
        self.assertEqual(w_mix["unique_winner_identifiable_rate"], 0.25)
        self.assertEqual(w_mix["unique_winner_accuracy"], 0.25)
        self.assertEqual(w_mix["conditional_winner_accuracy"], 1.0)

        fake_entry = {"child_id": "c0", "oracles": pos_o}
        fake_recs = [
            {"child_id": "c0", "feature": "redness", "score": 1.0},
            {"child_id": "c0", "feature": "brightness", "score": 0.0},
            {"child_id": "c0", "feature": "contrast", "score": 0.5},
            {"child_id": "c0", "feature": "detail", "score": 0.25},
        ]
        paired = v5.summarize_winner_recovery_with_receiver([fake_entry], {"c0": {"text": mixed}}, fake_recs)
        self.assertEqual(paired["receiver_accuracy_when_winner_correct"], 1.0)
        self.assertEqual(paired["n_winner_correct"], 1)
        self.assertEqual(paired["receiver_accuracy_when_winner_not_correct"], 0.25)
        self.assertEqual(paired["n_winner_not_correct"], 3)

        # Multi-feature clauses must not cross-bleed values, and integer boundaries (-1, 0, 1) must parse.
        multi = (
            "左上の赤み0.9、明るさ0.1。"
            "右上の赤み0.1、明るさ0.9。"
            "左下の赤み0、明るさ0。"
            "右下の赤み-1、明るさ0。"
        )
        parsed_m = v5._extract_japanese_feature_claims(multi)["numeric_values"]
        self.assertEqual(parsed_m["redness"], {"top_left": [0.9], "top_right": [0.1], "bottom_left": [0.0], "bottom_right": [-1.0]})
        self.assertEqual(parsed_m["brightness"], {"top_left": [0.1], "top_right": [0.9], "bottom_left": [0.0], "bottom_right": [0.0]})
        wr_m = v5.audit_japanese_text_winner_recovery(multi, pos_o)
        self.assertEqual(wr_m["per_feature"]["redness"]["status"], "unique_winner")
        self.assertEqual(wr_m["per_feature"]["redness"]["pred_winner"], "top_left")
        self.assertEqual(wr_m["per_feature"]["brightness"]["status"], "unique_winner")
        self.assertEqual(wr_m["per_feature"]["brightness"]["pred_winner"], "top_right")
        for minus in ("-", "−", "－"):
            parsed_b = v5._extract_japanese_feature_claims(
                f"### 左上\n- 赤み（{minus}1〜1）: {minus}1\n- 明るさ（0〜1）: 1\n- 明暗差: 0"
            )["numeric_values"]
            self.assertEqual(parsed_b["redness"]["top_left"], [-1.0], repr(minus))
            self.assertEqual(parsed_b["brightness"]["top_left"], [1.0], repr(minus))
            self.assertEqual(parsed_b["contrast"]["top_left"], [0.0], repr(minus))
        # Leading value before subsequent inline quadrants (Astra R2 #4).
        ml_nums = v5._extract_japanese_feature_claims("左上は赤み0.9、右上0.1、左下0.2、右下0.3。")["numeric_values"]
        self.assertEqual(
            ml_nums["redness"],
            {"top_left": [0.9], "top_right": [0.1], "bottom_left": [0.2], "bottom_right": [0.3]},
        )
        # ASCII hyphen/から ranges, spaced counters, and level labels ignored (Fable R2 #4).
        f_rng = v5._extract_japanese_feature_claims(
            "### 左上\n- 赤み: 0-1 の目安で 0.3\n- 明暗差: 0.3 と 1 枚の壁\n- 赤み: レベル1\n- 明るさ: 0から1で0.6"
        )["numeric_values"]
        self.assertEqual(f_rng["redness"]["top_left"], [0.3])
        self.assertEqual(f_rng["contrast"]["top_left"], [0.3])
        self.assertEqual(f_rng["brightness"]["top_left"], [0.6])

    def test_canonical_gloss_roundtrip_clause_superlatives_and_polarity(self):
        repo_root = Path(__file__).resolve().parents[1]
        _, m_entries, _ = v5.load_manifest(repo_root / "experiments" / "vision" / "v5_manifest.json")
        ev_entries = [e for e in m_entries if e["split"] == "v5_eval"]
        self.assertTrue(len(ev_entries) > 0)
        for e in ev_entries:
            wr = v5.audit_japanese_text_winner_recovery(
                v5.build_numeric_table_text(e["oracles"]), e["oracles"]
            )
            self.assertEqual(wr["unique_winner_identifiable_rate"], 1.0, e["child_id"])
            self.assertEqual(wr["unique_winner_accuracy"], 1.0, e["child_id"])

        for sent in (
            "最も赤みが強いのは左上、最も明るいのは右下です。",
            "左上が最も赤みが強く、右下が最も明るいです。",
        ):
            comp = v5._extract_japanese_feature_claims(sent)["comparative_winners"]
            self.assertEqual(comp["redness"], [frozenset({"top_left"})], sent)
            self.assertEqual(comp["brightness"], [frozenset({"bottom_right"})], sent)
            self.assertEqual(comp["contrast"], [], sent)
            self.assertEqual(comp["detail"], [], sent)

        pos_o = _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")
        for neg_sent in (
            "最も赤みが弱いのは右下です。",
            "右下が一番暗い領域です。",
            "明暗差が最小なのは右上です。",
            "最も細かい濃淡が少ないのは左下です。",
        ):
            wr_n = v5.audit_japanese_text_winner_recovery(neg_sent, pos_o)
            fa_n = v5.audit_japanese_text_facts(neg_sent, pos_o)
            self.assertEqual(fa_n["comparative_claims"], 0, neg_sent)
            self.assertEqual(wr_n["missing_winner_rate"], 1.0, neg_sent)

        wr_mix = v5.audit_japanese_text_winner_recovery(
            "最も赤みが強いのは左上、最も赤みが弱いのは右下です。", pos_o
        )
        self.assertEqual(wr_mix["per_feature"]["redness"]["status"], "unique_winner")
        self.assertEqual(wr_mix["per_feature"]["redness"]["pred_winner"], "top_left")

        for sent, exp in (
            ("最も赤みが強いのは左上ではなく右下です。", {"redness": [frozenset({"bottom_right"})]}),
            ("左上ではなく右下が最も赤みが強い。", {"redness": [frozenset({"bottom_right"})]}),
            ("最も赤みが強いのは左上ではありません。", {}),
            ("左上が最も明るいが右下が最も赤みが強い。", {"brightness": [frozenset({"top_left"})], "redness": [frozenset({"bottom_right"})]}),
            ("最も赤みが強いのは左上だが最も明るいのは右下です。", {"redness": [frozenset({"top_left"})], "brightness": [frozenset({"bottom_right"})]}),
            ("最も明るいのは左上ではありませんが右下は暗いです。", {}),
            ("右下の近くが最も赤みが強い。", {"redness": [frozenset({"bottom_right"})]}),
            ("赤みの度合いが最も強いのは右下です。", {"redness": [frozenset({"bottom_right"})]}),
            ("最も明るい領域は画面の右上が該当します。", {"brightness": [frozenset({"top_right"})]}),
            ("最も赤みが強いのは左上ではなく、右下です。", {"redness": [frozenset({"bottom_right"})]}),
        ):
            comp_r = v5._extract_japanese_feature_claims(sent)["comparative_winners"]
            self.assertEqual({k: v for k, v in comp_r.items() if v}, exp, sent)

        # F1: coordinated ties, repeated contradictory superlatives, and explanatory/partial negation (ja_winner_recovery_v6).
        self.assertEqual(v5.JA_SCORER_VERSION, "ja_winner_recovery_v6")
        for sent, exp_status, exp_pred in (
            ("最も明るいのは左上と右下です。", "tied_winner", None),
            ("左上と右下が最も明るい。", "tied_winner", None),
            ("左上が最も明るい。右下が最も明るい。", "contradictory_winner", None),
            ("左上が最も明るいわけではありません。", "missing_winner", None),
            ("左上が最も明るいとは言えません。", "missing_winner", None),
            ("最も明るいのは左上と右下ではありません。", "missing_winner", None),
            ("左上ではなく右下が最も明るい。", "unique_winner", "bottom_right"),
        ):
            wr_f1 = v5.audit_japanese_text_winner_recovery(sent, pos_o)
            self.assertEqual(wr_f1["per_feature"]["brightness"]["status"], exp_status, sent)
            self.assertEqual(wr_f1["per_feature"]["brightness"]["pred_winner"], exp_pred, sent)
        self.assertEqual(v5.audit_japanese_text_facts("最も明るいのは左上と右下です。", pos_o)["comparative_claims"], 0)
        wr_tie_match = v5.audit_japanese_text_winner_recovery(
            "最も明るいのは左上と右下です。\n### 左上\n- 明るさ: 0.8\n### 右上\n- 明るさ: 0.2\n### 左下\n- 明るさ: 0.2\n### 右下\n- 明るさ: 0.8",
            pos_o,
        )
        self.assertEqual(wr_tie_match["per_feature"]["brightness"]["status"], "tied_winner")
        wr_tie_mismatch = v5.audit_japanese_text_winner_recovery(
            "最も明るいのは左上と右下です。\n### 左上\n- 明るさ: 0.8\n### 右上\n- 明るさ: 0.8\n### 左下\n- 明るさ: 0.2\n### 右下\n- 明るさ: 0.2",
            pos_o,
        )
        self.assertEqual(wr_tie_mismatch["per_feature"]["brightness"]["status"], "contradictory_winner")
        # Round 1 JA auxiliary scoring refinements (ja_winner_recovery_v6):
        for sent, exp_status, exp_pred in (
            ("最も明るいのは左上というわけではありません。", "missing_winner", None),
            ("最も明るいのは左上とは言えません。", "missing_winner", None),
            ("最も明るいのは左上とは限りません。", "missing_winner", None),
            ("最も明るいのは左上と右下というわけではありません。", "missing_winner", None),
            ("左上が最も明るいことは間違いありません。", "unique_winner", "top_left"),
            ("左上が最も明るいのではないでしょうか。", "unique_winner", "top_left"),
            ("左上が最も明るいものの影も少ない。", "unique_winner", "top_left"),
            # Round 2 Delta closing sentences (Fable B1 + Astra #3; ja_winner_recovery_v6 retained with 0/384 frozen diffs):
            ("左上が最も明るいとは思えない。", "missing_winner", None),
            ("左上が最も明るいとは断言できない。", "missing_winner", None),
            ("左上が最も明るいとは考えられない。", "missing_winner", None),
            ("左上が最も明るいようには見えない。", "missing_winner", None),
            ("左上が最も明るいわけがない。", "missing_winner", None),
            ("左上が最も明るいはずがない。", "missing_winner", None),
            ("左上が最も明るいとは必ずしも言えない。", "missing_winner", None),
            ("最も明るいのは左上とは思えない。", "missing_winner", None),
            ("左上が最も明るいことは間違いない。", "unique_winner", "top_left"),
        ):
            wr_r1 = v5.audit_japanese_text_winner_recovery(sent, pos_o)
            self.assertEqual(wr_r1["per_feature"]["brightness"]["status"], exp_status, sent)
            self.assertEqual(wr_r1["per_feature"]["brightness"]["pred_winner"], exp_pred, sent)

    def test_sender_vs_receiver_body_token_lengths(self):
        model_dir = v5.DEFAULT_MODEL_DIRS["4b"]
        if not model_dir.is_dir() or importlib.util.find_spec("transformers") is None:
            self.skipTest("Cached Qwen3-VL-4B tokenizer not available")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        body = "赤みは右上です。"
        body_ids = tok.encode(body, add_special_tokens=False)
        eos_id = tok.convert_tokens_to_ids("<|im_end|>")
        gen_rec = {
            "token_ids": [*body_ids, eos_id],
            "text": body,
            "generated_tokens": len(body_ids) + 1,
            "stop_reason": "eos",
            "sender_forward_calls": 1,
        }
        v_tok = v5._message_variant(tok, gen_rec, token_limit=2048)
        self.assertEqual(v_tok["sender_generated_token_ids_len"], 8)
        self.assertEqual(v_tok["receiver_body_tokens"], 7)
        self.assertTrue(v_tok["sender_ended_with_eos"])
        self.assertEqual(v_tok["sender_stop_reason"], "eos")
        self.assertFalse(v_tok["body_truncated_for_delivery"])
        v_byte = v5._message_variant(tok, gen_rec, byte_limit=2056)
        self.assertEqual(v_byte["receiver_body_tokens"], 7)
        self.assertEqual(v_tok["sent_utf8_bytes"], v_byte["sent_utf8_bytes"])

        msg_path = Path(r"C:\Users\nyham\.cache\beyond-tokens-vision-data\run_cache\4b\generations\messages.jsonl")
        if msg_path.is_file():
            eval_rows = [
                json.loads(ln) for ln in msg_path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and json.loads(ln).get("split") == "v5_eval"
            ]
            t_lens = [v5._message_variant(tok, r["free_ja"], token_limit=2048)["receiver_body_tokens"] for r in eval_rows]
            b_lens = [v5._message_variant(tok, r["free_ja"], byte_limit=2056)["receiver_body_tokens"] for r in eval_rows]
            self.assertEqual(t_lens, b_lens)
            self.assertEqual(sum(t_lens) / len(t_lens), 211.4921875)

    def test_question_prior_balanced_macro_and_tightened_start_ok(self):
        # Tie-breaking uses QUADRANTS order (top_left before top_right).
        dev_tie = [
            {"child_id": "d0", "parent_id": "pd0", "stratum": "indoor", "oracles": _mk_oracle("top_right", "top_left", "bottom_left", "bottom_right")},
            {"child_id": "d1", "parent_id": "pd1", "stratum": "indoor", "oracles": _mk_oracle("top_left", "top_right", "bottom_left", "bottom_right")},
        ]
        ev_tie = [
            {"child_id": "e0", "parent_id": "pe0", "stratum": "indoor", "oracles": _mk_oracle("top_left", "top_left", "bottom_left", "bottom_right")},
        ]
        res_tie = v5.evaluate_question_prior_baseline(dev_tie, ev_tie)
        self.assertEqual(res_tie["prior_by_feature"]["redness"], "top_left")
        self.assertEqual(res_tie["prior_by_feature"]["brightness"], "top_left")

        # Initial V5 manifest verification.
        repo_root = Path(__file__).resolve().parents[1]
        _, m_entries, _ = v5.load_manifest(repo_root / "experiments" / "vision" / "v5_manifest.json")
        dev_e = [e for e in m_entries if e["split"] == "dev"]
        eval_e = [e for e in m_entries if e["split"] == "v5_eval"]
        prior = v5.evaluate_question_prior_baseline(dev_e, eval_e)
        self.assertEqual(prior["prior_by_feature"], {
            "redness": "bottom_right",
            "brightness": "top_left",
            "contrast": "top_left",
            "detail": "bottom_right",
        })
        self.assertEqual(prior["correct"], 158)
        self.assertEqual(prior["total"], 512)
        self.assertAlmostEqual(prior["parent_mean_accuracy"], 0.30859375)
        self.assertEqual(prior["decoupled_pair_both_correct_count"], 47)
        self.assertEqual(prior["total_decoupled_pairs"], 561)
        self.assertEqual(prior["balanced_4x4"]["total_cells"], 16)
        self.assertTrue(prior["balanced_4x4"]["all_16_cells_present"])

        # Tightened start_ok check: none_text 95% CI lower bound > 0.25 must fail & flag leakage/bias.
        self.assertEqual(v5.evaluate_start_conditions(0.80, 0.95, 0.293, 0.251302), (False, True))
        self.assertEqual(v5.evaluate_start_conditions(0.80, 0.95, 0.293, 0.25), (True, False))
        self.assertEqual(v5.evaluate_start_conditions(0.80, 0.95, 0.293, 0.249), (True, False))
        self.assertEqual(v5.evaluate_start_conditions(0.74, 0.95, 0.25, 0.21), (False, False))


if __name__ == "__main__":
    unittest.main()

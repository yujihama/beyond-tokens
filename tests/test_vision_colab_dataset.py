"""Unit tests for V5-07 768x768 oracle generalization, colab_dataset helpers, and built manifest."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from experiments.vision import colab_dataset as cd
from experiments.vision import preflight as pf

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_PIL = HAS_NUMPY and importlib.util.find_spec("PIL") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
ROOT = Path(__file__).resolve().parents[1]


class ColabDatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    @unittest.skipUnless(HAS_NUMPY, "NumPy required")
    def test_quadrant_pixel_features_768_and_general_even_square(self):
        import numpy as np

        side = 768
        half = side // 2
        rgb = np.zeros((side, side, 3), dtype=np.uint8)
        rgb[:half, :half] = (255, 0, 0)
        rgb[:half, half:] = (255, 255, 255)
        yy, xx = np.indices((half, half))
        bw = (((yy + xx) % 2) * 255).astype(np.uint8)
        rgb[half:, :half] = bw[..., None]
        rgb[half:, half:] = (128, 128, 128)

        feats = pf.quadrant_pixel_features(rgb)
        self.assertEqual(feats["redness"]["argmax"], "top_left")
        self.assertAlmostEqual(feats["redness"]["values"]["top_left"], 1.0, places=12)
        self.assertAlmostEqual(feats["redness"]["top1_minus_top2"], 1.0, places=12)
        self.assertEqual(feats["brightness"]["argmax"], "top_right")
        self.assertAlmostEqual(feats["brightness"]["values"]["top_right"], 1.0, places=12)
        self.assertAlmostEqual(feats["brightness"]["values"]["top_left"], 0.2126, places=12)
        self.assertEqual(feats["contrast"]["argmax"], "bottom_left")
        self.assertAlmostEqual(feats["contrast"]["values"]["bottom_left"], 0.5, places=12)
        self.assertEqual(feats["detail"]["argmax"], "bottom_left")
        self.assertAlmostEqual(feats["detail"]["values"]["bottom_left"], 1.0, places=12)
        self.assertEqual(feats["detail"]["values"]["top_right"], 0.0)

        # Uniform 768x768 image detects ties cleanly.
        uni = pf.quadrant_pixel_features(np.full((side, side, 3), 90, dtype=np.uint8))
        for feat in pf.FEATURES:
            self.assertTrue(uni[feat]["tie"])
            self.assertIsNone(uni[feat]["argmax"])
            self.assertEqual(uni[feat]["top1_minus_top2"], 0.0)

        # Default rejects 224x224 (preserving PR #4 preflight test contract), odd, non-square, float32.
        for bad in (
            np.zeros((224, 224, 3), dtype=np.uint8),
            np.zeros((449, 449, 3), dtype=np.uint8),
            np.zeros((448, 768, 3), dtype=np.uint8),
            np.zeros((768, 768, 3), dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                pf.quadrant_pixel_features(bad)

        # Explicit allowed_sides=None supports arbitrary even squares such as 64x64.
        small = np.zeros((64, 64, 3), dtype=np.uint8)
        small[:32, :32] = (255, 0, 0)
        s_feats = pf.quadrant_pixel_features(small, allowed_sides=None)
        self.assertEqual(s_feats["redness"]["argmax"], "top_left")
        with self.assertRaises(ValueError):
            pf.quadrant_pixel_features(np.zeros((63, 63, 3), dtype=np.uint8), allowed_sides=None)

    @unittest.skipUnless(HAS_PIL, "Pillow and NumPy required")
    def test_load_validated_srgb_rgb_guards_and_aspect_crop(self):
        import numpy as np
        from PIL import Image

        # Valid 1024x768 landscape image -> center-square crop 768x768 -> exact resize to 768 and 448.
        arr = np.zeros((768, 1024, 3), dtype=np.uint8)
        arr[:, :128] = (0, 255, 0)      # cropped out on left
        arr[:, 128:896] = (200, 50, 10)  # kept center square
        arr[:, 896:] = (0, 0, 255)      # cropped out on right
        ok_path = self.tmp / "landscape_ok.png"
        Image.fromarray(arr, mode="RGB").save(ok_path)
        im768 = cd.load_validated_srgb_rgb(ok_path, side=768)
        im448 = cd.load_validated_srgb_rgb(ok_path, side=448)
        self.assertEqual(im768.size, (768, 768))
        self.assertEqual(im448.size, (448, 448))
        self.assertTrue(np.all(np.asarray(im768) == np.array([200, 50, 10], dtype=np.uint8)))

        # Reject < 768.
        small = self.tmp / "small.png"
        Image.fromarray(np.zeros((767, 800, 3), dtype=np.uint8)).save(small)
        with self.assertRaisesRegex(ValueError, "too small"):
            cd.load_validated_srgb_rgb(small, side=768)

        # Reject aspect > 1.75.
        wide = self.tmp / "wide.png"
        Image.fromarray(np.zeros((768, 1400, 3), dtype=np.uint8)).save(wide)
        with self.assertRaisesRegex(ValueError, "Aspect ratio"):
            cd.load_validated_srgb_rgb(wide, side=768)

        # Reject corrupt ICC, untagged non-sRGB EXIF ColorSpace, 16-bit RGB PNG, and ICC-less CMYK.
        bad_icc = self.tmp / "bad_icc.png"
        Image.fromarray(np.zeros((800, 800, 3), dtype=np.uint8)).save(bad_icc, icc_profile=b"corrupt")
        with self.assertRaisesRegex(ValueError, "ICC"):
            cd.load_validated_srgb_rgb(bad_icc, side=768)

        exif = Image.Exif()
        exif[0xA001] = 65535
        non_srgb = self.tmp / "non_srgb.png"
        Image.fromarray(np.zeros((800, 800, 3), dtype=np.uint8)).save(non_srgb, exif=exif)
        with self.assertRaisesRegex(ValueError, "ColorSpace"):
            cd.load_validated_srgb_rgb(non_srgb, side=768)

        def png_chunk(ctype: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", 4, 4, 16, 2, 0, 0, 0)
        raw_scan = b"".join(b"\x00" + b"\x80\x00" * 12 for _ in range(4))
        rgb16 = self.tmp / "rgb16.png"
        rgb16.write_bytes(
            b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", zlib.compress(raw_scan)) + png_chunk(b"IEND", b"")
        )
        with self.assertRaisesRegex(ValueError, "bit depth"):
            cd.load_validated_srgb_rgb(rgb16, side=768)

        cmyk = self.tmp / "cmyk.tif"
        Image.fromarray(np.zeros((800, 800, 4), dtype=np.uint8), mode="CMYK").save(cmyk)
        with self.assertRaisesRegex(ValueError, "CMYK"):
            cd.load_validated_srgb_rgb(cmyk, side=768)

    @unittest.skipUnless(HAS_NUMPY, "NumPy required")
    def test_perceptual_duplicate_thresholds_and_initial_bans(self):
        import numpy as np

        rng = np.random.default_rng(7)
        base = rng.uniform(20.0, 230.0, size=(768,))
        bank = np.stack([base, rng.uniform(20.0, 230.0, size=(768,))], axis=0)
        norms = np.linalg.norm(bank, axis=1)

        # Identical / near-identical cosine > 0.985 rejected.
        scaled = np.clip(base * 1.25, 0.0, 255.0)
        dup, max_cos, _, _ = cd.check_perceptual_duplicate(scaled, float(np.linalg.norm(scaled)), bank, norms)
        self.assertTrue(dup)
        self.assertGreater(max_cos, 0.985)

        # Small additive shift with MAD < 12.0 rejected even if cosine < 0.985 on low-norm vector.
        low_base = np.full((768,), 15.0, dtype=np.float64)
        low_cand = np.full((768,), 15.0, dtype=np.float64)
        low_cand[:384] = 25.0
        low_cand[384:] = 5.0
        low_bank = low_base[None, :]
        low_norms = np.asarray([float(np.linalg.norm(low_base))], dtype=np.float64)
        dup_mad, _, min_mad, _ = cd.check_perceptual_duplicate(
            low_cand, float(np.linalg.norm(low_cand)), low_bank, low_norms
        )
        self.assertTrue(dup_mad)
        self.assertLess(min_mad, 12.0)

        # Orthogonal bright/dark pattern passes both checks.
        pat_a = np.where((np.arange(768) % 2) == 0, 240.0, 10.0)
        pat_b = np.where((np.arange(768) % 2) == 0, 10.0, 240.0)
        dup_ok, cos_ok, mad_ok, _ = cd.check_perceptual_duplicate(
            pat_b, float(np.linalg.norm(pat_b)), pat_a[None, :], np.asarray([float(np.linalg.norm(pat_a))])
        )
        self.assertFalse(dup_ok)
        self.assertLessEqual(cos_ok, 0.985)
        self.assertGreaterEqual(mad_ok, 12.0)

        if cd.DEFAULT_INITIAL_PROCESSED_DIR.is_dir() and cd.DEFAULT_INITIAL_MANIFEST.is_file():
            bans = cd.load_initial_v5_bans()
            self.assertEqual(bans["count_parents"], 384)
            self.assertEqual(bans["count_entries"], 576)
            self.assertEqual(bans["vecs"].shape, (576, 768))

    def test_latin_square_exact_uniformity_and_decoupled_pairs(self):
        for n in (32, 128):
            perms = cd.generate_latin_square_assignments(n, seed=cd.DEFAULT_SEED + n)
            self.assertEqual(len(perms), n)
            oracles = [
                {feat: {"argmax": p[feat], "tie": False} for feat in pf.FEATURES}
                for p in perms
            ]
            for feat in pf.FEATURES:
                for q in pf.QUADRANTS:
                    cnt = sum(1 for o in oracles if o[feat]["argmax"] == q)
                    self.assertEqual(cnt, n // 4)
            c_eval = pf.evaluate_same_image_feature_contrasts(oracles)
            self.assertEqual(c_eval["total_decoupled_pairs"], 6 * n)
            self.assertEqual(c_eval["best_question_blind_accuracy"], 0.25)
            self.assertEqual(c_eval["single_feature_shortcut_pair_accuracy"], 0.0)
            for v in c_eval["single_feature_shortcut_accuracy"].values():
                self.assertEqual(v, 0.25)
            for v in c_eval["constant_quadrant_accuracy"].values():
                self.assertEqual(v, 0.25)
            prior = cd._evaluate_question_prior_self(oracles)
            self.assertEqual(prior["accuracy"], 0.25)

        for bad_n in (0, -4, 10, 33):
            with self.assertRaises(ValueError):
                cd.generate_latin_square_assignments(bad_n, seed=1)

    @unittest.skipUnless(HAS_PIL, "Pillow and NumPy required")
    def test_controlled_stimulus_tiers_and_png_roundtrip(self):
        import numpy as np
        from PIL import Image

        rng = np.random.default_rng(2026)
        yy, xx = np.indices((768, 768), dtype=np.float64)
        base = np.stack([
            110.0 + 40.0 * np.sin(xx / 55.0) + 15.0 * np.cos(yy / 40.0),
            115.0 + 35.0 * np.cos(xx / 60.0) + 20.0 * np.sin(yy / 50.0),
            120.0 + 30.0 * np.sin((xx + yy) / 70.0),
        ], axis=-1)
        base += rng.normal(0.0, 5.0, size=base.shape)
        base_img = Image.fromarray(np.clip(np.rint(base), 0, 255).astype(np.uint8), mode="RGB")

        perm = {
            "redness": "bottom_right",
            "brightness": "top_left",
            "contrast": "bottom_left",
            "detail": "top_right",
        }
        prev_margins = {f: -1.0 for f in pf.FEATURES}
        for tier in cd.TIER_NAMES:
            out_img, oracle_rt, meta = cd.build_controlled_stimulus(base_img, perm, tier, "unit_parent", 123)
            self.assertTrue(meta["converged"])
            buf = io.BytesIO()
            out_img.save(buf, format="PNG", compress_level=6)
            with Image.open(io.BytesIO(buf.getvalue())) as reloaded:
                arr = np.asarray(reloaded.convert("RGB"), dtype=np.uint8)
            oracle_check = pf.quadrant_pixel_features(arr)
            ok, margins = cd._check_controlled_oracle(oracle_check, perm, cd.MARGIN_TIERS[tier])
            self.assertTrue(ok, msg=f"Tier {tier} failed check: {margins}")
            for f in pf.FEATURES:
                self.assertEqual(oracle_check[f]["argmax"], oracle_rt[f]["argmax"])
                self.assertGreater(margins[f], prev_margins[f])
                prev_margins[f] = margins[f]

    @unittest.skipUnless(HAS_PIL and HAS_TRANSFORMERS, "Pillow, NumPy, and Transformers required")
    def test_preprocessor_reconstruction_exact_and_negative_controls(self):
        import numpy as np
        from PIL import Image

        q_ip, g_ip = cd._load_pinned_image_processors()
        rng = np.random.default_rng(999)
        for side in (768, 448):
            arr = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
            img = Image.fromarray(arr, mode="RGB")

            qo = q_ip(images=[img], return_tensors="np")
            qr = cd.reconstruct_qwen38_effective_rgb(
                qo["pixel_values"],
                qo["image_grid_thw"],
                image_mean=tuple(float(v) for v in q_ip.image_mean),
                image_std=tuple(float(v) for v in q_ip.image_std),
                rescale_factor=float(q_ip.rescale_factor),
                patch_size=int(q_ip.patch_size),
                merge_size=int(q_ip.merge_size),
                temporal_patch_size=int(q_ip.temporal_patch_size),
            )
            self.assertTrue(np.array_equal(arr, qr))

            go = g_ip(images=[img], return_tensors="np")
            gr = cd.reconstruct_gemma4_effective_rgb(
                go["pixel_values"],
                go["image_position_ids"],
                go["num_soft_tokens_per_image"],
                patch_size=int(g_ip.patch_size),
                pooling_kernel_size=int(g_ip.pooling_kernel_size),
                rescale_factor=float(g_ip.rescale_factor),
            )
            if side == 768:
                self.assertTrue(np.array_equal(arr, gr))
            else:
                self.assertEqual(gr.shape, (768, 768, 3))

            if side == 768:
                # Negative control: break Qwen3.8 temporal slice equality.
                bad_qpv = np.array(qo["pixel_values"], copy=True)
                bad_qpv[0, 0] += 0.5
                with self.assertRaisesRegex(ValueError, "temporal"):
                    cd.reconstruct_qwen38_effective_rgb(bad_qpv, qo["image_grid_thw"])

                # Negative control: non-zero Gemma4 padding pixel value.
                bad_gpv = np.array(go["pixel_values"], copy=True)
                bad_gpv[0, -1, 0] = 0.25
                with self.assertRaisesRegex(ValueError, "padding"):
                    cd.reconstruct_gemma4_effective_rgb(
                        bad_gpv, go["image_position_ids"], go["num_soft_tokens_per_image"]
                    )

                # Negative control: duplicate Gemma4 valid coordinate.
                bad_pos = np.array(go["image_position_ids"], copy=True)
                bad_pos[0, 1] = bad_pos[0, 0]
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    cd.reconstruct_gemma4_effective_rgb(
                        go["pixel_values"], bad_pos, go["num_soft_tokens_per_image"]
                    )

    def test_built_colab_manifest_and_audit_integrity(self):
        m_path = cd.DEFAULT_MANIFEST_OUT
        a_path = cd.DEFAULT_AUDIT_OUT
        if not m_path.is_file() or not a_path.is_file():
            self.skipTest("v5_colab_manifest.json or dataset_audit.json not yet generated")

        m_raw = m_path.read_bytes()
        a_raw = a_path.read_bytes()
        self.assertNotIn(b"\r", m_raw)
        self.assertNotIn(b"\r", a_raw)

        manifest = json.loads(m_raw.decode("utf-8"))
        audit = json.loads(a_raw.decode("utf-8"))
        self.assertFalse(audit["gate_verdict_allowed"])
        self.assertEqual(audit["manifest_sha256"], hashlib.sha256(m_raw).hexdigest())
        self.assertEqual(manifest["total_parents"], 416)
        self.assertEqual(audit["total_parents"], 416)
        # 416 natural_768 + 416 controlled_768 + 128 dev natural_448 + 128 dev controlled_448 = 1088
        self.assertEqual(manifest["total_entries"], 1088)
        self.assertEqual(len(manifest["entries"]), 1088)

        # Zero overlap with initial V5.
        disj = audit["disjointness_audit"]
        self.assertTrue(all(v == 0 for v in disj["overlap_vs_initial_v5"].values()))
        self.assertTrue(all(v == 0 for v in disj["overlap_cross_split"].values()))
        self.assertLessEqual(disj["max_cosine_vs_initial_v5"], cd.COSINE_SIM_MAX)
        self.assertGreaterEqual(disj["min_mad_vs_initial_v5"], cd.MEAN_ABS_DIFF_MIN)

        # Every split has exact 25% controlled_768 uniformity, 6/6 decoupled pairs, and non-overlapping tiers.
        for split_name, expected_n in (("smoke", 32), ("train", 128), ("dev", 128), ("v5_eval", 128)):
            sp = audit["splits"][split_name]
            self.assertEqual(sp["parents"], expected_n)
            ctrl = sp["controlled_768"]
            self.assertEqual(ctrl["question_only_prior"]["accuracy"], 0.25)
            self.assertEqual(ctrl["contrast_audit"]["best_question_blind_accuracy"], 0.25)
            self.assertEqual(ctrl["contrast_audit"]["single_feature_shortcut_pair_accuracy"], 0.0)
            self.assertEqual(ctrl["contrast_audit"]["total_decoupled_pairs"], 6 * expected_n)
            for feat in pf.FEATURES:
                self.assertEqual(list(ctrl["quadrant_distribution"][feat].values()), [expected_n // 4] * 4)
            t1 = ctrl["tiers"]["tier1_subtle"]["achieved_margin_ranges"]
            t2 = ctrl["tiers"]["tier2_moderate"]["achieved_margin_ranges"]
            t3 = ctrl["tiers"]["tier3_clear"]["achieved_margin_ranges"]
            for feat in pf.FEATURES:
                self.assertLess(t1[feat]["max"], t2[feat]["min"])
                self.assertLess(t2[feat]["max"], t3[feat]["min"])

        # Preprocessor checks: 768x768 must show exact uint8 match and joint_comparable == 416 per task.
        for task_768 in ("natural_768", "controlled_768"):
            pv = audit["preprocessor_verification"][task_768]
            self.assertEqual(pv["qwen38_27b"]["exact_uint8_match_count"], 416)
            self.assertEqual(pv["gemma4_12b"]["exact_uint8_match_count"], 416)
            self.assertEqual(pv["joint_comparable_count"], 416)
            self.assertEqual(pv["excluded_count"], 0)

    @unittest.skipUnless(HAS_PIL, "Pillow and NumPy required")
    def test_v2_config_multiscale_carrier_window_and_v1_defaults(self):
        import numpy as np
        from PIL import Image

        # v1 default configuration must remain completely unchanged.
        c1 = cd._get_stimulus_config("v1")
        self.assertEqual(c1["dataset_id"], "v5_07_wikimedia_cc0_pd_colab_v1")
        self.assertEqual(c1["window_power"], 0.35)
        self.assertEqual(c1["detail_carrier"], "checker_1px")
        self.assertEqual(cd.MARGIN_TIERS["tier1_subtle"]["redness"], (0.03, 0.07))
        self.assertEqual(cd.MARGIN_TIERS["tier1_subtle"]["detail"], (0.012, 0.03))

        # v2 configuration: window power 0.15, multi-scale 0.25/0.45/0.30, stronger blur, stepped tiers.
        c2 = cd._get_stimulus_config("v2")
        self.assertEqual(c2["dataset_id"], "v5_07_wikimedia_cc0_pd_colab_v2")
        self.assertEqual(c2["window_power"], 0.15)
        self.assertEqual(c2["detail_carrier"], "multiscale_1_2_4")
        self.assertEqual(c2["detail_weights"], (0.25, 0.45, 0.30))
        self.assertEqual(c2["blur_radii_by_tier"]["tier1_subtle"][0], 5.0)
        self.assertEqual(c2["blur_radii_by_tier"]["tier2_moderate"][0], 6.5)
        self.assertEqual(c2["blur_radii_by_tier"]["tier3_clear"][0], 6.5)
        self.assertEqual(cd.MARGIN_TIERS_V2["tier1_subtle"]["redness"], (0.14, 0.20))
        self.assertEqual(cd.MARGIN_TIERS_V2["tier1_subtle"]["detail"], (0.055, 0.085))
        self.assertEqual(cd.MARGIN_TIERS_V2["tier2_moderate"]["redness"], (0.21, 0.29))
        self.assertEqual(cd.MARGIN_TIERS_V2["tier2_moderate"]["detail"], (0.090, 0.135))
        self.assertEqual(cd.MARGIN_TIERS_V2["tier3_clear"]["redness"], (0.30, 0.42))
        self.assertEqual(cd.MARGIN_TIERS_V2["tier3_clear"]["detail"], (0.140, 0.210))
        for feat in pf.FEATURES:
            self.assertLess(
                cd.MARGIN_TIERS_V2["tier1_subtle"][feat][1],
                cd.MARGIN_TIERS_V2["tier2_moderate"][feat][0],
            )
            self.assertLess(
                cd.MARGIN_TIERS_V2["tier2_moderate"][feat][1],
                cd.MARGIN_TIERS_V2["tier3_clear"][feat][0],
            )

        with self.assertRaises(ValueError):
            cd._get_stimulus_config("v99")

        # Window mean with power=0.15 is much broader (~0.80) than v1 power=0.35 (~0.67).
        b1 = cd._build_edit_bases(768, "seed_k", stimulus_version="v1")
        b2 = cd._build_edit_bases(768, "seed_k", stimulus_version="v2")
        self.assertAlmostEqual(b2["win_mean"], 0.80, delta=0.05)
        self.assertGreater(b2["win_mean"], b1["win_mean"] + 0.10)

        # Verify exact multi-scale carrier formula.
        yy, xx = np.indices((384, 384), dtype=np.float64)
        yi, xi = yy.astype(np.int64), xx.astype(np.int64)
        expected_ms = (
            0.25 * np.where(((yi + xi) % 2) == 0, 1.0, -1.0)
            + 0.45 * np.where((((yi // 2) + (xi // 2)) % 2) == 0, 1.0, -1.0)
            + 0.30 * np.where((((yi // 4) + (xi // 4)) % 2) == 0, 1.0, -1.0)
        )
        got_ms = cd._build_detail_carrier(yy, xx, stimulus_version="v2")
        self.assertTrue(np.array_equal(got_ms, expected_ms))

        # Controlled stimulus v2 converges across all 3 tiers and survives lossless PNG round-trip.
        rng = np.random.default_rng(202602)
        base = np.stack([
            110.0 + 40.0 * np.sin(xx / 55.0) + 15.0 * np.cos(yy / 40.0),
            115.0 + 35.0 * np.cos(xx / 60.0) + 20.0 * np.sin(yy / 50.0),
            120.0 + 30.0 * np.sin((xx + yy) / 70.0),
        ], axis=-1)
        base_full = np.tile(base, (2, 2, 1))
        base_full += rng.normal(0.0, 5.0, size=base_full.shape)
        base_img = Image.fromarray(np.clip(np.rint(base_full), 0, 255).astype(np.uint8), mode="RGB")
        perm = {
            "redness": "bottom_right",
            "brightness": "top_left",
            "contrast": "bottom_left",
            "detail": "top_right",
        }
        prev_margins = {f: -1.0 for f in pf.FEATURES}
        for tier in cd.TIER_NAMES:
            out_img, oracle_rt, meta = cd.build_controlled_stimulus(
                base_img, perm, tier, "unit_parent_v2", 123, stimulus_version="v2"
            )
            self.assertTrue(meta["converged"])
            self.assertEqual(meta["stimulus_version"], "v2")
            buf = io.BytesIO()
            out_img.save(buf, format="PNG", compress_level=6)
            with Image.open(io.BytesIO(buf.getvalue())) as reloaded:
                arr = np.asarray(reloaded.convert("RGB"), dtype=np.uint8)
            oracle_check = pf.quadrant_pixel_features(arr)
            ok, margins = cd._check_controlled_oracle(oracle_check, perm, cd.MARGIN_TIERS_V2[tier])
            self.assertTrue(ok, msg=f"v2 tier {tier} failed check: {margins}")
            for f in pf.FEATURES:
                self.assertEqual(oracle_check[f]["argmax"], oracle_rt[f]["argmax"])
                self.assertGreater(margins[f], prev_margins[f])
                prev_margins[f] = margins[f]

    def test_built_colab_v2_manifest_and_audit_integrity(self):
        m_path = cd.DEFAULT_V2_MANIFEST_OUT
        a_path = cd.DEFAULT_V2_AUDIT_OUT
        if not m_path.is_file() or not a_path.is_file():
            self.skipTest("v5_colab_v2_manifest.json or dataset_audit_v2.json not yet generated")

        m_raw = m_path.read_bytes()
        a_raw = a_path.read_bytes()
        self.assertNotIn(b"\r", m_raw)
        self.assertNotIn(b"\r", a_raw)

        manifest = json.loads(m_raw.decode("utf-8"))
        audit = json.loads(a_raw.decode("utf-8"))
        self.assertEqual(manifest["dataset_id"], cd.DATASET_ID_V2)
        self.assertEqual(manifest["stimulus_version"], "v2")
        self.assertEqual(audit["dataset_id"], cd.DATASET_ID_V2)
        self.assertEqual(audit["stimulus_version"], "v2")
        self.assertFalse(audit["gate_verdict_allowed"])
        self.assertEqual(audit["manifest_sha256"], hashlib.sha256(m_raw).hexdigest())
        self.assertEqual(manifest["total_parents"], 416)
        self.assertEqual(manifest["total_entries"], 1088)
        self.assertEqual(audit["convergence_stats"]["converged_count"], 416)
        self.assertEqual(audit["convergence_stats"]["failed_count"], 0)
        self.assertEqual(audit["v1_natural_reuse_check"]["natural_768_png_matches_v1"], 416)
        self.assertEqual(audit["v1_natural_reuse_check"]["dev_natural_448_png_matches_v1"], 128)

        # Canonical dev RGB merkle digests present for all 4 dev tasks.
        merkle = audit["dev_rgb_merkle_sha256"]
        self.assertEqual(merkle, manifest["dev_rgb_merkle_sha256"])
        for tname in ("natural_768", "controlled_768", "natural_448", "controlled_448"):
            self.assertEqual(len(merkle[tname]), 64)
            int(merkle[tname], 16)

        # Zero overlap vs initial V5 & across splits.
        disj = audit["disjointness_audit"]
        self.assertTrue(all(v == 0 for v in disj["overlap_vs_initial_v5"].values()))
        self.assertTrue(all(v == 0 for v in disj["overlap_cross_split"].values()))
        self.assertLessEqual(disj["max_cosine_vs_initial_v5"], cd.COSINE_SIM_MAX)
        self.assertGreaterEqual(disj["min_mad_vs_initial_v5"], cd.MEAN_ABS_DIFF_MIN)

        # Exact 25% uniformity, 6/6 decoupled pairs, and non-overlapping v2 margin tiers.
        for split_name, expected_n in (("smoke", 32), ("train", 128), ("dev", 128), ("v5_eval", 128)):
            sp = audit["splits"][split_name]
            self.assertEqual(sp["parents"], expected_n)
            ctrl = sp["controlled_768"]
            self.assertEqual(ctrl["question_only_prior"]["accuracy"], 0.25)
            self.assertEqual(ctrl["contrast_audit"]["best_question_blind_accuracy"], 0.25)
            self.assertEqual(ctrl["contrast_audit"]["single_feature_shortcut_pair_accuracy"], 0.0)
            self.assertEqual(ctrl["contrast_audit"]["total_decoupled_pairs"], 6 * expected_n)
            for feat in pf.FEATURES:
                self.assertEqual(list(ctrl["quadrant_distribution"][feat].values()), [expected_n // 4] * 4)
            for tier_name, bounds in cd.MARGIN_TIERS_V2.items():
                achieved = ctrl["tiers"][tier_name]["achieved_margin_ranges"]
                for feat in pf.FEATURES:
                    self.assertGreaterEqual(achieved[feat]["min"], bounds[feat][0])
                    self.assertLessEqual(achieved[feat]["max"], bounds[feat][1])

        # Exact 416/416 CPU preprocessor match on both 768 tasks.
        for task_768 in ("natural_768", "controlled_768"):
            pv = audit["preprocessor_verification"][task_768]
            self.assertEqual(pv["qwen38_27b"]["exact_uint8_match_count"], 416)
            self.assertEqual(pv["gemma4_12b"]["exact_uint8_match_count"], 416)
            self.assertEqual(pv["joint_comparable_count"], 416)
            self.assertEqual(pv["excluded_count"], 0)


if __name__ == "__main__":
    unittest.main()

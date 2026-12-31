"""Check local snapshot validation, V5-01 oracles, and atomic CLI output without GPU/network."""
from contextlib import redirect_stdout
from types import SimpleNamespace
import hashlib
import importlib.util
from importlib.metadata import version
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.vision import preflight as pf

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_PIL = HAS_NUMPY and importlib.util.find_spec("PIL") is not None
HAS_QWEN = (importlib.util.find_spec("torch") is not None and
            importlib.util.find_spec("transformers") is not None and version("transformers") == "5.27.1")
ROOT = Path(__file__).resolve().parents[1]


class PreflightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "snapshot"
        self.root.mkdir()
        files = {"config.json": b"{}", "chat_template.json": b"original", "model.safetensors": b"weights"}
        for name, raw in files.items():
            (self.root / name).write_bytes(raw)
        spec = dict(repo="local", revision="fixture", bf16_weight_bytes=85,
                    sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
        catalog = self.root.parent / "catalog.json"
        catalog.write_text(json.dumps({"mock": spec}), encoding="utf-8")
        guard = patch.object(pf, "MODELS", catalog)
        guard.start()
        self.addCleanup(guard.stop)

    def test_metadata_only_at_limit_and_over_limit(self):
        with redirect_stdout(io.StringIO()) as stream, patch.object(pf, "image_smoke") as gpu:
            pf.main(["--model-dir", str(self.root), "--vram-bytes", "100"])
        gpu.assert_not_called()
        report = json.loads(stream.getvalue())
        self.assertEqual(report["mode"], "snapshot_only")
        self.assertEqual(report["limit_bytes"], 85)
        self.assertFalse(report["gate_verdict_allowed"])
        with self.assertRaisesRegex(RuntimeError, "85%"):
            pf.verify_snapshot(self.root, 99)
        for bad_cap in (0, -1, True, False):
            with self.subTest(capacity=bad_cap), self.assertRaises(ValueError):
                pf.verify_snapshot(self.root, bad_cap)

    def test_reject_overrides_cache_strays_and_bad_config(self):
        for filename in ("chat_template.jinja", "adapter_config.json", "extra.safetensors"):
            (self.root / filename).touch()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                pf.verify_snapshot(self.root, 100)
            (self.root / filename).unlink()

        # Legitimate HF .cache metadata passes
        cache = self.root / ".cache" / "huggingface" / "download"
        cache.mkdir(parents=True)
        (self.root / ".cache" / "huggingface" / "CACHEDIR.TAG").write_text("tag", encoding="utf-8")
        (cache / "abc123.metadata").write_text("meta", encoding="utf-8")
        (cache / "89644892e4d85e24eaac8bacfd4f463576704203.json").write_text("{}", encoding="utf-8")
        (cache / "file.lock").write_bytes(b"")
        pf.verify_snapshot(self.root, 100)

        # Forbidden nested files inside .cache fail
        for bad_name in ("stray.safetensors", "adapter_config.json", "config.json", "helper.py", "tpl.jinja"):
            stray = cache / bad_name
            stray.touch()
            with self.subTest(stray=bad_name), self.assertRaisesRegex(ValueError, r"\.cache"):
                pf.verify_snapshot(self.root, 100)
            stray.unlink()

        # Symlink inside .cache fails
        sym_in_cache = cache / "link.metadata"
        sym_in_cache.touch()
        with patch.object(Path, "is_symlink", autospec=True, side_effect=lambda p: p == sym_in_cache):
            with self.assertRaisesRegex(ValueError, r"\.cache"):
                pf.verify_snapshot(self.root, 100)
        sym_in_cache.unlink()

        (self.root / "model.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "model.safetensors"):
            pf.verify_snapshot(self.root, 100)
        (self.root / "model.safetensors").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "model.safetensors"):
            pf.verify_snapshot(self.root, 100)
        (self.root / "chat_template.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "chat_template"):
            pf.verify_snapshot(self.root, 100)

        # Changed, missing, directory, and symlink config.json raise ValueError
        cfg = self.root / "config.json"
        cfg.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "pinned"):
            pf.verify_snapshot(self.root, 100)
        cfg.unlink()
        with self.assertRaisesRegex(ValueError, "Missing or modified file: config.json"):
            pf.verify_snapshot(self.root, 100)
        cfg.mkdir()
        with self.assertRaisesRegex(ValueError, "Missing or modified file: config.json"):
            pf.verify_snapshot(self.root, 100)
        cfg.rmdir()
        cfg.write_bytes(b"{}")
        with patch.object(Path, "is_symlink", autospec=True, side_effect=lambda p: p == cfg):
            with self.assertRaisesRegex(ValueError, "Missing or modified file: config.json"):
                pf.verify_snapshot(self.root, 100)

    def test_cli_non_empty_paths_and_atomic_out(self):
        for bad_args in (
            ["--model-dir", ""],
            ["--model-dir", str(self.root), "--image", ""],
            ["--model-dir", str(self.root), "--cpu-image", ""],
            ["--model-dir", str(self.root), "--out", ""],
        ):
            with self.assertRaises(SystemExit):
                pf.main(bad_args)

        out = self.root.parent / "out.json"
        with redirect_stdout(io.StringIO()):
            pf.main(["--model-dir", str(self.root), "--vram-bytes", "100", "--out", str(out)])
        raw = out.read_bytes()
        self.assertNotIn(b"\r", raw)
        self.assertEqual(json.loads(raw.decode("utf-8"))["mode"], "snapshot_only")
        with self.assertRaises(FileExistsError):
            pf.main(["--model-dir", str(self.root), "--vram-bytes", "100", "--out", str(out)])
        broken_sym = self.root.parent / "broken_out.json"
        with patch.object(Path, "is_symlink", autospec=True, side_effect=lambda p: p == broken_sym):
            with self.assertRaises(FileExistsError):
                pf.main(["--model-dir", str(self.root), "--vram-bytes", "100", "--out", str(broken_sym)])
        with self.assertRaises(FileNotFoundError):
            pf.main(["--model-dir", str(self.root), "--vram-bytes", "100",
                     "--out", str(self.root.parent / "missing_dir" / "out.json")])

        # R1-A3 / R1-F4: hardlink-unsupported rejected before image_smoke with zero leftover file
        import errno
        blocked_out = self.root.parent / "blocked_out.json"
        with patch.object(pf.os, "link", side_effect=OSError(errno.ENOTSUP, "unsupported")), \
                patch.object(pf, "image_smoke") as smoke:
            with self.assertRaisesRegex(OSError, "Hard links are required"):
                pf.main(["--model-dir", str(self.root), "--image", "img.png", "--out", str(blocked_out)])
            smoke.assert_not_called()
        self.assertFalse(blocked_out.exists())

        # Mid-run _write_json_atomic failure still emits valid JSON to stdout
        fail_out = self.root.parent / "fail_out.json"
        with redirect_stdout(io.StringIO()) as stream, \
                patch.object(pf, "_write_json_atomic", side_effect=OSError(errno.EIO, "disk error")):
            with self.assertRaisesRegex(OSError, "disk error"):
                pf.main(["--model-dir", str(self.root), "--vram-bytes", "100", "--out", str(fail_out)])
        emitted = json.loads(stream.getvalue())
        self.assertEqual(emitted["mode"], "snapshot_only")
        self.assertFalse(fail_out.exists())

    @unittest.skipUnless(HAS_NUMPY, "NumPy required for quadrant oracle test")
    def test_quadrant_pixel_features_exact_oracles(self):
        import numpy as np

        rgb = np.zeros((448, 448, 3), dtype=np.uint8)
        # top_left: pure red (R=255, G=0, B=0) -> redness=1.0, Y=0.2126, contrast=0, detail=0
        rgb[:224, :224] = (255, 0, 0)
        # top_right: pure white (255,255,255) -> redness=0.0, Y=1.0, contrast=0, detail=0
        rgb[:224, 224:] = (255, 255, 255)
        # bottom_left: checkerboard of black/white -> brightness=0.5, contrast=0.5, detail=1.0
        yy, xx = np.indices((224, 224))
        bw = (((yy + xx) % 2) * 255).astype(np.uint8)
        rgb[224:, :224] = bw[..., None]
        # bottom_right: constant gray (128,128,128) -> contrast=0, detail=0
        rgb[224:, 224:] = (128, 128, 128)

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

        # Tie detection on uniform image
        uniform = pf.quadrant_pixel_features(np.full((448, 448, 3), 100, dtype=np.uint8))
        for feat in ("redness", "brightness", "contrast", "detail"):
            self.assertTrue(uniform[feat]["tie"])
            self.assertIsNone(uniform[feat]["argmax"])
            self.assertEqual(uniform[feat]["top1_minus_top2"], 0.0)

        # Invalid shape / dtype rejected
        for bad in (np.zeros((224, 224, 3), dtype=np.uint8), np.zeros((448, 448, 3), dtype=np.float32)):
            with self.assertRaises(ValueError):
                pf.quadrant_pixel_features(bad)

        # R1-A1: 4 distinct flat monochromatic quadrants -> exact 0.0 tie for contrast & detail
        mono = np.zeros((448, 448, 3), dtype=np.uint8)
        mono[:224, :224] = (100, 100, 100)
        mono[:224, 224:] = (0, 0, 0)
        mono[224:, :224] = (50, 80, 20)
        mono[224:, 224:] = (200, 200, 200)
        mfeats = pf.quadrant_pixel_features(mono)
        for feat in ("contrast", "detail"):
            self.assertEqual(list(mfeats[feat]["values"].values()), [0.0, 0.0, 0.0, 0.0])
            self.assertTrue(mfeats[feat]["tie"])
            self.assertIsNone(mfeats[feat]["argmax"])
            self.assertEqual(mfeats[feat]["top1_minus_top2"], 0.0)

        # R1-F3: pin _synthetic_textured_canvas() geometry, gray neutrality, range, and SHA-256
        tex = pf._synthetic_textured_canvas()
        self.assertEqual(tex.shape, (448, 448, 3))
        self.assertEqual(tex.dtype, np.uint8)
        self.assertTrue(np.array_equal(tex[..., 0], tex[..., 1]))
        self.assertTrue(np.array_equal(tex[..., 1], tex[..., 2]))
        self.assertEqual((int(tex.min()), int(tex.max())), (56, 230))
        self.assertEqual(
            hashlib.sha256(tex.tobytes()).hexdigest(),
            "f4d44d27372533c23a34ef4094df35d58eb6d0a5b789e2cc75c974110598ef45",
        )

    @unittest.skipUnless(HAS_NUMPY, "NumPy required for decoupled contrast tests")
    def test_four_way_decoupled_and_confounded_feature_contrasts(self):
        import numpy as np

        decoupled = pf.build_four_way_decoupled_stimulus()
        d_oracle = pf.quadrant_pixel_features(decoupled)
        for feat in pf.FEATURES:
            self.assertFalse(d_oracle[feat]["tie"])
        self.assertEqual(
            tuple(d_oracle[f]["argmax"] for f in pf.FEATURES),
            ("top_left", "top_right", "bottom_left", "bottom_right"),
        )
        oracle_pred = {f: d_oracle[f]["argmax"] for f in pf.FEATURES}
        d_eval = pf.evaluate_same_image_feature_contrasts([d_oracle], [oracle_pred])
        self.assertEqual(d_eval["total_decoupled_pairs"], 6)
        self.assertTrue(d_eval["has_decoupled_pairs"])
        self.assertEqual(d_eval["best_question_blind_accuracy"], 0.25)
        self.assertEqual(d_eval["single_feature_shortcut_pair_accuracy"], 0.0)
        self.assertEqual(d_eval["overall_accuracy"], 1.0)
        self.assertEqual(d_eval["decoupled_pair_both_correct_rate"], 1.0)

        # Owner's confounded 4-image dataset: balanced winners, 0 ties, 0 decoupled pairs.
        yy, xx = np.indices((224, 224))
        checker = np.where((((yy + xx) % 2) == 0)[..., None], (255, 0, 0), (255, 255, 255))
        boxes = {
            "top_left": (slice(0, 224), slice(0, 224)),
            "top_right": (slice(0, 224), slice(224, 448)),
            "bottom_left": (slice(224, 448), slice(0, 224)),
            "bottom_right": (slice(224, 448), slice(224, 448)),
        }
        conf_oracles = []
        for quad in pf.QUADRANTS:
            img = np.full((448, 448, 3), 48, dtype=np.uint8)
            rs, cs = boxes[quad]
            img[rs, cs] = checker.astype(np.uint8)
            o = pf.quadrant_pixel_features(img)
            for feat in pf.FEATURES:
                self.assertFalse(o[feat]["tie"])
                self.assertEqual(o[feat]["argmax"], quad)
            conf_oracles.append(o)
        c_eval = pf.evaluate_same_image_feature_contrasts(
            conf_oracles,
            [{f: o[f]["argmax"] for f in pf.FEATURES} for o in conf_oracles],
        )
        self.assertEqual(c_eval["single_feature_shortcut_accuracy"]["brightness"], 1.0)
        self.assertEqual(c_eval["best_question_blind_accuracy"], 1.0)
        self.assertEqual(c_eval["total_decoupled_pairs"], 0)
        self.assertFalse(c_eval["has_decoupled_pairs"])
        self.assertIsNone(c_eval["single_feature_shortcut_pair_accuracy"])
        self.assertIsNone(c_eval["decoupled_pair_both_correct_rate"])

        # D-F4: per-image majority-quadrant upper bound exceeds fixed single-feature and constant shortcuts.
        def mk_oracle(r, b, c, d):
            return {
                feat: {"argmax": quad, "tie": False}
                for feat, quad in zip(pf.FEATURES, (r, b, c, d))
            }

        mixed = [
            mk_oracle("top_right", "top_left", "top_left", "top_left"),
            mk_oracle("top_left", "bottom_left", "top_left", "top_left"),
            mk_oracle("top_left", "top_left", "bottom_right", "top_left"),
            mk_oracle("top_right", "top_right", "top_right", "top_left"),
        ]
        m_eval = pf.evaluate_same_image_feature_contrasts(mixed)
        self.assertEqual(max(m_eval["single_feature_shortcut_accuracy"].values()), 0.625)
        self.assertEqual(max(m_eval["constant_quadrant_accuracy"].values()), 0.625)
        self.assertEqual(m_eval["best_question_blind_accuracy"], 0.75)

        with self.assertRaises(ValueError):
            pf.evaluate_same_image_feature_contrasts([])
        tie_oracle = pf.quadrant_pixel_features(np.full((448, 448, 3), 100, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "Tie"):
            pf.evaluate_same_image_feature_contrasts([tie_oracle])

    @staticmethod
    def _build_adobe_rgb_icc_bytes() -> bytes:
        import struct
        import numpy as np

        def s15f16(val: float) -> int:
            return int(round(val * 65536.0))

        def xy_to_xyz(x: float, y: float) -> np.ndarray:
            return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)

        w_d65 = xy_to_xyz(0.3127, 0.3290)
        w_d50 = np.array([0.9642, 1.0, 0.8249], dtype=np.float64)
        prim = np.column_stack([
            xy_to_xyz(0.64, 0.33),
            xy_to_xyz(0.21, 0.71),
            xy_to_xyz(0.15, 0.06),
        ])
        s_vec = np.linalg.solve(prim, w_d65)
        m_d65 = prim * s_vec[None, :]
        # Bradford chromatic adaptation from D65 to D50.
        m_brad = np.array([
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ], dtype=np.float64)
        src_c = m_brad @ w_d65
        dst_c = m_brad @ w_d50
        adapt = np.linalg.inv(m_brad) @ np.diag(dst_c / src_c) @ m_brad
        m_d50 = adapt @ m_d65

        def xyz_tag(vec) -> bytes:
            return b"XYZ \x00\x00\x00\x00" + struct.pack(">iii", *(s15f16(float(v)) for v in vec))

        def curv_tag(gamma: float) -> bytes:
            return b"curv\x00\x00\x00\x00" + struct.pack(">IH", 1, int(round(gamma * 256.0))) + b"\x00\x00"

        desc_txt = b"AdobeRGB1998-compat\x00"
        desc_data = b"desc\x00\x00\x00\x00" + struct.pack(">I", len(desc_txt)) + desc_txt
        desc_data += b"\x00" * ((4 - len(desc_data) % 4) % 4)
        trc = curv_tag(2.19921875)
        tags = [
            (b"desc", desc_data),
            (b"wtpt", xyz_tag(w_d50)),
            (b"rXYZ", xyz_tag(m_d50[:, 0])),
            (b"gXYZ", xyz_tag(m_d50[:, 1])),
            (b"bXYZ", xyz_tag(m_d50[:, 2])),
            (b"rTRC", trc),
            (b"gTRC", trc),
            (b"bTRC", trc),
        ]
        header_size = 128
        table_size = 4 + 12 * len(tags)
        offset = header_size + table_size
        tag_table = [struct.pack(">I", len(tags))]
        body = bytearray()
        for sig, data in tags:
            pad = (4 - len(data) % 4) % 4
            tag_table.append(struct.pack(">4sII", sig, offset, len(data)))
            body.extend(data)
            body.extend(b"\x00" * pad)
            offset += len(data) + pad
        header = bytearray(header_size)
        struct.pack_into(">I", header, 0, offset)
        struct.pack_into(">I", header, 8, 0x02100000)
        header[12:16] = b"mntr"
        header[16:20] = b"RGB "
        header[20:24] = b"XYZ "
        header[36:40] = b"acsp"
        struct.pack_into(">iii", header, 68, *(s15f16(float(v)) for v in w_d50))
        return bytes(header) + b"".join(tag_table) + bytes(body)

    @unittest.skipUnless(HAS_PIL, "Pillow and NumPy required for ICC color tests")
    def test_load_resized_rgb_icc_and_colorspace_guards(self):
        import numpy as np
        from PIL import Image

        arr = np.zeros((448, 448, 3), dtype=np.uint8)
        arr[:224, :224] = (128, 200, 0)
        arr[:224, 224:] = (100, 10, 0)
        icc_bytes = self._build_adobe_rgb_icc_bytes()
        icc_png = self.root.parent / "adobe_icc.png"
        Image.fromarray(arr).save(icc_png, icc_profile=icc_bytes)

        with Image.open(icc_png) as raw_img:
            naive_feats = pf.quadrant_pixel_features(np.asarray(raw_img.convert("RGB"), dtype=np.uint8))
        self.assertAlmostEqual(naive_feats["redness"]["values"]["top_left"], 128 / 255, places=3)
        self.assertAlmostEqual(naive_feats["redness"]["values"]["top_right"], 100 / 255, places=3)
        self.assertEqual(naive_feats["redness"]["argmax"], "top_left")

        conv = pf._load_resized_rgb(icc_png)
        self.assertNotIn("icc_profile", conv.info)
        conv_arr = np.asarray(conv, dtype=np.uint8)
        conv_feats = pf.quadrant_pixel_features(conv_arr)
        self.assertAlmostEqual(conv_feats["redness"]["values"]["top_left"], 0.302, delta=0.015)
        self.assertAlmostEqual(conv_feats["redness"]["values"]["top_right"], 0.459, delta=0.015)
        self.assertEqual(conv_feats["redness"]["argmax"], "top_right")

        # image_smoke(..., cpu=True) feeds the exact converted 448x448 image to both oracle and processor.
        if HAS_QWEN and importlib.util.find_spec("torchvision"):
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            seen_rgb = []
            model = SimpleNamespace(eval=lambda: model, to=lambda device: model, parameters=lambda: [])
            fake_batch = SimpleNamespace(to=lambda device: fake_batch)

            def cap_encode(proc, rgb_img):
                seen_rgb.append(np.asarray(rgb_img, dtype=np.uint8).copy())
                return fake_batch

            with patch.object(AutoProcessor, "from_pretrained", return_value=object()), \
                    patch.object(pf, "_encode_pil_image", side_effect=cap_encode), \
                    patch.object(pf, "inspect_features", return_value={}), \
                    patch.object(pf, "verify_spatial_alignment", return_value=({"passed": True}, [fake_batch])), \
                    patch.object(pf, "verify_receiver_injection", return_value={"passed": True}), \
                    patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", return_value=(model, {})):
                rep = pf.image_smoke(self.root, icc_png, cpu=True)
            self.assertEqual(len(seen_rgb), 1)
            self.assertTrue(np.array_equal(seen_rgb[0], conv_arr))
            self.assertEqual(
                rep["v5_01_verification"]["input_image_quadrant_features_preflight_only"]["redness"]["argmax"],
                "top_right",
            )

        # Corrupt ICC profile rejected
        bad_icc = self.root.parent / "bad_icc.png"
        Image.fromarray(arr).save(bad_icc, icc_profile=b"not-a-valid-icc")
        with self.assertRaisesRegex(ValueError, "ICC"):
            pf._load_resized_rgb(bad_icc)

        # Untagged EXIF ColorSpace=65535 rejected
        exif = Image.Exif()
        exif[0xA001] = 65535
        untagged_non_srgb = self.root.parent / "untagged_65535.png"
        Image.fromarray(arr).save(untagged_non_srgb, exif=exif)
        with self.assertRaisesRegex(ValueError, "ColorSpace"):
            pf._load_resized_rgb(untagged_non_srgb)

        # Untagged sRGB PNG loads cleanly
        plain = self.root.parent / "plain_srgb.png"
        Image.fromarray(arr).save(plain)
        plain_loaded = pf._load_resized_rgb(plain)
        self.assertEqual(plain_loaded.size, (448, 448))
        self.assertEqual(plain_loaded.mode, "RGB")

        # Alpha / 16-bit modes rejected
        rgba = self.root.parent / "alpha.png"
        Image.fromarray(np.zeros((64, 64, 4), dtype=np.uint8)).save(rgba)
        with self.assertRaisesRegex(ValueError, "mode or transparency"):
            pf._load_resized_rgb(rgba)
        i16 = self.root.parent / "i16.png"
        Image.fromarray(np.zeros((64, 64), dtype=np.uint16)).save(i16)
        with self.assertRaisesRegex(ValueError, "bit depth|mode or transparency"):
            pf._load_resized_rgb(i16)

        # D-A2 / D-F3: pure-Python 16-bit RGB PNG (Pillow opens as mode="RGB" with tile raw mode "RGB;16B").
        import struct
        import zlib

        def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", 4, 4, 16, 2, 0, 0, 0)
        raw_scan = b"".join(b"\x00" + b"\x80\x00" * (4 * 3) for _ in range(4))
        rgb16_png = self.root.parent / "rgb16.png"
        rgb16_png.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", ihdr)
            + png_chunk(b"IDAT", zlib.compress(raw_scan))
            + png_chunk(b"IEND", b"")
        )
        with Image.open(rgb16_png) as probe:
            self.assertEqual(probe.mode, "RGB")
            self.assertEqual(probe.tile[0][3], "RGB;16B")
        with self.assertRaisesRegex(ValueError, "bit depth"):
            pf._load_resized_rgb(rgb16_png)

        # D-A2 / D-F3: ICC-less CMYK TIFF rejected.
        cmyk_tif = self.root.parent / "cmyk_no_icc.tif"
        Image.fromarray(np.zeros((16, 16, 4), dtype=np.uint8), mode="CMYK").save(cmyk_tif)
        with self.assertRaisesRegex(ValueError, "CMYK"):
            pf._load_resized_rgb(cmyk_tif)

        # 5082174579: intact Adobe RGB ICC JPEG vs truncated (num_markers=2) / empty ICC profile.
        icc_jpg = self.root.parent / "adobe_icc.jpg"
        Image.fromarray(arr).save(icc_jpg, format="JPEG", quality=100, subsampling=0, icc_profile=icc_bytes)
        jpg_conv = pf._load_resized_rgb(icc_jpg)
        jpg_feats = pf.quadrant_pixel_features(np.asarray(jpg_conv, dtype=np.uint8))
        self.assertEqual(jpg_feats["redness"]["argmax"], "top_right")
        raw_jpg = bytearray(icc_jpg.read_bytes())
        marker_pos = raw_jpg.index(b"ICC_PROFILE\x00") + 13
        self.assertEqual(raw_jpg[marker_pos], 1)
        raw_jpg[marker_pos] = 2
        trunc_icc = self.root.parent / "adobe_icc_truncated.jpg"
        trunc_icc.write_bytes(bytes(raw_jpg))
        with Image.open(trunc_icc) as probe:
            self.assertIn("icc_profile", probe.info)
            self.assertIsNone(probe.info["icc_profile"])
        with self.assertRaisesRegex(ValueError, "Truncated or empty embedded ICC profile"):
            pf._load_resized_rgb(trunc_icc)

        real_open = Image.open

        def open_with_empty_icc(path):
            im = real_open(path)
            im.info["icc_profile"] = b""
            return im

        with patch.object(Image, "open", side_effect=open_with_empty_icc):
            with self.assertRaisesRegex(ValueError, "Truncated or empty embedded ICC profile"):
                pf._load_resized_rgb(plain)

    @unittest.skipUnless(HAS_QWEN and importlib.util.find_spec("torchvision"),
                         "Requires PyTorch, torchvision and Transformers 5.27.1")
    def test_cpu_and_gpu_budget_are_separate(self):
        import numpy as np
        from PIL import Image
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        image = self.root.parent / "input.png"
        image.write_bytes(b"fixture")
        model = SimpleNamespace(eval=lambda: model, to=lambda device: model, parameters=lambda: [])
        fake_batch = SimpleNamespace(to=lambda device: fake_batch)
        fake_rgb = Image.fromarray(np.zeros((448, 448, 3), dtype=np.uint8))
        with patch.object(AutoProcessor, "from_pretrained", return_value=object()), \
                patch.object(pf, "_load_resized_rgb", return_value=fake_rgb), \
                patch.object(pf, "_encode_pil_image", return_value=fake_batch), \
                patch.object(pf, "inspect_features", return_value={}), \
                patch.object(pf, "verify_spatial_alignment", return_value=({"passed": True}, fake_batch)) as vsa, \
                patch.object(pf, "verify_receiver_injection", return_value={"passed": True}) as vri, \
                patch.object(Qwen3VLForConditionalGeneration, "from_pretrained",
                             return_value=(model, {})) as from_pt, \
                patch.object(pf, "gpu_lock") as lock, patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "is_bf16_supported", return_value=True), \
                patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=100)), \
                patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "synchronize"), \
                patch.object(torch.cuda, "max_memory_reserved", return_value=86) as max_mem:
            report = pf.image_smoke(self.root, image, cpu=True)
            self.assertIs(from_pt.call_args.kwargs["trust_remote_code"], False)
            self.assertIsNone(report["limit_bytes"])
            self.assertNotIn("peak_reserved_bytes", report)
            self.assertIn("v5_01_verification", report)
            lock.assert_not_called()
            # R1-A2: single_image_peak=86 > 85 stops BEFORE V5-01 calls
            vsa.reset_mock()
            vri.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "Peak reserved VRAM"):
                pf.image_smoke(self.root, image, cpu=False)
            lock.assert_called_once()
            vsa.assert_not_called()
            vri.assert_not_called()
            # R1-A2: post-V5-01 peak=86 > 85 also raises RuntimeError
            max_mem.return_value = None
            max_mem.side_effect = [80, 86]
            with self.assertRaisesRegex(RuntimeError, "Peak reserved VRAM"):
                pf.image_smoke(self.root, image, cpu=False)
            vsa.assert_called_once()
            vri.assert_called_once()

    @unittest.skipUnless(HAS_QWEN, "Requires PyTorch and Transformers 5.27.1")
    def test_pool_spatial_grid_and_tiny_v5_01(self):
        import torch

        grid = torch.arange(14 * 14, dtype=torch.bfloat16).unsqueeze(1).repeat(1, 2)
        pooled = pf.pool_spatial_grid(grid, (14, 14), (0, 3, 7, 10, 14))
        self.assertEqual(tuple(pooled.shape), (16, 2))
        self.assertEqual(pooled.dtype, torch.bfloat16)
        # Top-left 3x3 block: rows 0..2, cols 0..2 -> mean((0+1+2+14+15+16+28+29+30)/9) = 15.0
        self.assertAlmostEqual(float(pooled[0, 0]), 15.0, places=3)
        # Second block (3x4): rows 0..2, cols 3..6 -> mean(rows=0..2, cols=3..6) = 14 + 4.5 = 18.5
        self.assertAlmostEqual(float(pooled[1, 0]), 18.5, places=3)
        for bad_cuts in ((0, 7, 7, 14), (1, 7, 14), (0, 7, 13), (0, 14, 7)):
            with self.assertRaises(ValueError):
                pf.pool_spatial_grid(grid, (14, 14), bad_cuts)

        with redirect_stdout(io.StringIO()) as stream:
            pf.main(["--tiny"])
        report = json.loads(stream.getvalue())
        self.assertFalse(report["gate_verdict_allowed"])
        self.assertEqual(report["mode"], "tiny_random_cpu")
        info = report["features"]
        self.assertEqual(info["vision_merger_shape"], [4, 32])
        self.assertEqual(info["deepstack_shapes"], [[4, 32]] * 3)
        self.assertEqual(info["decoder_image_shape"], [4, 32])
        self.assertEqual(info["decoder_layers"], 4)
        v5 = report["v5_01_verification"]
        self.assertTrue(v5["spatial_alignment"]["passed"])
        self.assertEqual(v5["spatial_alignment"]["raw_pixel_values_argmax_bins"], [0, 1, 2, 3])
        self.assertEqual(v5["spatial_alignment"]["deepstack0_argmax_bins"], [0, 1, 2, 3])
        self.assertEqual(v5["spatial_alignment"]["vision_merger_argmax_bins"], [0, 1, 2, 3])
        inj = v5["receiver_injection"]
        self.assertTrue(inj["passed"])
        self.assertTrue(inj["all_finite"])
        self.assertEqual(inj["identity_max_abs_logit_diff"], 0.0)
        self.assertGreater(inj["vision_merger_vs_zero_max_abs_logit_diff"], 0.0)
        self.assertGreater(inj["vision_merger_vs_swapped_max_abs_logit_diff"], 0.0)
        self.assertGreater(inj["decoder_4layer_vs_zero_max_abs_logit_diff"], 0.0)
        self.assertGreater(inj["decoder_4layer_vs_swapped_max_abs_logit_diff"], 0.0)

        # R1-F3: strict argmax tie rejection
        with self.assertRaisesRegex(ValueError, "tie"):
            pf._argmax_and_margin(torch.tensor([1.0, 2.0, 2.0, 0.5]), strict=True)

        # 5081708842: monkeypatching inject_slots with shift or slot permutation raises ValueError
        real_inject = pf.inject_slots

        def shifted_inject(base_emb, slot_start, slot_end, signal):
            out = base_emb.clone()
            out[0, slot_start + 1:slot_end + 1, :] = signal.to(dtype=base_emb.dtype, device=base_emb.device)
            return out

        def permuted_inject(base_emb, slot_start, slot_end, signal):
            return real_inject(base_emb, slot_start, slot_end, signal.flip(0))

        for bad_fn in (shifted_inject, permuted_inject):
            with patch.object(pf, "inject_slots", side_effect=bad_fn):
                with self.assertRaisesRegex(ValueError, "inject_slots"):
                    pf.tiny_v5_01()

        # R1-F3: fast CPU unit test for real-mode verify_spatial_alignment(tiny=False)
        if importlib.util.find_spec("PIL") and HAS_NUMPY:
            import numpy as np

            class FakeBatch(dict):
                def to(self, device):
                    return self

            def fake_encode(proc, img):
                arr = np.asarray(img, dtype=np.float32)
                # Downsample 448x448x3 -> 14x14x1 so each merged token tracks its exact cell
                grid14 = arr.reshape(14, 32, 14, 32, 3).mean(axis=(1, 3, 4))
                pv = torch.from_numpy(grid14.reshape(196, 1)).repeat(1, 4)
                return FakeBatch(pixel_values=pv)

            def make_mock_model(corrupt_merger: bool):
                class FakeVisualModel:
                    rope_deltas = None

                    def __call__(self, *, pixel_values, **kw):
                        feat = pixel_values[:, :1].repeat(1, 2)
                        ds0 = feat.clone()
                        if corrupt_merger and float(feat[0, 0]) != float(feat[195, 0]):
                            # Flip corner signal to bin 7 when top_left differs
                            feat = feat.clone()
                            feat[0] = 0.0
                            feat[195] = 0.0
                        if corrupt_merger:
                            feat = torch.zeros_like(feat)
                            feat[14 * 1 + 13] = pixel_values[:, :1].sum()
                        return SimpleNamespace(
                            image_outputs=SimpleNamespace(
                                deepstack_features=[[ds0]],
                                pooler_output=[feat],
                            )
                        )

                return SimpleNamespace(model=FakeVisualModel())

            with patch.object(pf, "_encode_pil_image", side_effect=fake_encode):
                res, cands = pf.verify_spatial_alignment(
                    make_mock_model(False), processor=object(), device="cpu", tiny=False
                )
                self.assertTrue(res["passed"])
                self.assertEqual(res["vision_merger_argmax_bins"], [0, 3, 12, 15])
                self.assertEqual(len(cands), 2)
                with self.assertRaisesRegex(ValueError, "Textured spatial alignment mismatch"):
                    pf.verify_spatial_alignment(
                        make_mock_model(True), processor=object(), device="cpu", tiny=False
                    )

    def test_committed_preflight_records_integrity(self):
        catalog = json.loads((ROOT / "experiments" / "vision" / "models.json").read_text(encoding="utf-8"))
        expected_img = "cf89da112c01a94faeb4a03f64cd32609225d797c0938f9d3153f3ddf941cab2"

        cpu_path = ROOT / "records" / "vision_preflight_2b_cpu.json"
        cpu_raw = cpu_path.read_bytes()
        self.assertNotIn(b"\r", cpu_raw)
        cpu = json.loads(cpu_raw.decode("utf-8"))
        self.assertFalse(cpu["gate_verdict_allowed"])
        self.assertEqual(cpu["mode"], "single_image_cpu")
        self.assertEqual(cpu["image_sha256"], expected_img)
        self.assertEqual(cpu["sha256"], catalog["2b"]["sha256"])

        for key, filename, exp_layers, exp_hidden, exp_bytes, exp_layer_idx, exp_ub_merger in (
            ("2b", "vision_preflight_2b_cuda.json", 28, 2048, 65536, [7, 14, 21, 28], [7, 9, 4, 15]),
            ("4b", "vision_preflight_4b_cuda.json", 36, 2560, 81920, [9, 18, 27, 36], [0, 3, 12, 15]),
        ):
            with self.subTest(model=key):
                path = ROOT / "records" / filename
                raw = path.read_bytes()
                self.assertNotIn(b"\r", raw)
                rec = json.loads(raw.decode("utf-8"))
                self.assertFalse(rec["gate_verdict_allowed"])
                self.assertEqual(rec["mode"], "single_image_cuda")
                self.assertEqual(rec["image_sha256"], expected_img)
                self.assertEqual(rec["repo"], catalog[key]["repo"])
                self.assertEqual(rec["revision"], catalog[key]["revision"])
                self.assertEqual(rec["transformers"], "5.27.1")
                self.assertEqual(rec["sha256"], catalog[key]["sha256"])
                self.assertEqual(rec["bf16_weight_bytes"], catalog[key]["bf16_weight_bytes"])
                self.assertEqual(rec["limit_bytes"], rec["total_vram_bytes"] * 85 // 100)
                self.assertLessEqual(rec["single_image_peak_reserved_bytes"], rec["peak_reserved_bytes"])
                self.assertLessEqual(rec["peak_reserved_bytes"], rec["limit_bytes"])
                feat = rec["features"]
                self.assertEqual(feat["decoder_layers"], exp_layers)
                self.assertEqual(feat["vision_merger_shape"], [196, exp_hidden])
                self.assertEqual(feat["decoder_image_shape"], [196, exp_hidden])
                sa = rec["v5_01_verification"]["spatial_alignment"]
                self.assertTrue(sa["passed"])
                self.assertEqual(sa["raw_pixel_values_argmax_bins"], [0, 3, 12, 15])
                self.assertEqual(sa["deepstack0_argmax_bins"], [0, 3, 12, 15])
                self.assertEqual(sa["vision_merger_argmax_bins"], [0, 3, 12, 15])
                self.assertEqual(sa["uniform_black_raw_pixel_values_argmax_bins"], [0, 3, 12, 15])
                self.assertEqual(sa["uniform_black_deepstack0_argmax_bins"], [0, 3, 12, 15])
                self.assertEqual(sa["uniform_black_vision_merger_argmax_bins"], exp_ub_merger)
                inj = rec["v5_01_verification"]["receiver_injection"]
                self.assertTrue(inj["passed"])
                self.assertTrue(inj["all_finite"])
                self.assertEqual(inj["layer_indices"], exp_layer_idx)
                self.assertEqual(inj["vision_merger_signal_bytes"], exp_bytes)
                self.assertEqual(inj["decoder_4layer_signal_bytes"], exp_bytes)
                self.assertEqual(inj["identity_max_abs_logit_diff"], 0.0)
                self.assertGreater(inj["vision_merger_vs_zero_max_abs_logit_diff"], 0.0)
                self.assertGreater(inj["vision_merger_vs_swapped_max_abs_logit_diff"], 0.0)
                self.assertGreater(inj["decoder_4layer_vs_zero_max_abs_logit_diff"], 0.0)
                self.assertGreater(inj["decoder_4layer_vs_swapped_max_abs_logit_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()

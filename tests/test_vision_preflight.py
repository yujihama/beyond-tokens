"""Check local snapshot validation without GPU access or network downloads."""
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

HAS_QWEN = (importlib.util.find_spec("torch") is not None and
            importlib.util.find_spec("transformers") is not None and version("transformers") == "5.27.1")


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
        with self.assertRaises(ValueError):
            pf.verify_snapshot(self.root, 0)

    def test_reject_overrides_and_changed_or_missing_files(self):
        for filename in ("chat_template.jinja", "adapter_config.json", "extra.safetensors"):
            (self.root / filename).touch()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                pf.verify_snapshot(self.root, 100)
            (self.root / filename).unlink()
        (self.root / "model.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "model.safetensors"):
            pf.verify_snapshot(self.root, 100)
        (self.root / "model.safetensors").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "model.safetensors"):
            pf.verify_snapshot(self.root, 100)
        (self.root / "chat_template.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "chat_template"):
            pf.verify_snapshot(self.root, 100)
        (self.root / "config.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "pinned"):
            pf.verify_snapshot(self.root, 100)

    @unittest.skipUnless(HAS_QWEN and importlib.util.find_spec("torchvision"),
                         "Requires PyTorch, torchvision and Transformers 5.27.1")
    def test_cpu_and_gpu_budget_are_separate(self):
        import torch
        from transformers import Qwen3VLForConditionalGeneration

        image = self.root.parent / "input.png"
        image.write_bytes(b"fixture")
        model = SimpleNamespace(eval=lambda: model, to=lambda device: model, parameters=lambda: [])
        with patch.object(pf, "image_batch"), patch.object(pf, "inspect_features", return_value={}), \
                patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", return_value=(model, {})), \
                patch.object(pf, "gpu_lock") as lock, patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "is_bf16_supported", return_value=True), \
                patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=100)), \
                patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "synchronize"), \
                patch.object(torch.cuda, "max_memory_reserved", return_value=86):
            report = pf.image_smoke(self.root, image, cpu=True)
            self.assertIsNone(report["limit_bytes"])
            self.assertNotIn("peak_reserved_bytes", report)
            lock.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "Peak reserved VRAM"):
                pf.image_smoke(self.root, image, cpu=False)
            lock.assert_called_once()

    @unittest.skipUnless(HAS_QWEN, "Requires PyTorch and Transformers 5.27.1")
    def test_random_cpu_exposes_all_three_interfaces(self):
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


if __name__ == "__main__":
    unittest.main()

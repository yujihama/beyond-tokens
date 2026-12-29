"""Check a pinned local Qwen3-VL snapshot or inspect a tiny, random CPU model."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform

from experiments.common.gpu_lock import gpu_lock

MODELS = Path(__file__).with_name("models.json")
IMAGE_SIDE = 448


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_snapshot(root: Path, capacity: int | None) -> dict:
    """Check weight budget and all pinned bytes without importing PyTorch."""
    if not root.is_dir() or (capacity is not None and capacity <= 0):
        raise ValueError("Provide a local snapshot directory and positive VRAM capacity")
    catalog = json.loads(MODELS.read_text(encoding="utf-8"))
    digest = _sha256(root / "config.json")
    spec = next((s for s in catalog.values() if s["sha256"]["config.json"] == digest), None)
    if not spec:
        raise ValueError("Expected a pinned Qwen3-VL configuration")
    budget = capacity * 85 // 100 if capacity is not None else None
    weights = spec["bf16_weight_bytes"]
    if budget is not None and weights > budget:
        raise RuntimeError(f"BF16 weights alone ({weights} bytes) exceed the 85% limit ({budget})")
    # The pinned processor includes chat_template.json. No separate templates,
    # adapters, additional weights or tokenizer files may override it.
    allowed = set(spec["sha256"]) | {".gitattributes", "README.md", "LICENSE", ".cache"}
    extra = {p.name for p in root.iterdir()} - allowed
    if extra:
        raise ValueError(f"Unexpected snapshot entries: {sorted(extra)}")
    for name, expected in spec["sha256"].items():
        if Path(name).name != name or not (root / name).is_file() or _sha256(root / name) != expected:
            raise ValueError(f"Missing or modified file: {name}")

    return dict(repo=spec["repo"], revision=spec["revision"], sha256=spec["sha256"],
                bf16_weight_bytes=weights, total_vram_bytes=capacity, limit_bytes=budget)


def inspect_features(model, batch: dict) -> dict:
    """Inspect the same forward pass at the vision merger and decoder image positions."""
    import torch

    cfg = model.config
    ids, grid = batch["input_ids"], batch["image_grid_thw"]
    if ids.shape[0] != 1 or grid.shape != (1, 3):
        raise ValueError("Expected one image in one prompt")
    mask = ids == cfg.image_token_id
    count = int(grid.prod()) // cfg.vision_config.spatial_merge_size**2
    if count <= 0 or int(mask.sum()) != count:
        raise ValueError("Image token count differs from the merged grid")
    with torch.inference_mode():
        out = model.model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
        vision = out.image_outputs
        pooled = vision.pooler_output[0]
        stack = [layer[0] for layer in vision.deepstack_features]
        states = [layer[mask] for layer in out.hidden_states]
        if (not stack or len(stack) != len(cfg.vision_config.deepstack_visual_indexes)
                or len(states) != cfg.text_config.num_hidden_layers + 1
                or not torch.equal(states[0], pooled)):
            raise ValueError("Missing layers or inconsistent visual embedding placement")
        shape = (count, cfg.text_config.hidden_size)
        for tensor in [pooled, *stack, *states]:
            if tensor.shape != shape or not torch.isfinite(tensor).all():
                raise ValueError("Invalid feature shape or non-finite features")
    return dict(image_grid_thw=grid[0].tolist(), image_tokens=count, input_tokens=ids.numel(),
                vision_merger_shape=list(pooled.shape), deepstack_shapes=[list(s.shape) for s in stack],
                deepstack_visual_indexes=list(cfg.vision_config.deepstack_visual_indexes),
                decoder_layers=len(states) - 1, decoder_image_shape=list(shape), dtype=str(pooled.dtype))


def tiny_smoke() -> dict:
    """Check interfaces and tensor alignment only, without a tokenizer or trained weights."""
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                                          "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=3, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
                           num_position_embeddings=16, deepstack_visual_indexes=[0, 1, 2]),
        image_token_id=3, video_token_id=4, vision_start_token_id=1, vision_end_token_id=2)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(4)
        model = Qwen3VLForConditionalGeneration(cfg).eval()
        ids = torch.tensor([[7, 1, 3, 3, 3, 3, 2, 8]])
        batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=(ids == 3).long(),
                     image_grid_thw=torch.tensor([[1, 4, 4]]), pixel_values=torch.randn(16, 1536))
        return inspect_features(model, batch)


def image_batch(root: Path, image: Path):
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    with Image.open(image) as src:
        rgb = src.convert("RGB").resize((IMAGE_SIDE, IMAGE_SIDE), Image.Resampling.BICUBIC)
    chat = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "この画像を観察してください。"}]}]
    prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], images=[rgb], return_tensors="pt")
    if batch["image_grid_thw"].tolist() != [[1, 28, 28]]:
        raise ValueError("Expected one 448×448 image with 16×16 patches")
    return batch


def image_smoke(root: Path, image: Path, *, cpu: bool) -> dict:
    import PIL
    import torchvision
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    device = "cpu" if cpu else "cuda"
    with nullcontext() if cpu else gpu_lock(label="vision_preflight"):
        capacity = None
        if not cpu:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("A CUDA device with native BF16 support is required")
            capacity = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.reset_peak_memory_stats()
        report = verify_snapshot(root, capacity)
        report.update(device=device, torchvision=torchvision.__version__, pillow=PIL.__version__,
                      image_sha256=_sha256(image), image_side=IMAGE_SIDE)
        batch = image_batch(root, image)
        model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
            root, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16, output_loading_info=True)
        if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Snapshot did not fully load")
        model.eval().to(device)
        if any(p.dtype != torch.bfloat16 for p in model.parameters()):
            raise ValueError("Expected BF16 model parameters")
        report["features"] = inspect_features(model, batch.to(device))
        if cpu:
            return report
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_reserved()
        if peak > report["limit_bytes"]:
            raise RuntimeError(f"Peak reserved VRAM ({peak} bytes) exceeds the 85% limit")
        return dict(report, peak_reserved_bytes=peak, device=torch.cuda.get_device_name(0),
                    cuda=torch.version.cuda)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model-dir", type=Path)
    mode.add_argument("--tiny", action="store_true", help="CPU interface test with random weights")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--vram-bytes", type=int, help="Metadata-only capacity (default 16 GiB)")
    group.add_argument("--image", type=Path, help="Run one actual forward pass on a local image with CUDA")
    group.add_argument("--cpu-image", type=Path, help="Check the full BF16 snapshot on CPU without VRAM claims")
    args = parser.parse_args(argv)
    image = args.cpu_image or args.image
    if args.tiny and (image or args.vram_bytes is not None):
        parser.error("--tiny takes no additional arguments")
    if args.tiny or image:
        import torch
        import transformers
        if transformers.__version__ != "5.27.1":
            raise RuntimeError("Use Transformers 5.27.1 for Qwen3-VL feature inspection")
        if args.tiny:
            report = dict(mode="tiny_random_cpu", features=tiny_smoke())
        else:
            report = image_smoke(args.model_dir, image, cpu=args.cpu_image is not None)
            report["mode"] = "single_image_cpu" if args.cpu_image else "single_image_cuda"
        report.update(torch=torch.__version__, transformers=transformers.__version__)
    else:
        capacity = args.vram_bytes if args.vram_bytes is not None else 16 * 2**30
        report = dict(mode="snapshot_only", **verify_snapshot(args.model_dir, capacity))
    print(json.dumps(dict(report, python=platform.python_version(), gate_verdict_allowed=False), indent=2))


if __name__ == "__main__":
    main()

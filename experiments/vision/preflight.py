"""Check a pinned local Qwen3-VL snapshot, run V5-01 checks, or inspect a tiny CPU model."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import tempfile
from typing import Sequence

from experiments.common.gpu_lock import gpu_lock

MODELS = Path(__file__).with_name("models.json")
IMAGE_SIDE = 448
QUADRANTS = ("top_left", "top_right", "bottom_left", "bottom_right")
FEATURES = ("redness", "brightness", "contrast", "detail")
CORNER_BOXES = {
    "top_left": (slice(0, 96), slice(0, 96)),
    "top_right": (slice(0, 96), slice(352, 448)),
    "bottom_left": (slice(352, 448), slice(0, 96)),
    "bottom_right": (slice(352, 448), slice(352, 448)),
}
EXPECTED_REAL_CORNER_BINS = [0, 3, 12, 15]
_CACHE_FORBIDDEN_SUFFIXES = {
    ".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".jinja", ".py",
}
_CACHE_FORBIDDEN_NAMES = {
    "adapter_config.json", "config.json", "chat_template.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "preprocessor_config.json",
    "video_preprocessor_config.json", "generation_config.json",
    "model.safetensors.index.json",
}
_OPTIONAL_TOP_FILES = (".gitattributes", "README.md", "LICENSE")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _non_empty_path(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError("Path argument must not be empty")
    return Path(value)


def _check_hardlink_support(directory: Path) -> None:
    with tempfile.TemporaryDirectory(dir=directory) as tmp_dir:
        probe = Path(tmp_dir) / "probe"
        probe.write_bytes(b"")
        try:
            os.link(probe, Path(tmp_dir) / "probe_link")
        except OSError as exc:
            raise OSError(
                errno.ENOTSUP, "Hard links are required for atomic --out publication"
            ) from exc


def _write_json_atomic(out_path: Path, report: dict) -> None:
    if out_path.exists() or out_path.is_symlink():
        raise FileExistsError(out_path)
    if not out_path.parent.is_dir():
        raise FileNotFoundError(out_path.parent)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp_dir:
        tmp_path = Path(tmp_dir) / "report.json"
        tmp_path.write_text(payload, encoding="utf-8", newline="\n")
        os.link(tmp_path, out_path)


def verify_snapshot(root: Path, capacity: int | None) -> dict:
    """Check weight budget, directory hygiene, and all pinned bytes without importing PyTorch."""
    if not root.is_dir() or (capacity is not None and (type(capacity) is not int or capacity <= 0)):
        raise ValueError("Provide a local snapshot directory and positive VRAM capacity")
    cfg_path = root / "config.json"
    if cfg_path.is_symlink() or not cfg_path.is_file():
        raise ValueError("Missing or modified file: config.json")
    catalog = json.loads(MODELS.read_text(encoding="utf-8"))
    digest = _sha256(cfg_path)
    spec = next((s for s in catalog.values() if s["sha256"]["config.json"] == digest), None)
    if not spec:
        raise ValueError("Expected a pinned Qwen3-VL configuration")
    budget = capacity * 85 // 100 if capacity is not None else None
    weights = spec["bf16_weight_bytes"]
    if budget is not None and weights > budget:
        raise RuntimeError(f"BF16 weights alone ({weights} bytes) exceed the 85% limit ({budget})")
    # The pinned processor includes chat_template.json. No separate templates,
    # adapters, additional weights or tokenizer files may override it.
    allowed = set(spec["sha256"]) | set(_OPTIONAL_TOP_FILES) | {".cache"}
    extra = {p.name for p in root.iterdir()} - allowed
    if extra:
        raise ValueError(f"Unexpected snapshot entries: {sorted(extra)}")
    for name in _OPTIONAL_TOP_FILES:
        opt = root / name
        if (opt.exists() or opt.is_symlink()) and (opt.is_symlink() or not opt.is_file()):
            raise ValueError(f"Invalid optional snapshot file: {name}")
    cache_dir = root / ".cache"
    if cache_dir.exists() or cache_dir.is_symlink():
        if cache_dir.is_symlink() or not cache_dir.is_dir():
            raise ValueError("Invalid .cache directory")
        for entry in cache_dir.rglob("*"):
            if entry.is_symlink():
                raise ValueError(f"Symlink not allowed inside .cache: {entry}")
            if entry.is_file() and (
                entry.suffix.lower() in _CACHE_FORBIDDEN_SUFFIXES
                or entry.name.lower() in _CACHE_FORBIDDEN_NAMES
            ):
                raise ValueError(f"Unexpected file inside .cache: {entry}")
    for name, expected in spec["sha256"].items():
        target = root / name
        if Path(name).name != name or target.is_symlink() or not target.is_file() or _sha256(target) != expected:
            raise ValueError(f"Missing or modified file: {name}")

    return dict(repo=spec["repo"], revision=spec["revision"], sha256=spec["sha256"],
                bf16_weight_bytes=weights, total_vram_bytes=capacity, limit_bytes=budget)


def quadrant_pixel_features(rgb, *, allowed_sides: Sequence[int] | None = (IMAGE_SIDE, 768)) -> dict:
    """Compute Section 16 quadrant pixel-feature oracles from an even square uint8 RGB image."""
    import numpy as np

    arr = np.asarray(rgb)
    if (
        arr.ndim != 3
        or arr.shape[0] != arr.shape[1]
        or arr.shape[2] != 3
        or arr.dtype != np.uint8
        or arr.shape[0] < 2
        or (arr.shape[0] % 2) != 0
        or (allowed_sides is not None and arr.shape[0] not in allowed_sides)
    ):
        raise ValueError(
            f"Expected even square uint8 RGB array (allowed_sides={allowed_sides!r}), "
            f"got shape={arr.shape}, dtype={arr.dtype}"
        )
    side = int(arr.shape[0])
    half = side // 2
    slices = {
        "top_left": (slice(0, half), slice(0, half)),
        "top_right": (slice(0, half), slice(half, side)),
        "bottom_left": (slice(half, side), slice(0, half)),
        "bottom_right": (slice(half, side), slice(half, side)),
    }
    iarr = arr.astype(np.int64)
    r_i, g_i, b_i = iarr[..., 0], iarr[..., 1], iarr[..., 2]
    y_i = 2126 * r_i + 7152 * g_i + 722 * b_i
    n_pix = half * half
    n_edges = 2 * half * (half - 1)
    raw_int: dict[str, dict[str, int]] = {
        "redness": {}, "brightness": {}, "contrast": {}, "detail": {},
    }
    raw_float: dict[str, dict[str, float]] = {
        "redness": {}, "brightness": {}, "contrast": {}, "detail": {},
    }
    for name in QUADRANTS:
        rs, cs = slices[name]
        rq, bq, yq = r_i[rs, cs], b_i[rs, cs], y_i[rs, cs]
        rb_sum = int((rq - bq).sum())
        y_sum = int(yq.sum())
        y2_sum = sum(int(s) for s in (yq * yq).sum(axis=1))
        var_num = n_pix * y2_sum - y_sum * y_sum
        if var_num < 0:
            raise ValueError(f"Negative exact variance numerator for {name}: {var_num}")
        det_sum = int(np.abs(yq[:, 1:] - yq[:, :-1]).sum()) + int(np.abs(yq[1:, :] - yq[:-1, :]).sum())
        raw_int["redness"][name] = rb_sum
        raw_int["brightness"][name] = y_sum
        raw_int["contrast"][name] = var_num
        raw_int["detail"][name] = det_sum
        raw_float["redness"][name] = rb_sum / (n_pix * 255.0)
        raw_float["brightness"][name] = y_sum / (n_pix * 2_550_000.0)
        raw_float["contrast"][name] = math.sqrt(var_num) / (n_pix * 2_550_000.0)
        raw_float["detail"][name] = det_sum / (n_edges * 2_550_000.0)
    result = {}
    for feat in ("redness", "brightness", "contrast", "detail"):
        keys = raw_int[feat]
        vals = raw_float[feat]
        ranked = sorted(keys.items(), key=lambda kv: kv[1], reverse=True)
        top1_name, top1_key = ranked[0]
        top2_name, top2_key = ranked[1]
        tie = (top1_key == top2_key)
        result[feat] = {
            "values": vals,
            "argmax": None if tie else top1_name,
            "tie": tie,
            "top1_minus_top2": 0.0 if tie else float(vals[top1_name] - vals[top2_name]),
        }
    return result


def build_four_way_decoupled_stimulus():
    """Build a (448, 448, 3) uint8 image where each of the 4 features peaks in a distinct quadrant."""
    import numpy as np

    half = IMAGE_SIDE // 2
    arr = np.zeros((IMAGE_SIDE, IMAGE_SIDE, 3), dtype=np.uint8)
    arr[:half, :half] = (255, 0, 0)
    arr[:half, half:] = (255, 255, 255)
    arr[half:, :half // 2] = (0, 0, 0)
    arr[half:, half // 2:half] = (255, 255, 255)
    yy, xx = np.indices((half, half))
    checker = np.where(((yy + xx) % 2) == 0, 64, 192).astype(np.uint8)
    arr[half:, half:] = checker[..., None]
    return arr


def evaluate_same_image_feature_contrasts(
    oracles: Sequence[dict],
    predictions: Sequence[dict] | None = None,
) -> dict:
    """Measure same-image decoupled feature-pair coverage and question-blind shortcuts."""
    oracle_list = list(oracles)
    if not oracle_list:
        raise ValueError("oracles must be non-empty")
    pred_list = None
    if predictions is not None:
        pred_list = list(predictions)
        if len(pred_list) != len(oracle_list):
            raise ValueError("predictions length must match oracles length")
    total_decoupled_pairs = 0
    pair_both_correct = 0
    for idx, oracle in enumerate(oracle_list):
        if not isinstance(oracle, dict):
            raise ValueError(f"Expected dict oracle at index {idx}")
        for feat in FEATURES:
            entry = oracle.get(feat)
            if not isinstance(entry, dict):
                raise ValueError(f"Missing feature {feat!r} in oracle[{idx}]")
            if entry.get("tie") is True:
                raise ValueError(f"Tie detected in oracle[{idx}][{feat!r}]")
            if entry.get("argmax") not in QUADRANTS:
                raise ValueError(f"Invalid argmax in oracle[{idx}][{feat!r}]: {entry.get('argmax')!r}")
        if pred_list is not None:
            pred = pred_list[idx]
            if not isinstance(pred, dict):
                raise ValueError(f"Expected dict prediction at index {idx}")
            for feat in FEATURES:
                if feat not in pred:
                    raise ValueError(f"Missing feature {feat!r} in predictions[{idx}]")
        for i in range(len(FEATURES)):
            f1 = FEATURES[i]
            for j in range(i + 1, len(FEATURES)):
                f2 = FEATURES[j]
                if oracle[f1]["argmax"] != oracle[f2]["argmax"]:
                    total_decoupled_pairs += 1
                    if pred_list is not None:
                        pair_both_correct += int(
                            pred_list[idx][f1] == oracle[f1]["argmax"]
                            and pred_list[idx][f2] == oracle[f2]["argmax"]
                        )
    n_questions = len(oracle_list) * len(FEATURES)
    single_feature_shortcut_accuracy = {
        fixed: sum(o[feat]["argmax"] == o[fixed]["argmax"] for o in oracle_list for feat in FEATURES) / n_questions
        for fixed in FEATURES
    }
    constant_quadrant_accuracy = {
        quad: sum(o[feat]["argmax"] == quad for o in oracle_list for feat in FEATURES) / n_questions
        for quad in QUADRANTS
    }
    has_decoupled = total_decoupled_pairs > 0
    best_question_blind_accuracy = (
        sum(max(Counter(o[feat]["argmax"] for feat in FEATURES).values()) for o in oracle_list)
        / n_questions
    )
    result = {
        "images": len(oracle_list),
        "total_decoupled_pairs": total_decoupled_pairs,
        "has_decoupled_pairs": has_decoupled,
        "single_feature_shortcut_accuracy": single_feature_shortcut_accuracy,
        "constant_quadrant_accuracy": constant_quadrant_accuracy,
        "single_feature_shortcut_pair_accuracy": 0.0 if has_decoupled else None,
        "best_question_blind_accuracy": best_question_blind_accuracy,
    }
    if pred_list is not None:
        correct = sum(
            pred_list[i][feat] == oracle_list[i][feat]["argmax"]
            for i in range(len(oracle_list))
            for feat in FEATURES
        )
        result["overall_accuracy"] = correct / n_questions
        result["decoupled_pair_both_correct_rate"] = (
            (pair_both_correct / total_decoupled_pairs) if has_decoupled else None
        )
    return result


def pool_spatial_grid(
    tokens,
    grid_hw: tuple[int, int] = (14, 14),
    cuts: Sequence[int] = (0, 3, 7, 10, 14),
):
    """Average a (H*W, D) spatial token grid over rectilinear blocks in float32."""
    import torch

    h, w = grid_hw
    if type(h) is not int or type(w) is not int or h <= 0 or w <= 0 or h != w:
        raise ValueError(f"Expected positive square grid_hw, got {grid_hw!r}")
    cut_tuple = tuple(cuts)
    if (len(cut_tuple) < 2
            or not all(type(c) is int for c in cut_tuple)
            or cut_tuple[0] != 0 or cut_tuple[-1] != h
            or not all(a < b for a, b in zip(cut_tuple, cut_tuple[1:]))):
        raise ValueError(f"Invalid monotonic cuts {cut_tuple!r} for grid_hw={grid_hw!r}")
    if tokens.ndim != 2 or tokens.shape[0] != h * w or tokens.shape[1] <= 0:
        raise ValueError(f"Expected tokens shape ({h * w}, D), got {tuple(tokens.shape)}")
    if not torch.isfinite(tokens).all():
        raise ValueError("Non-finite values in spatial token grid")
    grid = tokens.float().reshape(h, w, tokens.shape[1])
    pooled = [
        grid[r0:r1, c0:c1].mean(dim=(0, 1))
        for r0, r1 in zip(cut_tuple, cut_tuple[1:])
        for c0, c1 in zip(cut_tuple, cut_tuple[1:])
    ]
    return torch.stack(pooled, dim=0).to(dtype=tokens.dtype)


def inspect_features(model, batch: dict) -> dict:
    """Inspect the same forward pass at the vision merger and decoder image positions."""
    import torch

    cfg = model.config
    ids, grid = batch["input_ids"], batch["image_grid_thw"]
    if ids.shape[0] != 1 or grid.shape != (1, 3):
        raise ValueError("Expected one image in one prompt")
    merge = cfg.vision_config.spatial_merge_size
    if (grid <= 0).any() or (grid[:, 1:] % merge != 0).any():
        raise ValueError(f"Invalid image_grid_thw {grid.tolist()} for spatial_merge_size={merge}")
    mask = ids == cfg.image_token_id
    count = int(grid.prod()) // merge**2
    if count <= 0 or int(mask.sum()) != count:
        raise ValueError("Image token count differs from the merged grid")
    with torch.inference_mode():
        out = model.model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
        vision = out.image_outputs
        if len(vision.pooler_output) != 1 or any(len(layer) != 1 for layer in vision.deepstack_features):
            raise ValueError("Expected single-image vision outputs")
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


def _load_resized_rgb(image: Path):
    from PIL import Image, ImageCms, ImageOps

    with Image.open(image) as src:
        raw_modes = [
            t[3] if isinstance(t[3], str) else t[3][0]
            for t in getattr(src, "tile", ())
            if len(t) >= 4
            and (
                isinstance(t[3], str)
                or (isinstance(t[3], tuple) and t[3] and isinstance(t[3][0], str))
            )
        ]
        if any(tok in rm for rm in raw_modes for tok in ("16", "32", "F")):
            raise ValueError(f"Unsupported bit depth in raw image mode: {raw_modes!r}")
        tag_v2 = getattr(src, "tag_v2", None)
        if tag_v2 is not None:
            bps = tag_v2.get(258)
            if bps is not None:
                depths = bps if isinstance(bps, (tuple, list)) else (bps,)
                if any(d != 8 for d in depths):
                    raise ValueError(f"Unsupported TIFF BitsPerSample: {depths!r}")
        exif = src.getexif()
        cs = exif.get(0xA001)
        if cs is None:
            try:
                exif_ifd = exif.get_ifd(0x8769)
                if exif_ifd:
                    cs = exif_ifd.get(0xA001)
            except (KeyError, ValueError, OSError):
                cs = None
        has_src_icc = "icc_profile" in src.info
        src_icc = src.info.get("icc_profile")
        if has_src_icc and (not isinstance(src_icc, (bytes, bytearray)) or len(src_icc) == 0):
            raise ValueError("Truncated or empty embedded ICC profile")
        transposed = ImageOps.exif_transpose(src)
        has_tr_icc = "icc_profile" in transposed.info
        tr_icc = transposed.info.get("icc_profile")
        if has_tr_icc and (not isinstance(tr_icc, (bytes, bytearray)) or len(tr_icc) == 0):
            raise ValueError("Truncated or empty embedded ICC profile")
        icc = tr_icc if has_tr_icc else src_icc
        if (transposed.mode in ("I", "I;16", "I;16B", "I;16L", "F")
                or "A" in transposed.mode
                or "transparency" in transposed.info):
            raise ValueError(
                f"Unsupported image mode or transparency: mode={transposed.mode!r}"
            )
        if transposed.mode == "CMYK" and not icc:
            raise ValueError("CMYK image without embedded ICC profile")
        if icc:
            if not isinstance(icc, (bytes, bytearray)):
                raise ValueError("Invalid embedded ICC profile")
            try:
                src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
                srgb_profile = ImageCms.createProfile("sRGB")
                rgb = ImageCms.profileToProfile(
                    transposed, src_profile, srgb_profile, outputMode="RGB"
                )
            except (ImageCms.PyCMSError, OSError, ValueError) as exc:
                raise ValueError(f"Failed to convert embedded ICC profile to sRGB: {exc}") from exc
            if rgb is None:
                raise ValueError("ICC profile conversion returned None")
        elif cs is not None and cs != 1:
            raise ValueError(
                f"Non-sRGB EXIF ColorSpace ({cs}) without embedded ICC profile"
            )
        else:
            rgb = transposed.convert("RGB")
        resized = rgb.resize((IMAGE_SIDE, IMAGE_SIDE), Image.Resampling.BICUBIC)
        resized.info.pop("icc_profile", None)
        return resized


def _encode_pil_image(processor, rgb):
    chat = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "この画像を観察してください。"}]}]
    prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], images=[rgb], return_tensors="pt")
    if batch["image_grid_thw"].tolist() != [[1, 28, 28]]:
        raise ValueError("Expected one 448×448 image with 16×16 patches")
    return batch


def image_batch(root: Path, image: Path):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    rgb = _load_resized_rgb(image)
    return _encode_pil_image(processor, rgb)


def _synthetic_textured_canvas():
    """Build a deterministic image-independent 448x448 grayscale textured RGB canvas."""
    import numpy as np

    yy, xx = np.indices((IMAGE_SIDE, IMAGE_SIDE))
    checker = np.where((((yy // 8) + (xx // 8)) % 2) == 0, 72, 184)
    ramp = (yy * 32) // IMAGE_SIDE + (xx * 32) // IMAGE_SIDE
    gray = np.clip(checker + ramp - 16, 0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=-1)


def _argmax_and_margin(norms, *, strict: bool = True) -> tuple[int, float]:
    ranked = sorted(enumerate(norms.tolist()), key=lambda kv: kv[1], reverse=True)
    idx0, val0 = ranked[0]
    _, val1 = ranked[1]
    if strict and val0 <= val1:
        raise ValueError(f"Non-strict L2-diff argmax tie: top1={val0}, top2={val1}")
    return idx0, float(val0 - val1)


def verify_spatial_alignment(
    model,
    *,
    processor=None,
    device: str = "cpu",
    tiny: bool = False,
) -> tuple[dict, list[dict]]:
    """Verify patch, DeepStack-0, and vision-merger spatial alignment using corner stimuli.

    On real models, the primary gating check uses a deterministic synthetic
    grayscale textured canvas with pure red 96x96 corners (raw pixel values,
    deepstack_features[0], and pooler_output must all hit [0, 3, 12, 15]).
    Uniform black with white 96x96 corners is also evaluated: raw pixel values
    and deepstack_features[0] are gated at [0, 3, 12, 15], while pooler_output
    argmax bins and margins are recorded verbatim as non-gating diagnostics.
    """
    import torch

    with torch.inference_mode():
        if tiny:
            ids = torch.tensor([[7, 1, 3, 3, 3, 3, 2, 8]], device=device)
            base_pv = torch.zeros(16, 1536, device=device)
            base_batch = dict(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                mm_token_type_ids=(ids == 3).long(),
                image_grid_thw=torch.tensor([[1, 4, 4]], device=device),
                pixel_values=base_pv,
            )
            model.model.rope_deltas = None
            base_out = model.model(**base_batch, output_hidden_states=False, use_cache=False, return_dict=True).image_outputs
            base_ds0 = pool_spatial_grid(base_out.deepstack_features[0][0], (2, 2), (0, 1, 2))
            base_merged = pool_spatial_grid(base_out.pooler_output[0], (2, 2), (0, 1, 2))
            base_raw = base_pv.float().reshape(4, -1)
            expected = [0, 1, 2, 3]
            raw_argmax, ds0_argmax, merger_argmax = [], [], []
            raw_margins, ds0_margins, merger_margins = [], [], []
            swapped_candidates = []
            for idx in range(4):
                pv = base_pv.clone()
                pv[idx * 4:(idx + 1) * 4] = 1.0
                stim_batch = dict(base_batch, pixel_values=pv)
                if idx in (0, 3):
                    swapped_candidates.append(stim_batch)
                model.model.rope_deltas = None
                stim_out = model.model(**stim_batch, output_hidden_states=False, use_cache=False, return_dict=True).image_outputs
                stim_ds0 = pool_spatial_grid(stim_out.deepstack_features[0][0], (2, 2), (0, 1, 2))
                stim_merged = pool_spatial_grid(stim_out.pooler_output[0], (2, 2), (0, 1, 2))
                stim_raw = pv.float().reshape(4, -1)
                r_idx, r_m = _argmax_and_margin(torch.linalg.vector_norm(stim_raw - base_raw, dim=-1))
                d_idx, d_m = _argmax_and_margin(torch.linalg.vector_norm((stim_ds0 - base_ds0).float(), dim=-1))
                m_idx, m_m = _argmax_and_margin(torch.linalg.vector_norm((stim_merged - base_merged).float(), dim=-1))
                raw_argmax.append(r_idx); raw_margins.append(r_m)
                ds0_argmax.append(d_idx); ds0_margins.append(d_m)
                merger_argmax.append(m_idx); merger_margins.append(m_m)
            if raw_argmax != expected or ds0_argmax != expected or merger_argmax != expected:
                raise ValueError(
                    f"Tiny spatial alignment mismatch: expected={expected}, "
                    f"raw={raw_argmax}, ds0={ds0_argmax}, merger={merger_argmax}"
                )
            return (
                {
                    "stimulus": "tiny_2x2_unit_blocks",
                    "expected_bins": expected,
                    "raw_pixel_values_argmax_bins": raw_argmax,
                    "raw_pixel_values_margins": raw_margins,
                    "deepstack0_argmax_bins": ds0_argmax,
                    "deepstack0_margins": ds0_margins,
                    "vision_merger_argmax_bins": merger_argmax,
                    "vision_merger_margins": merger_margins,
                    "passed": True,
                },
                swapped_candidates,
            )

        if processor is None:
            raise ValueError("processor is required for real-model spatial alignment verification")
        import numpy as np
        from PIL import Image

        expected = list(EXPECTED_REAL_CORNER_BINS)
        cuts = (0, 3, 7, 10, 14)

        def eval_canvas(bg_arr, corner_color):
            base_batch = _encode_pil_image(processor, Image.fromarray(bg_arr)).to(device)
            model.model.rope_deltas = None
            base_out = model.model(**base_batch, output_hidden_states=False, use_cache=False, return_dict=True).image_outputs
            base_ds0 = pool_spatial_grid(base_out.deepstack_features[0][0], (14, 14), cuts)
            base_merged = pool_spatial_grid(base_out.pooler_output[0], (14, 14), cuts)
            base_raw = base_batch["pixel_values"].float().reshape(196, -1)
            r_args, d_args, m_args = [], [], []
            r_mars, d_mars, m_mars = [], [], []
            corner_batches = {}
            for corner in QUADRANTS:
                arr = bg_arr.copy()
                rs, cs = CORNER_BOXES[corner]
                arr[rs, cs] = corner_color
                stim_batch = _encode_pil_image(processor, Image.fromarray(arr)).to(device)
                corner_batches[corner] = stim_batch
                model.model.rope_deltas = None
                stim_out = model.model(**stim_batch, output_hidden_states=False, use_cache=False, return_dict=True).image_outputs
                stim_ds0 = pool_spatial_grid(stim_out.deepstack_features[0][0], (14, 14), cuts)
                stim_merged = pool_spatial_grid(stim_out.pooler_output[0], (14, 14), cuts)
                stim_raw = stim_batch["pixel_values"].float().reshape(196, -1)
                raw_norms = torch.linalg.vector_norm(
                    pool_spatial_grid(stim_raw - base_raw, (14, 14), cuts), dim=-1
                )
                r_idx, r_m = _argmax_and_margin(raw_norms, strict=True)
                d_idx, d_m = _argmax_and_margin(
                    torch.linalg.vector_norm((stim_ds0 - base_ds0).float(), dim=-1), strict=True
                )
                m_idx, m_m = _argmax_and_margin(
                    torch.linalg.vector_norm((stim_merged - base_merged).float(), dim=-1), strict=False
                )
                r_args.append(r_idx); r_mars.append(r_m)
                d_args.append(d_idx); d_mars.append(d_m)
                m_args.append(m_idx); m_mars.append(m_m)
            return r_args, r_mars, d_args, d_mars, m_args, m_mars, corner_batches

        # Primary gating check: deterministic synthetic grayscale texture + pure red 96x96 corners.
        tex_arr = _synthetic_textured_canvas()
        r_args, r_mars, d_args, d_mars, m_args, m_mars, tex_batches = eval_canvas(tex_arr, (255, 0, 0))
        if (r_args != expected or d_args != expected or m_args != expected
                or any(m <= 0.0 for m in m_mars)):
            raise ValueError(
                f"Textured spatial alignment mismatch: expected={expected}, "
                f"raw={r_args}, ds0={d_args}, merger={m_args}, merger_margins={m_mars}"
            )

        # Diagnostic check: uniform black + white 96x96 corners (gate raw & ds0; record merger verbatim).
        black_arr = np.zeros((IMAGE_SIDE, IMAGE_SIDE, 3), dtype=np.uint8)
        br_args, br_mars, bd_args, bd_mars, bm_args, bm_mars, _ = eval_canvas(black_arr, 255)
        if br_args != expected or bd_args != expected:
            raise ValueError(
                f"Uniform-black raw/ds0 alignment mismatch: expected={expected}, "
                f"raw={br_args}, ds0={bd_args}"
            )
    return (
        {
            "stimulus": "synthetic_textured_8px_checker_ramp_red_96x96_corners",
            "expected_bins": expected,
            "raw_pixel_values_argmax_bins": r_args,
            "raw_pixel_values_margins": r_mars,
            "deepstack0_argmax_bins": d_args,
            "deepstack0_margins": d_mars,
            "vision_merger_argmax_bins": m_args,
            "vision_merger_margins": m_mars,
            "uniform_black_raw_pixel_values_argmax_bins": br_args,
            "uniform_black_raw_pixel_values_margins": br_mars,
            "uniform_black_deepstack0_argmax_bins": bd_args,
            "uniform_black_deepstack0_margins": bd_mars,
            "uniform_black_vision_merger_argmax_bins": bm_args,
            "uniform_black_vision_merger_margins": bm_mars,
            "passed": True,
        },
        [tex_batches["top_left"], tex_batches["bottom_right"]],
    )


def _select_slot_token_id(model, processor=None) -> int:
    cfg = model.config
    forbidden = {
        cfg.image_token_id,
        cfg.video_token_id,
        cfg.vision_start_token_id,
        cfg.vision_end_token_id,
        getattr(cfg, "eos_token_id", None),
        getattr(cfg, "pad_token_id", None),
        getattr(cfg.text_config, "eos_token_id", None),
        getattr(cfg.text_config, "pad_token_id", None),
    }
    if processor is None:
        for cand in (10, 11, 12, 13, 14, 15):
            if cand not in forbidden:
                return cand
        raise ValueError("No non-special slot_token_id available for tiny model")
    tok = processor.tokenizer
    forbidden |= {tok.eos_token_id, tok.pad_token_id} | set(tok.all_special_ids)
    for text in ("A", "X", "Z", "あ"):
        encoded = tok.encode(text, add_special_tokens=False)
        if len(encoded) == 1 and type(encoded[0]) is int and encoded[0] not in forbidden:
            return encoded[0]
    raise ValueError("Failed to find a regular single-token placeholder ID")


def inject_slots(base_emb, slot_start: int, slot_end: int, signal):
    """Clone receiver embeddings and replace [slot_start, slot_end) with signal rows."""
    if base_emb.ndim != 3 or base_emb.shape[0] != 1:
        raise ValueError(f"Expected base_emb shape (1, T, D), got {tuple(base_emb.shape)}")
    if (type(slot_start) is not int or type(slot_end) is not int
            or not (0 <= slot_start < slot_end <= base_emb.shape[1])):
        raise ValueError(
            f"Invalid slot range [{slot_start}, {slot_end}) for sequence length {base_emb.shape[1]}"
        )
    expected_shape = (slot_end - slot_start, base_emb.shape[2])
    if signal.ndim != 2 or tuple(signal.shape) != expected_shape:
        raise ValueError(f"Unexpected signal shape: {tuple(signal.shape)} vs {expected_shape}")
    injected = base_emb.clone()
    injected[0, slot_start:slot_end, :] = signal.to(dtype=base_emb.dtype, device=base_emb.device)
    return injected


def verify_receiver_injection(
    model,
    sender_batch: dict,
    swapped_candidates: Sequence[dict],
    *,
    processor=None,
    device: str = "cpu",
    tiny: bool = False,
) -> dict:
    """Verify text-only receiver B inputs_embeds identity and sender-signal contrast."""
    import torch

    cfg = model.config
    n_slots = 4 if tiny else 16
    grid_hw = (2, 2) if tiny else (14, 14)
    cuts = (0, 1, 2) if tiny else (0, 3, 7, 10, 14)
    n_layers = cfg.text_config.num_hidden_layers
    if tiny:
        layer_indices = [1, 2, 3, 4]
    else:
        if n_layers % 4 != 0:
            raise ValueError(f"Expected num_hidden_layers divisible by 4, got {n_layers}")
        layer_indices = [n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers]
    slot_token_id = _select_slot_token_id(model, processor=processor)

    def extract_signals(batch: dict):
        model.model.rope_deltas = None
        mask = batch["input_ids"] == cfg.image_token_id
        out = model.model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
        if len(out.image_outputs.pooler_output) != 1:
            raise ValueError("Expected single-image vision output")
        vm = pool_spatial_grid(out.image_outputs.pooler_output[0], grid_hw, cuts)
        if tiny:
            dec = torch.stack(
                [out.hidden_states[idx][mask].float().mean(dim=0) for idx in layer_indices], dim=0
            ).to(dtype=vm.dtype)
        else:
            dec = torch.cat(
                [pool_spatial_grid(out.hidden_states[idx][mask], (14, 14), (0, 7, 14))
                 for idx in layer_indices],
                dim=0,
            )
        return vm, dec

    with torch.inference_mode():
        vm_sig, dec_sig = extract_signals(sender_batch)
        if not swapped_candidates:
            raise ValueError("swapped_candidates must be non-empty")
        cand_signals = [extract_signals(b) for b in swapped_candidates]
        dists = [
            float(torch.linalg.vector_norm((c_vm - vm_sig).float()).item())
            for c_vm, _ in cand_signals
        ]
        swap_idx = max(range(len(dists)), key=lambda i: dists[i])
        swap_vm_sig, swap_dec_sig = cand_signals[swap_idx]

        if processor is None:
            prefix_ids = [7, 8]
            suffix_ids = [9]
        else:
            tok = processor.tokenizer
            prefix_ids = tok.encode("受信情報: ", add_special_tokens=False)
            suffix_ids = tok.encode("\nこの情報をもとに次の質問に答えてください。", add_special_tokens=False)
        recv_ids_list = [*prefix_ids, *([slot_token_id] * n_slots), *suffix_ids]
        if cfg.image_token_id in recv_ids_list or cfg.video_token_id in recv_ids_list:
            raise ValueError("Receiver prompt must not contain image or video placeholder tokens")
        recv_ids = torch.tensor([recv_ids_list], dtype=torch.long, device=device)
        recv_mask = torch.ones_like(recv_ids)
        # Clear sender A's cached M-RoPE offset and pass explicit text-only 3D positions
        # so Qwen3VLModel never leaks sender A's rope_deltas into receiver B's inputs_embeds.
        pos3 = torch.arange(len(recv_ids_list), dtype=torch.long, device=device).view(1, 1, -1).expand(3, 1, -1)
        emb_layer = model.get_input_embeddings()
        head = model.get_output_embeddings()
        base_emb = emb_layer(recv_ids)
        slot_start = len(prefix_ids)
        slot_end = slot_start + n_slots

        def forward_last_logits(*, input_ids=None, inputs_embeds=None):
            model.model.rope_deltas = None
            out = model.model(
                input_ids=input_ids,
                attention_mask=recv_mask,
                position_ids=pos3,
                inputs_embeds=inputs_embeds,
                pixel_values=None,
                image_grid_thw=None,
                mm_token_type_ids=None,
                use_cache=False,
                return_dict=True,
            )
            return head(out.last_hidden_state[:, -1, :]).float()

        orig_slots = base_emb[0, slot_start:slot_end, :]
        reinjected_base = inject_slots(base_emb, slot_start, slot_end, orig_slots)
        if not torch.equal(reinjected_base, base_emb):
            raise ValueError("inject_slots identity check failed")
        row_offsets = (torch.arange(n_slots, device=device, dtype=torch.float32) + 101.0).unsqueeze(1)
        probe_vals = row_offsets.expand(n_slots, cfg.text_config.hidden_size).to(
            dtype=base_emb.dtype, device=device
        )
        if int(probe_vals[:, 0].unique().numel()) != n_slots:
            raise ValueError("inject_slots probe rows must be pairwise distinct")
        probed = inject_slots(base_emb, slot_start, slot_end, probe_vals)
        if (not torch.equal(probed[:, :slot_start, :], base_emb[:, :slot_start, :])
                or not torch.equal(probed[:, slot_end:, :], base_emb[:, slot_end:, :])
                or not torch.equal(probed[0, slot_start:slot_end, :], probe_vals)):
            raise ValueError("inject_slots slot placement or prefix/suffix preservation check failed")

        logits_ids = forward_last_logits(input_ids=recv_ids)
        logits_emb_id = forward_last_logits(inputs_embeds=base_emb)
        logits_vm = forward_last_logits(inputs_embeds=inject_slots(base_emb, slot_start, slot_end, vm_sig))
        logits_dec = forward_last_logits(inputs_embeds=inject_slots(base_emb, slot_start, slot_end, dec_sig))
        logits_zero = forward_last_logits(
            inputs_embeds=inject_slots(base_emb, slot_start, slot_end, torch.zeros_like(vm_sig))
        )
        logits_vm_swap = forward_last_logits(
            inputs_embeds=inject_slots(base_emb, slot_start, slot_end, swap_vm_sig)
        )
        logits_dec_swap = forward_last_logits(
            inputs_embeds=inject_slots(base_emb, slot_start, slot_end, swap_dec_sig)
        )

    all_logits = (
        logits_ids, logits_emb_id, logits_vm, logits_dec,
        logits_zero, logits_vm_swap, logits_dec_swap,
    )
    all_finite = all(bool(torch.isfinite(t).all()) for t in all_logits)
    id_diff = float((logits_ids - logits_emb_id).abs().max().item())
    vm_vs_zero = float((logits_vm - logits_zero).abs().max().item())
    vm_vs_swap = float((logits_vm - logits_vm_swap).abs().max().item())
    dec_vs_zero = float((logits_dec - logits_zero).abs().max().item())
    dec_vs_swap = float((logits_dec - logits_dec_swap).abs().max().item())
    if (not all_finite or id_diff != 0.0
            or vm_vs_zero <= 0.0 or vm_vs_swap <= 0.0
            or dec_vs_zero <= 0.0 or dec_vs_swap <= 0.0):
        raise ValueError(
            f"Receiver injection check failed: all_finite={all_finite}, id_diff={id_diff}, "
            f"vm_vs_zero={vm_vs_zero}, vm_vs_swap={vm_vs_swap}, "
            f"dec_vs_zero={dec_vs_zero}, dec_vs_swap={dec_vs_swap}"
        )
    return {
        "slot_token_id": slot_token_id,
        "n_slots": n_slots,
        "receiver_tokens": len(recv_ids_list),
        "layer_indices": layer_indices,
        "swapped_candidate_index": swap_idx,
        "vision_merger_pooled_shape": list(vm_sig.shape),
        "vision_merger_signal_bytes": int(vm_sig.numel() * vm_sig.element_size()),
        "decoder_4layer_pooled_shape": list(dec_sig.shape),
        "decoder_4layer_signal_bytes": int(dec_sig.numel() * dec_sig.element_size()),
        "all_finite": all_finite,
        "identity_max_abs_logit_diff": id_diff,
        "vision_merger_vs_zero_max_abs_logit_diff": vm_vs_zero,
        "vision_merger_vs_swapped_max_abs_logit_diff": vm_vs_swap,
        "decoder_4layer_vs_zero_max_abs_logit_diff": dec_vs_zero,
        "decoder_4layer_vs_swapped_max_abs_logit_diff": dec_vs_swap,
        "passed": True,
    }


def _tiny_config_and_batch():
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
    return model, batch


def tiny_smoke() -> dict:
    """Check interfaces and tensor alignment only, without a tokenizer or trained weights."""
    model, batch = _tiny_config_and_batch()
    return inspect_features(model, batch)


def tiny_v5_01() -> dict:
    """Run V5-01 alignment and receiver injection checks on the tiny random CPU model."""
    model, batch = _tiny_config_and_batch()
    alignment, swapped_batch = verify_spatial_alignment(model, device="cpu", tiny=True)
    injection = verify_receiver_injection(model, batch, swapped_batch, device="cpu", tiny=True)
    return {"spatial_alignment": alignment, "receiver_injection": injection}


def image_smoke(root: Path, image: Path, *, cpu: bool) -> dict:
    import numpy as np
    import PIL
    import torchvision
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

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
        processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        rgb = _load_resized_rgb(image)
        quad_stats = quadrant_pixel_features(np.asarray(rgb, dtype=np.uint8))
        batch = _encode_pil_image(processor, rgb)
        model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
            root, local_files_only=True, use_safetensors=True, trust_remote_code=False,
            dtype=torch.bfloat16, output_loading_info=True)
        if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Snapshot did not fully load")
        model.eval().to(device)
        if any(p.dtype != torch.bfloat16 for p in model.parameters()):
            raise ValueError("Expected BF16 model parameters")
        device_batch = batch.to(device)
        report["features"] = inspect_features(model, device_batch)
        single_image_peak = None
        if not cpu:
            torch.cuda.synchronize()
            single_image_peak = torch.cuda.max_memory_reserved()
            if single_image_peak > report["limit_bytes"]:
                raise RuntimeError(f"Peak reserved VRAM ({single_image_peak} bytes) exceeds the 85% limit")
        alignment, swapped_candidates = verify_spatial_alignment(
            model, processor=processor, device=device, tiny=False
        )
        injection = verify_receiver_injection(
            model, device_batch, swapped_candidates, processor=processor, device=device, tiny=False
        )
        report["v5_01_verification"] = {
            "spatial_alignment": alignment,
            "receiver_injection": injection,
            "input_image_quadrant_features_preflight_only": quad_stats,
        }
        if cpu:
            return report
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_reserved()
        if peak > report["limit_bytes"]:
            raise RuntimeError(f"Peak reserved VRAM ({peak} bytes) exceeds the 85% limit")
        return dict(report, single_image_peak_reserved_bytes=single_image_peak,
                    peak_reserved_bytes=peak, device=torch.cuda.get_device_name(0),
                    cuda=torch.version.cuda)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model-dir", type=_non_empty_path)
    mode.add_argument("--tiny", action="store_true", help="CPU interface test with random weights")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--vram-bytes", type=int, help="Metadata-only capacity (default 16 GiB)")
    group.add_argument("--image", type=_non_empty_path, help="Run one actual forward pass on a local image with CUDA")
    group.add_argument("--cpu-image", type=_non_empty_path, help="Check the full BF16 snapshot on CPU without VRAM claims")
    parser.add_argument("--out", type=_non_empty_path, default=None, help="Write JSON atomically without overwriting")
    args = parser.parse_args(argv)
    image = args.cpu_image or args.image
    if args.tiny and (image or args.vram_bytes is not None):
        parser.error("--tiny takes no additional arguments")
    if args.out is not None:
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(args.out)
        if not args.out.parent.is_dir():
            raise FileNotFoundError(args.out.parent)
        _check_hardlink_support(args.out.parent)
    if args.tiny or image:
        import torch
        import transformers
        if transformers.__version__ != "5.27.1":
            raise RuntimeError("Use Transformers 5.27.1 for Qwen3-VL feature inspection")
        if args.tiny:
            report = dict(mode="tiny_random_cpu", features=tiny_smoke(), v5_01_verification=tiny_v5_01())
        else:
            report = image_smoke(args.model_dir, image, cpu=args.cpu_image is not None)
            report["mode"] = "single_image_cpu" if args.cpu_image else "single_image_cuda"
        report.update(torch=torch.__version__, transformers=transformers.__version__)
    else:
        capacity = args.vram_bytes if args.vram_bytes is not None else 16 * 2**30
        report = dict(mode="snapshot_only", **verify_snapshot(args.model_dir, capacity))
    final_report = dict(report, python=platform.python_version(), gate_verdict_allowed=False)
    print(json.dumps(final_report, indent=2, ensure_ascii=False, allow_nan=False))
    if args.out is not None:
        _write_json_atomic(args.out, final_report)


if __name__ == "__main__":
    main()

"""Offline local Hugging Face model and tokenizer loading utilities."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import inspect
import os
from pathlib import Path
import platform
import sys
from typing import Any

QWEN_05B_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
QWEN_15B_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

PINNED_MODEL_ARTIFACT_SHA256: dict[str, str] = {
    "QWEN_05B": "3d86dc11b16c6602840481e5958a2872c71356644a0cd392b2ff8a9e5c571364",
    "QWEN_15B": "4f8652adc59a00e0ff7ed439b7059a87d0f91eaa69695aa812dd3721dbf57c2c",
}
_ARTIFACT_EXACT_NAMES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
)
_ARTIFACT_SHA_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], str] = {}
_ARTIFACT_CACHE_THRESHOLD_BYTES = 64 * 1024 * 1024


def compute_model_artifact_sha256(model_dir: str | Path) -> str:
    """Compute a deterministic SHA-256 fingerprint over local config, tokenizer, and weight files."""
    mdir = Path(model_dir)
    if not mdir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {mdir}")
    files = sorted(
        (
            f
            for f in mdir.iterdir()
            if f.is_file()
            and (
                f.name in _ARTIFACT_EXACT_NAMES
                or f.suffix == ".safetensors"
                or (f.name.startswith("pytorch_model") and f.suffix == ".bin")
            )
        ),
        key=lambda x: x.name,
    )
    if not files:
        raise FileNotFoundError(f"No model config/tokenizer/weight files found in: {mdir}")
    file_stats = [(f, f.stat()) for f in files]
    total_bytes = sum(st.st_size for _, st in file_stats)
    cache_key = (
        str(mdir.resolve()),
        tuple((f.name, int(st.st_size), int(st.st_mtime_ns)) for f, st in file_stats),
    )
    if total_bytes > _ARTIFACT_CACHE_THRESHOLD_BYTES and cache_key in _ARTIFACT_SHA_CACHE:
        return _ARTIFACT_SHA_CACHE[cache_key]
    h = hashlib.sha256()
    for f, st in file_stats:
        h.update(f"{f.name}\0{st.st_size}\0".encode("utf-8"))
        with f.open("rb") as fp:
            while chunk := fp.read(4 * 1024 * 1024):
                h.update(chunk)
    digest = h.hexdigest()
    if total_bytes > _ARTIFACT_CACHE_THRESHOLD_BYTES:
        _ARTIFACT_SHA_CACHE[cache_key] = digest
    return digest

_QWEN_05B_REPO_DIR = "models--Qwen--Qwen2.5-0.5B-Instruct"
_QWEN_15B_REPO_DIR = "models--Qwen--Qwen2.5-1.5B-Instruct"
_LEGACY_WIN_HF_HUB = Path(r"C:\Users\nyham\.cache\huggingface\hub")

_MODEL_ENV_VARS = {
    "QWEN_05B": "BEYOND_TOKENS_QWEN_05B_PATH",
    "QWEN_15B": "BEYOND_TOKENS_QWEN_15B_PATH",
}
_MODEL_REPO_DIRS = {
    "QWEN_05B": _QWEN_05B_REPO_DIR,
    "QWEN_15B": _QWEN_15B_REPO_DIR,
}
_MODEL_REVISIONS = {
    "QWEN_05B": QWEN_05B_REVISION,
    "QWEN_15B": QWEN_15B_REVISION,
}


def resolve_default_model_path(model_key: str) -> Path:
    """Resolve local snapshot path for a known model alias via env vars and standard HF caches.

    If BEYOND_TOKENS_QWEN_{05B,15B}_PATH is explicitly set, it is returned verbatim without fallback.
    """
    env_var = _MODEL_ENV_VARS[model_key]
    explicit = os.environ.get(env_var, "").strip()
    if explicit:
        return Path(explicit)

    repo_dir = _MODEL_REPO_DIRS[model_key]
    revision = _MODEL_REVISIONS[model_key]
    rel = Path(repo_dir) / "snapshots" / revision

    hub_candidates: list[Path] = []
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub_cache:
        hub_candidates.append(Path(hf_hub_cache))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        hub_candidates.append(Path(hf_home) / "hub")
    hub_candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    hub_candidates.append(_LEGACY_WIN_HF_HUB)

    seen: set[str] = set()
    first_candidate: Path | None = None
    for hub_root in hub_candidates:
        key = str(hub_root)
        if key in seen:
            continue
        seen.add(key)
        candidate = hub_root / rel
        if first_candidate is None:
            first_candidate = candidate
        if candidate.is_dir():
            return candidate
    assert first_candidate is not None
    return first_candidate


QWEN_05B_PATH = resolve_default_model_path("QWEN_05B")
QWEN_15B_PATH = resolve_default_model_path("QWEN_15B")

MODELS: dict[str, dict[str, Any]] = {
    "QWEN_05B": {
        "key": "QWEN_05B",
        "name": "Qwen2.5-0.5B-Instruct",
        "path": QWEN_05B_PATH,
        "revision": QWEN_05B_REVISION,
        "model_type": "qwen2",
        "num_hidden_layers": 24,
        "hidden_size": 896,
        "tie_word_embeddings": True,
    },
    "QWEN_15B": {
        "key": "QWEN_15B",
        "name": "Qwen2.5-1.5B-Instruct",
        "path": QWEN_15B_PATH,
        "revision": QWEN_15B_REVISION,
        "model_type": "qwen2",
        "num_hidden_layers": 28,
        "hidden_size": 1536,
        "tie_word_embeddings": True,
    },
}


def set_offline_env() -> None:
    """Enforce strictly offline Hugging Face / Transformers execution."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def resolve_model_spec(model_key_or_path: str | Path) -> dict[str, Any]:
    """Resolve a known model alias ('QWEN_05B', 'QWEN_15B') or local path."""
    if isinstance(model_key_or_path, str) and model_key_or_path in MODELS:
        spec = dict(MODELS[model_key_or_path])
        resolved_path = resolve_default_model_path(model_key_or_path)
        spec["path"] = resolved_path
        if not resolved_path.is_dir():
            raise FileNotFoundError(f"Model directory not found: {resolved_path}")
        return spec
    path = Path(model_key_or_path)
    if not path.is_dir() or not (path / "config.json").is_file():
        raise FileNotFoundError(f"Local HF model directory not found: {path}")
    for key, base_spec in MODELS.items():
        candidate = resolve_default_model_path(key)
        if candidate.is_dir() and candidate.resolve() == path.resolve():
            spec = dict(base_spec)
            spec["path"] = candidate
            return spec
    return {
        "key": path.name,
        "name": path.name,
        "path": path,
        "revision": path.name,
    }


def resolve_device_and_dtype(device: str = "auto", dtype: str = "auto") -> tuple[str, str]:
    """Pick execution device and dtype, preferring CUDA and BF16."""
    import torch

    dev = device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = dtype
    if dt == "auto":
        if dev == "cuda":
            dt = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        else:
            dt = "float32"
    return dev, dt


def load_tokenizer(model_key_or_path: str | Path):
    """Load tokenizer offline without remote code."""
    set_offline_env()
    spec = resolve_model_spec(model_key_or_path)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(spec["path"]),
        local_files_only=True,
        trust_remote_code=False,
    )


def load_causal_lm(
    model_key_or_path: str | Path,
    device: str = "auto",
    dtype: str = "auto",
    freeze_params: bool = True,
    untie_embeddings: bool = False,
):
    """Load CausalLM offline with safetensors. Callers must hold gpu_lock for CUDA.

    Returns (model, config, metadata_dict).
    """
    set_offline_env()
    spec = resolve_model_spec(model_key_or_path)
    import torch
    import transformers

    dev, dt = resolve_device_and_dtype(device=device, dtype=dtype)
    config = transformers.AutoConfig.from_pretrained(
        str(spec["path"]),
        local_files_only=True,
        trust_remote_code=False,
    )
    if config.model_type not in {"qwen2", "qwen3", "llama"}:
        raise ValueError(f"Unsupported model_type: {config.model_type!r}")
    if getattr(config, "quantization_config", None):
        raise ValueError("Quantized models are not supported.")
    was_tied = bool(getattr(config, "tie_word_embeddings", False))
    load_kwargs: dict[str, Any] = {
        "config": config,
        "trust_remote_code": False,
        "use_safetensors": True,
        "local_files_only": True,
    }
    sig = inspect.signature(transformers.AutoModelForCausalLM.from_pretrained)
    if "dtype" in sig.parameters:
        load_kwargs["dtype"] = getattr(torch, dt)
    else:
        load_kwargs["torch_dtype"] = getattr(torch, dt)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(spec["path"]), **load_kwargs
    )
    if untie_embeddings:
        in_weight = model.get_input_embeddings().weight
        out_emb = model.get_output_embeddings()
        cloned = torch.nn.Parameter(in_weight.detach().clone())
        # Ensure lm_head.weight starts numerically identical to embed_tokens.weight
        # without sharing storage, even when model.safetensors omits lm_head.weight.
        out_emb.weight = cloned
        model.config.tie_word_embeddings = False
        if hasattr(config, "tie_word_embeddings"):
            config.tie_word_embeddings = False
        new_in = model.get_input_embeddings().weight
        new_out = model.get_output_embeddings().weight
        if new_in.data_ptr() == new_out.data_ptr():
            raise RuntimeError("Failed to untie input and output embeddings (shared storage).")
        max_diff = float((new_in.detach().float() - new_out.detach().float()).abs().max().item())
        if max_diff != 0.0:
            raise RuntimeError(f"Untied lm_head differs from embed_tokens: max_diff={max_diff}")
    model = model.to(dev)
    if freeze_params:
        for p in model.parameters():
            p.requires_grad_(False)
    model.eval()
    artifact_sha256 = compute_model_artifact_sha256(spec["path"])
    expected_pinned = PINNED_MODEL_ARTIFACT_SHA256.get(spec["key"])
    if expected_pinned is not None:
        pinned_verified = artifact_sha256 == expected_pinned
        effective_revision = spec["revision"] if pinned_verified else f"custom:{artifact_sha256}"
    else:
        pinned_verified = False
        effective_revision = f"{spec['revision']}:{artifact_sha256[:16]}"
    meta = {
        "model_key": spec["key"],
        "model_name": spec["name"],
        "model_path": str(spec["path"]),
        "model_revision": effective_revision,
        "declared_model_revision": spec["revision"],
        "model_artifact_sha256": artifact_sha256,
        "pinned_revision_verified": pinned_verified,
        "model_type": config.model_type,
        "num_hidden_layers": int(config.num_hidden_layers),
        "hidden_size": int(config.hidden_size),
        "vocab_size": int(config.vocab_size),
        "max_position_embeddings": int(getattr(config, "max_position_embeddings", 0)),
        "config_tie_word_embeddings_original": was_tied,
        "config_tie_word_embeddings_loaded": bool(getattr(config, "tie_word_embeddings", False)),
        "device": dev,
        "dtype": dt,
    }
    return model, config, meta


def layer_indices_by_fraction(
    num_layers: int,
    fractions: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00),
) -> list[int]:
    """Return 0-based decoder layer indices closest to the requested depth fractions."""
    indices: list[int] = []
    for f in fractions:
        idx = int(round(f * num_layers)) - 1
        idx = max(0, min(num_layers - 1, idx))
        indices.append(idx)
    return indices


def get_env_metadata() -> dict[str, Any]:
    """Collect runtime software and GPU metadata."""
    set_offline_env()
    import numpy as np
    import safetensors
    import torch
    import transformers

    info: dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "safetensors": safetensors.__version__,
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    }
    try:
        import accelerate

        info["accelerate"] = accelerate.__version__
    except ImportError:
        info["accelerate"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_total_memory_mib"] = round(props.total_memory / (1024 * 1024), 2)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        info["gpu_multi_processor_count"] = int(props.multi_processor_count)
    return info

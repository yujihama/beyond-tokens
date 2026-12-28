"""Pinned local models, identical user role and last-position scoring for all arms."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

from experiments.common.models import load_causal_lm, load_tokenizer
from .cases import Case

MODELS = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))
BUTTONS = {"H5": "01", "H6": "AB"}


def verify_files(root: Path, expected: dict[str, str]) -> None:
    # No adapter, separate template or additional tokenizer entries may override the pinned files.
    overrides = ("adapter_config.json", "chat_template.jinja", "chat_templates",
                 "chat_template.json", "added_tokens.json", "special_tokens_map.json")
    conditional = ("model.safetensors.index.json", "pytorch_model.bin.index.json", "adapter_model.bin")
    bad_shards = [f for f in root.rglob("*.safetensors")
                  if f.parent != root or f.name not in expected]
    bad_bins = list(root.rglob("*.bin"))
    if (bad_shards or bad_bins
            or any((root / name).exists() for name in overrides)
            or any((root / name).exists() and name not in expected for name in conditional)):
        raise ValueError(f"Unexpected local model overrides in {root}")
    for name, digest in expected.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f"Missing pinned model file: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Model file does not match the pinned snapshot: {path}")


def encode(tok, case: Case) -> list[int]:
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": case.prompt}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )
    ids = tok.encode(rendered, add_special_tokens=False)
    if not ids:
        raise ValueError("Empty prompt")
    return ids


def button_ids(tok, study: str) -> list[int]:
    buttons = [tok.encode(b, add_special_tokens=False) for b in BUTTONS[study]]
    if any(len(b) != 1 for b in buttons) or buttons[0] == buttons[1]:
        raise ValueError(f"Expected distinct single-token choices for {study}")
    return [b[0] for b in buttons]


def score(model, tok, cases: list[Case], batch_size: int) -> list[dict]:
    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if type(pad) is not int:
        raise ValueError(f"Expected integer pad_token_id or eos_token_id, got {pad!r}")
    head = model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Only bias-free Qwen output heads are supported")
    device = head.weight.device
    choices = {k: button_ids(tok, k) for k in BUTTONS}
    rows = []
    with torch.inference_mode():
        for start in range(0, len(cases), batch_size):
            chunk = cases[start:start + batch_size]
            sequences = [encode(tok, c) for c in chunk]
            width = max(map(len, sequences))
            if width > model.config.max_position_embeddings:
                raise ValueError("Input would be truncated")
            ids = torch.full((len(chunk), width), pad, dtype=torch.long, device=device)
            mask = torch.zeros_like(ids)
            for i, seq in enumerate(sequences):
                ids[i, :len(seq)] = torch.tensor(seq, device=device)
                mask[i, :len(seq)] = 1
            base = model.model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
            last = base.last_hidden_state[torch.arange(len(chunk), device=device), mask.sum(1) - 1]
            indices = torch.tensor([choices[c.study] for c in chunk], device=device)
            weights = head.weight[indices].float()
            logits = (weights * last.float().unsqueeze(1)).sum(-1)
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite button logits")
            for c, seq, (a, b) in zip(chunk, sequences, logits.tolist()):
                rows.append(dict(study=c.study, parent=c.parent, question=c.question,
                                 condition=c.condition, tokens=len(seq), logits=[a, b],
                                 predicted=int(b > a), correct_button=c.correct))
            del base
    return rows


def run_model(name: str, root: Path, cases: list[Case], batch_size: int):
    import numpy
    import safetensors
    import torch
    import transformers

    spec = MODELS[name]
    verify_files(root, spec["sha256"])
    torch.cuda.reset_peak_memory_stats()
    tok = load_tokenizer(root)
    if not isinstance(tok.chat_template, str) or not tok.chat_template:
        raise ValueError(f"Expected non-empty string chat_template for {name}")
    template_sha256 = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    choices = {k: button_ids(tok, k) for k in BUTTONS}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _, meta = load_causal_lm(root, device="cuda", dtype="bfloat16")
    head = model.get_output_embeddings()
    if (any(p.dtype != torch.bfloat16 for p in model.parameters())
            or head.weight.dtype != torch.bfloat16):
        raise ValueError("Expected BF16 weights")
    torch.cuda.synchronize()
    start = time.perf_counter()
    rows = score(model, tok, cases, batch_size)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_reserved()
    total = torch.cuda.get_device_properties(0).total_memory
    if peak > 0.85 * total:
        raise RuntimeError("Peak reserved VRAM exceeded 85%. Reduce batch size or use a larger GPU.")
    record = dict(
        repo=spec["repo"], revision=spec["revision"],
        model_artifact_sha256=meta["model_artifact_sha256"],
        template_sha256=template_sha256,
        button_ids=choices, pad_token_id=pad,
        python=sys.version, numpy=numpy.__version__, safetensors=safetensors.__version__,
        torch=torch.__version__, transformers=transformers.__version__,
        device=torch.cuda.get_device_name(0), dtype=meta["dtype"], batch_size=batch_size,
        total_vram_bytes=total, peak_reserved_bytes=peak, scoring_seconds=elapsed,
    )
    return rows, record

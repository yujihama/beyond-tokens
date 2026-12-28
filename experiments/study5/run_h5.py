"""GPU runner for Study 5 H5 (T13-T20): dev checks, training, probes, swaps, and paired evaluation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import (
    JsonlWriter,
    get_env_metadata,
    gpu_lock,
    layer_indices_by_fraction,
    load_causal_lm,
    load_tokenizer,
    make_message_record,
    make_trial_record,
    paired_bootstrap_ci,
    set_offline_env,
    write_json,
)
from experiments.study5 import data_h5_l5 as d5
from experiments.study5 import h5_config as h5c
from experiments.study5 import l5_text as t5

DATA_DIR = ROOT / "results" / "H5" / "data"
OUT_DIR = ROOT / "results" / "H5"
PROTOCOL_VERSION = "h5_v1"
SENDER_PROMPT_VERSION = "h5_sender_latent_v1"
DEFAULT_SEEDS = [101, 202, 303, 404, 505]
# 16 single-token trailing markers verified at runtime against the tokenizer.
SLOT_MARKER_CHAR = "｜"


def resolve_slot_token_id(tokenizer) -> int:
    slot_ids = tokenizer.encode(SLOT_MARKER_CHAR, add_special_tokens=False)
    if len(slot_ids) != 1:
        slot_ids = tokenizer.encode("|", add_special_tokens=False)
        if len(slot_ids) != 1:
            raise ValueError("1トークンの固定末尾記号が見つかりません。")
    return int(slot_ids[0])


def compute_sender_prompts_sha256(sender_rows: Sequence[Mapping[str, Any]]) -> str:
    h = hashlib.sha256()
    for row in sender_rows:
        prompt = t5.build_sender_prompt(row["roads"], "latent") + "\n"
        h.update(prompt.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def build_sender_cache_meta(
    sender_rows: Sequence[Mapping[str, Any]],
    tokenizer,
    model_revision: str,
    four_layers: Sequence[int],
    model_artifact_sha256: str = "",
) -> dict[str, Any]:
    return {
        "world_ids": [str(r["world_id"]) for r in sender_rows],
        "prompts_sha256": compute_sender_prompts_sha256(sender_rows),
        "model_revision": str(model_revision),
        "model_artifact_sha256": str(model_artifact_sha256),
        "four_layers": [int(x) for x in four_layers],
        "slot_token_id": resolve_slot_token_id(tokenizer),
        "trailing_slot_count": int(h5c.TRAILING_SLOT_COUNT),
        "prompt_version": SENDER_PROMPT_VERSION,
    }


def load_or_extract_sender_cache(
    cache_path: Path,
    sender_rows: Sequence[Mapping[str, Any]],
    tokenizer,
    model_revision: str,
    four_layers: Sequence[int],
    extract_fn,
    model_artifact_sha256: str = "",
):
    """Load sender cache only if wrapped with metadata matching every identity field; otherwise re-extract."""
    import torch

    cache_path = Path(cache_path)
    expected_meta = build_sender_cache_meta(
        sender_rows,
        tokenizer,
        model_revision,
        four_layers,
        model_artifact_sha256=model_artifact_sha256,
    )
    reason = "missing"
    if cache_path.is_file():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            isinstance(loaded, dict)
            and "features" in loaded
            and "meta" in loaded
            and isinstance(loaded["meta"], dict)
            and loaded["meta"] == expected_meta
            and hasattr(loaded["features"], "shape")
            and int(loaded["features"].shape[0]) == len(sender_rows)
        ):
            return loaded["features"], {"cache_status": "hit", "meta": expected_meta}
        reason = "legacy_bare_tensor" if not isinstance(loaded, dict) else "meta_mismatch"
    features = extract_fn(sender_rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": features, "meta": expected_meta}, cache_path)
    return features, {"cache_status": f"reextracted:{reason}", "meta": expected_meta}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_single_digit_tokens(tokenizer) -> tuple[int, int]:
    ids0 = tokenizer.encode("0", add_special_tokens=False)
    ids1 = tokenizer.encode("1", add_special_tokens=False)
    if len(ids0) != 1 or len(ids1) != 1 or ids0[0] == ids1[0]:
        raise ValueError(f"'0'/'1' が各1トークンになりません: {ids0}, {ids1}")
    return int(ids0[0]), int(ids1[0])


def build_sender_ids_with_16_slots(tokenizer, roads: list[dict[str, Any]]) -> tuple[list[int], int]:
    """Append exactly 16 fixed neutral token positions to the latent sender prompt."""
    base_prompt = t5.build_sender_prompt(roads, "latent") + "\n"
    d5.audit_no_leak_in_sender_prompt(base_prompt)
    base_ids = tokenizer.encode(base_prompt, add_special_tokens=False)
    slot_ids = tokenizer.encode(SLOT_MARKER_CHAR, add_special_tokens=False)
    if len(slot_ids) != 1:
        # Fallback to a neutral ASCII pipe token known to be 1 token in Qwen2.5.
        slot_ids = tokenizer.encode("|", add_special_tokens=False)
        if len(slot_ids) != 1:
            raise ValueError("1トークンの固定末尾記号が見つかりません。")
    full_ids = base_ids + slot_ids * h5c.TRAILING_SLOT_COUNT
    return full_ids, int(slot_ids[0])


def format_chat_user_prefix_and_suffix(tokenizer, user_text: str) -> str:
    """Format a user message with Qwen2.5 chat template ending at assistant generation start."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"


def get_receiver_chat_wrappers(tokenizer) -> tuple[list[int], list[int]]:
    """Return token IDs strictly BEFORE the 16 latent slots and AFTER the question."""
    sentinel = "__LATENT_ANCHOR__"
    rendered = format_chat_user_prefix_and_suffix(tokenizer, sentinel)
    pre_str, _ = rendered.split(sentinel, 1)
    pre_ids = tokenizer.encode(pre_str, add_special_tokens=False)
    return pre_ids, []


def build_receiver_post_ids(
    tokenizer,
    area: str,
    question: str,
    buttons: list[str],
    include_text: str | None = None,
) -> list[int]:
    """Token IDs following the 16 latent slots (or full user content when include_text given)."""
    user_body = t5.build_receiver_question_prompt(include_text, area, question, buttons)
    if include_text is not None:
        return tokenizer.encode(format_chat_user_prefix_and_suffix(tokenizer, user_body), add_special_tokens=False)
    sentinel = "__LATENT_ANCHOR__"
    rendered = format_chat_user_prefix_and_suffix(tokenizer, sentinel + "\n" + user_body)
    _, post_str = rendered.split(sentinel, 1)
    return tokenizer.encode(post_str, add_special_tokens=False)


def _extract_sender_features(
    model,
    tokenizer,
    sender_rows: Sequence[Mapping[str, Any]],
    layer_indices: Sequence[int],
    batch_size: int = 16,
    device: str = "cuda",
):
    """Run frozen sender ONCE per map and return [N, len(layer_indices), 16, hidden] BF16 on CPU."""
    import torch

    blocks = model.model.layers
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    all_ids = [build_sender_ids_with_16_slots(tokenizer, r["roads"])[0] for r in sender_rows]
    n_maps = len(all_ids)
    hidden = int(model.config.hidden_size)
    n_layers = len(layer_indices)
    layer_pos = {li: idx for idx, li in enumerate(layer_indices)}
    out = torch.empty((n_maps, n_layers, h5c.TRAILING_SLOT_COUNT, hidden), dtype=torch.bfloat16, device="cpu")

    # Right-pad batch and gather exact trailing 16 slots per example.
    with torch.inference_mode():
        for start in range(0, n_maps, batch_size):
            batch_seqs = all_ids[start:start + batch_size]
            bs = len(batch_seqs)
            max_len = max(len(s) for s in batch_seqs)
            inp = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((bs, max_len), dtype=torch.long, device=device)
            lens = []
            for bi, seq in enumerate(batch_seqs):
                L = len(seq)
                inp[bi, :L] = torch.tensor(seq, dtype=torch.long, device=device)
                attn[bi, :L] = 1
                lens.append(L)

            captured: dict[int, torch.Tensor] = {}
            hooks = []

            def make_hook(li: int):
                def tap(_mod, _inp, h_out):
                    h = h_out[0] if isinstance(h_out, tuple) else h_out
                    captured[li] = h
                return tap

            try:
                for li in layer_indices:
                    hooks.append(blocks[li].register_forward_hook(make_hook(li)))
                model.model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True)
            finally:
                for hk in hooks:
                    hk.remove()

            for bi, L in enumerate(lens):
                sl = slice(L - h5c.TRAILING_SLOT_COUNT, L)
                for li in layer_indices:
                    out[start + bi, layer_pos[li]] = captured[li][bi, sl, :].detach().to("cpu", dtype=torch.bfloat16)
            captured.clear()
    return out


def _two_row_logits(model, last_hidden, tok0: int, tok1: int):
    """Project last hidden state [B, d] onto ONLY the 2 rows [tok0, tok1] of lm_head.weight."""
    w = model.get_output_embeddings().weight
    pair_w = w[[tok0, tok1], :]  # [2, d]
    return last_hidden @ pair_w.transpose(0, 1)  # [B, 2]


def score_full_text_split(
    model,
    tokenizer,
    sender_rows: Sequence[Mapping[str, Any]],
    q_rows: Sequence[Mapping[str, Any]],
    key_rows: Sequence[Mapping[str, Any]],
    tok0: int,
    tok1: int,
    batch_size: int = 16,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate FULL (single-model direct map + question) using Qwen2.5 chat template & 2-row lm_head."""
    import torch

    s_by_w = {s["world_id"]: s["roads"] for s in sender_rows}
    ans_by_q = {a["question_id"]: a for k in key_rows for a in k["answers"]}
    meta_by_w = {k["world_id"]: k for k in key_rows}
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    prompts = []
    meta = []
    for qr in q_rows:
        map_txt = t5.format_map_text(s_by_w[qr["world_id"]])
        ids = build_receiver_post_ids(tokenizer, qr["area"], qr["question"], qr["buttons"], include_text=map_txt)
        prompts.append(ids)
        ans = ans_by_q[qr["question_id"]]
        wm = meta_by_w[qr["world_id"]]
        meta.append((qr, ans, wm))

    preds = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            bseqs = prompts[start:start + batch_size]
            bs = len(bseqs)
            max_len = max(len(s) for s in bseqs)
            inp = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((bs, max_len), dtype=torch.long, device=device)
            lens = torch.empty((bs,), dtype=torch.long, device=device)
            for bi, seq in enumerate(bseqs):
                L = len(seq)
                inp[bi, :L] = torch.tensor(seq, dtype=torch.long, device=device)
                attn[bi, :L] = 1
                lens[bi] = L
            hidden = model.model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True).last_hidden_state
            last_h = hidden[torch.arange(bs, device=device), lens - 1, :]
            logits2 = _two_row_logits(model, last_h, tok0, tok1).float()
            probs = torch.softmax(logits2, dim=-1).cpu().numpy()
            logits_np = logits2.cpu().numpy()
            for bi in range(bs):
                qr, ans, wm = meta[start + bi]
                pred_btn = int(logits_np[bi, 1] > logits_np[bi, 0])
                yes_btn = qr["buttons"].index("はい")
                preds.append({
                    "parent_id": wm["parent_id"],
                    "stratum": wm["stratum"],
                    "world_id": qr["world_id"],
                    "question_id": qr["question_id"],
                    "question_type": qr["question_type"],
                    "yes_button": yes_btn,
                    "predicted_button": pred_btn,
                    "correct_button": int(ans["button"]),
                    "correct": pred_btn == int(ans["button"]),
                    "score_yes": float(logits_np[bi, yes_btn]),
                    "score_no": float(logits_np[bi, 1 - yes_btn]),
                    "p_yes": float(probs[bi, yes_btn]),
                })

    basic_acc = sum(p["correct"] for p in preds if p["question_type"] == "basic") / max(
        1, sum(1 for p in preds if p["question_type"] == "basic")
    )
    extra_preds = [p for p in preds if p["question_type"] == "extra"]
    extra_acc = sum(p["correct"] for p in extra_preds) / max(1, len(extra_preds))
    btn1_rate = sum(p["predicted_button"] == 1 for p in preds) / max(1, len(preds))

    # Parent-level bootstrap CI for extra & basic vs 0.5 chance.
    by_parent_extra: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_parent_basic: dict[tuple[str, str], list[float]] = defaultdict(list)
    for p in preds:
        k = (p["parent_id"], p["stratum"])
        if p["question_type"] == "extra":
            by_parent_extra[k].append(float(p["correct"]))
        else:
            by_parent_basic[k].append(float(p["correct"]))
    extra_diffs = []
    extra_strata = []
    for (pid, st), vals in sorted(by_parent_extra.items()):
        extra_diffs.append(sum(vals) / len(vals) - 0.5)
        extra_strata.append(st)
    basic_diffs = []
    basic_strata = []
    for (pid, st), vals in sorted(by_parent_basic.items()):
        basic_diffs.append(sum(vals) / len(vals) - 0.5)
        basic_strata.append(st)

    ci_extra = paired_bootstrap_ci({"extra_minus_05": extra_diffs}, extra_strata) if extra_diffs else None
    ci_basic = paired_bootstrap_ci({"basic_minus_05": basic_diffs}, basic_strata) if basic_diffs else None
    return {
        "basic_accuracy": round(basic_acc, 6),
        "extra_accuracy": round(extra_acc, 6),
        "pred_button_1_rate": round(btn1_rate, 6),
        "extra_minus_05_ci": ci_extra,
        "basic_minus_05_ci": ci_basic,
        "n_predictions": len(preds),
        "predictions": preds,
    }


def slice_condition_features(feats_4l, layer_indices: Sequence[int], slot_spec: Sequence[Mapping[str, int]]):
    """Assemble [N, 16, d] from [N, len(layer_indices), 16, d] matching slot_spec exactly."""
    import torch

    lmap = {li: i for i, li in enumerate(layer_indices)}
    cols = []
    for item in slot_spec:
        li = lmap[item["layer"]]
        si = item["slot_0based"]
        cols.append(feats_4l[:, li, si, :])
    return torch.stack(cols, dim=1)  # [N, 16, d]


def standardize_by_train(train_x, *others):
    """Standardize [N, 16, d] per (slot, dim) using train-only statistics (removes common mean)."""
    import torch

    tr_f = train_x.float()
    mu = tr_f.mean(dim=0, keepdim=True)  # [1, 16, d]
    sd = tr_f.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)
    res = [((t.float() - mu) / sd).to(train_x.dtype) for t in (train_x, *others)]
    return res, (mu, sd)


def make_shared_adapter(hidden_size: int, arch: str, target_embed_rms: float, device: str):
    """Build parameter-matched shared adapter applied identically to each of the 16 latent slots."""
    import torch
    import torch.nn as nn

    class RMSLinearAdapter(nn.Module):
        def __init__(self, d: int, target_rms: float):
            super().__init__()
            self.proj = nn.Linear(d, d, bias=True)
            self.scale = nn.Parameter(torch.tensor(target_rms, dtype=torch.float32))
            nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(d))
            nn.init.zeros_(self.proj.bias)

        def forward(self, x):
            y = self.proj(x.float())
            rms = y.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            return (y / rms) * self.scale.clamp(min=1e-4, max=1.0)

    class RMSBottleneckAdapter(nn.Module):
        def __init__(self, d: int, bottleneck: int, target_rms: float):
            super().__init__()
            self.fc1 = nn.Linear(d, bottleneck, bias=True)
            self.fc2 = nn.Linear(bottleneck, d, bias=True)
            self.scale = nn.Parameter(torch.tensor(target_rms, dtype=torch.float32))

        def forward(self, x):
            y = self.fc2(torch.nn.functional.gelu(self.fc1(x.float())))
            rms = y.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            return (y / rms) * self.scale.clamp(min=1e-4, max=1.0)

    if arch == "linear_rms":
        return RMSLinearAdapter(hidden_size, target_embed_rms).to(device)
    if arch == "bn64_rms":
        return RMSBottleneckAdapter(hidden_size, 64, target_embed_rms).to(device)
    raise ValueError(f"未知の adapter arch です: {arch}")


def _precompute_question_tensors(tokenizer, q_rows, key_rows, world_to_idx):
    """Build grouped-by-world question tensors for fast parent-grouped batching."""
    ans_by_q = {a["question_id"]: a for k in key_rows for a in k["answers"]}
    meta_by_w = {k["world_id"]: k for k in key_rows}
    by_w: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qr in q_rows:
        ans = ans_by_q[qr["question_id"]]
        ids = build_receiver_post_ids(tokenizer, qr["area"], qr["question"], qr["buttons"], include_text=None)
        by_w[qr["world_id"]].append({
            "world_idx": world_to_idx[qr["world_id"]],
            "world_id": qr["world_id"],
            "parent_id": meta_by_w[qr["world_id"]]["parent_id"],
            "stratum": meta_by_w[qr["world_id"]]["stratum"],
            "question_id": qr["question_id"],
            "area": qr["area"],
            "question_type": qr["question_type"],
            "yes_button": qr["buttons"].index("はい"),
            "label": int(ans["button"]),
            "post_ids": ids,
        })
    return by_w


def _forward_receiver_batch(model, pre_emb, slot_embs, items, pad_emb, pad_len_target, tok0, tok1, device, return_last_hidden=False):
    """Run frozen receiver B with [pre_emb, slot_embs(16), post_ids] and 2-row lm_head."""
    import torch

    bs = len(items)
    n_pre = pre_emb.shape[1]
    n_slots = slot_embs.shape[1]
    post_lens = [len(it["post_ids"]) for it in items]
    max_post = max(post_lens)
    total_len = n_pre + n_slots + max_post
    d = pre_emb.shape[2]
    dtype = pre_emb.dtype

    emb_layer = model.get_input_embeddings()
    # Build padded post token IDs on GPU once per batch.
    pad_id = 0
    post_ids_t = torch.full((bs, max_post), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((bs, total_len), dtype=torch.long, device=device)
    attn[:, :n_pre + n_slots] = 1
    last_pos = torch.empty((bs,), dtype=torch.long, device=device)
    for bi, it in enumerate(items):
        L = len(it["post_ids"])
        post_ids_t[bi, :L] = torch.tensor(it["post_ids"], dtype=torch.long, device=device)
        attn[bi, n_pre + n_slots:n_pre + n_slots + L] = 1
        last_pos[bi] = n_pre + n_slots + L - 1

    post_emb = emb_layer(post_ids_t)
    pre_rep = pre_emb.expand(bs, -1, -1)
    inputs_embeds = torch.cat([pre_rep, slot_embs.to(dtype), post_emb], dim=1)
    hidden = model.model(inputs_embeds=inputs_embeds, attention_mask=attn, use_cache=False, return_dict=True).last_hidden_state
    last_h = hidden[torch.arange(bs, device=device), last_pos, :]
    logits2 = _two_row_logits(model, last_h, tok0, tok1).float()
    if return_last_hidden:
        return logits2, last_h
    return logits2


def train_and_eval_adapter(
    model,
    tokenizer,
    pre_ids: Sequence[int],
    tok0: int,
    tok1: int,
    train_x_gpu,       # [N_tr, 16, d] standardized
    train_world_ids: Sequence[str],
    train_q_by_w: Mapping[str, list[dict[str, Any]]],
    dev_x_gpu,         # [N_dv, 16, d] standardized
    dev_world_ids: Sequence[str],
    dev_q_by_w: Mapping[str, list[dict[str, Any]]],
    arch: str,
    target_embed_rms: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    patience: int,
    worlds_per_step: int,
    micro_worlds: int,
    seed: int,
    device: str = "cuda",
):
    """Train shared adapter strictly on basic 6 questions (asserted!), early-stop on dev_basic loss."""
    import torch
    import torch.nn.functional as F

    # Hard leak guard: basic questions ONLY!
    for wq in train_q_by_w.values():
        h5c.assert_basic_questions_only(wq, context="H5 adapter train")
    for wq in dev_q_by_w.values():
        h5c.assert_basic_questions_only(wq, context="H5 adapter dev_basic")

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    hidden_size = int(model.config.hidden_size)
    adapter = make_shared_adapter(hidden_size, arch, target_embed_rms, device)
    param_count = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)

    emb_layer = model.get_input_embeddings()
    with torch.no_grad():
        pre_emb = emb_layer(torch.tensor([pre_ids], dtype=torch.long, device=device))

    best_loss = float("inf")
    best_acc = 0.0
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history = []

    tr_order = list(range(len(train_world_ids)))
    t0 = time.perf_counter()

    def eval_dev():
        adapter.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.inference_mode():
            for st in range(0, len(dev_world_ids), 8):
                batch_w = dev_world_ids[st:st + 8]
                items = []
                w_idx_list = []
                for wid in batch_w:
                    for it in dev_q_by_w[wid]:
                        items.append(it)
                        w_idx_list.append(it["world_idx"])
                x_b = dev_x_gpu[w_idx_list]
                slot_embs = adapter(x_b)
                logits2 = _forward_receiver_batch(model, pre_emb, slot_embs, items, None, 0, tok0, tok1, device)
                labels = torch.tensor([it["label"] for it in items], dtype=torch.long, device=device)
                loss = F.cross_entropy(logits2, labels, reduction="sum")
                total_loss += float(loss.item())
                preds = logits2.argmax(dim=-1)
                correct += int((preds == labels).sum().item())
                total += len(items)
        return total_loss / max(1, total), correct / max(1, total)

    for ep in range(1, epochs + 1):
        adapter.train()
        rng.shuffle(tr_order)
        ep_t0 = time.perf_counter()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for step_start in range(0, len(tr_order), worlds_per_step):
            group = tr_order[step_start:step_start + worlds_per_step]
            opt.zero_grad(set_to_none=True)
            total_q_in_step = sum(len(train_q_by_w[train_world_ids[wi]]) for wi in group)
            for ms in range(0, len(group), micro_worlds):
                sub = group[ms:ms + micro_worlds]
                items = []
                w_idx_list = []
                for wi in sub:
                    wid = train_world_ids[wi]
                    for it in train_q_by_w[wid]:
                        items.append(it)
                        w_idx_list.append(wi)
                x_b = train_x_gpu[w_idx_list]
                slot_embs = adapter(x_b)
                logits2 = _forward_receiver_batch(model, pre_emb, slot_embs, items, None, 0, tok0, tok1, device)
                labels = torch.tensor([it["label"] for it in items], dtype=torch.long, device=device)
                loss_sum = F.cross_entropy(logits2, labels, reduction="sum")
                (loss_sum / total_q_in_step).backward()
                tr_loss_sum += float(loss_sum.item())
                tr_correct += int((logits2.detach().argmax(dim=-1) == labels).sum().item())
                tr_total += len(items)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()

        dev_loss, dev_acc = eval_dev()
        ep_sec = time.perf_counter() - ep_t0
        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss_sum / max(1, tr_total), 6),
            "train_acc": round(tr_correct / max(1, tr_total), 6),
            "dev_loss": round(dev_loss, 6),
            "dev_acc": round(dev_acc, 6),
            "epoch_sec": round(ep_sec, 2),
        })
        if dev_loss < best_loss - 1e-6:
            best_loss = dev_loss
            best_acc = dev_acc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        adapter.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    adapter.eval()
    return adapter, {
        "param_count": param_count,
        "best_epoch": best_epoch,
        "best_dev_loss": round(best_loss, 6),
        "best_dev_acc": round(best_acc, 6),
        "epochs_run": len(history),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }


def eval_adapter_on_questions(
    model,
    adapter,
    pre_ids: Sequence[int],
    tok0: int,
    tok1: int,
    x_gpu,
    q_items: Sequence[dict[str, Any]],
    device: str = "cuda",
    batch_size: int = 32,
    zero_input: bool = False,
    capture_last_hidden: bool = False,
):
    """Evaluate trained adapter on question list; optionally return pre-logit hidden states."""
    import torch

    adapter.eval()
    emb_layer = model.get_input_embeddings()
    with torch.no_grad():
        pre_emb = emb_layer(torch.tensor([pre_ids], dtype=torch.long, device=device))

    preds = []
    saved_h = []
    with torch.inference_mode():
        for st in range(0, len(q_items), batch_size):
            batch = q_items[st:st + batch_size]
            w_idx = [it["world_idx"] for it in batch]
            x_b = x_gpu[w_idx]
            if zero_input:
                slot_embs = torch.zeros_like(x_b)
            else:
                slot_embs = adapter(x_b)
            if capture_last_hidden:
                logits2, last_h = _forward_receiver_batch(
                    model, pre_emb, slot_embs, batch, None, 0, tok0, tok1, device, return_last_hidden=True
                )
                saved_h.append(last_h.detach().float().cpu())
            else:
                logits2 = _forward_receiver_batch(model, pre_emb, slot_embs, batch, None, 0, tok0, tok1, device)
            probs = torch.softmax(logits2, dim=-1).cpu().numpy()
            logits_np = logits2.cpu().numpy()
            for bi, it in enumerate(batch):
                pred_btn = int(logits_np[bi, 1] > logits_np[bi, 0])
                yes_btn = it["yes_button"]
                preds.append({
                    "parent_id": it["parent_id"],
                    "stratum": it["stratum"],
                    "world_id": it["world_id"],
                    "question_id": it["question_id"],
                    "question_type": it["question_type"],
                    "yes_button": yes_btn,
                    "predicted_button": pred_btn,
                    "correct_button": it["label"],
                    "correct": pred_btn == it["label"],
                    "score_yes": float(logits_np[bi, yes_btn]),
                    "score_no": float(logits_np[bi, 1 - yes_btn]),
                    "p_yes": float(probs[bi, yes_btn]),
                })
    if capture_last_hidden:
        import torch
        return preds, torch.cat(saved_h, dim=0).numpy()
    return preds


def fit_eval_linear_probe(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray, y_ev: np.ndarray, device: str = "cpu") -> dict[str, Any]:
    """L2-regularized logistic regression probe predicting target shared count (1 vs 2)."""
    import torch
    import torch.nn.functional as F

    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.clip(x_tr.std(axis=0, keepdims=True), 1e-4, None)
    xtr = torch.tensor((x_tr - mu) / sd, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_tr, dtype=torch.float32, device=device)
    xev = torch.tensor((x_ev - mu) / sd, dtype=torch.float32, device=device)

    d = xtr.shape[1]
    best_acc = -1.0
    best_c = 1.0
    best_preds = None
    for l2 in (1e-1, 1.0, 10.0):
        torch.manual_seed(0)
        w = torch.zeros((d,), dtype=torch.float32, device=device, requires_grad=True)
        b = torch.zeros((1,), dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = xtr @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, ytr) + 0.5 * l2 * w.square().sum() / len(ytr)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            ev_logits = (xev @ w + b).cpu().numpy()
        ev_pred = (ev_logits > 0).astype(np.int64)
        ev_acc = float((ev_pred == y_ev).mean())
        if ev_acc > best_acc:
            best_acc = ev_acc
            best_c = l2
            best_preds = ev_pred
    # Note: report primary fixed l2=1.0 cleanly alongside best to avoid tuning on eval.
    torch.manual_seed(0)
    w = torch.zeros((d,), dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros((1,), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = xtr @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, ytr) + 0.5 * 1.0 * w.square().sum() / len(ytr)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        ev_logits = (xev @ w + b).cpu().numpy()
    fixed_pred = (ev_logits > 0).astype(np.int64)
    fixed_acc = float((fixed_pred == y_ev).mean())
    return {
        "fixed_l2_1_accuracy": round(fixed_acc, 6),
        "n_train": int(len(y_tr)),
        "n_eval": int(len(y_ev)),
        "dim": int(d),
    }


def run_swap_interventions(
    model,
    adapter,
    pre_ids: Sequence[int],
    tok0: int,
    tok1: int,
    eval_x_gpu,
    eval_pairs: Sequence[Mapping[str, Any]],
    eval_q_by_w: Mapping[str, list[dict[str, Any]]],
    world_to_idx: Mapping[str, int],
    slot_spec: Sequence[Mapping[str, int]],
    device: str = "cuda",
) -> dict[str, Any]:
    """Measure delta p_yes when swapping 1 layer (4 slots) or 1 position (4 slots) across pair members."""
    import torch

    layers_uniq = sorted({s["layer"] for s in slot_spec})
    pos_uniq = sorted({s["slot_1based"] for s in slot_spec})
    emb_layer = model.get_input_embeddings()
    with torch.no_grad():
        pre_emb = emb_layer(torch.tensor([pre_ids], dtype=torch.long, device=device))

    results: dict[str, Any] = {"by_layer": {}, "by_position": {}, "full_swap": {}, "zero_mask": {}}

    def eval_variant(mod_name: str, indices_to_swap: list[int] | None, zero_all: bool = False):
        target_signed = []   # donor=2 minus base=1 should be +, donor=1 minus base=2 should be -
        target_abs = []
        nontarget_abs = []
        flip_to_donor = []
        for pair in eval_pairs:
            w1, w2 = pair["member_1_world_id"], pair["member_2_world_id"]
            i1, i2 = world_to_idx[w1], world_to_idx[w2]
            t_area = pair["target_area"]
            # Direction: base=m1 (shared=1, false) <- donor=m2 (shared=2, true), and reverse.
            for base_w, base_i, donor_i, donor_label in ((w1, i1, i2, 1), (w2, i2, i1, 0)):
                extra_item = next(it for it in eval_q_by_w[base_w] if it["question_type"] == "extra")
                other_items = [it for it in eval_q_by_w[base_w] if it["question_type"] == "basic" and it["area"] != t_area]
                items = [extra_item] + other_items[:2]
                xb = eval_x_gpu[[base_i] * len(items)].clone()
                if zero_all:
                    xm = torch.zeros_like(xb)
                else:
                    xm = xb.clone()
                    if indices_to_swap is not None:
                        xm[:, indices_to_swap, :] = eval_x_gpu[donor_i, indices_to_swap, :].unsqueeze(0)
                with torch.inference_mode():
                    s_base = adapter(xb)
                    s_mod = torch.zeros_like(s_base) if zero_all else adapter(xm)
                    l_base = _forward_receiver_batch(model, pre_emb, s_base, items, None, 0, tok0, tok1, device)
                    l_mod = _forward_receiver_batch(model, pre_emb, s_mod, items, None, 0, tok0, tok1, device)
                    p_base = torch.softmax(l_base, dim=-1).cpu().numpy()
                    p_mod = torch.softmax(l_mod, dim=-1).cpu().numpy()
                yb0 = items[0]["yes_button"]
                delta_t = float(p_mod[0, yb0] - p_base[0, yb0])
                sign = 1.0 if donor_label == 1 else -1.0
                target_signed.append(delta_t * sign)
                target_abs.append(abs(delta_t))
                flip_to_donor.append(float((delta_t * sign) > 0))
                for k in range(1, len(items)):
                    ybk = items[k]["yes_button"]
                    nontarget_abs.append(abs(float(p_mod[k, ybk] - p_base[k, ybk])))
        return {
            "target_mean_signed_delta_toward_donor": round(float(np.mean(target_signed)), 6),
            "target_mean_abs_delta": round(float(np.mean(target_abs)), 6),
            "target_frac_moved_toward_donor": round(float(np.mean(flip_to_donor)), 6),
            "nontarget_mean_abs_delta": round(float(np.mean(nontarget_abs)), 6),
            "n_directions": len(target_signed),
        }

    for lay in layers_uniq:
        idxs = [i for i, s in enumerate(slot_spec) if s["layer"] == lay]
        results["by_layer"][str(lay)] = eval_variant(f"layer_{lay}", idxs)
    for pos in pos_uniq:
        idxs = [i for i, s in enumerate(slot_spec) if s["slot_1based"] == pos]
        results["by_position"][str(pos)] = eval_variant(f"pos_{pos}", idxs)
    results["full_swap"] = eval_variant("full_swap", list(range(len(slot_spec))))
    results["zero_mask"] = eval_variant("zero_mask", None, zero_all=True)
    return results


def select_stratified_eval_pairs(pairs: Sequence[Mapping[str, Any]], pairs_per_stratum: int) -> list[dict[str, Any]]:
    """Deterministically select exact `pairs_per_stratum` pairs from each of the 12 strata."""
    by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(pairs, key=lambda x: x["parent_id"]):
        by_s[p["stratum"]].append(dict(p))
    selected = []
    for sname in sorted(by_s):
        if len(by_s[sname]) < pairs_per_stratum:
            raise ValueError(f"層 {sname} の評価対数が不足しています: {len(by_s[sname])} < {pairs_per_stratum}")
        selected.extend(by_s[sname][:pairs_per_stratum])
    return selected


def mode_dev(args):
    """Run dev-only checks (NEVER reads eval_pairs!): FULL sanity, single-layer selection, timing."""
    import torch

    set_offline_env()
    ds = d5.read_dataset(DATA_DIR)
    sp = ds["splits"]
    four_layers = layer_indices_by_fraction(28, h5c.LAYER_FRACTIONS)

    with gpu_lock("study5_h5_dev"):
        env_meta = get_env_metadata()
        tokenizer = load_tokenizer("QWEN_15B")
        tok0, tok1 = verify_single_digit_tokens(tokenizer)
        model, config, model_meta = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        torch.cuda.reset_peak_memory_stats()

        emb_w = model.get_input_embeddings().weight.detach().float()
        target_embed_rms = float(emb_w.square().mean(dim=-1).sqrt().mean().item())

        # 1. FULL sanity check on dev_pairs (with Qwen2.5 chat template!).
        full_dev = score_full_text_split(
            model, tokenizer,
            sp["dev_pairs"]["sender_A"],
            sp["dev_pairs"]["receiver_B"],
            sp["dev_pairs"]["answer_key"],
            tok0, tok1, batch_size=16, device="cuda",
        )
        # Drop raw prediction list from summary JSON.
        full_dev_summary = {k: v for k, v in full_dev.items() if k != "predictions"}

        # 2. Extract sender features for train, dev_basic (never eval_pairs!).
        t_ext = time.perf_counter()
        tr_feats = _extract_sender_features(model, tokenizer, sp["train"]["sender_A"], four_layers, batch_size=16)
        dv_feats = _extract_sender_features(model, tokenizer, sp["dev_basic"]["sender_A"], four_layers, batch_size=16)
        ext_sec = time.perf_counter() - t_ext

        tr_wids = [s["world_id"] for s in sp["train"]["sender_A"]]
        dv_wids = [s["world_id"] for s in sp["dev_basic"]["sender_A"]]
        tr_w2i = {w: i for i, w in enumerate(tr_wids)}
        dv_w2i = {w: i for i, w in enumerate(dv_wids)}
        tr_q = _precompute_question_tensors(tokenizer, sp["train"]["receiver_B"], sp["train"]["answer_key"], tr_w2i)
        dv_q = _precompute_question_tensors(tokenizer, sp["dev_basic"]["receiver_B"], sp["dev_basic"]["answer_key"], dv_w2i)
        pre_ids, _ = get_receiver_chat_wrappers(tokenizer)

        # 3. Single-layer selection strictly on dev_basic 6 basic questions (16 slots per candidate layer).
        layer_sel_records = []
        for lay in four_layers:
            spec = h5c.build_h5_slot_spec(28, "control1", single_layer=lay)
            x_tr_cpu = slice_condition_features(tr_feats, four_layers, spec)
            x_dv_cpu = slice_condition_features(dv_feats, four_layers, spec)
            (x_tr_s, x_dv_s), _ = standardize_by_train(x_tr_cpu, x_dv_cpu)
            _, info = train_and_eval_adapter(
                model, tokenizer, pre_ids, tok0, tok1,
                x_tr_s.to("cuda"), tr_wids, tr_q,
                x_dv_s.to("cuda"), dv_wids, dv_q,
                arch="linear_rms", target_embed_rms=target_embed_rms,
                lr=3e-3, weight_decay=0.01, epochs=3, patience=2,
                worlds_per_step=16, micro_worlds=4, seed=101,
            )
            layer_sel_records.append({
                "layer": lay,
                "split": "dev_basic",
                "question_type": "basic",
                "selection_source": "dev_basic_6q_adapter",
                "includes_extra_questions": False,
                "dev_basic_accuracy": info["best_dev_acc"],
                "dev_basic_loss": info["best_dev_loss"],
                "train_elapsed_s": info["train_elapsed_s"],
                "param_count": info["param_count"],
                "history": info["history"],
            })
            torch.cuda.empty_cache()

        chosen_single_layer = h5c.select_single_layer_from_dev_basic(
            layer_sel_records, candidate_layers=four_layers
        )

        # 4. Quick architecture check on main (linear_rms vs bn64_rms, strictly dev_basic!).
        main_spec = h5c.build_h5_slot_spec(28, "main")
        xm_tr, xm_dv = standardize_by_train(
            slice_condition_features(tr_feats, four_layers, main_spec),
            slice_condition_features(dv_feats, four_layers, main_spec),
        )[0]
        arch_checks = []
        for arch, lr in (("linear_rms", 3e-3), ("bn64_rms", 3e-3)):
            _, info = train_and_eval_adapter(
                model, tokenizer, pre_ids, tok0, tok1,
                xm_tr.to("cuda"), tr_wids, tr_q,
                xm_dv.to("cuda"), dv_wids, dv_q,
                arch=arch, target_embed_rms=target_embed_rms,
                lr=lr, weight_decay=0.01, epochs=3, patience=2,
                worlds_per_step=16, micro_worlds=4, seed=101,
            )
            arch_checks.append({"arch": arch, "lr": lr, **info})
            torch.cuda.empty_cache()

        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    chosen_arch = min(arch_checks, key=lambda r: (r["best_dev_loss"], -r["best_dev_acc"]))["arch"]
    summary = {
        "mode": "dev",
        "eval_pairs_accessed": False,
        "env": env_meta,
        "model": model_meta,
        "four_layers": four_layers,
        "target_embed_rms": round(target_embed_rms, 6),
        "extract_train_dev_basic_s": round(ext_sec, 2),
        "peak_vram_mib": peak_mib,
        "full_dev_pairs": full_dev_summary,
        "layer_selection_dev_basic": layer_sel_records,
        "chosen_single_layer": chosen_single_layer,
        "arch_checks_main_dev_basic": arch_checks,
        "chosen_arch": chosen_arch,
        "tok0_id": tok0,
        "tok1_id": tok1,
    }
    write_json(OUT_DIR / "dev_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def mode_eval(args):
    """Run preregistered H5 evaluation (verifies SHA-256 of prereg docs before touching eval_pairs)."""
    import torch

    prereg_json = Path(args.prereg)
    prereg_cfg = json.loads(prereg_json.read_text(encoding="utf-8"))
    prereg_md = ROOT / prereg_cfg["prereg_md_path"]
    actual_md_sha = sha256_file(prereg_md)
    actual_cfg_sha = sha256_file(prereg_json)
    if prereg_cfg.get("prereg_md_sha256") and actual_md_sha != prereg_cfg["prereg_md_sha256"]:
        raise ValueError("records/preregistration_H5_L5.md の SHA-256 が一致しません。")

    set_offline_env()
    ds = d5.read_dataset(DATA_DIR)
    sp = ds["splits"]

    pairs_per_stratum = int(prereg_cfg["eval_pairs_per_stratum"])
    selected_pairs = select_stratified_eval_pairs(sp["eval_pairs"]["pairs"], pairs_per_stratum)
    sel_pids = [p["parent_id"] for p in selected_pairs]
    sel_wids = {w for p in selected_pairs for w in (p["member_1_world_id"], p["member_2_world_id"])}

    ev_senders = [s for s in sp["eval_pairs"]["sender_A"] if s["world_id"] in sel_wids]
    ev_receivers = [q for q in sp["eval_pairs"]["receiver_B"] if q["world_id"] in sel_wids]
    ev_keys = [k for k in sp["eval_pairs"]["answer_key"] if k["world_id"] in sel_wids]

    four_layers = list(prereg_cfg["four_layers"])
    single_layer = int(prereg_cfg["chosen_single_layer"])
    arch = str(prereg_cfg["adapter_arch"])
    lr = float(prereg_cfg["lr"])
    wd = float(prereg_cfg["weight_decay"])
    epochs = int(prereg_cfg["epochs"])
    patience = int(prereg_cfg["patience"])
    seeds = list(prereg_cfg["seeds"])
    aux_seeds = list(prereg_cfg.get("aux_seeds", seeds))
    wps = int(prereg_cfg["worlds_per_step"])
    micro = int(prereg_cfg["micro_worlds"])
    n_train_per_seed = int(prereg_cfg.get("n_train_per_seed", len(sp["train"]["sender_A"])))
    cache_dir = OUT_DIR / "cache"
    t_all = time.perf_counter()

    # Balanced subset indices from train (keeping full 2,048-map standardization stats!).
    tr_k_by_w = {k["world_id"]: k for k in sp["train"]["answer_key"]}
    if n_train_per_seed < len(sp["train"]["sender_A"]):
        by_bits: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(sp["train"]["sender_A"]):
            by_bits[tr_k_by_w[s["world_id"]]["bits"]].append(i)
        per_pat = n_train_per_seed // 8
        sub_tr_idx = [idx for bits in sorted(by_bits) for idx in by_bits[bits][:per_pat]]
        print(f"[h5_eval] using balanced n_train_per_seed={len(sub_tr_idx)} (per_pattern={per_pat}); stats use full {len(sp['train']['sender_A'])} maps", flush=True)
    else:
        sub_tr_idx = list(range(len(sp["train"]["sender_A"])))
        print(f"[h5_eval] using full train={len(sub_tr_idx)} maps", flush=True)

    with gpu_lock("study5_h5_eval"):
        env_meta = get_env_metadata()
        tokenizer = load_tokenizer("QWEN_15B")
        tok0, tok1 = verify_single_digit_tokens(tokenizer)
        model, config, model_meta = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        torch.cuda.reset_peak_memory_stats()

        emb_w = model.get_input_embeddings().weight.detach().float()
        target_embed_rms = float(emb_w.square().mean(dim=-1).sqrt().mean().item())
        pre_ids, _ = get_receiver_chat_wrappers(tokenizer)

        # FULL baseline on eval_pairs.
        print(f"[h5_eval] scoring FULL on {len(selected_pairs)} pairs ({len(ev_senders)} maps)...", flush=True)
        full_eval = score_full_text_split(
            model, tokenizer, ev_senders, ev_receivers, ev_keys, tok0, tok1, batch_size=16, device="cuda"
        )
        full_eval_summary = {k: v for k, v in full_eval.items() if k != "predictions"}
        print(f"[h5_eval] FULL extra={full_eval_summary['extra_accuracy']} basic={full_eval_summary['basic_accuracy']}", flush=True)

        # Reuse cached sender features only when full cache metadata matches; extract eval_pairs fresh.
        def _extract_fn(rows):
            return _extract_sender_features(model, tokenizer, rows, four_layers, batch_size=16)

        def _load_or_extract(sname: str, rows):
            if sname == "eval_pairs":
                ft = _extract_fn(rows)
                print(f"[h5_eval] extracted {sname} {tuple(ft.shape)}", flush=True)
                return ft
            ft, cinfo = load_or_extract_sender_cache(
                cache_dir / f"{sname}_4l16.pt",
                rows,
                tokenizer,
                model_meta["model_revision"],
                four_layers,
                _extract_fn,
                model_artifact_sha256=model_meta.get("model_artifact_sha256", ""),
            )
            print(f"[h5_eval] {sname} {tuple(ft.shape)} ({cinfo['cache_status']})", flush=True)
            return ft

        tr_feats = _load_or_extract("train", sp["train"]["sender_A"])
        dv_feats = _load_or_extract("dev_basic", sp["dev_basic"]["sender_A"])
        pt_feats = _load_or_extract("probe_train", sp["probe_train"]["sender_A"])
        ev_feats = _load_or_extract("eval_pairs", ev_senders)

        tr_wids_all = [s["world_id"] for s in sp["train"]["sender_A"]]
        tr_wids = [tr_wids_all[i] for i in sub_tr_idx]
        dv_wids = [s["world_id"] for s in sp["dev_basic"]["sender_A"]]
        pt_wids = [s["world_id"] for s in sp["probe_train"]["sender_A"]]
        ev_wids = [s["world_id"] for s in ev_senders]
        tr_w2i = {w: i for i, w in enumerate(tr_wids)}
        dv_w2i = {w: i for i, w in enumerate(dv_wids)}
        pt_w2i = {w: i for i, w in enumerate(pt_wids)}
        ev_w2i = {w: i for i, w in enumerate(ev_wids)}

        tr_q_raw = [q for q in sp["train"]["receiver_B"] if q["world_id"] in tr_w2i]
        tr_k_sub = [tr_k_by_w[w] for w in tr_wids]
        tr_q = _precompute_question_tensors(tokenizer, tr_q_raw, tr_k_sub, tr_w2i)
        dv_q = _precompute_question_tensors(tokenizer, sp["dev_basic"]["receiver_B"], sp["dev_basic"]["answer_key"], dv_w2i)
        pt_q = _precompute_question_tensors(tokenizer, sp["probe_train"]["receiver_B"], sp["probe_train"]["answer_key"], pt_w2i)
        ev_q = _precompute_question_tensors(tokenizer, ev_receivers, ev_keys, ev_w2i)

        ev_extra_items = [it for w in ev_wids for it in ev_q[w] if it["question_type"] == "extra"]
        ev_basic_items = [it for w in ev_wids for it in ev_q[w] if it["question_type"] == "basic"]
        pt_extra_items = [it for w in pt_wids for it in pt_q[w] if it["question_type"] == "extra"]
        pt_key_by_w = {k["world_id"]: k for k in sp["probe_train"]["answer_key"]}
        ev_key_by_w = {k["world_id"]: k for k in ev_keys}
        y_pt = np.array([int(pt_key_by_w[it["world_id"]]["shared_count_target"] == 2) for it in pt_extra_items], dtype=np.int64)
        y_ev = np.array([int(ev_key_by_w[it["world_id"]]["shared_count_target"] == 2) for it in ev_extra_items], dtype=np.int64)

        # Save message & trial records strictly adhering to protocol templates.
        msg_writer = JsonlWriter(OUT_DIR / "messages.jsonl", mode="w").open()
        trial_writer = JsonlWriter(OUT_DIR / "trials.jsonl", mode="w").open()

        cond_summaries: dict[str, Any] = {}
        primary_agg_rows: list[dict[str, Any]] = []
        param_counts: dict[str, int] = {}
        probes: dict[str, Any] = {}
        swaps: dict[str, Any] = {}
        tensor_audit_counts: dict[str, dict[str, int]] = {}
        none_extra_acc = None
        eval_ref_full = full_eval["predictions"]
        for p in eval_ref_full:
            trial_writer.write(make_trial_record(
                run_id="h5_eval",
                experiment="H5",
                split="eval_pairs",
                protocol_version=PROTOCOL_VERSION,
                model_revision=model_meta["model_revision"],
                world_id=p["world_id"],
                parent_world_id=p["parent_id"],
                stratum=p["stratum"],
                question_id=p["question_id"],
                train_seed=0,
                condition="FULL",
                yes_button=p["yes_button"],
                predicted_button=p["predicted_button"],
                score_yes=p["score_yes"],
                score_no=p["score_no"],
                p_yes=p["p_yes"],
                correct_button_after_scoring=p["correct_button"],
            ))

        try:
            for cond in ("main", "control1", "control2", "aux_1x4", "aux_1x1"):
                slot_spec = h5c.build_h5_slot_spec(
                    28, cond, single_layer=(single_layer if cond in ("control1", "aux_1x4", "aux_1x1") else None)
                )
                x_tr_c = slice_condition_features(tr_feats, four_layers, slot_spec)
                x_dv_c = slice_condition_features(dv_feats, four_layers, slot_spec)
                x_pt_c = slice_condition_features(pt_feats, four_layers, slot_spec)
                x_ev_c = slice_condition_features(ev_feats, four_layers, slot_spec)
                (x_tr_s, x_dv_s, x_pt_s, x_ev_s), _ = standardize_by_train(x_tr_c, x_dv_c, x_pt_c, x_ev_c)

                # Real torch.equal tensor-transfer audit on EVERY eval map for this condition.
                t_ok = 0
                t_fail = 0
                x_ev_gpu = x_ev_s.to("cuda")
                exp_layers = sorted({s["layer"] for s in slot_spec})
                exp_pos = sorted({s["slot_1based"] for s in slot_spec})
                for wi, wid in enumerate(ev_wids):
                    sent_t = x_ev_s[wi]
                    recv_t = x_ev_gpu[wi].detach().to("cpu")
                    tres = h5c.verify_tensor_transfer(
                        sent_t, recv_t, slot_spec=slot_spec,
                        expected_layers=exp_layers, expected_positions=exp_pos,
                    )
                    matched = h5c.tensor_match_or_null(tres)
                    if matched:
                        t_ok += 1
                    else:
                        t_fail += 1
                    msg_writer.write(make_message_record(
                        run_id="h5_eval",
                        protocol_version=PROTOCOL_VERSION,
                        experiment="H5",
                        split="eval_pairs",
                        parent_id=ev_key_by_w[wid]["parent_id"],
                        child_id=wid,
                        stratum=ev_key_by_w[wid]["stratum"],
                        condition=cond,
                        exchange_id=f"H5:{cond}:{wid}",
                        message_id=f"H5:{cond}:{wid}:m1",
                        turn=1,
                        sender="A",
                        receiver="B",
                        medium="latent",
                        model_revision=model_meta["model_revision"],
                        sender_private_inputs=["roads"],
                        receiver_private_inputs=[],
                        layers=[s["layer"] for s in slot_spec],
                        positions=[s["slot_1based"] for s in slot_spec],
                        element_order=tres["element_order"],
                        shape=tres["shape"],
                        dtype=tres["dtype"],
                        tensor_match=matched,
                        wire_bytes=int(sent_t.numel() * sent_t.element_size()),
                        forward_calls=1,
                    ))
                tensor_audit_counts[cond] = {"exact_match": t_ok, "mismatch": t_fail}

                # Pre-send probe (strictly probe_train -> eval_pairs, zero label leak).
                if cond in ("main", "control1", "control2"):
                    pt_pre = x_pt_s[[it["world_idx"] for it in pt_extra_items]].float().numpy().reshape(len(pt_extra_items), -1)
                    ev_pre = x_ev_s[[it["world_idx"] for it in ev_extra_items]].float().numpy().reshape(len(ev_extra_items), -1)
                    probes[f"{cond}_before_send"] = fit_eval_linear_probe(pt_pre, y_pt, ev_pre, y_ev)

                use_seeds = seeds if cond in ("main", "control1", "control2") else aux_seeds
                cond_extra_accs = []
                cond_basic_accs = []
                cond_pair_both = []
                seed_infos = []

                x_tr_gpu = x_tr_s[sub_tr_idx].to("cuda")
                x_dv_gpu = x_dv_s.to("cuda")
                x_pt_gpu = x_pt_s.to("cuda")

                for si_idx, seed in enumerate(use_seeds):
                    print(f"[h5_eval] cond={cond} seed={seed} ({si_idx+1}/{len(use_seeds)}) training...", flush=True)
                    adapter, info = train_and_eval_adapter(
                        model, tokenizer, pre_ids, tok0, tok1,
                        x_tr_gpu, tr_wids, tr_q,
                        x_dv_gpu, dv_wids, dv_q,
                        arch=arch, target_embed_rms=target_embed_rms,
                        lr=lr, weight_decay=wd, epochs=epochs, patience=patience,
                        worlds_per_step=wps, micro_worlds=micro, seed=seed,
                    )
                    param_counts[cond] = info["param_count"]
                    seed_infos.append({"seed": seed, **info})

                    extra_preds, ev_last_h = eval_adapter_on_questions(
                        model, adapter, pre_ids, tok0, tok1, x_ev_gpu, ev_extra_items, capture_last_hidden=True
                    )
                    basic_preds = eval_adapter_on_questions(
                        model, adapter, pre_ids, tok0, tok1, x_ev_gpu, ev_basic_items, capture_last_hidden=False
                    )

                    if cond == "main" and si_idx == 0:
                        none_preds = eval_adapter_on_questions(
                            model, adapter, pre_ids, tok0, tok1, x_ev_gpu, ev_extra_items, zero_input=True
                        )
                        none_extra_acc = round(sum(p["correct"] for p in none_preds) / len(none_preds), 6)

                    # Probes after adapter & pre-logit (first seed to keep probe report deterministic and fast).
                    if cond in ("main", "control1", "control2") and si_idx == 0:
                        with torch.inference_mode():
                            pt_after = adapter(x_pt_gpu[[it["world_idx"] for it in pt_extra_items]]).detach().float().cpu().numpy().reshape(len(pt_extra_items), -1)
                            ev_after = adapter(x_ev_gpu[[it["world_idx"] for it in ev_extra_items]]).detach().float().cpu().numpy().reshape(len(ev_extra_items), -1)
                        probes[f"{cond}_after_adapter_seed{seed}"] = fit_eval_linear_probe(pt_after, y_pt, ev_after, y_ev)
                        _, pt_last_h = eval_adapter_on_questions(
                            model, adapter, pre_ids, tok0, tok1, x_pt_gpu, pt_extra_items, capture_last_hidden=True
                        )
                        probes[f"{cond}_pre_logit_seed{seed}"] = fit_eval_linear_probe(pt_last_h, y_pt, ev_last_h, y_ev)

                    if cond == "main" and si_idx == 0:
                        swaps["main_seed" + str(seed)] = run_swap_interventions(
                            model, adapter, pre_ids, tok0, tok1, x_ev_gpu,
                            selected_pairs, ev_q, ev_w2i, slot_spec, device="cuda",
                        )

                    ex_acc = sum(p["correct"] for p in extra_preds) / len(extra_preds)
                    bs_acc = sum(p["correct"] for p in basic_preds) / len(basic_preds)
                    cond_extra_accs.append(ex_acc)
                    cond_basic_accs.append(bs_acc)

                    # Pair-both accuracy (both members answered correctly on extra question).
                    corr_by_w = {p["world_id"]: p["correct"] for p in extra_preds}
                    both_cnt = sum(
                        1 for pair in selected_pairs
                        if corr_by_w[pair["member_1_world_id"]] and corr_by_w[pair["member_2_world_id"]]
                    )
                    cond_pair_both.append(both_cnt / len(selected_pairs))

                    for p in extra_preds:
                        if cond in ("main", "control1", "control2"):
                            primary_agg_rows.append({
                                "parent_id": p["parent_id"],
                                "stratum": p["stratum"],
                                "condition": cond,
                                "world_id": p["world_id"],
                                "seed": seed,
                                "question_type": "extra",
                                "correct": p["correct"],
                            })
                        trial_writer.write(make_trial_record(
                            run_id="h5_eval",
                            experiment="H5",
                            split="eval_pairs",
                            protocol_version=PROTOCOL_VERSION,
                            model_revision=model_meta["model_revision"],
                            world_id=p["world_id"],
                            parent_world_id=p["parent_id"],
                            stratum=p["stratum"],
                            question_id=p["question_id"],
                            train_seed=seed,
                            condition=cond,
                            message_id=f"H5:{cond}:{p['world_id']}:m1",
                            yes_button=p["yes_button"],
                            predicted_button=p["predicted_button"],
                            score_yes=p["score_yes"],
                            score_no=p["score_no"],
                            p_yes=p["p_yes"],
                            correct_button_after_scoring=p["correct_button"],
                        ))

                cond_summaries[cond] = {
                    "param_count": param_counts[cond],
                    "seeds": use_seeds,
                    "extra_accuracy_mean": round(float(np.mean(cond_extra_accs)), 6),
                    "extra_accuracy_by_seed": [round(x, 6) for x in cond_extra_accs],
                    "basic_accuracy_mean": round(float(np.mean(cond_basic_accs)), 6),
                    "pair_both_correct_mean": round(float(np.mean(cond_pair_both)), 6),
                    "seed_runs": seed_infos,
                }
                del x_tr_gpu, x_dv_gpu, x_pt_gpu, x_ev_gpu
                torch.cuda.empty_cache()

        finally:
            msg_writer.close()
            trial_writer.close()

        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    # Assert exact parameter count match across all conditions.
    if len(set(param_counts.values())) != 1:
        raise AssertionError(f"条件間で学習可能パラメータ数が一致しません: {param_counts}")

    # Strict aggregation & paired_analysis.py H5 execution.
    parent_rows = h5c.aggregate_h5_trials_to_parent_rows(
        primary_agg_rows, expected_seeds=seeds, expected_parents=sel_pids
    )
    h5_csv = h5c.write_h5_paired_csv(parent_rows, OUT_DIR / "H5.csv")

    import subprocess
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "paired_analysis.py"), "H5", str(h5_csv)],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    paired_res = json.loads(proc.stdout)
    write_json(OUT_DIR / "paired_analysis_H5.json", paired_res)

    summary = {
        "experiment": "H5",
        "protocol_version": PROTOCOL_VERSION,
        "prereg_md_path": prereg_cfg["prereg_md_path"],
        "prereg_md_sha256": actual_md_sha,
        "prereg_config_path": str(prereg_json.resolve().relative_to(ROOT)).replace("\\", "/"),
        "prereg_config_sha256": actual_cfg_sha,
        "env": env_meta,
        "model": model_meta,
        "eval_pairs_count": len(selected_pairs),
        "eval_pairs_per_stratum": pairs_per_stratum,
        "n_train_per_seed": len(sub_tr_idx),
        "standardization_train_maps": len(sp["train"]["sender_A"]),
        "eval_parent_ids": sorted(sel_pids),
        "four_layers": four_layers,
        "chosen_single_layer": single_layer,
        "adapter_arch": arch,
        "param_counts": param_counts,
        "full_eval_pairs": full_eval_summary,
        "none_extra_accuracy_main_seed0": none_extra_acc,
        "conditions": cond_summaries,
        "tensor_audit_counts": tensor_audit_counts,
        "probes": probes,
        "swaps": swaps,
        "paired_analysis": paired_res,
        "peak_vram_mib": peak_mib,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    write_json(OUT_DIR / "h5_summary.json", summary)
    print(json.dumps({
        "eval_pairs": len(selected_pairs),
        "peak_vram_mib": peak_mib,
        "total_elapsed_s": summary["total_elapsed_s"],
        "paired_candidate": paired_res["candidate"],
        "means": paired_res["means"],
        "differences": paired_res["differences"],
    }, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Study 5 H5 GPU runner")
    ap.add_argument("--mode", choices=("dev", "eval"), required=True)
    ap.add_argument("--prereg", type=Path, default=OUT_DIR / "prereg_config.json")
    args = ap.parse_args()
    if args.mode == "dev":
        mode_dev(args)
    else:
        mode_eval(args)


if __name__ == "__main__":
    main()

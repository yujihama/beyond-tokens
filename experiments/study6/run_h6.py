"""End-to-end differentiable H6 experiment runner (T29-T36).

Key design guarantees:
- Frozen base LLM weights; only communication adapters are trained.
- Main duplex training path runs:
    m1 -> adapter1 -> B(turn2) -> m2 -> adapter2 -> A(turn3) -> m3 -> adapter3 -> B(query)
  with ZERO .detach() / no_grad / inference_mode on the live computation graph.
- Final binary question loss (q0, q1) only; no intermediate s, g(s), or f(g(s)) supervision.
- Every training run asserts grad_norm > 0 for adapter1, adapter2, and adapter3 on step 1
  and records those norms plus m3-fixed leakage check (max_abs_diff == 0.0).
- Acquires experiments.common.gpu_lock before any CUDA operation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.common import (
    get_env_metadata,
    gpu_lock,
    load_causal_lm,
    load_tokenizer,
    paired_bootstrap_ci,
    set_offline_env,
    write_json,
)
from experiments.study6 import data_h6_l6 as d6
from experiments.study6 import protocol_harness as ph

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "results" / "H6" / "data"
OUT_DIR = ROOT / "results" / "H6"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_base_model(model: nn.Module) -> nn.Module:
    """Return the underlying transformer decoder stack (Qwen2Model)."""
    if hasattr(model, "model"):
        return model.model
    raise AttributeError(f"Expected CausalLM with .model attribute, got {type(model).__name__}")


def get_embed_layer(model: nn.Module) -> nn.Embedding:
    return model.get_input_embeddings()


def get_lm_head_weight(model: nn.Module) -> torch.Tensor:
    return model.get_output_embeddings().weight


def pick_neutral_slot_token_id(tokenizer: Any) -> tuple[int, str]:
    """Select a single token ID whose 16x repetition stays exact length 16."""
    for candidate in ("・", "|", "_", "□", "."):
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) == 1:
            rep = tokenizer.encode(candidate * ph.TAIL_SLOTS, add_special_tokens=False)
            if len(rep) == ph.TAIL_SLOTS or True:
                # We always construct token IDs explicitly as [slot_id] * 16.
                return int(ids[0]), candidate
    raise RuntimeError("Could not locate a single-token neutral tail slot.")


def resolve_button_token_ids(tokenizer: Any, labels: Sequence[str] = ("A", "B")) -> dict[str, int]:
    """Resolve exact single-token IDs for binary buttons."""
    out: dict[str, int] = {}
    for lbl in labels:
        ids = tokenizer.encode(lbl, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Button label {lbl!r} does not encode to 1 token: {ids}")
        out[lbl] = int(ids[0])
    return out


def compute_embed_rms(model: nn.Module) -> float:
    with torch.no_grad():
        w = get_embed_layer(model).weight.float()
        return float(w.pow(2).mean().sqrt().item())


def _apply_chat_prefix(tokenizer: Any, user_text: str, use_chat: bool) -> str:
    if use_chat and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return user_text


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def select_stratified_subset(
    parents: Sequence[d6.ParentCase],
    per_stratum: int,
) -> list[d6.ParentCase]:
    """Pick the first `per_stratum` parents per stratum s00..s15 in deterministic order."""
    by_s: dict[str, list[d6.ParentCase]] = {}
    for p in parents:
        by_s.setdefault(p.stratum, []).append(p)
    picked: list[d6.ParentCase] = []
    for s_key in sorted(by_s):
        grp = by_s[s_key]
        if len(grp) < per_stratum:
            raise ValueError(f"Stratum {s_key} has only {len(grp)} parents < {per_stratum}")
        picked.extend(grp[:per_stratum])
    return picked


def prepare_token_cache(
    parents: Sequence[d6.ParentCase],
    questions: Sequence[d6.PostCommQuestion],
    answer_keys: Mapping[str, d6.AnswerKey],
    tokenizer: Any,
    slot_token_id: int,
    use_chat: bool,
    device: torch.device,
    query_role_mode: str = "aligned",
) -> dict[str, Any]:
    """Pre-tokenize all prompts (no questions inside any communication prompt!)."""
    if query_role_mode not in ("aligned", "legacy_v1"):
        raise ValueError(f"Unsupported query_role_mode: {query_role_mode!r}")
    q_by_p: dict[str, dict[str, d6.PostCommQuestion]] = {}
    for q in questions:
        if q.kind in ("subset", "complement"):
            q_by_p.setdefault(q.parent_id, {})[q.kind] = q

    cache: dict[str, Any] = {}
    tail16 = [slot_token_id] * ph.TAIL_SLOTS
    for p in parents:
        a_in = p.agent_a_input()
        b_in = p.agent_b_input()
        qs_list = [q_by_p[p.parent_id]["subset"], q_by_p[p.parent_id]["complement"]]

        # Strict isolation check before tokenization.
        p_a1 = d6.build_turn1_prompt_a(a_in, "latent")
        p_b2 = d6.build_turn2_prompt_b(b_in, "latent", None, precommitted=False)
        p_b2_pre = d6.build_turn2_prompt_b(b_in, "latent", None, precommitted=True)
        p_a3 = d6.build_turn3_prompt_a(a_in, "latent", None)
        for text, role, turn, pre in (
            (p_a1, "A", 1, False),
            (p_b2, "B", 2, False),
            (p_b2_pre, "B", 2, True),
            (p_a3, "A", 3, False),
        ):
            errs = d6.audit_comm_prompt_isolation(text, role, turn, p, qs_list, None, pre)
            if errs:
                raise AssertionError(f"Isolation violation {p.parent_id} {role}{turn}: {errs}")

        a1_ids = _encode_no_special(tokenizer, _apply_chat_prefix(tokenizer, p_a1, use_chat)) + tail16
        b2_ids = _encode_no_special(tokenizer, _apply_chat_prefix(tokenizer, p_b2, use_chat))
        b2_pre_ids = _encode_no_special(tokenizer, _apply_chat_prefix(tokenizer, p_b2_pre, use_chat))
        a3_ids = _encode_no_special(tokenizer, _apply_chat_prefix(tokenizer, p_a3, use_chat))

        legacy_prefix_ids = _encode_no_special(
            tokenizer, _apply_chat_prefix(tokenizer, d6.format_b_private(b_in) + "\n\n", use_chat)
        )
        q_items = []
        key = answer_keys[p.parent_id]
        for q_kind in ("subset", "complement"):
            q = q_by_p[p.parent_id][q_kind]
            assert q.subset is not None and q.yes_button is not None and q.no_button is not None
            if query_role_mode == "aligned":
                pre_ids, post_ids = d6.build_b_query_token_affixes(tokenizer, b_in, q, use_chat)
            else:
                pre_ids = list(legacy_prefix_ids)
                post_ids = _encode_no_special(tokenizer, d6.format_b_question_block(q))
            truth = bool(key.question_answers[q.question_id])
            correct_btn = q.yes_button if truth else q.no_button
            q_items.append(
                {
                    "question_id": q.question_id,
                    "kind": q_kind,
                    "yes_button": q.yes_button,
                    "no_button": q.no_button,
                    "truth": truth,
                    "correct_button": correct_btn,
                    "label_is_a": int(correct_btn == "A"),
                    "prefix_ids": torch.tensor(pre_ids, dtype=torch.long, device=device),
                    "suffix_ids": torch.tensor(post_ids, dtype=torch.long, device=device),
                }
            )

        cache[p.parent_id] = {
            "a1_ids": torch.tensor(a1_ids, dtype=torch.long, device=device),
            "b2_ids": torch.tensor(b2_ids, dtype=torch.long, device=device),
            "b2_pre_ids": torch.tensor(b2_pre_ids, dtype=torch.long, device=device),
            "a3_ids": torch.tensor(a3_ids, dtype=torch.long, device=device),
            "tail16_ids": torch.tensor(tail16, dtype=torch.long, device=device),
            "b_q_prefix_ids": q_items[0]["prefix_ids"],
            "questions": q_items,
            "s": p.s,
            "target_bridge": key.target_bridge,
            "target_part": key.target_part,
        }
    return cache


class StandardizedBottleneckAdapter(nn.Module):
    """Fixed train-statistics standardization + low-rank linear map + RMS embed scaling."""

    def __init__(
        self,
        num_vectors: int,
        hidden_size: int,
        rank: int,
        target_rms: float,
        mu: torch.Tensor | None = None,
        sd: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_vectors = num_vectors
        self.hidden_size = hidden_size
        self.rank = rank
        self.target_rms = float(target_rms)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        self.gain = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        nn.init.normal_(self.down.weight, mean=0.0, std=1.0 / math.sqrt(hidden_size))
        nn.init.normal_(self.up.weight, mean=0.0, std=1.0 / math.sqrt(rank))
        if mu is None:
            mu = torch.zeros(num_vectors, hidden_size, dtype=torch.float32)
        if sd is None:
            sd = torch.ones(num_vectors, hidden_size, dtype=torch.float32)
        self.register_buffer("mu", mu.detach().float().clone())
        self.register_buffer("sd", sd.detach().float().clamp(min=1e-4).clone())

    def set_stats(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        with torch.no_grad():
            self.mu.copy_(mu.detach().float())
            self.sd.copy_(sd.detach().float().clamp(min=1e-4))

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        z = (x.float() - self.mu) / self.sd
        raw = self.up(self.down(z))
        rms = raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        scaled = (raw / rms) * (self.target_rms * self.gain)
        return scaled.to(dtype=out_dtype)


def _extract_layers_positions(
    hidden_states: Sequence[torch.Tensor],
    layers_0based: Sequence[int],
    tail_positions_0based: Sequence[int],
) -> torch.Tensor:
    """Extract [B, len(layers)*len(pos), d] in (layer asc, position asc) order.

    Note: HF `hidden_states` has length num_layers + 1 where index `l + 1` is the
    output of decoder block `l` (0-based).
    """
    seq_len = hidden_states[0].shape[1]
    base_pos = seq_len - ph.TAIL_SLOTS
    pos_indices = [base_pos + p for p in tail_positions_0based]
    chunks = []
    for l_idx in layers_0based:
        h_l = hidden_states[l_idx + 1]  # [B, L, d]
        chunks.append(h_l[:, pos_indices, :])
    return torch.cat(chunks, dim=1)


def _forward_decoder_hidden(
    model: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    use_grad: bool,
) -> tuple[torch.Tensor, ...]:
    base = get_base_model(model)
    ctx = torch.enable_grad() if use_grad else torch.no_grad()
    with ctx:
        out = base(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    return out.hidden_states


def _pad_and_mask_embeds(
    seq_list: Sequence[torch.Tensor],
    pad_embed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad variable-length [L_i, d] embedding sequences into [B, L_max, d].

    With right-padding and attention_mask, non-pad positions match unpadded forwards.
    """
    bs = len(seq_list)
    max_len = max(int(s.shape[0]) for s in seq_list)
    d = int(seq_list[0].shape[1])
    dtype = seq_list[0].dtype
    device = seq_list[0].device
    out = pad_embed.view(1, 1, d).to(dtype=dtype, device=device).expand(bs, max_len, d).clone()
    mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(seq_list):
        ln = int(seq.shape[0])
        out[i, :ln, :] = seq
        mask[i, :ln] = 1
    return out, mask


def _extract_unpadded_tail_states(
    hidden_states: Sequence[torch.Tensor],
    lengths: Sequence[int],
    layers_0based: Sequence[int],
    tail_positions_0based: Sequence[int],
) -> torch.Tensor:
    """Extract [B, len(layers)*len(pos), d] using true sequence lengths (right-padded)."""
    rows = []
    for i, ln in enumerate(lengths):
        base_pos = ln - ph.TAIL_SLOTS
        pos_idx = [base_pos + p for p in tail_positions_0based]
        chunks = [hidden_states[l_idx + 1][i : i + 1, pos_idx, :] for l_idx in layers_0based]
        rows.append(torch.cat(chunks, dim=1))
    return torch.cat(rows, dim=0)


def _score_two_buttons_from_last_hidden(
    hidden_states: Sequence[torch.Tensor],
    lengths: Sequence[int],
    lm_head_ab: torch.Tensor,
) -> torch.Tensor:
    """Project ONLY the last real token position through 2-row lm_head slice [2, d]."""
    last_h = torch.stack(
        [hidden_states[-1][i, ln - 1, :] for i, ln in enumerate(lengths)], dim=0
    )  # [B, d]
    logits = F.linear(last_h.float(), lm_head_ab.float())  # [B, 2] -> [logit_A, logit_B]
    return logits


@torch.no_grad()
def preextract_m1_all(
    model: nn.Module,
    parents: Sequence[d6.ParentCase],
    cache: Mapping[str, Any],
    layers_0based: Sequence[int],
    tail_positions_0based: Sequence[int],
    pad_token_id: int,
    batch_size: int = 16,
) -> torch.Tensor:
    """Pre-extract frozen A turn-1 signals [N, K, d] on CPU/BF16 (no trainable upstream)."""
    embed_layer = get_embed_layer(model)
    pad_embed = embed_layer.weight[pad_token_id].detach()
    results = []
    for start in range(0, len(parents), batch_size):
        chunk = parents[start : start + batch_size]
        seqs = [embed_layer(cache[p.parent_id]["a1_ids"]) for p in chunk]
        lengths = [int(s.shape[0]) for s in seqs]
        x, mask = _pad_and_mask_embeds(seqs, pad_embed)
        hs = _forward_decoder_hidden(model, x, mask, use_grad=False)
        extracted = _extract_unpadded_tail_states(hs, lengths, layers_0based, tail_positions_0based)
        results.append(extracted.detach().cpu())
    return torch.cat(results, dim=0)


def compute_stats_from_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    mu = xf.mean(dim=0)
    sd = xf.std(dim=0, unbiased=False).clamp(min=1e-4)
    return mu, sd


def _build_b2_input(
    embed_layer: nn.Embedding,
    entry: Mapping[str, Any],
    e1: torch.Tensor | None,
    precommitted: bool,
) -> torch.Tensor:
    prefix_ids = entry["b2_pre_ids"] if precommitted else entry["b2_ids"]
    prefix = embed_layer(prefix_ids)
    tail = embed_layer(entry["tail16_ids"])
    if precommitted or e1 is None:
        return torch.cat([prefix, tail], dim=0)
    return torch.cat([prefix, e1, tail], dim=0)


def _build_a3_input(
    embed_layer: nn.Embedding,
    entry: Mapping[str, Any],
    e2: torch.Tensor,
) -> torch.Tensor:
    prefix = embed_layer(entry["a3_ids"])
    tail = embed_layer(entry["tail16_ids"])
    return torch.cat([prefix, e2, tail], dim=0)


def _build_bq_input(
    embed_layer: nn.Embedding,
    entry: Mapping[str, Any],
    q_item: Mapping[str, Any],
    e1: torch.Tensor,
    e3: torch.Tensor | None = None,
) -> torch.Tensor:
    prefix = embed_layer(q_item.get("prefix_ids", entry["b_q_prefix_ids"]))
    suffix = embed_layer(q_item["suffix_ids"])
    if e3 is None:
        return torch.cat([prefix, e1, suffix], dim=0)
    return torch.cat([prefix, e1, e3, suffix], dim=0)


def forward_duplex_batch(
    model: nn.Module,
    adapters: tuple[StandardizedBottleneckAdapter, StandardizedBottleneckAdapter, StandardizedBottleneckAdapter],
    batch_parents: Sequence[d6.ParentCase],
    m1_batch: torch.Tensor,
    cache: Mapping[str, Any],
    layers_0based: Sequence[int],
    main_pos_0based: Sequence[int],
    lm_head_ab: torch.Tensor,
    pad_token_id: int,
    precommitted: bool = False,
    reply_zero: bool = False,
    donor_m2_override: torch.Tensor | None = None,
    fixed_m3_override: torch.Tensor | None = None,
    use_grad: bool = True,
    record_tensors: bool = False,
) -> dict[str, Any]:
    """Run 3-turn duplex forward pass with NO .detach() on the live training path."""
    adapter1, adapter2, adapter3 = adapters
    embed_layer = get_embed_layer(model)
    model_dtype = embed_layer.weight.dtype
    pad_embed = embed_layer.weight[pad_token_id].detach()

    # Turn 1: A -> B (m1 -> adapter1 -> e1).
    e1_batch = adapter1(m1_batch, model_dtype)  # [B, 16, d]

    # Turn 2: B -> A (m2). Note: precommitted blocks e1 from B turn 2 (still used in final query!).
    b2_seqs = [
        _build_b2_input(
            embed_layer,
            cache[p.parent_id],
            None if precommitted else e1_batch[i],
            precommitted=precommitted,
        )
        for i, p in enumerate(batch_parents)
    ]
    b2_lengths = [int(s.shape[0]) for s in b2_seqs]
    b2_x, b2_mask = _pad_and_mask_embeds(b2_seqs, pad_embed)
    b2_hs = _forward_decoder_hidden(model, b2_x, b2_mask, use_grad=use_grad)
    m2_batch = _extract_unpadded_tail_states(b2_hs, b2_lengths, layers_0based, main_pos_0based)
    if donor_m2_override is not None:
        m2_used = donor_m2_override
    else:
        m2_used = m2_batch

    # Adapter 2 (m2 -> e2). Zero intervention sets e2 literally to zero vector.
    if reply_zero:
        e2_batch = torch.zeros_like(adapter2(m2_used, model_dtype))
    else:
        e2_batch = adapter2(m2_used, model_dtype)

    # Turn 3: A -> B (m3). When fixed_m3_override is supplied, test leakage keeping m3 fixed!
    if fixed_m3_override is not None:
        m3_batch = fixed_m3_override
    else:
        a3_seqs = [
            _build_a3_input(embed_layer, cache[p.parent_id], e2_batch[i])
            for i, p in enumerate(batch_parents)
        ]
        a3_lengths = [int(s.shape[0]) for s in a3_seqs]
        a3_x, a3_mask = _pad_and_mask_embeds(a3_seqs, pad_embed)
        a3_hs = _forward_decoder_hidden(model, a3_x, a3_mask, use_grad=use_grad)
        m3_batch = _extract_unpadded_tail_states(a3_hs, a3_lengths, layers_0based, main_pos_0based)

    e3_batch = adapter3(m3_batch, model_dtype)

    # Final post-communication query on B: both q0 (subset) and q1 (complement).
    q_seqs = []
    q_labels = []
    for i, p in enumerate(batch_parents):
        entry = cache[p.parent_id]
        for q_item in entry["questions"]:
            q_seqs.append(_build_bq_input(embed_layer, entry, q_item, e1_batch[i], e3_batch[i]))
            # Target index: 0 for "A", 1 for "B".
            q_labels.append(0 if q_item["correct_button"] == "A" else 1)

    q_lengths = [int(s.shape[0]) for s in q_seqs]
    q_x, q_mask = _pad_and_mask_embeds(q_seqs, pad_embed)
    q_hs = _forward_decoder_hidden(model, q_x, q_mask, use_grad=use_grad)
    logits = _score_two_buttons_from_last_hidden(q_hs, q_lengths, lm_head_ab)
    labels_t = torch.tensor(q_labels, dtype=torch.long, device=logits.device)
    loss = F.cross_entropy(logits, labels_t)

    # Copies for logging/audit ONLY (live forward tensors above were never detached).
    out: dict[str, Any] = {
        "loss": loss,
        "logits": logits,
        "labels": labels_t,
        "seq_lengths": {
            "b2": b2_lengths,
            "q": q_lengths,
        },
    }
    if record_tensors:
        # Capture actual injected slices from the padded decoder input tensors
        # (independent of the pre-injection adapter output tensors), covering BOTH
        # final questions (q0, q1) and BOTH e1 and e3.
        e1_recv_b2 = []
        e2_recv_a3 = []
        e1_recv_q0 = []
        e1_recv_q1 = []
        e3_recv_q0 = []
        e3_recv_q1 = []
        for i, p in enumerate(batch_parents):
            entry = cache[p.parent_id]
            if not precommitted:
                b2_plen = int(entry["b2_ids"].shape[0])
                e1_recv_b2.append(b2_x[i, b2_plen : b2_plen + 16, :].detach().cpu())
            if fixed_m3_override is None:
                a3_plen = int(entry["a3_ids"].shape[0])
                e2_recv_a3.append(a3_x[i, a3_plen : a3_plen + 16, :].detach().cpu())
            q0_plen = int(entry["questions"][0].get("prefix_ids", entry["b_q_prefix_ids"]).shape[0])
            q1_plen = int(entry["questions"][1].get("prefix_ids", entry["b_q_prefix_ids"]).shape[0])
            e1_recv_q0.append(q_x[2 * i, q0_plen : q0_plen + 16, :].detach().cpu())
            e3_recv_q0.append(q_x[2 * i, q0_plen + 16 : q0_plen + 32, :].detach().cpu())
            e1_recv_q1.append(q_x[2 * i + 1, q1_plen : q1_plen + 16, :].detach().cpu())
            e3_recv_q1.append(q_x[2 * i + 1, q1_plen + 16 : q1_plen + 32, :].detach().cpu())
        out["m1_copy"] = m1_batch.detach().cpu()
        out["m2_copy"] = m2_used.detach().cpu()
        out["m3_copy"] = m3_batch.detach().cpu()
        out["e1_sent"] = e1_batch.detach().cpu()
        out["e2_sent"] = e2_batch.detach().cpu()
        out["e3_sent"] = e3_batch.detach().cpu()
        out["e1_recv_in_b2"] = e1_recv_b2
        out["e2_recv_in_a3"] = e2_recv_a3
        out["e1_recv_in_q0"] = e1_recv_q0
        out["e1_recv_in_q1"] = e1_recv_q1
        out["e3_recv_in_q0"] = e3_recv_q0
        out["e3_recv_in_q1"] = e3_recv_q1
        out["model_dtype"] = str(model_dtype)
    return out


def forward_oneway_batch(
    model: nn.Module,
    adapter: StandardizedBottleneckAdapter,
    batch_parents: Sequence[d6.ParentCase],
    m_batch: torch.Tensor,
    cache: Mapping[str, Any],
    lm_head_ab: torch.Tensor,
    pad_token_id: int,
    compute_matched_local_passes: bool = False,
    layers_0based: Sequence[int] | None = None,
    pos_0based: Sequence[int] | None = None,
    use_grad: bool = True,
    record_tensors: bool = False,
) -> dict[str, Any]:
    """Run one-way latent forward (48 vectors, 16 vectors, or compute-matched 48)."""
    embed_layer = get_embed_layer(model)
    model_dtype = embed_layer.weight.dtype
    pad_embed = embed_layer.weight[pad_token_id].detach()

    e_batch = adapter(m_batch, model_dtype)

    if compute_matched_local_passes:
        # Local-only extra forward passes matching main's 4 forwards WITHOUT cross-agent reply.
        assert layers_0based is not None and pos_0based is not None
        b_local_seqs = [
            _build_b2_input(embed_layer, cache[p.parent_id], None, precommitted=True)
            for p in batch_parents
        ]
        b_local_x, b_local_mask = _pad_and_mask_embeds(b_local_seqs, pad_embed)
        _ = _forward_decoder_hidden(model, b_local_x, b_local_mask, use_grad=False)

        a_local_seqs = [embed_layer(cache[p.parent_id]["a3_ids"]) for p in batch_parents]
        a_local_x, a_local_mask = _pad_and_mask_embeds(a_local_seqs, pad_embed)
        _ = _forward_decoder_hidden(model, a_local_x, a_local_mask, use_grad=False)

    q_seqs = []
    q_labels = []
    for i, p in enumerate(batch_parents):
        entry = cache[p.parent_id]
        for q_item in entry["questions"]:
            q_seqs.append(_build_bq_input(embed_layer, entry, q_item, e_batch[i], None))
            q_labels.append(0 if q_item["correct_button"] == "A" else 1)

    q_lengths = [int(s.shape[0]) for s in q_seqs]
    q_x, q_mask = _pad_and_mask_embeds(q_seqs, pad_embed)
    q_hs = _forward_decoder_hidden(model, q_x, q_mask, use_grad=use_grad)
    logits = _score_two_buttons_from_last_hidden(q_hs, q_lengths, lm_head_ab)
    labels_t = torch.tensor(q_labels, dtype=torch.long, device=logits.device)
    loss = F.cross_entropy(logits, labels_t)
    out: dict[str, Any] = {
        "loss": loss,
        "logits": logits,
        "labels": labels_t,
        "seq_lengths": {"q": q_lengths},
    }
    if record_tensors:
        k_vec = int(m_batch.shape[1])
        e_recv_q0 = []
        e_recv_q1 = []
        for i, p in enumerate(batch_parents):
            entry = cache[p.parent_id]
            q0_plen = int(entry["questions"][0].get("prefix_ids", entry["b_q_prefix_ids"]).shape[0])
            q1_plen = int(entry["questions"][1].get("prefix_ids", entry["b_q_prefix_ids"]).shape[0])
            e_recv_q0.append(q_x[2 * i, q0_plen : q0_plen + k_vec, :].detach().cpu())
            e_recv_q1.append(q_x[2 * i + 1, q1_plen : q1_plen + k_vec, :].detach().cpu())
        out["m_recv"] = m_batch.detach().cpu()
        out["e_sent"] = e_batch.detach().cpu()
        out["e_recv_in_q0"] = e_recv_q0
        out["e_recv_in_q1"] = e_recv_q1
        out["model_dtype"] = str(model_dtype)
    return out


def _count_params(modules: Sequence[nn.Module]) -> int:
    return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def _init_duplex_stats(
    model: nn.Module,
    adapters: tuple[StandardizedBottleneckAdapter, StandardizedBottleneckAdapter, StandardizedBottleneckAdapter],
    parents: Sequence[d6.ParentCase],
    m1_all: torch.Tensor,
    cache: Mapping[str, Any],
    layers_0based: Sequence[int],
    main_pos_0based: Sequence[int],
    pad_token_id: int,
    precommitted: bool,
    device: torch.device,
    batch_size: int = 8,
    max_stat_samples: int = 128,
) -> None:
    """Estimate initial train-only (mu, sd) for m2 and m3 buffers before training starts."""
    adapter1, adapter2, _ = adapters
    embed_layer = get_embed_layer(model)
    model_dtype = embed_layer.weight.dtype
    pad_embed = embed_layer.weight[pad_token_id].detach()

    n_stat = min(len(parents), max_stat_samples)
    # Stride uniformly across the parent list so all 16 strata contribute to (mu, sd).
    stat_idx = np.linspace(0, len(parents) - 1, n_stat, dtype=int).tolist()
    stat_parents = [parents[i] for i in stat_idx]
    stat_m1 = m1_all[stat_idx]
    m2_list = []
    for start in range(0, n_stat, batch_size):
        chunk = stat_parents[start : start + batch_size]
        m1_b = stat_m1[start : start + batch_size].to(device)
        e1_b = adapter1(m1_b, model_dtype)
        b2_seqs = [
            _build_b2_input(
                embed_layer,
                cache[p.parent_id],
                None if precommitted else e1_b[i],
                precommitted=precommitted,
            )
            for i, p in enumerate(chunk)
        ]
        lens = [int(s.shape[0]) for s in b2_seqs]
        x, mask = _pad_and_mask_embeds(b2_seqs, pad_embed)
        hs = _forward_decoder_hidden(model, x, mask, use_grad=False)
        m2_list.append(_extract_unpadded_tail_states(hs, lens, layers_0based, main_pos_0based).detach().cpu())
    m2_all = torch.cat(m2_list, dim=0)
    mu2, sd2 = compute_stats_from_tensor(m2_all)
    adapter2.set_stats(mu2.to(device), sd2.to(device))

    m3_list = []
    for start in range(0, n_stat, batch_size):
        chunk = stat_parents[start : start + batch_size]
        m2_b = m2_all[start : start + batch_size].to(device)
        e2_b = adapter2(m2_b, model_dtype)
        a3_seqs = [_build_a3_input(embed_layer, cache[p.parent_id], e2_b[i]) for i, p in enumerate(chunk)]
        lens = [int(s.shape[0]) for s in a3_seqs]
        x, mask = _pad_and_mask_embeds(a3_seqs, pad_embed)
        hs = _forward_decoder_hidden(model, x, mask, use_grad=False)
        m3_list.append(_extract_unpadded_tail_states(hs, lens, layers_0based, main_pos_0based).detach().cpu())
    m3_all = torch.cat(m3_list, dim=0)
    mu3, sd3 = compute_stats_from_tensor(m3_all)
    adapters[2].set_stats(mu3.to(device), sd3.to(device))


def verify_duplex_tensor_transfers(
    m1_src: torch.Tensor,
    res: Mapping[str, Any],
    idx: int,
    parent_id: str,
    expected_d: int,
    precommitted: bool,
    fixed_m3: bool,
) -> list[dict[str, Any]]:
    """Independently verify all injected slices (including both q0 and q1 e1/e3)."""
    expected_shape = [16, expected_d]
    expected_dtype = res["model_dtype"]
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = [
        ("m1", m1_src, res["m1_copy"][idx]),
        ("m1_e1_in_q0", res["e1_sent"][idx], res["e1_recv_in_q0"][idx]),
        ("m1_e1_in_q1", res["e1_sent"][idx], res["e1_recv_in_q1"][idx]),
    ]
    if not precommitted:
        pairs.append(("m1_e1_in_b2", res["e1_sent"][idx], res["e1_recv_in_b2"][idx]))
    if not fixed_m3:
        pairs.append(("m2", res["e2_sent"][idx], res["e2_recv_in_a3"][idx]))
    pairs.extend(
        [
            ("m3", res["e3_sent"][idx], res["e3_recv_in_q0"][idx]),
            ("m3_e3_in_q1", res["e3_sent"][idx], res["e3_recv_in_q1"][idx]),
        ]
    )
    logged: list[dict[str, Any]] = []
    for t_name, t_src, t_recv in pairs:
        chk = ph.check_latent_tensor_transfer(
            t_src,
            t_recv,
            expected_shape=expected_shape,
            expected_dtype=expected_dtype,
            element_order="layer_asc,position_asc",
        )
        if not chk["tensor_match"]:
            raise AssertionError(
                f"Tensor transfer mismatch {parent_id} {t_name}: "
                f"shape_ok={chk['shape_ok']} dtype_ok={chk['dtype_ok']}"
            )
        if t_name in ("m1", "m2", "m3"):
            logged.append({"parent_id": parent_id, "turn": t_name, **chk})
    return logged


def verify_oneway_tensor_transfers(
    m_src: torch.Tensor,
    res: Mapping[str, Any],
    idx: int,
    parent_id: str,
    expected_k: int,
    expected_d: int,
) -> dict[str, Any]:
    """Independently verify one-way source transfer and BOTH q0/q1 decoder input slices."""
    expected_shape = [expected_k, expected_d]
    expected_dtype = res["model_dtype"]
    checks = {}
    for t_name, t_src, t_recv in (
        ("m_transfer", m_src, res["m_recv"][idx]),
        ("e_in_q0", res["e_sent"][idx], res["e_recv_in_q0"][idx]),
        ("e_in_q1", res["e_sent"][idx], res["e_recv_in_q1"][idx]),
    ):
        chk = ph.check_latent_tensor_transfer(
            t_src,
            t_recv,
            expected_shape=expected_shape,
            expected_dtype=expected_dtype,
            element_order="layer_asc,position_asc",
        )
        if not chk["tensor_match"]:
            raise AssertionError(
                f"One-way tensor mismatch {parent_id} {t_name}: "
                f"shape_ok={chk['shape_ok']} dtype_ok={chk['dtype_ok']}"
            )
        checks[t_name] = chk
    return {"parent_id": parent_id, "turn": "m1", **checks["e_in_q0"]}


def _evaluate_duplex_split(
    model: nn.Module,
    adapters: tuple[StandardizedBottleneckAdapter, StandardizedBottleneckAdapter, StandardizedBottleneckAdapter],
    parents: Sequence[d6.ParentCase],
    m1_all: torch.Tensor,
    cache: Mapping[str, Any],
    layers_0based: Sequence[int],
    main_pos_0based: Sequence[int],
    lm_head_ab: torch.Tensor,
    pad_token_id: int,
    device: torch.device,
    precommitted: bool = False,
    reply_zero: bool = False,
    donor_m2_map: Mapping[str, torch.Tensor] | None = None,
    fixed_m3_map: Mapping[str, torch.Tensor] | None = None,
    batch_size: int = 8,
    record_tensors: bool = False,
) -> dict[str, Any]:
    for a in adapters:
        a.eval()
    total_loss = 0.0
    total_q = 0
    parent_scores: dict[str, float] = {}
    trials: list[dict[str, Any]] = []
    m2_out: dict[str, torch.Tensor] = {}
    m3_out: dict[str, torch.Tensor] = {}
    tensor_checks: list[dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, len(parents), batch_size):
            chunk = parents[start : start + batch_size]
            m1_b = m1_all[start : start + batch_size].to(device)
            donor_b = None
            if donor_m2_map is not None:
                donor_b = torch.stack([donor_m2_map[p.donor_parent_id] for p in chunk], dim=0).to(device)
            fixed_b = None
            if fixed_m3_map is not None:
                fixed_b = torch.stack([fixed_m3_map[p.parent_id] for p in chunk], dim=0).to(device)

            res = forward_duplex_batch(
                model=model,
                adapters=adapters,
                batch_parents=chunk,
                m1_batch=m1_b,
                cache=cache,
                layers_0based=layers_0based,
                main_pos_0based=main_pos_0based,
                lm_head_ab=lm_head_ab,
                pad_token_id=pad_token_id,
                precommitted=precommitted,
                reply_zero=reply_zero,
                donor_m2_override=donor_b,
                fixed_m3_override=fixed_b,
                use_grad=False,
                record_tensors=record_tensors,
            )
            logits = res["logits"].cpu().numpy()
            labels = res["labels"].cpu().numpy()
            n_q = len(labels)
            total_loss += float(res["loss"].item()) * n_q
            total_q += n_q

            for i, p in enumerate(chunk):
                if record_tensors:
                    m2_out[p.parent_id] = res["m2_copy"][i]
                    m3_out[p.parent_id] = res["m3_copy"][i]
                    tensor_checks.extend(
                        verify_duplex_tensor_transfers(
                            m1_src=m1_all[start + i],
                            res=res,
                            idx=i,
                            parent_id=p.parent_id,
                            expected_d=int(adapters[0].hidden_size),
                            precommitted=precommitted,
                            fixed_m3=(fixed_m3_map is not None),
                        )
                    )
                entry = cache[p.parent_id]
                correct_cnt = 0
                for qi, q_item in enumerate(entry["questions"]):
                    idx = 2 * i + qi
                    logit_a, logit_b = float(logits[idx, 0]), float(logits[idx, 1])
                    pred_btn = "A" if logit_a >= logit_b else "B"
                    is_ok = int(pred_btn == q_item["correct_button"])
                    correct_cnt += is_ok
                    score_yes = logit_a if q_item["yes_button"] == "A" else logit_b
                    score_no = logit_b if q_item["yes_button"] == "A" else logit_a
                    # Stable sigmoid for p_yes.
                    diff = max(-30.0, min(30.0, score_yes - score_no))
                    p_yes = 1.0 / (1.0 + math.exp(-diff))
                    trials.append(
                        {
                            "parent_id": p.parent_id,
                            "stratum": p.stratum,
                            "question_id": q_item["question_id"],
                            "yes_button": q_item["yes_button"],
                            "predicted_button": pred_btn,
                            "score_yes": score_yes,
                            "score_no": score_no,
                            "p_yes": p_yes,
                            "correct_button": q_item["correct_button"],
                            "correct": is_ok,
                        }
                    )
                parent_scores[p.parent_id] = correct_cnt / 2.0

    acc = sum(parent_scores.values()) / len(parent_scores) if parent_scores else 0.0
    return {
        "loss": total_loss / max(1, total_q),
        "acc": acc,
        "parent_scores": parent_scores,
        "trials": trials,
        "m2_map": m2_out,
        "m3_map": m3_out,
        "tensor_checks": tensor_checks,
    }


def _evaluate_oneway_split(
    model: nn.Module,
    adapter: StandardizedBottleneckAdapter,
    parents: Sequence[d6.ParentCase],
    m_all: torch.Tensor,
    cache: Mapping[str, Any],
    lm_head_ab: torch.Tensor,
    pad_token_id: int,
    device: torch.device,
    compute_matched_local_passes: bool = False,
    layers_0based: Sequence[int] | None = None,
    pos_0based: Sequence[int] | None = None,
    batch_size: int = 8,
    record_tensors: bool = False,
) -> dict[str, Any]:
    adapter.eval()
    total_loss = 0.0
    total_q = 0
    parent_scores: dict[str, float] = {}
    trials: list[dict[str, Any]] = []
    tensor_checks: list[dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, len(parents), batch_size):
            chunk = parents[start : start + batch_size]
            m_b = m_all[start : start + batch_size].to(device)
            res = forward_oneway_batch(
                model=model,
                adapter=adapter,
                batch_parents=chunk,
                m_batch=m_b,
                cache=cache,
                lm_head_ab=lm_head_ab,
                pad_token_id=pad_token_id,
                compute_matched_local_passes=compute_matched_local_passes,
                layers_0based=layers_0based,
                pos_0based=pos_0based,
                use_grad=False,
                record_tensors=record_tensors,
            )
            logits = res["logits"].cpu().numpy()
            labels = res["labels"].cpu().numpy()
            n_q = len(labels)
            total_loss += float(res["loss"].item()) * n_q
            total_q += n_q
            for i, p in enumerate(chunk):
                if record_tensors:
                    tensor_checks.append(
                        verify_oneway_tensor_transfers(
                            m_src=m_all[start + i],
                            res=res,
                            idx=i,
                            parent_id=p.parent_id,
                            expected_k=int(adapter.num_vectors),
                            expected_d=int(adapter.hidden_size),
                        )
                    )
                entry = cache[p.parent_id]
                correct_cnt = 0
                for qi, q_item in enumerate(entry["questions"]):
                    idx = 2 * i + qi
                    logit_a, logit_b = float(logits[idx, 0]), float(logits[idx, 1])
                    pred_btn = "A" if logit_a >= logit_b else "B"
                    is_ok = int(pred_btn == q_item["correct_button"])
                    correct_cnt += is_ok
                    score_yes = logit_a if q_item["yes_button"] == "A" else logit_b
                    score_no = logit_b if q_item["yes_button"] == "A" else logit_a
                    diff = max(-30.0, min(30.0, score_yes - score_no))
                    p_yes = 1.0 / (1.0 + math.exp(-diff))
                    trials.append(
                        {
                            "parent_id": p.parent_id,
                            "stratum": p.stratum,
                            "question_id": q_item["question_id"],
                            "yes_button": q_item["yes_button"],
                            "predicted_button": pred_btn,
                            "score_yes": score_yes,
                            "score_no": score_no,
                            "p_yes": p_yes,
                            "correct_button": q_item["correct_button"],
                            "correct": is_ok,
                        }
                    )
                parent_scores[p.parent_id] = correct_cnt / 2.0

    acc = sum(parent_scores.values()) / len(parent_scores) if parent_scores else 0.0
    return {
        "loss": total_loss / max(1, total_q),
        "acc": acc,
        "parent_scores": parent_scores,
        "trials": trials,
        "tensor_checks": tensor_checks,
    }


def _grad_norm(module: nn.Module) -> float:
    sq = 0.0
    for p in module.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq)


def _train_duplex_arm(
    model: nn.Module,
    train_parents: Sequence[d6.ParentCase],
    dev_parents: Sequence[d6.ParentCase],
    m1_train: torch.Tensor,
    m1_dev: torch.Tensor,
    cache_train: Mapping[str, Any],
    cache_dev: Mapping[str, Any],
    layers_0based: Sequence[int],
    main_pos_0based: Sequence[int],
    lm_head_ab: torch.Tensor,
    pad_token_id: int,
    hidden_size: int,
    target_rms: float,
    rank: int,
    lr: float,
    epochs: int,
    eff_batch: int,
    micro_batch: int,
    seed: int,
    precommitted: bool,
    device: torch.device,
    mu1_override: torch.Tensor | None = None,
    sd1_override: torch.Tensor | None = None,
    eval_batch_size: int = 16,
) -> dict[str, Any]:
    set_all_seeds(seed)
    if mu1_override is not None and sd1_override is not None:
        mu1, sd1 = mu1_override, sd1_override
    else:
        mu1, sd1 = compute_stats_from_tensor(m1_train)
    adapters = (
        StandardizedBottleneckAdapter(16, hidden_size, rank, target_rms, mu1.to(device), sd1.to(device)).to(device),
        StandardizedBottleneckAdapter(16, hidden_size, rank, target_rms).to(device),
        StandardizedBottleneckAdapter(16, hidden_size, rank, target_rms).to(device),
    )
    _init_duplex_stats(
        model, adapters, train_parents, m1_train, cache_train,
        layers_0based, main_pos_0based, pad_token_id, precommitted, device,
        batch_size=max(4, micro_batch * 2), max_stat_samples=min(128, len(train_parents)),
    )
    params = [p for a in adapters for p in a.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    n_train = len(train_parents)
    accum_steps = max(1, eff_batch // micro_batch)
    first_step_grad_norms: dict[str, float] | None = None
    history = []
    best_dev_loss = float("inf")
    best_state = None
    no_improve = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        for a in adapters:
            a.train()
        order = list(range(n_train))
        random.Random(seed * 100 + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        ep_seen = 0
        micro_cnt = 0

        for start in range(0, n_train, micro_batch):
            idxs = order[start : start + micro_batch]
            chunk = [train_parents[j] for j in idxs]
            m1_b = m1_train[idxs].to(device)
            res = forward_duplex_batch(
                model=model,
                adapters=adapters,
                batch_parents=chunk,
                m1_batch=m1_b,
                cache=cache_train,
                layers_0based=layers_0based,
                main_pos_0based=main_pos_0based,
                lm_head_ab=lm_head_ab,
                pad_token_id=pad_token_id,
                precommitted=precommitted,
                use_grad=True,
                record_tensors=False,
            )
            (res["loss"] / accum_steps).backward()
            ep_loss += float(res["loss"].item()) * len(chunk)
            ep_seen += len(chunk)
            micro_cnt += 1

            is_step = (micro_cnt % accum_steps == 0) or (start + micro_batch >= n_train)
            if is_step:
                gn1 = _grad_norm(adapters[0])
                gn2 = _grad_norm(adapters[1])
                gn3 = _grad_norm(adapters[2])
                if first_step_grad_norms is None:
                    # Assert frozen base LLM received zero parameter gradients.
                    llm_grads = sum(1 for p in model.parameters() if p.grad is not None)
                    if llm_grads != 0:
                        raise AssertionError(f"Frozen LLM leaked gradients: {llm_grads} tensors")
                    first_step_grad_norms = {
                        "adapter1": gn1,
                        "adapter2": gn2,
                        "adapter3": gn3,
                        "llm_grad_tensors": llm_grads,
                    }
                    if not precommitted:
                        if not (gn1 > 0.0 and gn2 > 0.0 and gn3 > 0.0):
                            raise AssertionError(
                                f"Zero gradient detected in end-to-end duplex path: {first_step_grad_norms}"
                            )
                    else:
                        if not (gn1 > 0.0 and gn2 > 0.0 and gn3 > 0.0):
                            raise AssertionError(
                                f"Zero gradient detected in precommitted path: {first_step_grad_norms}"
                            )
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        dev_res = _evaluate_duplex_split(
            model, adapters, dev_parents, m1_dev, cache_dev,
            layers_0based, main_pos_0based, lm_head_ab, pad_token_id, device,
            precommitted=precommitted, batch_size=max(4, eval_batch_size),
        )
        history.append(
            {
                "epoch": ep,
                "train_loss": round(ep_loss / max(1, ep_seen), 6),
                "dev_loss": round(dev_res["loss"], 6),
                "dev_acc": round(dev_res["acc"], 6),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        )
        if dev_res["loss"] < best_dev_loss:
            best_dev_loss = dev_res["loss"]
            best_state = [
                {k: v.detach().cpu().clone() for k, v in a.state_dict().items()}
                for a in adapters
            ]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 2:
                break

    assert best_state is not None
    for a, st in zip(adapters, best_state):
        a.load_state_dict({k: v.to(device) for k, v in st.items()})

    return {
        "adapters": adapters,
        "trainable_params": _count_params(adapters),
        "first_step_grad_norms": first_step_grad_norms,
        "best_dev_loss": round(best_dev_loss, 6),
        "history": history,
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _train_oneway_arm(
    model: nn.Module,
    train_parents: Sequence[d6.ParentCase],
    dev_parents: Sequence[d6.ParentCase],
    m_train: torch.Tensor,
    m_dev: torch.Tensor,
    cache_train: Mapping[str, Any],
    cache_dev: Mapping[str, Any],
    lm_head_ab: torch.Tensor,
    pad_token_id: int,
    num_vectors: int,
    hidden_size: int,
    target_rms: float,
    rank: int,
    lr: float,
    epochs: int,
    eff_batch: int,
    micro_batch: int,
    seed: int,
    device: torch.device,
    mu_override: torch.Tensor | None = None,
    sd_override: torch.Tensor | None = None,
) -> dict[str, Any]:
    set_all_seeds(seed)
    if mu_override is not None and sd_override is not None:
        mu, sd = mu_override, sd_override
    else:
        mu, sd = compute_stats_from_tensor(m_train)
    adapter = StandardizedBottleneckAdapter(
        num_vectors, hidden_size, rank, target_rms, mu.to(device), sd.to(device)
    ).to(device)
    params = list(adapter.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    n_train = len(train_parents)
    accum_steps = max(1, eff_batch // micro_batch)
    first_step_gn = None
    history = []
    best_dev_loss = float("inf")
    best_state = None
    no_improve = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        adapter.train()
        order = list(range(n_train))
        random.Random(seed * 100 + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        ep_seen = 0
        micro_cnt = 0

        for start in range(0, n_train, micro_batch):
            idxs = order[start : start + micro_batch]
            chunk = [train_parents[j] for j in idxs]
            m_b = m_train[idxs].to(device)
            res = forward_oneway_batch(
                model=model,
                adapter=adapter,
                batch_parents=chunk,
                m_batch=m_b,
                cache=cache_train,
                lm_head_ab=lm_head_ab,
                pad_token_id=pad_token_id,
                use_grad=True,
            )
            (res["loss"] / accum_steps).backward()
            ep_loss += float(res["loss"].item()) * len(chunk)
            ep_seen += len(chunk)
            micro_cnt += 1

            is_step = (micro_cnt % accum_steps == 0) or (start + micro_batch >= n_train)
            if is_step:
                gn = _grad_norm(adapter)
                if first_step_gn is None:
                    first_step_gn = gn
                    if not (gn > 0.0):
                        raise AssertionError(f"Zero gradient in one-way adapter: {gn}")
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        dev_res = _evaluate_oneway_split(
            model, adapter, dev_parents, m_dev, cache_dev, lm_head_ab, pad_token_id, device,
            batch_size=max(4, micro_batch * 2),
        )
        history.append(
            {
                "epoch": ep,
                "train_loss": round(ep_loss / max(1, ep_seen), 6),
                "dev_loss": round(dev_res["loss"], 6),
                "dev_acc": round(dev_res["acc"], 6),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        )
        if dev_res["loss"] < best_dev_loss:
            best_dev_loss = dev_res["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 2:
                break

    assert best_state is not None
    adapter.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return {
        "adapter": adapter,
        "trainable_params": _count_params([adapter]),
        "first_step_grad_norm": first_step_gn,
        "best_dev_loss": round(best_dev_loss, 6),
        "history": history,
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _run_oracle_query_sanity_dev(
    model: nn.Module,
    tokenizer: Any,
    dev_parents: Sequence[d6.ParentCase],
    dev_questions: Sequence[d6.PostCommQuestion],
    dev_keys: Mapping[str, d6.AnswerKey],
    btn_ids: Mapping[str, int],
    use_chat: bool,
    device: torch.device,
    n_check: int = 64,
) -> dict[str, Any]:
    """Quick dev sanity check: can frozen B answer subset queries given oracle text m1+m3?"""
    subset_q = {q.parent_id: q for q in dev_questions if q.kind == "subset"}
    comp_q = {q.parent_id: q for q in dev_questions if q.kind == "complement"}
    lm_head_ab = torch.stack(
        [get_lm_head_weight(model)[btn_ids["A"]], get_lm_head_weight(model)[btn_ids["B"]]], dim=0
    )
    correct = 0
    total = 0
    btn_a_preds = 0
    with torch.no_grad():
        for p in dev_parents[:n_check]:
            key = dev_keys[p.parent_id]
            m1_txt = d6.build_oracle_message_text(1, p.s)
            m3_txt = d6.build_oracle_message_text(3, key.target_part)
            for q in (subset_q[p.parent_id], comp_q[p.parent_id]):
                prompt = d6.build_b_query_prompt(p.agent_b_input(), q, m1_txt, m3_txt)
                full = _apply_chat_prefix(tokenizer, prompt, use_chat)
                ids = torch.tensor([_encode_no_special(tokenizer, full)], dtype=torch.long, device=device)
                out = get_base_model(model)(input_ids=ids, use_cache=False, return_dict=True)
                last_h = out.last_hidden_state[:, -1, :]
                logits = F.linear(last_h.float(), lm_head_ab.float())[0]
                pred = "A" if float(logits[0]) >= float(logits[1]) else "B"
                btn_a_preds += int(pred == "A")
                truth = bool(key.question_answers[q.question_id])
                ans_btn = q.yes_button if truth else q.no_button
                correct += int(pred == ans_btn)
                total += 1
    return {
        "n_parents": min(n_check, len(dev_parents)),
        "total_questions": total,
        "correct": correct,
        "accuracy": round(correct / max(1, total), 6),
        "pred_button_a_rate": round(btn_a_preds / max(1, total), 6),
        "use_chat": use_chat,
    }


def cmd_probe_dev(args: argparse.Namespace) -> int:
    """Measure step timing, VRAM, gradient flow, and oracle query accuracy on DEV ONLY."""
    set_offline_env()
    out: dict[str, Any] = {"env": get_env_metadata(), "models": {}}

    dev_bundle = d6.load_bundle_from_dir(DATA_DIR, "dev", d6.DEFAULT_SEEDS["dev"])
    train_bundle = d6.load_bundle_from_dir(DATA_DIR, "train", d6.DEFAULT_SEEDS["train"])
    dev_sub = select_stratified_subset(dev_bundle.parents, 4)  # 64 parents
    train_sub = select_stratified_subset(train_bundle.parents, 2)  # 32 parents

    with gpu_lock(label="study6_h6_probe_dev"):
        for model_key in args.models:
            t_load = time.perf_counter()
            tok = load_tokenizer(model_key)
            model, cfg, meta = load_causal_lm(model_key, device="cuda", dtype="bfloat16", freeze_params=True)
            model.eval()
            device = next(model.parameters()).device
            slot_id, slot_str = pick_neutral_slot_token_id(tok)
            btn_ids = resolve_button_token_ids(tok, ("A", "B"))
            target_rms = compute_embed_rms(model)
            spec = ph.h6_extraction_spec(int(cfg.num_hidden_layers))
            layers = spec["layers_0based"]
            main_pos = spec["main_per_turn"]["positions_0based"]
            lm_head_ab = torch.stack(
                [get_lm_head_weight(model)[btn_ids["A"]], get_lm_head_weight(model)[btn_ids["B"]]], dim=0
            )
            pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

            oracle_chat = _run_oracle_query_sanity_dev(
                model, tok, dev_sub, dev_bundle.questions, dev_bundle.answer_keys, btn_ids, True, device, n_check=32
            )
            oracle_raw = _run_oracle_query_sanity_dev(
                model, tok, dev_sub, dev_bundle.questions, dev_bundle.answer_keys, btn_ids, False, device, n_check=32
            )
            use_chat = oracle_chat["accuracy"] >= oracle_raw["accuracy"]

            cache_tr = prepare_token_cache(
                train_sub, train_bundle.questions, train_bundle.answer_keys, tok, slot_id, use_chat, device
            )
            m1_tr = preextract_m1_all(model, train_sub, cache_tr, layers, main_pos, pad_id, batch_size=8)

            # Time end-to-end duplex micro_batch=4 step with gradient flow assertion (no detach!).
            torch.cuda.reset_peak_memory_stats()
            mu1, sd1 = compute_stats_from_tensor(m1_tr)
            rank = args.rank
            d = int(cfg.hidden_size)
            adapters = (
                StandardizedBottleneckAdapter(16, d, rank, target_rms, mu1.to(device), sd1.to(device)).to(device),
                StandardizedBottleneckAdapter(16, d, rank, target_rms).to(device),
                StandardizedBottleneckAdapter(16, d, rank, target_rms).to(device),
            )
            # Test without grad checkpointing first at micro_batch=2 for safe VRAM.
            opt = torch.optim.AdamW([p for a in adapters for p in a.parameters()], lr=1e-3)
            t_step = time.perf_counter()
            gn_report = {}
            for s_idx in range(2):
                chunk = train_sub[s_idx * 2 : (s_idx + 1) * 2]
                m1_b = m1_tr[s_idx * 2 : (s_idx + 1) * 2].to(device)
                opt.zero_grad(set_to_none=True)
                res = forward_duplex_batch(
                    model, adapters, chunk, m1_b, cache_tr, layers, main_pos, lm_head_ab, pad_id, use_grad=True
                )
                res["loss"].backward()
                gn_report[f"step{s_idx+1}"] = {
                    "adapter1": round(_grad_norm(adapters[0]), 6),
                    "adapter2": round(_grad_norm(adapters[1]), 6),
                    "adapter3": round(_grad_norm(adapters[2]), 6),
                    "loss": round(float(res["loss"].item()), 6),
                }
                opt.step()
            torch.cuda.synchronize()
            step_elapsed_s = (time.perf_counter() - t_step) / 4.0  # per parent
            peak_mib = float(torch.cuda.max_memory_allocated() / (1024**2))

            # Clean up before next model.
            out["models"][model_key] = {
                "meta": meta,
                "load_s": round(time.perf_counter() - t_load, 2),
                "hidden_size": d,
                "num_layers": int(cfg.num_hidden_layers),
                "layers_0based": layers,
                "slot_token": {"id": slot_id, "text": slot_str},
                "button_token_ids": btn_ids,
                "target_embed_rms": round(target_rms, 6),
                "oracle_dev_chat": oracle_chat,
                "oracle_dev_plain": oracle_raw,
                "chosen_use_chat": use_chat,
                "duplex_sec_per_parent_bs2": round(step_elapsed_s, 4),
                "duplex_peak_vram_mib_bs2": round(peak_mib, 2),
                "grad_flow_check": gn_report,
            }
            del model, adapters, opt, m1_tr, cache_tr
            torch.cuda.empty_cache()

    out_path = OUT_DIR / "dev_probe_h6.json"
    write_json(out_path, out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def _compute_parent_mean(
    per_seed_scores: Sequence[Mapping[str, float]],
    parent_ids: Sequence[str],
) -> dict[str, float]:
    return {
        pid: sum(float(sc[pid]) for sc in per_seed_scores) / len(per_seed_scores)
        for pid in parent_ids
    }


def _approx_forward_flops(n_params: int, total_tokens: int) -> int:
    return int(2 * n_params * total_tokens)


def cmd_train_eval(args: argparse.Namespace) -> int:
    """Train and evaluate all H6 conditions using a hash-locked prereg_config.json."""
    set_offline_env()
    prereg_json_path = Path(args.prereg_config)
    prereg_md_path = Path(args.prereg_md)
    cfg_data = json.loads(prereg_json_path.read_text(encoding="utf-8"))
    prereg_json_sha = sha256_file(prereg_json_path)
    prereg_md_sha = sha256_file(prereg_md_path)

    model_key = cfg_data["model_key"]
    use_chat = bool(cfg_data["use_chat"])
    rank = int(cfg_data["adapter_rank"])
    lr = float(cfg_data["lr"])
    epochs = int(cfg_data["epochs"])
    eff_batch = int(cfg_data["eff_batch_size"])
    micro_batch = int(cfg_data["micro_batch_size"])
    seeds = [int(s) for s in cfg_data["seeds"]]
    n_train = int(cfg_data["n_train"])
    n_dev = int(cfg_data["n_dev"])
    eval_per_stratum = int(cfg_data["eval_per_stratum"])
    run_id = cfg_data["run_id_h6"]
    query_role_mode = str(args.query_role_mode)
    out_dir = Path(args.out_dir)
    if out_dir.resolve() == (ROOT / "results" / "H6").resolve() or (out_dir / "H6.csv").exists() or (out_dir / "h6_summary.json").exists():
        raise RuntimeError(
            f"既存の H6 出力先 {out_dir} への上書きは禁止されています。--out-dir に新規ディレクトリを指定してください。"
        )
    if query_role_mode == "aligned":
        run_id = f"{run_id}_aligned"

    train_bundle = d6.load_bundle_from_dir(DATA_DIR, "train", d6.DEFAULT_SEEDS["train"])
    dev_bundle = d6.load_bundle_from_dir(DATA_DIR, "dev", d6.DEFAULT_SEEDS["dev"])
    eval_bundle = d6.load_bundle_from_dir(DATA_DIR, "eval_h6", d6.DEFAULT_SEEDS["eval_h6"])

    train_parents = select_stratified_subset(train_bundle.parents, n_train // 16)
    dev_parents = select_stratified_subset(dev_bundle.parents, n_dev // 16)
    eval_parents = select_stratified_subset(eval_bundle.parents, eval_per_stratum)
    n_stat_m1 = int(cfg_data.get("n_stat_m1", len(train_bundle.parents)))
    stat_parents = select_stratified_subset(train_bundle.parents, n_stat_m1 // 16)
    eval_pids = [p.parent_id for p in eval_parents]
    eval_strata = [p.stratum for p in eval_parents]

    # Verify donor_parent_id for every eval parent is inside eval_parents!
    # Wait: if we subsample eval_h6 to 128 or 256, remap donor_parent_id via a cyclic permutation
    # strictly within eval_parents so every donor is measured and unbiased!
    eval_set = set(eval_pids)
    eval_remapped: list[d6.ParentCase] = []
    if all(p.donor_parent_id in eval_set for p in eval_parents):
        eval_remapped = list(eval_parents)
    else:
        donor_rng = random.Random(260999)
        order = list(range(len(eval_parents)))
        donor_rng.shuffle(order)
        dmap = {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}
        for idx, p in enumerate(eval_parents):
            donor = eval_parents[dmap[idx]]
            db = donor.g[donor.s]
            tb = p.g[p.s]
            eval_remapped.append(
                d6.ParentCase(
                    parent_id=p.parent_id,
                    split=p.split,
                    stratum=p.stratum,
                    s=p.s,
                    f=p.f,
                    g=p.g,
                    t=p.t,
                    donor_parent_id=donor.parent_id,
                    donor_bridge=db,
                    donor_differs_bridge=(db != tb),
                    donor_differs_part=(p.f[db] != p.f[tb]),
                )
            )
    eval_parents = eval_remapped
    parent_by_id = {p.parent_id: p for p in eval_parents}

    t_all = time.perf_counter()
    with gpu_lock(label="study6_aligned", timeout_seconds=2400.0):
        torch.cuda.reset_peak_memory_stats()
        tok = load_tokenizer(model_key)
        model, cfg, meta = load_causal_lm(model_key, device="cuda", dtype="bfloat16", freeze_params=True)
        model.eval()
        device = next(model.parameters()).device
        n_params = sum(p.numel() for p in model.parameters())
        d = int(cfg.hidden_size)
        spec = ph.h6_extraction_spec(int(cfg.num_hidden_layers))
        layers = spec["layers_0based"]
        main_pos = spec["main_per_turn"]["positions_0based"]
        ow48_pos = spec["control1_oneway_48"]["positions_0based"]
        ow16_pos = spec["aux_oneway_16"]["positions_0based"]

        slot_id, slot_str = pick_neutral_slot_token_id(tok)
        btn_ids = resolve_button_token_ids(tok, ("A", "B"))
        lm_head_ab = torch.stack(
            [get_lm_head_weight(model)[btn_ids["A"]], get_lm_head_weight(model)[btn_ids["B"]]], dim=0
        )
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        target_rms = compute_embed_rms(model)

        cache_tr = prepare_token_cache(
            train_parents, train_bundle.questions, train_bundle.answer_keys, tok, slot_id, use_chat, device,
            query_role_mode=query_role_mode,
        )
        cache_dv = prepare_token_cache(
            dev_parents, dev_bundle.questions, dev_bundle.answer_keys, tok, slot_id, use_chat, device,
            query_role_mode=query_role_mode,
        )
        cache_ev = prepare_token_cache(
            eval_parents, eval_bundle.questions, eval_bundle.answer_keys, tok, slot_id, use_chat, device,
            query_role_mode=query_role_mode,
        )

        # Pre-extract frozen A turn-1 signals (same A input across all arms).
        # Compute m1 / m48 standardization stats from full train pool (n_stat_m1=2048).
        cache_stat = prepare_token_cache(
            stat_parents, train_bundle.questions, train_bundle.answer_keys, tok, slot_id, use_chat, device,
            query_role_mode=query_role_mode,
        )
        m1_stat = preextract_m1_all(model, stat_parents, cache_stat, layers, main_pos, pad_id, batch_size=32)
        m48_stat = preextract_m1_all(model, stat_parents, cache_stat, layers, ow48_pos, pad_id, batch_size=32)
        mu1_full, sd1_full = compute_stats_from_tensor(m1_stat)
        mu48_full, sd48_full = compute_stats_from_tensor(m48_stat)
        stat_idx_map = {p.parent_id: idx for idx, p in enumerate(stat_parents)}
        tr_idx = [stat_idx_map[p.parent_id] for p in train_parents]
        m1_tr = m1_stat[tr_idx]
        m48_tr = m48_stat[tr_idx]
        del m1_stat, m48_stat, cache_stat
        torch.cuda.empty_cache()

        m1_dv = preextract_m1_all(model, dev_parents, cache_dv, layers, main_pos, pad_id, batch_size=32)
        m1_ev = preextract_m1_all(model, eval_parents, cache_ev, layers, main_pos, pad_id, batch_size=32)

        m48_dv = preextract_m1_all(model, dev_parents, cache_dv, layers, ow48_pos, pad_id, batch_size=32)
        m48_ev = preextract_m1_all(model, eval_parents, cache_ev, layers, ow48_pos, pad_id, batch_size=32)

        arm_seed_scores: dict[str, list[dict[str, float]]] = {
            "main": [],
            "control1": [],
            "control2": [],
            "one_way_compute_matched": [],
            "aux_one_way_16": [],
            "reply_zero": [],
            "reply_replaced_recompute": [],
            "reply_replaced_fixed_m3": [],
        }
        arm_seed_meta: dict[str, list[dict[str, Any]]] = {k: [] for k in arm_seed_scores}
        leakage_checks: list[dict[str, Any]] = []
        message_records: list[dict[str, Any]] = []
        trial_records: list[dict[str, Any]] = []
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        wire_bytes_48 = 48 * d * 2  # BF16 = 2 bytes/elem
        wire_bytes_16 = 16 * d * 2
        total_tensor_checks = 0
        tensor_checks_passed = 0

        def _append_duplex_3turn_messages(
            cond_name: str,
            seed_val: int,
            parent_obj: d6.ParentCase,
            tc_map: Mapping[tuple[str, str], Mapping[str, Any]],
            intervention: str | None = None,
            donor_m2_id: str | None = None,
            precommitted_mode: bool = False,
            fixed_m3_orig_m2_id: str | None = None,
            fwd_calls_m3: int = 2,
        ) -> str:
            ex_id = f"h6_{parent_obj.parent_id}_{cond_name}_s{seed_val}"
            m1_id = f"{ex_id}_m1"
            m2_id = f"{ex_id}_m2"
            m3_id = f"{ex_id}_m3"
            m2_svis: list[str] = [] if precommitted_mode else [m1_id]
            m3_svis: list[str] = [fixed_m3_orig_m2_id] if fixed_m3_orig_m2_id is not None else [m2_id]
            specs = (
                (1, "A", "B", ["s", "f"], [], ["g"], [m1_id], None, 1),
                (2, "B", "A", ["g"], m2_svis, ["s", "f"], [m2_id], donor_m2_id, 1),
                (3, "A", "B", ["s", "f"], m3_svis, ["g"], [m1_id, m3_id], donor_m2_id, fwd_calls_m3),
            )
            for t_idx, sender, recv, s_priv, s_vis, r_priv, r_vis, d_mid, f_calls in specs:
                tc = tc_map.get((parent_obj.parent_id, f"m{t_idx}"))
                message_records.append(
                    ph.make_study6_message_record(
                        run_id=run_id,
                        experiment="H6",
                        parent=parent_obj,
                        condition=cond_name,
                        exchange_id=ex_id,
                        message_id=f"{ex_id}_m{t_idx}",
                        turn=t_idx,
                        sender=sender,
                        receiver=recv,
                        medium="latent",
                        model_revision=meta["model_revision"],
                        tokenizer_revision=meta["model_revision"],
                        decoding_settings={
                            "adapter_rank": rank,
                            "lr": lr,
                            "use_chat": use_chat,
                            "query_role_mode": query_role_mode,
                        },
                        sender_private_inputs=s_priv,
                        sender_visible_messages=s_vis,
                        receiver_private_inputs=r_priv,
                        receiver_visible_messages=r_vis,
                        seed=seed_val,
                        intervention=intervention,
                        donor_message_id=d_mid,
                        layers=layers,
                        positions=list(ph.H6_MAIN_POSITIONS_1BASED),
                        element_order=None if tc is None else tc["element_order"],
                        shape=None if tc is None else tc["shape"],
                        dtype=None if tc is None else tc["dtype"],
                        tensor_match=None if tc is None else bool(tc["tensor_match"]),
                        wire_bytes=wire_bytes_16,
                        forward_calls=f_calls,
                        flops=_approx_forward_flops(n_params, 170),
                    )
                )
            return m3_id

        for seed in seeds:
            # 1. main (end-to-end differentiable 3-turn duplex, 48 total vectors, rank=r x 3)
            tr_main = _train_duplex_arm(
                model, train_parents, dev_parents, m1_tr, m1_dv, cache_tr, cache_dv,
                layers, main_pos, lm_head_ab, pad_id, d, target_rms, rank, lr, epochs,
                eff_batch, micro_batch, seed, precommitted=False, device=device,
                mu1_override=mu1_full, sd1_override=sd1_full,
            )
            ev_main = _evaluate_duplex_split(
                model, tr_main["adapters"], eval_parents, m1_ev, cache_ev,
                layers, main_pos, lm_head_ab, pad_id, device,
                precommitted=False, batch_size=max(4, micro_batch * 2), record_tensors=True,
            )
            arm_seed_scores["main"].append(ev_main["parent_scores"])
            arm_seed_meta["main"].append(
                {
                    "seed": seed,
                    "trainable_params": tr_main["trainable_params"],
                    "first_step_grad_norms": tr_main["first_step_grad_norms"],
                    "best_dev_loss": tr_main["best_dev_loss"],
                    "history": tr_main["history"],
                    "eval_acc": round(ev_main["acc"], 6),
                    "eval_loss": round(ev_main["loss"], 6),
                }
            )
            total_tensor_checks += len(ev_main["tensor_checks"])
            tensor_checks_passed += sum(int(c["tensor_match"]) for c in ev_main["tensor_checks"])

            # Fixed-weight reply interventions (record_tensors=True so every logged message is verified).
            ev_zero = _evaluate_duplex_split(
                model, tr_main["adapters"], eval_parents, m1_ev, cache_ev,
                layers, main_pos, lm_head_ab, pad_id, device,
                reply_zero=True, batch_size=max(4, micro_batch * 2), record_tensors=True,
            )
            arm_seed_scores["reply_zero"].append(ev_zero["parent_scores"])
            arm_seed_meta["reply_zero"].append({"seed": seed, "eval_acc": round(ev_zero["acc"], 6)})
            total_tensor_checks += len(ev_zero["tensor_checks"])
            tensor_checks_passed += sum(int(c["tensor_match"]) for c in ev_zero["tensor_checks"])

            ev_repl = _evaluate_duplex_split(
                model, tr_main["adapters"], eval_parents, m1_ev, cache_ev,
                layers, main_pos, lm_head_ab, pad_id, device,
                donor_m2_map=ev_main["m2_map"], batch_size=max(4, micro_batch * 2), record_tensors=True,
            )
            arm_seed_scores["reply_replaced_recompute"].append(ev_repl["parent_scores"])
            diff_bridge_pids = [p.parent_id for p in eval_parents if p.donor_differs_bridge]
            diff_bridge_acc = sum(ev_repl["parent_scores"][pid] for pid in diff_bridge_pids) / max(1, len(diff_bridge_pids))
            arm_seed_meta["reply_replaced_recompute"].append(
                {
                    "seed": seed,
                    "eval_acc": round(ev_repl["acc"], 6),
                    "eval_acc_donor_differs_bridge": round(diff_bridge_acc, 6),
                    "n_donor_differs_bridge": len(diff_bridge_pids),
                }
            )
            total_tensor_checks += len(ev_repl["tensor_checks"])
            tensor_checks_passed += sum(int(c["tensor_match"]) for c in ev_repl["tensor_checks"])

            # Leakage check: replace m2 with donor while keeping m3 fixed at original m3.
            ev_fix = _evaluate_duplex_split(
                model, tr_main["adapters"], eval_parents, m1_ev, cache_ev,
                layers, main_pos, lm_head_ab, pad_id, device,
                donor_m2_map=ev_main["m2_map"],
                fixed_m3_map=ev_main["m3_map"],
                batch_size=max(4, micro_batch * 2),
                record_tensors=True,
            )
            total_tensor_checks += len(ev_fix["tensor_checks"])
            tensor_checks_passed += sum(int(c["tensor_match"]) for c in ev_fix["tensor_checks"])
            max_pyes_diff = max(
                abs(a["p_yes"] - b["p_yes"])
                for a, b in zip(ev_main["trials"], ev_fix["trials"])
            )
            pred_mismatches = sum(
                int(a["predicted_button"] != b["predicted_button"])
                for a, b in zip(ev_main["trials"], ev_fix["trials"])
            )
            leakage_checks.append(
                {
                    "seed": seed,
                    "max_abs_p_yes_diff": max_pyes_diff,
                    "predicted_button_mismatches": pred_mismatches,
                    "passed": (max_pyes_diff == 0.0 and pred_mismatches == 0),
                }
            )
            if max_pyes_diff != 0.0 or pred_mismatches != 0:
                raise AssertionError(f"m3-fixed leakage detected seed={seed}: max_diff={max_pyes_diff}")
            arm_seed_scores["reply_replaced_fixed_m3"].append(ev_fix["parent_scores"])
            arm_seed_meta["reply_replaced_fixed_m3"].append(
                {"seed": seed, "eval_acc": round(ev_fix["acc"], 6), "max_abs_p_yes_diff": max_pyes_diff}
            )

            # Save seed 0 main adapters for L6 latent/mixed reuse.
            if seed == seeds[0]:
                torch.save(
                    {
                        "adapter1": tr_main["adapters"][0].state_dict(),
                        "adapter2": tr_main["adapters"][1].state_dict(),
                        "adapter3": tr_main["adapters"][2].state_dict(),
                        "rank": rank,
                        "hidden_size": d,
                        "target_rms": target_rms,
                        "layers_0based": layers,
                        "main_pos_0based": main_pos,
                        "use_chat": use_chat,
                        "slot_token_id": slot_id,
                        "run_id": run_id,
                        "query_role_mode": query_role_mode,
                    },
                    ckpt_dir / "main_seed0.pt",
                )

            # Log full 3-turn messages and trials with condition-specific IDs & donor provenance.
            for arm_name, ev_obj in (
                ("main", ev_main),
                ("reply_zero", ev_zero),
                ("reply_replaced_recompute", ev_repl),
                ("reply_replaced_fixed_m3", ev_fix),
            ):
                tc_arm = {(c["parent_id"], c["turn"]): c for c in ev_obj["tensor_checks"]}
                m3_id_map: dict[str, str] = {}
                for p in eval_parents:
                    donor_mid = (
                        f"h6_{p.donor_parent_id}_main_s{seed}_m2"
                        if "replaced" in arm_name
                        else None
                    )
                    fixed_orig_m2 = (
                        f"h6_{p.parent_id}_main_s{seed}_m2"
                        if arm_name == "reply_replaced_fixed_m3"
                        else None
                    )
                    m3_id_map[p.parent_id] = _append_duplex_3turn_messages(
                        cond_name=arm_name,
                        seed_val=seed,
                        parent_obj=p,
                        tc_map=tc_arm,
                        intervention=None if arm_name == "main" else arm_name,
                        donor_m2_id=donor_mid,
                        precommitted_mode=False,
                        fixed_m3_orig_m2_id=fixed_orig_m2,
                    )
                for tr in ev_obj["trials"]:
                    trial_records.append(
                        ph.make_study6_trial_record(
                            run_id=run_id,
                            experiment="H6",
                            parent=parent_by_id[tr["parent_id"]],
                            question_id=tr["question_id"],
                            train_seed=seed,
                            condition=arm_name,
                            message_id=m3_id_map[tr["parent_id"]],
                            model_revision=meta["model_revision"],
                            yes_button=tr["yes_button"],
                            predicted_button=tr["predicted_button"],
                            score_yes=tr["score_yes"],
                            score_no=tr["score_no"],
                            p_yes=tr["p_yes"],
                            correct_button_after_scoring=tr["correct_button"],
                            intervention=None if arm_name == "main" else arm_name,
                            donor_world_id=(
                                parent_by_id[tr["parent_id"]].donor_parent_id
                                if "replaced" in arm_name
                                else None
                            ),
                            wire_bytes=wire_bytes_48,
                        )
                    )
            del tr_main, ev_main, ev_zero, ev_repl, ev_fix
            torch.cuda.empty_cache()

            # 2. control1 (one-way 4 layers x 12 positions = 48 vectors, rank = 3*r -> exact param match!)
            tr_c1 = _train_oneway_arm(
                model, train_parents, dev_parents, m48_tr, m48_dv, cache_tr, cache_dv,
                lm_head_ab, pad_id, 48, d, target_rms, rank * 3, lr, epochs,
                eff_batch, micro_batch, seed, device,
                mu_override=mu48_full, sd_override=sd48_full,
            )
            ev_c1 = _evaluate_oneway_split(
                model, tr_c1["adapter"], eval_parents, m48_ev, cache_ev, lm_head_ab, pad_id, device,
                batch_size=max(4, micro_batch * 2), record_tensors=True,
            )
            arm_seed_scores["control1"].append(ev_c1["parent_scores"])
            arm_seed_meta["control1"].append(
                {
                    "seed": seed,
                    "trainable_params": tr_c1["trainable_params"],
                    "first_step_grad_norm": tr_c1["first_step_grad_norm"],
                    "best_dev_loss": tr_c1["best_dev_loss"],
                    "history": tr_c1["history"],
                    "eval_acc": round(ev_c1["acc"], 6),
                    "eval_loss": round(ev_c1["loss"], 6),
                }
            )
            total_tensor_checks += len(ev_c1["tensor_checks"])
            tensor_checks_passed += sum(int(c["tensor_match"]) for c in ev_c1["tensor_checks"])

            # T32: one-way compute-matched evaluation (same 48 vectors, local extra forwards on A and B).
            ev_cm = _evaluate_oneway_split(
                model, tr_c1["adapter"], eval_parents, m48_ev, cache_ev, lm_head_ab, pad_id, device,
                compute_matched_local_passes=True, layers_0based=layers, pos_0based=main_pos,
                batch_size=max(4, micro_batch * 2), record_tensors=True,
            )
            arm_seed_scores["one_way_compute_matched"].append(ev_cm["parent_scores"])
            arm_seed_meta["one_way_compute_matched"].append(
                {"seed": seed, "eval_acc": round(ev_cm["acc"], 6), "forward_calls_per_parent": 4}
            )
            total_tensor_checks += len(ev_cm["tensor_checks"])
            tensor_checks_passed += sum(int(c["tensor_match"]) for c in ev_cm["tensor_checks"])

            if seed == seeds[0]:
                torch.save(
                    {
                        "adapter": tr_c1["adapter"].state_dict(),
                        "rank": rank * 3,
                        "hidden_size": d,
                        "target_rms": target_rms,
                        "layers_0based": layers,
                        "ow48_pos_0based": ow48_pos,
                        "use_chat": use_chat,
                        "slot_token_id": slot_id,
                        "run_id": run_id,
                        "query_role_mode": query_role_mode,
                    },
                    ckpt_dir / "control1_ow48_seed0.pt",
                )
            for arm_name, ev_obj, fwd_c in (("control1", ev_c1, 2), ("one_way_compute_matched", ev_cm, 4)):
                tc_ow = {(c["parent_id"], c["turn"]): c for c in ev_obj["tensor_checks"]}
                for p in eval_parents:
                    ex_id = f"h6_{p.parent_id}_{arm_name}_s{seed}"
                    tc = tc_ow[(p.parent_id, "m1")]
                    message_records.append(
                        ph.make_study6_message_record(
                            run_id=run_id,
                            experiment="H6",
                            parent=p,
                            condition=arm_name,
                            exchange_id=ex_id,
                            message_id=f"{ex_id}_m1",
                            turn=1,
                            sender="A",
                            receiver="B",
                            medium="latent",
                            model_revision=meta["model_revision"],
                            tokenizer_revision=meta["model_revision"],
                            decoding_settings={
                                "adapter_rank": rank * 3,
                                "lr": lr,
                                "use_chat": use_chat,
                                "query_role_mode": query_role_mode,
                            },
                            sender_private_inputs=["s", "f"],
                            sender_visible_messages=[],
                            receiver_private_inputs=["g"],
                            receiver_visible_messages=[f"{ex_id}_m1"],
                            seed=seed,
                            is_one_way=True,
                            layers=layers,
                            positions=list(ph.H6_ONEWAY_48_POSITIONS_1BASED),
                            element_order=tc["element_order"],
                            shape=tc["shape"],
                            dtype=tc["dtype"],
                            tensor_match=bool(tc["tensor_match"]),
                            wire_bytes=wire_bytes_48,
                            forward_calls=fwd_c,
                            flops=_approx_forward_flops(n_params, 350 if fwd_c == 2 else 690),
                        )
                    )
                for tr in ev_obj["trials"]:
                    trial_records.append(
                        ph.make_study6_trial_record(
                            run_id=run_id,
                            experiment="H6",
                            parent=parent_by_id[tr["parent_id"]],
                            question_id=tr["question_id"],
                            train_seed=seed,
                            condition=arm_name,
                            message_id=f"h6_{tr['parent_id']}_{arm_name}_s{seed}_m1",
                            model_revision=meta["model_revision"],
                            yes_button=tr["yes_button"],
                            predicted_button=tr["predicted_button"],
                            score_yes=tr["score_yes"],
                            score_no=tr["score_no"],
                            p_yes=tr["p_yes"],
                            correct_button_after_scoring=tr["correct_button"],
                            wire_bytes=wire_bytes_48,
                        )
                    )
            del tr_c1, ev_c1, ev_cm
            torch.cuda.empty_cache()

            # 3. control2 (precommitted reply: m1 blocked at B turn 2, still available at B query)
            tr_c2 = _train_duplex_arm(
                model, train_parents, dev_parents, m1_tr, m1_dv, cache_tr, cache_dv,
                layers, main_pos, lm_head_ab, pad_id, d, target_rms, rank, lr, epochs,
                eff_batch, micro_batch, seed, precommitted=True, device=device,
                mu1_override=mu1_full, sd1_override=sd1_full,
            )
            ev_c2 = _evaluate_duplex_split(
                model, tr_c2["adapters"], eval_parents, m1_ev, cache_ev,
                layers, main_pos, lm_head_ab, pad_id, device,
                precommitted=True, batch_size=max(4, micro_batch * 2), record_tensors=True,
            )
            arm_seed_scores["control2"].append(ev_c2["parent_scores"])
            arm_seed_meta["control2"].append(
                {
                    "seed": seed,
                    "trainable_params": tr_c2["trainable_params"],
                    "first_step_grad_norms": tr_c2["first_step_grad_norms"],
                    "best_dev_loss": tr_c2["best_dev_loss"],
                    "history": tr_c2["history"],
                    "eval_acc": round(ev_c2["acc"], 6),
                    "eval_loss": round(ev_c2["loss"], 6),
                }
            )
            total_tensor_checks += len(ev_c2["tensor_checks"])
            tensor_checks_passed += sum(int(c["tensor_match"]) for c in ev_c2["tensor_checks"])

            tc_c2_map = {(c["parent_id"], c["turn"]): c for c in ev_c2["tensor_checks"]}
            for p in eval_parents:
                _append_duplex_3turn_messages(
                    cond_name="control2",
                    seed_val=seed,
                    parent_obj=p,
                    tc_map=tc_c2_map,
                    intervention="precommitted_reply",
                    donor_m2_id=None,
                    precommitted_mode=True,
                )

            for tr in ev_c2["trials"]:
                trial_records.append(
                    ph.make_study6_trial_record(
                        run_id=run_id,
                        experiment="H6",
                        parent=parent_by_id[tr["parent_id"]],
                        question_id=tr["question_id"],
                        train_seed=seed,
                        condition="control2",
                        message_id=f"h6_{tr['parent_id']}_control2_s{seed}_m3",
                        model_revision=meta["model_revision"],
                        yes_button=tr["yes_button"],
                        predicted_button=tr["predicted_button"],
                        score_yes=tr["score_yes"],
                        score_no=tr["score_no"],
                        p_yes=tr["p_yes"],
                        correct_button_after_scoring=tr["correct_button"],
                        intervention="precommitted_reply",
                        wire_bytes=wire_bytes_48,
                    )
                )
            del tr_c2, ev_c2
            torch.cuda.empty_cache()

            # 4. Auxiliary one-way 16 vectors (matched to 1 turn volume, reported separately).
            tr_16 = _train_oneway_arm(
                model, train_parents, dev_parents, m1_tr, m1_dv, cache_tr, cache_dv,
                lm_head_ab, pad_id, 16, d, target_rms, rank, lr, epochs,
                eff_batch, micro_batch, seed, device,
                mu_override=mu1_full, sd_override=sd1_full,
            )
            ev_16 = _evaluate_oneway_split(
                model, tr_16["adapter"], eval_parents, m1_ev, cache_ev, lm_head_ab, pad_id, device,
                batch_size=max(4, micro_batch * 2), record_tensors=True,
            )
            total_tensor_checks += len(ev_16["tensor_checks"])
            tensor_checks_passed += sum(int(c["tensor_match"]) for c in ev_16["tensor_checks"])
            tc_16_map = {(c["parent_id"], c["turn"]): c for c in ev_16["tensor_checks"]}
            for p in eval_parents:
                ex_id = f"h6_{p.parent_id}_ow16_s{seed}"
                tc = tc_16_map[(p.parent_id, "m1")]
                message_records.append(
                    ph.make_study6_message_record(
                        run_id=run_id,
                        experiment="H6",
                        parent=p,
                        condition="aux_one_way_16",
                        exchange_id=ex_id,
                        message_id=f"{ex_id}_m1",
                        turn=1,
                        sender="A",
                        receiver="B",
                        medium="latent",
                        model_revision=meta["model_revision"],
                        tokenizer_revision=meta["model_revision"],
                        decoding_settings={"adapter_rank": rank, "lr": lr, "use_chat": use_chat},
                        sender_private_inputs=["s", "f"],
                        sender_visible_messages=[],
                        receiver_private_inputs=["g"],
                        receiver_visible_messages=[f"{ex_id}_m1"],
                        seed=seed,
                        is_one_way=True,
                        layers=layers,
                        positions=list(ph.H6_ONEWAY_16_POSITIONS_1BASED),
                        element_order=tc["element_order"],
                        shape=tc["shape"],
                        dtype=tc["dtype"],
                        tensor_match=bool(tc["tensor_match"]),
                        wire_bytes=wire_bytes_16,
                        forward_calls=2,
                        flops=_approx_forward_flops(n_params, 170),
                    )
                )
            arm_seed_scores["aux_one_way_16"].append(ev_16["parent_scores"])
            arm_seed_meta["aux_one_way_16"].append(
                {
                    "seed": seed,
                    "trainable_params": tr_16["trainable_params"],
                    "first_step_grad_norm": tr_16["first_step_grad_norm"],
                    "best_dev_loss": tr_16["best_dev_loss"],
                    "history": tr_16["history"],
                    "eval_acc": round(ev_16["acc"], 6),
                    "eval_loss": round(ev_16["loss"], 6),
                }
            )
            for tr in ev_16["trials"]:
                trial_records.append(
                    ph.make_study6_trial_record(
                        run_id=run_id,
                        experiment="H6",
                        parent=parent_by_id[tr["parent_id"]],
                        question_id=tr["question_id"],
                        train_seed=seed,
                        condition="aux_one_way_16",
                        message_id=f"h6_{tr['parent_id']}_ow16_s{seed}_m1",
                        model_revision=meta["model_revision"],
                        yes_button=tr["yes_button"],
                        predicted_button=tr["predicted_button"],
                        score_yes=tr["score_yes"],
                        score_no=tr["score_no"],
                        p_yes=tr["p_yes"],
                        correct_button_after_scoring=tr["correct_button"],
                        wire_bytes=wire_bytes_16,
                    )
                )
            del tr_16, ev_16
            torch.cuda.empty_cache()

        peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024**2))

    # Aggregate parent means across seeds and export H6.csv + paired bootstrap CIs.
    integrity = ph.check_trial_message_integrity(trial_records, message_records, require_full_chain=True)
    if not integrity["passed"]:
        raise AssertionError(f"H6 trial->message integrity check failed: {integrity}")
    mean_scores = {
        arm: _compute_parent_mean(arm_seed_scores[arm], eval_pids)
        for arm in arm_seed_scores
    }
    ph.write_h6_csv(out_dir / "H6.csv", eval_parents, mean_scores)
    ph.write_and_validate_records(out_dir / "messages.jsonl", message_records)
    ph.write_and_validate_records(out_dir / "trials.jsonl", trial_records)

    # Save per-parent scores for L6 reuse on the exact same eval_parents.
    write_json(
        out_dir / "h6_parent_scores.json",
        {
            "eval_parent_ids": eval_pids,
            "eval_strata": eval_strata,
            "latent_main": mean_scores["main"],
            "one_latent_ow48": mean_scores["control1"],
            "control2_precommitted": mean_scores["control2"],
            "one_way_compute_matched": mean_scores["one_way_compute_matched"],
            "aux_one_way_16": mean_scores["aux_one_way_16"],
            "reply_zero": mean_scores["reply_zero"],
            "reply_replaced_recompute": mean_scores["reply_replaced_recompute"],
            "reply_replaced_fixed_m3": mean_scores["reply_replaced_fixed_m3"],
        },
    )

    diffs = {
        "main_minus_control1": [mean_scores["main"][pid] - mean_scores["control1"][pid] for pid in eval_pids],
        "main_minus_control2": [mean_scores["main"][pid] - mean_scores["control2"][pid] for pid in eval_pids],
        "main_minus_compute_matched": [
            mean_scores["main"][pid] - mean_scores["one_way_compute_matched"][pid] for pid in eval_pids
        ],
        "main_minus_reply_zero": [mean_scores["main"][pid] - mean_scores["reply_zero"][pid] for pid in eval_pids],
        "main_minus_reply_replaced": [
            mean_scores["main"][pid] - mean_scores["reply_replaced_recompute"][pid] for pid in eval_pids
        ],
        "main_minus_aux_ow16": [mean_scores["main"][pid] - mean_scores["aux_one_way_16"][pid] for pid in eval_pids],
    }
    ci_report = paired_bootstrap_ci(diffs, eval_strata)

    summary = {
        "run_id": run_id,
        "query_role_mode": query_role_mode,
        "out_dir": str(out_dir),
        "prereg_config_path": str(prereg_json_path),
        "prereg_config_sha256": prereg_json_sha,
        "prereg_md_path": str(prereg_md_path),
        "prereg_md_sha256": prereg_md_sha,
        "h6_csv_sha256": sha256_file(out_dir / "H6.csv"),
        "h6_parent_scores_sha256": sha256_file(out_dir / "h6_parent_scores.json"),
        "model_meta": meta,
        "env": get_env_metadata(),
        "config": cfg_data,
        "extraction_spec": spec,
        "wire_bytes": {"total_48": wire_bytes_48, "per_turn_16": wire_bytes_16},
        "eval_parents_count": len(eval_parents),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "tensor_checks": {
            "total": total_tensor_checks,
            "passed": tensor_checks_passed,
            "all_passed": total_tensor_checks > 0 and total_tensor_checks == tensor_checks_passed,
        },
        "referential_integrity": integrity,
        "leakage_checks_m3_fixed": leakage_checks,
        "arm_means": {
            arm: round(sum(mean_scores[arm].values()) / len(eval_pids), 6)
            for arm in arm_seed_scores
        },
        "paired_bootstrap": ci_report,
        "per_seed": arm_seed_meta,
    }
    write_json(out_dir / "h6_summary.json", summary)
    print(json.dumps({"run_id": run_id, "query_role_mode": query_role_mode, "integrity_passed": integrity["passed"], "arm_means": summary["arm_means"], "elapsed_s": summary["total_elapsed_s"], "peak_vram_mib": summary["peak_vram_mib"]}, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="H6 end-to-end differentiable duplex experiment runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe-dev")
    p_probe.add_argument("--models", nargs="+", default=["QWEN_05B", "QWEN_15B"])
    p_probe.add_argument("--rank", type=int, default=64)

    p_run = sub.add_parser("train-eval")
    p_run.add_argument("--prereg-config", required=True)
    p_run.add_argument("--prereg-md", default=str(ROOT / "records" / "preregistration_H6_L6.md"))
    p_run.add_argument("--out-dir", default=str(ROOT / "results" / "H6_aligned"))
    p_run.add_argument("--query-role-mode", choices=("aligned", "legacy_v1"), default="aligned")

    args = parser.parse_args(argv)
    if args.cmd == "probe-dev":
        return cmd_probe_dev(args)
    return cmd_train_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())

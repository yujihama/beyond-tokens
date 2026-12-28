"""L6 natural-text, mixed-media, and staged oracle runner (T37-T44).

Uses the exact same stratified eval parents as H6 (from results/H6/h6_parent_scores.json),
protocol/communication.md instructions verbatim, greedy deterministic decoding
(do_sample=False), no-carryover allocations (10/10/12, 42/42/44, 170/170/172,
682/682/684), one-way total limits (32, 128, 512, 2048), blind two-system
automated fact extraction (explicitly NOT human raters), mixed-media runs
(reply-text-only and reply-latent-only), and staged oracle injection checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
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
from experiments.study6 import fact_extractor_l6 as fe
from experiments.study6 import protocol_harness as ph
from experiments.study6.run_h6 import (
    StandardizedBottleneckAdapter,
    _apply_chat_prefix,
    _encode_no_special,
    _extract_unpadded_tail_states,
    _forward_decoder_hidden,
    _pad_and_mask_embeds,
    get_base_model,
    get_embed_layer,
    get_lm_head_weight,
    resolve_button_token_ids,
    select_stratified_subset,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "results" / "H6" / "data"
H6_DIR = ROOT / "results" / "H6_aligned"
OUT_DIR = ROOT / "results" / "L6"
L6_EVAL_SEED = 0
EXPECTED_H6_RUN_ID = "h6_qwen15b_v1_aligned"
EXPECTED_H6_QUERY_ROLE_MODE = "aligned"


def verify_h6_source_for_l6(
    h6_dir: Path,
    *,
    expected_run_id: str = EXPECTED_H6_RUN_ID,
    expected_query_role_mode: str = EXPECTED_H6_QUERY_ROLE_MODE,
    ckpt_path: Path | None = None,
    expected_prereg_config_sha256: str | None = None,
    expected_prereg_md_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify H6 summary, parent scores vs H6.csv, and optional checkpoint metadata BEFORE loading models/data."""
    import csv as _csv

    h6_path = Path(h6_dir)
    summary_path = h6_path / "h6_summary.json"
    scores_path = h6_path / "h6_parent_scores.json"
    csv_path = h6_path / "H6.csv"
    if not summary_path.is_file():
        raise RuntimeError(f"H6 集計JSONが存在しません: {summary_path}")
    if not scores_path.is_file():
        raise RuntimeError(f"H6 親事例スコアJSONが存在しません: {scores_path}")
    if not csv_path.is_file():
        raise RuntimeError(f"H6 CSVが存在しません: {csv_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("run_id") != expected_run_id:
        raise RuntimeError(
            f"H6 run_id 不一致のため拒否します: got={summary.get('run_id')!r}, expected={expected_run_id!r}"
        )
    if summary.get("query_role_mode") != expected_query_role_mode:
        raise RuntimeError(
            f"H6 query_role_mode 不一致のため拒否します: got={summary.get('query_role_mode')!r}, expected={expected_query_role_mode!r}"
        )
    if expected_prereg_config_sha256 is not None and summary.get("prereg_config_sha256") != expected_prereg_config_sha256:
        raise RuntimeError(
            f"H6 prereg_config_sha256 不一致のため拒否します: got={summary.get('prereg_config_sha256')!r}, expected={expected_prereg_config_sha256!r}"
        )
    if expected_prereg_md_sha256 is not None and summary.get("prereg_md_sha256") != expected_prereg_md_sha256:
        raise RuntimeError(
            f"H6 prereg_md_sha256 不一致のため拒否します: got={summary.get('prereg_md_sha256')!r}, expected={expected_prereg_md_sha256!r}"
        )
    if "h6_parent_scores_sha256" in summary and sha256_file(scores_path) != summary["h6_parent_scores_sha256"]:
        raise RuntimeError(f"H6 h6_parent_scores_sha256 不一致のため拒否します: {scores_path}")
    if "h6_csv_sha256" in summary and sha256_file(csv_path) != summary["h6_csv_sha256"]:
        raise RuntimeError(f"H6 h6_csv_sha256 不一致のため拒否します: {csv_path}")
    ref_int = summary.get("referential_integrity")
    if not isinstance(ref_int, dict) or ref_int.get("passed") is not True:
        raise RuntimeError(f"H6 参照整合検査が通過していないため拒否します: {ref_int!r}")

    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        csv_rows = list(_csv.DictReader(f))
    eval_pids = list(scores.get("eval_parent_ids") or [])
    eval_strata = list(scores.get("eval_strata") or [])
    if not eval_pids or not eval_strata or len(eval_pids) != len(eval_strata):
        raise RuntimeError("H6 親事例スコアJSONの eval_parent_ids / eval_strata が空または長さ不一致です。")
    expected_n = int(summary.get("eval_parents_count", len(eval_pids)))
    if len(eval_pids) != expected_n:
        raise RuntimeError(f"H6 eval_parents_count 不一致: scores={len(eval_pids)}, summary={expected_n}")
    csv_pids = [r["parent_id"] for r in csv_rows]
    csv_strata = [r["stratum"] for r in csv_rows]
    if csv_pids != eval_pids or csv_strata != eval_strata:
        raise RuntimeError("H6.csv と h6_parent_scores.json の parent_id / stratum 並びが一致しません。")

    csv_by_pid = {r["parent_id"]: r for r in csv_rows}
    for score_key, csv_col in (
        ("latent_main", "main"),
        ("one_latent_ow48", "control1"),
    ):
        s_map = scores.get(score_key)
        if not isinstance(s_map, dict) or set(s_map.keys()) != set(eval_pids):
            raise RuntimeError(f"H6 h6_parent_scores.json の {score_key} が eval_parent_ids と一致しません。")
        for pid in eval_pids:
            if csv_col not in csv_by_pid[pid]:
                raise RuntimeError(f"H6.csv に必須列 {csv_col} がありません。")
            sv = float(s_map[pid])
            cv = float(csv_by_pid[pid][csv_col])
            if abs(sv - cv) > 1e-9:
                raise RuntimeError(
                    f"H6.csv と h6_parent_scores.json の親事例得点不一致: col={csv_col}, parent_id={pid}, scores={sv}, csv={cv}"
                )

    for score_key, csv_col in (
        ("control2_precommitted", "control2"),
        ("one_way_compute_matched", "one_way_compute_matched"),
        ("reply_zero", "reply_zero"),
        ("reply_replaced_recompute", "reply_replaced_recompute"),
    ):
        s_map = scores.get(score_key)
        if not isinstance(s_map, dict) or not csv_rows or csv_col not in csv_rows[0]:
            continue
        for pid in eval_pids:
            if pid not in s_map:
                raise RuntimeError(f"H6 h6_parent_scores.json の {score_key} に {pid} がありません。")
            if abs(float(s_map[pid]) - float(csv_by_pid[pid][csv_col])) > 1e-9:
                raise RuntimeError(
                    f"H6.csv と h6_parent_scores.json の親事例得点不一致: col={csv_col}, parent_id={pid}"
                )

    arm_means = summary.get("arm_means")
    if isinstance(arm_means, dict):
        for score_key, mean_key in (("latent_main", "main"), ("one_latent_ow48", "control1")):
            if mean_key in arm_means:
                calc_mean = sum(float(scores[score_key][pid]) for pid in eval_pids) / len(eval_pids)
                if abs(calc_mean - float(arm_means[mean_key])) > 1e-6:
                    raise RuntimeError(
                        f"H6 h6_summary.json の arm_means[{mean_key}] と h6_parent_scores.json[{score_key}] が不一致です: "
                        f"scores_mean={calc_mean:.6f}, summary={arm_means[mean_key]}"
                    )

    if ckpt_path is not None and Path(ckpt_path).is_file():
        ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        if not isinstance(ck, dict):
            raise RuntimeError(f"H6 チェックポイント形式が不正です: {ckpt_path}")
        if "run_id" in ck and ck["run_id"] != expected_run_id:
            raise RuntimeError(
                f"H6 ckpt run_id 不一致のため拒否します: got={ck['run_id']!r}, expected={expected_run_id!r}"
            )
        if "query_role_mode" in ck and ck["query_role_mode"] != expected_query_role_mode:
            raise RuntimeError(
                f"H6 ckpt query_role_mode 不一致のため拒否します: got={ck['query_role_mode']!r}, expected={expected_query_role_mode!r}"
            )
    return summary


def resolve_rescored_csv_path(text_dir: Path, rescored_csv_arg: str | Path | None = None) -> Path:
    """Resolve raw text messages.jsonl directory and explicit or default rescored CSV path."""
    tdir = Path(text_dir)
    if not (tdir / "messages.jsonl").is_file():
        raise FileNotFoundError(
            f"--reuse-text-dir には messages.jsonl を含むディレクトリを指定してください: {tdir} "
            "（再採点CSVは --rescored-csv で別途指定できます）"
        )
    if rescored_csv_arg is not None:
        p = Path(rescored_csv_arg)
        if p.is_dir():
            p = p / "L6_rescored_v2.csv"
        if not p.is_file():
            raise FileNotFoundError(f"--rescored-csv で指定されたCSVが存在しません: {p}")
        return p
    p = tdir / "v2_rescored" / "L6_rescored_v2.csv"
    if not p.is_file():
        raise FileNotFoundError(
            f"既定の再採点CSVが存在しません: {p}（rescore_wave2_cpu.py の新規出力は --rescored-csv で指定してください）"
        )
    return p


def _eos_ids_set(model: nn.Module, tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    cfg_eos = getattr(model.config, "eos_token_id", None)
    if isinstance(cfg_eos, int):
        ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple)):
        ids.update(int(x) for x in cfg_eos)
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        ids.update(int(x) for x in gen_eos)
    return ids


@torch.no_grad()
def generate_batch_text(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    turn_limit: int,
    use_chat: bool,
    batch_size: int = 16,
    receiver_context_cap: int | None = None,
) -> list[dict[str, Any]]:
    """Left-padded greedy generation strictly capped at turn_limit (no carryover)."""
    device = next(model.parameters()).device
    eos_ids = _eos_ids_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    results: list[dict[str, Any]] = []

    rendered = [_apply_chat_prefix(tokenizer, p, use_chat) for p in prompts]
    for start in range(0, len(rendered), batch_size):
        chunk = rendered[start : start + batch_size]
        enc_list = [_encode_no_special(tokenizer, txt) for txt in chunk]
        max_len = max(len(x) for x in enc_list)
        bs = len(enc_list)
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(enc_list):
            ln = len(seq)
            input_ids[i, max_len - ln :] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, max_len - ln :] = 1

        t0 = time.perf_counter()
        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=turn_limit,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=list(eos_ids) if eos_ids else pad_id,
            top_p=None,
            top_k=None,
            temperature=None,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / bs

        for i in range(bs):
            new_tokens = gen_out[i, max_len:].tolist()
            # Strip EOS and trailing pad tokens from body (protocol/communication.md).
            eos_reached = False
            body_ids: list[int] = []
            for tid in new_tokens:
                if tid in eos_ids:
                    eos_reached = True
                    break
                if tid == pad_id and eos_reached:
                    break
                body_ids.append(int(tid))
            acct = ph.apply_turn_token_limit(
                body_ids,
                turn_limit=turn_limit,
                eos_reached=eos_reached,
                receiver_context_cap=receiver_context_cap,
            )
            sent_text = tokenizer.decode(acct["sent_token_ids"], skip_special_tokens=True)
            recv_text = tokenizer.decode(acct["received_token_ids"], skip_special_tokens=True)
            results.append(
                {
                    "sent_token_ids": acct["sent_token_ids"],
                    "received_token_ids": acct["received_token_ids"],
                    "generated_tokens": acct["generated_tokens"],
                    "sent_tokens": acct["sent_tokens"],
                    "received_tokens": acct["received_tokens"],
                    "reached_limit": acct["reached_limit"],
                    "stop_reason": acct["stop_reason"],
                    "receiver_truncated": acct["receiver_truncated"],
                    "sent_text": sent_text,
                    "received_text": recv_text,
                    "utf8_bytes": len(sent_text.encode("utf-8")),
                    "token_id_bytes": acct["sent_tokens"] * 4,  # int32 token IDs
                    "elapsed_ms": round(elapsed_ms, 3),
                    "prompt_tokens": len(enc_list[i]),
                }
            )
    return results


@torch.no_grad()
def generate_batch_text_with_latent_prefix(
    model: nn.Module,
    tokenizer: Any,
    prefix_texts: Sequence[str],
    latent_embeds: torch.Tensor,  # [N, K, d] already adapted
    turn_limit: int,
    use_chat: bool,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Left-padded greedy generation conditioned on private text + injected latent vectors."""
    device = next(model.parameters()).device
    embed_layer = get_embed_layer(model)
    eos_ids = _eos_ids_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    pad_embed = embed_layer.weight[pad_id].detach()
    results: list[dict[str, Any]] = []

    rendered = [_apply_chat_prefix(tokenizer, p, use_chat) for p in prefix_texts]
    for start in range(0, len(rendered), batch_size):
        chunk = rendered[start : start + batch_size]
        lat_chunk = latent_embeds[start : start + batch_size].to(device=device, dtype=embed_layer.weight.dtype)
        seqs = []
        for i, txt in enumerate(chunk):
            ids = torch.tensor(_encode_no_special(tokenizer, txt), dtype=torch.long, device=device)
            seqs.append(torch.cat([embed_layer(ids), lat_chunk[i]], dim=0))
        bs = len(seqs)
        max_len = max(int(s.shape[0]) for s in seqs)
        d = int(seqs[0].shape[1])
        emb = pad_embed.view(1, 1, d).expand(bs, max_len, d).clone()
        mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ln = int(s.shape[0])
            emb[i, max_len - ln :, :] = s
            mask[i, max_len - ln :] = 1

        t0 = time.perf_counter()
        gen_out = model.generate(
            inputs_embeds=emb,
            attention_mask=mask,
            max_new_tokens=turn_limit,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=list(eos_ids) if eos_ids else pad_id,
            top_p=None,
            top_k=None,
            temperature=None,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / bs

        for i in range(bs):
            new_tokens = gen_out[i].tolist()
            # When using inputs_embeds, HF generate returns only newly generated token IDs (verify!).
            if len(new_tokens) > turn_limit:
                new_tokens = new_tokens[-turn_limit:]
            eos_reached = False
            body_ids: list[int] = []
            for tid in new_tokens:
                if tid in eos_ids:
                    eos_reached = True
                    break
                body_ids.append(int(tid))
            acct = ph.apply_turn_token_limit(body_ids, turn_limit=turn_limit, eos_reached=eos_reached)
            sent_text = tokenizer.decode(acct["sent_token_ids"], skip_special_tokens=True)
            results.append(
                {
                    "sent_token_ids": acct["sent_token_ids"],
                    "generated_tokens": acct["generated_tokens"],
                    "sent_tokens": acct["sent_tokens"],
                    "received_tokens": acct["received_tokens"],
                    "reached_limit": acct["reached_limit"],
                    "stop_reason": acct["stop_reason"],
                    "receiver_truncated": acct["receiver_truncated"],
                    "sent_text": sent_text,
                    "received_text": sent_text,
                    "utf8_bytes": len(sent_text.encode("utf-8")),
                    "token_id_bytes": acct["sent_tokens"] * 4,
                    "elapsed_ms": round(elapsed_ms, 3),
                }
            )
    return results


@torch.no_grad()
def score_b_queries_text(
    model: nn.Module,
    tokenizer: Any,
    parents: Sequence[d6.ParentCase],
    q_by_p: Mapping[str, Sequence[d6.PostCommQuestion]],
    answer_keys: Mapping[str, d6.AnswerKey],
    btn_ids: Mapping[str, int],
    use_chat: bool,
    m1_texts: Sequence[str] | None = None,
    m3_texts: Sequence[str] | None = None,
    one_way_texts: Sequence[str] | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Score post-communication subset & complement queries using 2-row lm_head projection."""
    device = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    lm_head_ab = torch.stack(
        [get_lm_head_weight(model)[btn_ids["A"]], get_lm_head_weight(model)[btn_ids["B"]]], dim=0
    )
    items = []
    for i, p in enumerate(parents):
        b_in = p.agent_b_input()
        for q in q_by_p[p.parent_id]:
            prompt = d6.build_b_query_prompt(
                b_in,
                q,
                received_m1_text=None if m1_texts is None else m1_texts[i],
                received_m3_text=None if m3_texts is None else m3_texts[i],
                one_way_text=None if one_way_texts is None else one_way_texts[i],
            )
            rendered = _apply_chat_prefix(tokenizer, prompt, use_chat)
            ids = _encode_no_special(tokenizer, rendered)
            truth = bool(answer_keys[p.parent_id].question_answers[q.question_id])
            correct_btn = q.yes_button if truth else q.no_button
            items.append((p, q, ids, correct_btn))

    parent_correct: dict[str, int] = {p.parent_id: 0 for p in parents}
    trials: list[dict[str, Any]] = []
    max_prompt_tokens = 0
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        max_len = max(len(x[2]) for x in chunk)
        max_prompt_tokens = max(max_prompt_tokens, max_len)
        bs = len(chunk)
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        lens = []
        for i, (_, _, seq, _) in enumerate(chunk):
            ln = len(seq)
            lens.append(ln)
            input_ids[i, :ln] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, :ln] = 1
        out = get_base_model(model)(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=False,
            return_dict=True,
        )
        last_h = torch.stack([out.last_hidden_state[i, ln - 1, :] for i, ln in enumerate(lens)], dim=0)
        logits = F.linear(last_h.float(), lm_head_ab.float()).cpu().numpy()
        for i, (p, q, _, correct_btn) in enumerate(chunk):
            la, lb = float(logits[i, 0]), float(logits[i, 1])
            pred_btn = "A" if la >= lb else "B"
            ok = int(pred_btn == correct_btn)
            parent_correct[p.parent_id] += ok
            sy = la if q.yes_button == "A" else lb
            sn = lb if q.yes_button == "A" else la
            diff = max(-30.0, min(30.0, sy - sn))
            trials.append(
                {
                    "parent_id": p.parent_id,
                    "stratum": p.stratum,
                    "question_id": q.question_id,
                    "yes_button": q.yes_button,
                    "predicted_button": pred_btn,
                    "score_yes": sy,
                    "score_no": sn,
                    "p_yes": 1.0 / (1.0 + math.exp(-diff)),
                    "correct_button": correct_btn,
                    "correct": ok,
                }
            )
    parent_scores = {pid: c / 2.0 for pid, c in parent_correct.items()}
    return {
        "accuracy": sum(parent_scores.values()) / max(1, len(parent_scores)),
        "parent_scores": parent_scores,
        "trials": trials,
        "max_prompt_tokens": max_prompt_tokens,
    }


def _load_h6_seed0_adapters(
    ckpt_path: Path, device: torch.device
) -> tuple[tuple[StandardizedBottleneckAdapter, StandardizedBottleneckAdapter, StandardizedBottleneckAdapter], dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    adapters = []
    for k in ("adapter1", "adapter2", "adapter3"):
        a = StandardizedBottleneckAdapter(16, int(ckpt["hidden_size"]), int(ckpt["rank"]), float(ckpt["target_rms"]))
        a.load_state_dict(ckpt[k])
        a.to(device).eval()
        adapters.append(a)
    return (adapters[0], adapters[1], adapters[2]), ckpt


def _run_three_turn_text_condition(
    model: nn.Module,
    tokenizer: Any,
    parents: Sequence[d6.ParentCase],
    q_by_p: Mapping[str, Sequence[d6.PostCommQuestion]],
    answer_keys: Mapping[str, d6.AnswerKey],
    btn_ids: Mapping[str, int],
    use_chat: bool,
    total_limit: int,
    condition_name: str,
    batch_size: int,
    receiver_context_cap: int | None = None,
    oracle_turns: int = 0,
    run_id: str = "",
    model_revision: str = "",
    log_messages: bool = False,
) -> dict[str, Any]:
    """Run 3-turn natural text communication with strict no-carryover limits."""
    l1, l2, l3 = d6.allocate_turn_limits(total_limit)
    # Turn 1: A -> B.
    if oracle_turns >= 1:
        m1_list = []
        for p in parents:
            txt = d6.build_oracle_message_text(1, p.s)
            ids = _encode_no_special(tokenizer, txt)
            m1_list.append(
                {
                    "sent_token_ids": ids,
                    "generated_tokens": len(ids),
                    "sent_tokens": len(ids),
                    "received_tokens": len(ids),
                    "reached_limit": False,
                    "stop_reason": "oracle_injection",
                    "receiver_truncated": False,
                    "sent_text": txt,
                    "received_text": txt,
                    "utf8_bytes": len(txt.encode("utf-8")),
                    "token_id_bytes": len(ids) * 4,
                    "elapsed_ms": 0.0,
                }
            )
    else:
        p1_list = [d6.build_turn1_prompt_a(p.agent_a_input(), "text") for p in parents]
        for p, pr in zip(parents, p1_list):
            errs = d6.audit_comm_prompt_isolation(pr, "A", 1, p, q_by_p[p.parent_id])
            if errs:
                raise AssertionError(f"L6 T1 isolation error {p.parent_id}: {errs}")
        m1_list = generate_batch_text(
            model, tokenizer, p1_list, l1, use_chat, batch_size=batch_size, receiver_context_cap=receiver_context_cap
        )

    # Turn 2: B -> A (strictly generated from truncated received_text of Turn 1!).
    if oracle_turns >= 2:
        m2_list = []
        for p in parents:
            txt = d6.build_oracle_message_text(2, answer_keys[p.parent_id].target_bridge)
            ids = _encode_no_special(tokenizer, txt)
            m2_list.append(
                {
                    "sent_token_ids": ids,
                    "generated_tokens": len(ids),
                    "sent_tokens": len(ids),
                    "received_tokens": len(ids),
                    "reached_limit": False,
                    "stop_reason": "oracle_injection",
                    "receiver_truncated": False,
                    "sent_text": txt,
                    "received_text": txt,
                    "utf8_bytes": len(txt.encode("utf-8")),
                    "token_id_bytes": len(ids) * 4,
                    "elapsed_ms": 0.0,
                }
            )
    else:
        p2_list = [
            d6.build_turn2_prompt_b(p.agent_b_input(), "text", m1["received_text"], precommitted=False)
            for p, m1 in zip(parents, m1_list)
        ]
        for p, pr, m1 in zip(parents, p2_list, m1_list):
            errs = d6.audit_comm_prompt_isolation(
                pr, "B", 2, p, q_by_p[p.parent_id], received_text=m1["received_text"]
            )
            if errs:
                raise AssertionError(f"L6 T2 isolation error {p.parent_id}: {errs}")
        m2_list = generate_batch_text(
            model, tokenizer, p2_list, l2, use_chat, batch_size=batch_size, receiver_context_cap=receiver_context_cap
        )

    # Turn 3: A -> B (strictly generated from truncated received_text of Turn 2!).
    if oracle_turns >= 3:
        m3_list = []
        for p in parents:
            txt = d6.build_oracle_message_text(3, answer_keys[p.parent_id].target_part)
            ids = _encode_no_special(tokenizer, txt)
            m3_list.append(
                {
                    "sent_token_ids": ids,
                    "generated_tokens": len(ids),
                    "sent_tokens": len(ids),
                    "received_tokens": len(ids),
                    "reached_limit": False,
                    "stop_reason": "oracle_injection",
                    "receiver_truncated": False,
                    "sent_text": txt,
                    "received_text": txt,
                    "utf8_bytes": len(txt.encode("utf-8")),
                    "token_id_bytes": len(ids) * 4,
                    "elapsed_ms": 0.0,
                }
            )
    else:
        p3_list = [
            d6.build_turn3_prompt_a(p.agent_a_input(), "text", m2["received_text"])
            for p, m2 in zip(parents, m2_list)
        ]
        for p, pr, m2 in zip(parents, p3_list, m2_list):
            errs = d6.audit_comm_prompt_isolation(
                pr, "A", 3, p, q_by_p[p.parent_id], received_text=m2["received_text"]
            )
            if errs:
                raise AssertionError(f"L6 T3 isolation error {p.parent_id}: {errs}")
        m3_list = generate_batch_text(
            model, tokenizer, p3_list, l3, use_chat, batch_size=batch_size, receiver_context_cap=receiver_context_cap
        )

    # Post-comm query on B using received m1 and m3.
    scored = score_b_queries_text(
        model,
        tokenizer,
        parents,
        q_by_p,
        answer_keys,
        btn_ids,
        use_chat,
        m1_texts=[m["received_text"] for m in m1_list],
        m3_texts=[m["received_text"] for m in m3_list],
        batch_size=max(4, batch_size // 4),
    )

    # Blind two-system automatic fact extraction (NOT human raters!).
    parent_tokens: dict[str, float] = {}
    parent_facts: dict[str, float] = {}
    reviews: list[fe.L6FactReview] = []
    msg_records: list[dict[str, Any]] = []
    total_utf8 = 0
    total_id_bytes = 0
    turn_limit_hits = [0, 0, 0]
    recv_truncs = 0
    init_matches = 0
    total_disagreements = 0
    per_turn_recovered = [0, 0, 0]

    for p, m1, m2, m3 in zip(parents, m1_list, m2_list, m3_list):
        rev = fe.review_l6_exchange(
            m1["received_text"],
            m2["received_text"],
            m3["received_text"],
            p.s,
            p.f,
            p.g,
        )
        reviews.append(rev)
        init_matches += rev.initial_matches
        total_disagreements += rev.disagreements
        for ti in range(3):
            per_turn_recovered[ti] += int(rev.correct_after_freeze[ti])
        parent_facts[p.parent_id] = rev.recall
        parent_tokens[p.parent_id] = float(m1["sent_tokens"] + m2["sent_tokens"] + m3["sent_tokens"])
        total_utf8 += m1["utf8_bytes"] + m2["utf8_bytes"] + m3["utf8_bytes"]
        total_id_bytes += m1["token_id_bytes"] + m2["token_id_bytes"] + m3["token_id_bytes"]
        for ti, m in enumerate((m1, m2, m3)):
            turn_limit_hits[ti] += int(m["reached_limit"])
            recv_truncs += int(m["receiver_truncated"])

        if log_messages:
            ex_id = f"l6_{p.parent_id}_{condition_name}"
            for ti, (m, sender, recv, s_priv, s_vis, r_priv, r_vis, t_lim) in enumerate(
                (
                    (m1, "A", "B", ["s", "f"], [], ["g"], [f"{ex_id}_m1"], l1),
                    (m2, "B", "A", ["g"], [f"{ex_id}_m1"], ["s", "f"], [f"{ex_id}_m2"], l2),
                    (m3, "A", "B", ["s", "f"], [f"{ex_id}_m2"], ["g"], [f"{ex_id}_m1", f"{ex_id}_m3"], l3),
                ),
                start=1,
            ):
                msg_records.append(
                    ph.make_study6_message_record(
                        run_id=run_id,
                        experiment="L6",
                        parent=p,
                        condition=condition_name,
                        exchange_id=ex_id,
                        message_id=f"{ex_id}_m{ti}",
                        turn=ti,
                        sender=sender,
                        receiver=recv,
                        medium="text",
                        model_revision=model_revision,
                        tokenizer_revision=model_revision,
                        decoding_settings={"do_sample": False, "use_chat": use_chat},
                        sender_private_inputs=s_priv,
                        sender_visible_messages=s_vis,
                        receiver_private_inputs=r_priv,
                        receiver_visible_messages=r_vis,
                        seed=L6_EVAL_SEED,
                        intervention=None if oracle_turns == 0 else f"oracle_turns_{oracle_turns}",
                        total_token_limit=None if oracle_turns > 0 else total_limit,
                        turn_token_limit=None if oracle_turns > 0 else t_lim,
                        generated_tokens=m["generated_tokens"],
                        sent_tokens=m["sent_tokens"],
                        received_tokens=m["received_tokens"],
                        reached_limit=m["reached_limit"],
                        stop_reason=m["stop_reason"],
                        receiver_truncated=m["receiver_truncated"],
                        sent_text=m["sent_text"],
                        received_text=m["received_text"],
                        utf8_bytes=m["utf8_bytes"],
                        token_id_bytes=m["token_id_bytes"],
                        wire_bytes=m["utf8_bytes"],
                        forward_calls=1,
                        elapsed_ms=m["elapsed_ms"],
                        fact_review=rev if ti == 3 else None,
                    )
                )

    n = len(parents)
    return {
        "condition": condition_name,
        "total_token_limit": total_limit,
        "turn_allocations": [l1, l2, l3],
        "accuracy": round(scored["accuracy"], 6),
        "mean_total_sent_tokens": round(sum(parent_tokens.values()) / max(1, n), 4),
        "mean_turn_sent_tokens": [
            round(sum(m["sent_tokens"] for m in ml) / max(1, n), 4) for ml in (m1_list, m2_list, m3_list)
        ],
        "mean_total_utf8_bytes": round(total_utf8 / max(1, n), 2),
        "mean_total_token_id_bytes": round(total_id_bytes / max(1, n), 2),
        "mean_fact_recall": round(sum(parent_facts.values()) / max(1, n), 6),
        "per_turn_fact_recovery_rate": [round(x / max(1, n), 6) for x in per_turn_recovered],
        "turn_reached_limit_rate": [round(x / max(1, n), 6) for x in turn_limit_hits],
        "receiver_truncated_count": recv_truncs,
        "fact_review_agreement": {
            "reviewer_kind": fe.REVIEWER_KIND,
            "extractor_version": fe.EXTRACTOR_VERSION,
            "initial_matches": init_matches,
            "total_items": n * 3,
            "disagreements": total_disagreements,
        },
        "max_query_prompt_tokens": scored["max_prompt_tokens"],
        "parent_scores": scored["parent_scores"],
        "parent_tokens": parent_tokens,
        "parent_facts": parent_facts,
        "trials": scored["trials"],
        "message_records": msg_records,
        "m1_list": m1_list,
        "m2_list": m2_list,
        "m3_list": m3_list,
    }


def cmd_probe_dev(args: argparse.Namespace) -> int:
    """Quick DEV timing check + save sample transcripts for human/model visual inspection."""
    set_offline_env()
    dev_bundle = d6.load_bundle_from_dir(DATA_DIR, "dev", d6.DEFAULT_SEEDS["dev"])
    dev_sub = select_stratified_subset(dev_bundle.parents, 1)  # 16 parents
    q_by_p: dict[str, list[d6.PostCommQuestion]] = {}
    for q in dev_bundle.questions:
        if q.kind in ("subset", "complement"):
            q_by_p.setdefault(q.parent_id, []).append(q)

    with gpu_lock(label="study6_l6_probe_dev"):
        tok = load_tokenizer(args.model)
        model, _, meta = load_causal_lm(args.model, device="cuda", dtype="bfloat16", freeze_params=True)
        model.eval()
        btn_ids = resolve_button_token_ids(tok, ("A", "B"))
        t0 = time.perf_counter()
        res_short = _run_three_turn_text_condition(
            model, tok, dev_sub, q_by_p, dev_bundle.answer_keys, btn_ids, args.use_chat,
            32, "dev_short", batch_size=16,
        )
        t_short = time.perf_counter() - t0
        t1 = time.perf_counter()
        res_long = _run_three_turn_text_condition(
            model, tok, dev_sub, q_by_p, dev_bundle.answer_keys, btn_ids, args.use_chat,
            2048, "dev_long", batch_size=16,
        )
        t_long = time.perf_counter() - t1

        # Save dev transcripts for visual extractor auditing (Astra/Fable review!).
        samples = []
        for i, p in enumerate(dev_sub):
            for tag, obj in (("short", res_short), ("long", res_long)):
                rev = fe.review_l6_exchange(
                    obj["m1_list"][i]["received_text"],
                    obj["m2_list"][i]["received_text"],
                    obj["m3_list"][i]["received_text"],
                    p.s,
                    p.f,
                    p.g,
                )
                samples.append(
                    {
                        "parent_id": p.parent_id,
                        "condition": tag,
                        "truth_s": p.s,
                        "truth_bridge": p.g[p.s],
                        "truth_part": p.f[p.g[p.s]],
                        "m1_received_text": obj["m1_list"][i]["received_text"],
                        "m2_received_text": obj["m2_list"][i]["received_text"],
                        "m3_received_text": obj["m3_list"][i]["received_text"],
                        "m1_sent_tokens": obj["m1_list"][i]["sent_tokens"],
                        "m2_sent_tokens": obj["m2_list"][i]["sent_tokens"],
                        "m3_sent_tokens": obj["m3_list"][i]["sent_tokens"],
                        "extractor_final_values": rev.final_values,
                        "extractor_r1": rev.reviewer_1_values,
                        "extractor_r2": rev.reviewer_2_values,
                        "extractor_correct": rev.correct_after_freeze,
                    }
                )
        ph.write_and_validate_records(OUT_DIR / "dev_spotcheck_samples.jsonl", samples)
        summary = {
            "model_key": args.model,
            "model_meta": meta,
            "dev_parents": len(dev_sub),
            "short_elapsed_s": round(t_short, 2),
            "long_elapsed_s": round(t_long, 2),
            "short_acc": res_short["accuracy"],
            "long_acc": res_long["accuracy"],
            "short_mean_tokens": res_short["mean_total_sent_tokens"],
            "long_mean_tokens": res_long["mean_total_sent_tokens"],
            "short_facts": res_short["mean_fact_recall"],
            "long_facts": res_long["mean_fact_recall"],
            "long_turn_reached_limit_rate": res_long["turn_reached_limit_rate"],
        }
        write_json(OUT_DIR / "dev_probe_l6.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def iter_parent_subbatches(items: Sequence[Any], batch_size: int) -> list[tuple[int, list[Any]]]:
    """Compute sub_bs ONCE and slice identically so no parent is ever skipped."""
    sub_bs = max(1, int(batch_size) // 2)
    out: list[tuple[int, list[Any]]] = []
    for st in range(0, len(items), sub_bs):
        out.append((st, list(items[st : st + sub_bs])))
    return out


def cmd_eval(args: argparse.Namespace) -> int:
    """Run full L6 evaluation on the exact same eval parents as H6."""
    set_offline_env()
    extractor_version = str(args.extractor_version)
    if extractor_version == fe.EXTRACTOR_VERSION_V1:
        raise RuntimeError(
            "l6_auto_blind_v1 による再実行は禁止されています。既存主集計 results/L6/L6.csv を参照してください。"
        )
    if extractor_version != fe.EXTRACTOR_VERSION_V2:
        raise ValueError(f"Unsupported extractor_version: {extractor_version!r}")
    out_dir = Path(args.out_dir)
    if out_dir.resolve() == (ROOT / "results" / "L6").resolve() or (out_dir / "L6.csv").exists() or (out_dir / "l6_summary.json").exists():
        raise RuntimeError(
            f"既存の L6 出力先 {out_dir} への上書きは禁止されています。--out-dir に新規ディレクトリを指定してください。"
        )
    h6_dir = Path(args.h6_dir)

    prereg_json_path = Path(args.prereg_config)
    prereg_md_path = Path(args.prereg_md)
    cfg_data = json.loads(prereg_json_path.read_text(encoding="utf-8"))
    prereg_json_sha = sha256_file(prereg_json_path)
    prereg_md_sha = sha256_file(prereg_md_path)

    verify_h6_source_for_l6(
        h6_dir,
        ckpt_path=h6_dir / "checkpoints" / "main_seed0.pt",
        expected_prereg_config_sha256=prereg_json_sha,
        expected_prereg_md_sha256=prereg_md_sha,
    )

    h6_scores_path = h6_dir / "h6_parent_scores.json"
    h6_scores = json.loads(h6_scores_path.read_text(encoding="utf-8"))
    eval_pids: list[str] = list(h6_scores["eval_parent_ids"])

    eval_bundle = d6.load_bundle_from_dir(DATA_DIR, "eval_h6", d6.DEFAULT_SEEDS["eval_h6"])
    parent_map = {p.parent_id: p for p in eval_bundle.parents}
    eval_parents = [parent_map[pid] for pid in eval_pids]
    eval_strata = [p.stratum for p in eval_parents]
    assert eval_strata == h6_scores["eval_strata"], "H6/L6 strata mismatch!"

    q_by_p: dict[str, list[d6.PostCommQuestion]] = {}
    for q in eval_bundle.questions:
        if q.kind in ("subset", "complement"):
            q_by_p.setdefault(q.parent_id, []).append(q)

    model_key = cfg_data["model_key"]
    use_chat = bool(cfg_data["use_chat"])
    batch_size = int(args.batch_size_override if args.batch_size_override is not None else cfg_data.get("l6_batch_size", 16))
    run_id = f"{cfg_data['run_id_l6']}_{extractor_version}"
    t_all = time.perf_counter()

    with gpu_lock(label="study6_l6_eval", timeout_seconds=2400.0):
        torch.cuda.reset_peak_memory_stats()
        tok = load_tokenizer(model_key)
        model, cfg, meta = load_causal_lm(model_key, device="cuda", dtype="bfloat16", freeze_params=True)
        model.eval()
        device = next(model.parameters()).device
        btn_ids = resolve_button_token_ids(tok, ("A", "B"))
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

        all_messages: list[dict[str, Any]] = []
        all_trials: list[dict[str, Any]] = []
        cond_summaries: dict[str, Any] = {}
        res_by_limit: dict[int, dict[str, Any]] = {}

        # 1. Three-turn natural text across all 4 limits (32, 128, 512, 2048).
        for total_lim, cname in ((32, "short"), (128, "mid128"), (512, "mid512"), (2048, "long")):
            print(f"[L6] starting {cname} (limit={total_lim}, bs={batch_size})", flush=True)
            res = _run_three_turn_text_condition(
                model, tok, eval_parents, q_by_p, eval_bundle.answer_keys, btn_ids, use_chat,
                total_lim, cname, batch_size=batch_size, run_id=run_id, model_revision=meta["model_revision"],
                log_messages=True,
            )
            torch.cuda.empty_cache()
            print(f"[L6] done {cname}: acc={res['accuracy']}, tok={res['mean_total_sent_tokens']}, facts={res['mean_fact_recall']}, vram={torch.cuda.max_memory_allocated()/(1024**2):.1f}MiB", flush=True)
            res_by_limit[total_lim] = res
            all_messages.extend(res["message_records"])
            for tr in res["trials"]:
                all_trials.append(
                    ph.make_study6_trial_record(
                        run_id=run_id, experiment="L6", parent=parent_map[tr["parent_id"]],
                        question_id=tr["question_id"], train_seed=L6_EVAL_SEED, condition=cname,
                        message_id=f"l6_{tr['parent_id']}_{cname}_m3", model_revision=meta["model_revision"],
                        yes_button=tr["yes_button"], predicted_button=tr["predicted_button"],
                        score_yes=tr["score_yes"], score_no=tr["score_no"], p_yes=tr["p_yes"],
                        correct_button_after_scoring=tr["correct_button"],
                    )
                )
            cond_summaries[cname] = {
                k: v for k, v in res.items()
                if k not in ("parent_scores", "parent_tokens", "parent_facts", "trials", "message_records", "m1_list", "m2_list", "m3_list")
            }

        # Prefix-consistency check: native 10-token m1 vs first 10 tokens of long (682-token) m1.
        prefix_exact_matches = 0
        prefix_checked = len(eval_parents)
        for m_s, m_l in zip(res_by_limit[32]["m1_list"], res_by_limit[2048]["m1_list"]):
            if m_s["sent_token_ids"] == m_l["sent_token_ids"][:10]:
                prefix_exact_matches += 1

        # 2. One-way natural text (total limit directly, NOT 3-turn allocation!).
        one_way_results: dict[str, dict[str, Any]] = {}
        p1_ow_prompts = [d6.build_one_way_text_prompt_a(p.agent_a_input()) for p in eval_parents]
        for total_lim, cname in ((32, "one_short"), (128, "one_mid128"), (512, "one_mid512"), (2048, "one_long")):
            print(f"[L6] starting {cname} (limit={total_lim}, bs={batch_size})", flush=True)
            gen_ow = generate_batch_text(model, tok, p1_ow_prompts, total_lim, use_chat, batch_size=batch_size)
            sc_ow = score_b_queries_text(
                model, tok, eval_parents, q_by_p, eval_bundle.answer_keys, btn_ids, use_chat,
                one_way_texts=[m["received_text"] for m in gen_ow], batch_size=max(4, batch_size // 2),
            )
            torch.cuda.empty_cache()
            print(f"[L6] done {cname}: acc={sc_ow['accuracy']:.4f}, vram={torch.cuda.max_memory_allocated()/(1024**2):.1f}MiB", flush=True)
            recovered = sum(
                int(fe.recover_one_way_target_part(m["received_text"], p.g).value == eval_bundle.answer_keys[p.parent_id].target_part)
                for p, m in zip(eval_parents, gen_ow)
            )
            for p, m in zip(eval_parents, gen_ow):
                ex_id = f"l6_{p.parent_id}_{cname}"
                all_messages.append(
                    ph.make_study6_message_record(
                        run_id=run_id, experiment="L6", parent=p, condition=cname,
                        exchange_id=ex_id, message_id=f"{ex_id}_m1", turn=1,
                        sender="A", receiver="B", medium="text",
                        model_revision=meta["model_revision"], tokenizer_revision=meta["model_revision"],
                        decoding_settings={"do_sample": False, "use_chat": use_chat},
                        sender_private_inputs=["s", "f"], sender_visible_messages=[],
                        receiver_private_inputs=["g"], receiver_visible_messages=[f"{ex_id}_m1"],
                        seed=L6_EVAL_SEED,
                        total_token_limit=total_lim, is_one_way=True,
                        generated_tokens=m["generated_tokens"], sent_tokens=m["sent_tokens"],
                        received_tokens=m["received_tokens"], reached_limit=m["reached_limit"],
                        stop_reason=m["stop_reason"], receiver_truncated=m["receiver_truncated"],
                        sent_text=m["sent_text"], received_text=m["received_text"],
                        utf8_bytes=m["utf8_bytes"], token_id_bytes=m["token_id_bytes"],
                        wire_bytes=m["utf8_bytes"], forward_calls=1, elapsed_ms=m["elapsed_ms"],
                    )
                )
            for tr in sc_ow["trials"]:
                all_trials.append(
                    ph.make_study6_trial_record(
                        run_id=run_id, experiment="L6", parent=parent_map[tr["parent_id"]],
                        question_id=tr["question_id"], train_seed=L6_EVAL_SEED, condition=cname,
                        message_id=f"l6_{tr['parent_id']}_{cname}_m1", model_revision=meta["model_revision"],
                        yes_button=tr["yes_button"], predicted_button=tr["predicted_button"],
                        score_yes=tr["score_yes"], score_no=tr["score_no"], p_yes=tr["p_yes"],
                        correct_button_after_scoring=tr["correct_button"],
                    )
                )
            one_way_results[cname] = {"parent_scores": sc_ow["parent_scores"], "accuracy": sc_ow["accuracy"]}
            cond_summaries[cname] = {
                "condition": cname,
                "total_token_limit": total_lim,
                "turn_limit": total_lim,
                "accuracy": round(sc_ow["accuracy"], 6),
                "mean_sent_tokens": round(sum(m["sent_tokens"] for m in gen_ow) / len(eval_parents), 4),
                "mean_utf8_bytes": round(sum(m["utf8_bytes"] for m in gen_ow) / len(eval_parents), 2),
                "mean_token_id_bytes": round(sum(m["token_id_bytes"] for m in gen_ow) / len(eval_parents), 2),
                "reached_limit_rate": round(sum(int(m["reached_limit"]) for m in gen_ow) / len(eval_parents), 6),
                "blind_target_part_recovery_rate": round(recovered / len(eval_parents), 6),
            }

        # 3. Lossless deterministic Japanese full description (upper-bound receiver reading check).
        full_jp = [d6.build_structured_japanese_full_a(p.agent_a_input()) for p in eval_parents]
        sc_full_jp = score_b_queries_text(
            model, tok, eval_parents, q_by_p, eval_bundle.answer_keys, btn_ids, use_chat,
            one_way_texts=full_jp, batch_size=batch_size,
        )
        full_jp_recovered = sum(
            int(fe.recover_one_way_target_part(txt, p.g).value == eval_bundle.answer_keys[p.parent_id].target_part)
            for p, txt in zip(eval_parents, full_jp)
        )
        cond_summaries["one_way_structured_full"] = {
            "condition": "one_way_structured_full",
            "accuracy": round(sc_full_jp["accuracy"], 6),
            "mean_utf8_bytes": round(sum(len(t.encode("utf-8")) for t in full_jp) / len(eval_parents), 2),
            "blind_target_part_recovery_rate": round(full_jp_recovered / len(eval_parents), 6),
        }

        # 4. Staged oracle completions (T41): inject s, then s+g(s), then s+g(s)+f(g(s)).
        for n_or, cname in ((1, "oracle_m1"), (2, "oracle_m1_m2"), (3, "oracle_m1_m2_m3")):
            print(f"[L6] starting {cname} (oracle_turns={n_or}, bs={batch_size})", flush=True)
            res_or = _run_three_turn_text_condition(
                model, tok, eval_parents, q_by_p, eval_bundle.answer_keys, btn_ids, use_chat,
                2048, cname, batch_size=batch_size, oracle_turns=n_or,
            )
            torch.cuda.empty_cache()
            print(f"[L6] done {cname}: acc={res_or['accuracy']:.4f}, vram={torch.cuda.max_memory_allocated()/(1024**2):.1f}MiB", flush=True)
            cond_summaries[cname] = {
                k: v for k, v in res_or.items()
                if k not in ("parent_scores", "parent_tokens", "parent_facts", "trials", "message_records", "m1_list", "m2_list", "m3_list")
            }

        # 5. Mixed-media conditions (T40) using frozen H6 seed 0 adapters (zero-shot transfer noted explicitly!).
        mixed_ckpt = h6_dir / "checkpoints" / "main_seed0.pt"
        mixed_summaries: dict[str, Any] = {}
        if mixed_ckpt.is_file():
            mixed_summaries = _run_mixed_media_with_aligned_role(
                model=model,
                tok=tok,
                eval_parents=eval_parents,
                q_by_p=q_by_p,
                answer_keys=eval_bundle.answer_keys,
                btn_ids=btn_ids,
                use_chat=use_chat,
                m1_long_list=res_by_limit[2048]["m1_list"],
                ckpt_path=mixed_ckpt,
                batch_size=batch_size,
            )

        peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024**2))

    # Write L6.csv joined strictly with H6 parent scores on identical parent IDs.
    l6_values = {
        "latent": h6_scores["latent_main"],
        "short": res_by_limit[32]["parent_scores"],
        "long": res_by_limit[2048]["parent_scores"],
        "short_tokens": res_by_limit[32]["parent_tokens"],
        "long_tokens": res_by_limit[2048]["parent_tokens"],
        "short_facts": res_by_limit[32]["parent_facts"],
        "long_facts": res_by_limit[2048]["parent_facts"],
        "one_latent": h6_scores["one_latent_ow48"],
        "one_long": one_way_results["one_long"]["parent_scores"],
    }
    integrity = ph.check_trial_message_integrity(all_trials, all_messages, require_full_chain=True)
    if not integrity["passed"]:
        raise AssertionError(f"L6 trial->message integrity check failed: {integrity}")
    ph.write_l6_csv(out_dir / "L6.csv", eval_parents, l6_values)
    ph.write_and_validate_records(out_dir / "messages.jsonl", all_messages)
    ph.write_and_validate_records(out_dir / "trials.jsonl", all_trials)

    # Extra paired bootstrap CIs (including mixed and oracle deltas).
    extra_diffs = {
        "latent_gain_duplex_minus_oneway": [
            l6_values["latent"][pid] - l6_values["one_latent"][pid] for pid in eval_pids
        ],
        "text_long_gain_duplex_minus_oneway": [
            l6_values["long"][pid] - l6_values["one_long"][pid] for pid in eval_pids
        ],
        "interaction": [
            (l6_values["latent"][pid] - l6_values["one_latent"][pid])
            - (l6_values["long"][pid] - l6_values["one_long"][pid])
            for pid in eval_pids
        ],
    }
    if "mixed_reply_text" in mixed_summaries:
        extra_diffs["mixed_reply_text_minus_long"] = [
            mixed_summaries["mixed_reply_text"]["parent_scores"][pid] - l6_values["long"][pid] for pid in eval_pids
        ]
    if "mixed_reply_latent" in mixed_summaries:
        extra_diffs["mixed_reply_latent_minus_long"] = [
            mixed_summaries["mixed_reply_latent"]["parent_scores"][pid] - l6_values["long"][pid] for pid in eval_pids
        ]
    extra_ci = paired_bootstrap_ci(extra_diffs, eval_strata)

    mixed_summary_clean = {
        k: {mk: mv for mk, mv in v.items() if mk != "parent_scores"}
        for k, v in mixed_summaries.items()
    }
    summary = {
        "run_id": run_id,
        "prereg_config_path": str(prereg_json_path),
        "prereg_config_sha256": prereg_json_sha,
        "prereg_md_path": str(prereg_md_path),
        "prereg_md_sha256": prereg_md_sha,
        "model_meta": meta,
        "env": get_env_metadata(),
        "eval_parents_count": len(eval_parents),
        "effective_l6_batch_size": batch_size,
        "out_dir": str(out_dir),
        "reviewer_kind": fe.REVIEWER_KIND,
        "extractor_version": extractor_version,
        "prefix_truncation_consistency_m1_10_vs_682": {
            "exact_matches": prefix_exact_matches,
            "total": prefix_checked,
            "rate": round(prefix_exact_matches / max(1, prefix_checked), 6),
        },
        "conditions": cond_summaries,
        "mixed_media": mixed_summary_clean,
        "referential_integrity": integrity,
        "extra_paired_bootstrap": extra_ci,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
    }
    write_json(out_dir / "l6_summary.json", summary)
    print(
        json.dumps(
            {
                "short_acc": cond_summaries["short"]["accuracy"],
                "long_acc": cond_summaries["long"]["accuracy"],
                "one_long_acc": cond_summaries["one_long"]["accuracy"],
                "full_jp_acc": cond_summaries["one_way_structured_full"]["accuracy"],
                "oracle_m1_m2_m3_acc": cond_summaries["oracle_m1_m2_m3"]["accuracy"],
                "prefix_match_rate": summary["prefix_truncation_consistency_m1_10_vs_682"]["rate"],
                "elapsed_s": summary["total_elapsed_s"],
                "peak_vram_mib": summary["peak_vram_mib"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_mixed_media_with_aligned_role(
    model: nn.Module,
    tok: Any,
    eval_parents: Sequence[d6.ParentCase],
    q_by_p: Mapping[str, Sequence[d6.PostCommQuestion]],
    answer_keys: Mapping[str, d6.AnswerKey],
    btn_ids: Mapping[str, int],
    use_chat: bool,
    m1_long_list: Sequence[Mapping[str, Any]],
    ckpt_path: Path,
    batch_size: int,
) -> dict[str, Any]:
    """Run T40 mixed-media conditions with unified user-role query affixes and safe sub_bs."""
    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    (a1, a2, a3), ck = _load_h6_seed0_adapters(ckpt_path, device)
    layers = list(ck["layers_0based"])
    main_pos = list(ck["main_pos_0based"])
    slot_id = int(ck["slot_token_id"])
    tail16 = [slot_id] * ph.TAIL_SLOTS
    embed_layer = get_embed_layer(model)
    model_dtype = embed_layer.weight.dtype
    pad_embed = embed_layer.weight[pad_id].detach()
    lm_head_ab = torch.stack(
        [get_lm_head_weight(model)[btn_ids["A"]], get_lm_head_weight(model)[btn_ids["B"]]], dim=0
    )
    mixed_summaries: dict[str, Any] = {}

    # 5a. mixed_reply_text: m1(latent) -> m2(text, lim=682) -> m3(latent) -> B(g, e1, e3, q)
    with torch.no_grad():
        m1_seqs = [
            embed_layer(
                torch.tensor(
                    _encode_no_special(
                        tok,
                        _apply_chat_prefix(tok, d6.build_turn1_prompt_a(p.agent_a_input(), "latent"), use_chat),
                    )
                    + tail16,
                    dtype=torch.long,
                    device=device,
                )
            )
            for p in eval_parents
        ]
        m1_list_t = []
        for st in range(0, len(eval_parents), batch_size):
            sub = m1_seqs[st : st + batch_size]
            lens = [int(s.shape[0]) for s in sub]
            x, mk = _pad_and_mask_embeds(sub, pad_embed)
            hs = _forward_decoder_hidden(model, x, mk, use_grad=False)
            m1_list_t.append(_extract_unpadded_tail_states(hs, lens, layers, main_pos))
        e1_all = a1(torch.cat(m1_list_t, dim=0), model_dtype)

        b2_prefixes = [
            d6.build_turn2_prompt_b(p.agent_b_input(), "latent", None, precommitted=False)
            for p in eval_parents
        ]
        m2_txt_res = generate_batch_text_with_latent_prefix(
            model, tok, b2_prefixes, e1_all, turn_limit=682, use_chat=use_chat, batch_size=batch_size
        )
        m3_list_t = []
        for st in range(0, len(eval_parents), batch_size):
            sub_p = eval_parents[st : st + batch_size]
            sub_m2 = m2_txt_res[st : st + batch_size]
            seqs = [
                embed_layer(
                    torch.tensor(
                        _encode_no_special(
                            tok,
                            _apply_chat_prefix(
                                tok, d6.build_turn3_prompt_a(p.agent_a_input(), "text", m2r["received_text"]), use_chat
                            ),
                        )
                        + tail16,
                        dtype=torch.long,
                        device=device,
                    )
                )
                for p, m2r in zip(sub_p, sub_m2)
            ]
            lens = [int(s.shape[0]) for s in seqs]
            x, mk = _pad_and_mask_embeds(seqs, pad_embed)
            hs = _forward_decoder_hidden(model, x, mk, use_grad=False)
            m3_list_t.append(_extract_unpadded_tail_states(hs, lens, layers, main_pos))
        e3_all = a3(torch.cat(m3_list_t, dim=0), model_dtype)

        mrt_correct: dict[str, int] = {p.parent_id: 0 for p in eval_parents}
        mrt_q_count: dict[str, int] = {p.parent_id: 0 for p in eval_parents}
        for st, sub_p in iter_parent_subbatches(eval_parents, batch_size):
            seqs = []
            meta_q = []
            for ii, p in enumerate(sub_p):
                idx = st + ii
                for q in q_by_p[p.parent_id]:
                    pre_ids, post_ids = d6.build_b_query_token_affixes(tok, p.agent_b_input(), q, use_chat)
                    bp = embed_layer(torch.tensor(pre_ids, dtype=torch.long, device=device))
                    sf = embed_layer(torch.tensor(post_ids, dtype=torch.long, device=device))
                    seqs.append(torch.cat([bp, e1_all[idx], e3_all[idx], sf], dim=0))
                    truth = bool(answer_keys[p.parent_id].question_answers[q.question_id])
                    meta_q.append((p.parent_id, q.yes_button if truth else q.no_button))
            lens = [int(s.shape[0]) for s in seqs]
            x, mk = _pad_and_mask_embeds(seqs, pad_embed)
            hs = _forward_decoder_hidden(model, x, mk, use_grad=False)
            last_h = torch.stack([hs[-1][i, ln - 1, :] for i, ln in enumerate(lens)], dim=0)
            logits = F.linear(last_h.float(), lm_head_ab.float()).cpu().numpy()
            for i, (pid, cbtn) in enumerate(meta_q):
                pred = "A" if logits[i, 0] >= logits[i, 1] else "B"
                mrt_correct[pid] += int(pred == cbtn)
                mrt_q_count[pid] += 1
        assert all(v == 2 for v in mrt_q_count.values()), f"mixed_reply_text missed questions: {mrt_q_count}"
        mrt_scores = {pid: c / 2.0 for pid, c in mrt_correct.items()}
        mrt_t2_rec = sum(
            int(fe.extract2_turn2_bridge(m2r["received_text"], p.s, p.f).value == answer_keys[p.parent_id].target_bridge)
            for p, m2r in zip(eval_parents, m2_txt_res)
        )
        mixed_summaries["mixed_reply_text"] = {
            "accuracy": round(sum(mrt_scores.values()) / len(eval_parents), 6),
            "reply_text_mean_tokens": round(sum(m["sent_tokens"] for m in m2_txt_res) / len(eval_parents), 4),
            "reply_text_mean_utf8_bytes": round(sum(m["utf8_bytes"] for m in m2_txt_res) / len(eval_parents), 2),
            "reply_turn2_bridge_recovery_rate": round(mrt_t2_rec / len(eval_parents), 6),
            "query_role_mode": "aligned",
            "adapter_mode": "frozen_h6_seed0_zero_shot_transfer",
            "parent_scores": mrt_scores,
        }

    # 5b. mixed_reply_latent: m1(text, lim=682) -> m2(latent, 16) -> m3(text, lim=684) -> B(g, m1, m3, q)
    with torch.no_grad():
        m2_lat_list = []
        for st in range(0, len(eval_parents), batch_size):
            sub_p = eval_parents[st : st + batch_size]
            sub_m1 = m1_long_list[st : st + batch_size]
            seqs = [
                embed_layer(
                    torch.tensor(
                        _encode_no_special(
                            tok,
                            _apply_chat_prefix(
                                tok, d6.build_turn2_prompt_b(p.agent_b_input(), "text", m1r["received_text"]), use_chat
                            ),
                        )
                        + tail16,
                        dtype=torch.long,
                        device=device,
                    )
                )
                for p, m1r in zip(sub_p, sub_m1)
            ]
            lens = [int(s.shape[0]) for s in seqs]
            x, mk = _pad_and_mask_embeds(seqs, pad_embed)
            hs = _forward_decoder_hidden(model, x, mk, use_grad=False)
            m2_lat_list.append(_extract_unpadded_tail_states(hs, lens, layers, main_pos))
        e2_all = a2(torch.cat(m2_lat_list, dim=0), model_dtype)

        a3_prefixes = [d6.build_turn3_prompt_a(p.agent_a_input(), "latent", None) for p in eval_parents]
        m3_txt_res = generate_batch_text_with_latent_prefix(
            model, tok, a3_prefixes, e2_all, turn_limit=684, use_chat=use_chat, batch_size=batch_size
        )
        sc_mrl = score_b_queries_text(
            model, tok, eval_parents, q_by_p, answer_keys, btn_ids, use_chat,
            m1_texts=[m["received_text"] for m in m1_long_list],
            m3_texts=[m["received_text"] for m in m3_txt_res],
            batch_size=max(4, batch_size // 2),
        )
        mrl_t3_rec = sum(
            int(fe.extract2_turn3_part(m1r["received_text"], m3r["received_text"], p.g).value == answer_keys[p.parent_id].target_part)
            for p, m1r, m3r in zip(eval_parents, m1_long_list, m3_txt_res)
        )
        mixed_summaries["mixed_reply_latent"] = {
            "accuracy": round(sc_mrl["accuracy"], 6),
            "m3_text_mean_tokens": round(sum(m["sent_tokens"] for m in m3_txt_res) / len(eval_parents), 4),
            "m3_text_mean_utf8_bytes": round(sum(m["utf8_bytes"] for m in m3_txt_res) / len(eval_parents), 2),
            "turn3_part_recovery_rate": round(mrl_t3_rec / len(eval_parents), 6),
            "query_role_mode": "aligned",
            "adapter_mode": "frozen_h6_seed0_zero_shot_transfer_discrete_m3_blocks_backprop",
            "parent_scores": sc_mrl["parent_scores"],
        }
    return mixed_summaries


def _load_aligned_text_inputs(
    text_dir: Path, rescored_csv: Path, eval_pids: Sequence[str]
) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    """Load one CSV row and one long first message per evaluated parent, in H6 order."""
    import csv as _csv

    text_rows = {}
    with rescored_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in _csv.DictReader(f):
            pid = row["parent_id"]
            if pid in text_rows:
                raise ValueError(f"L6 再採点CSVで親ID {pid} が重複しています。")
            text_rows[pid] = row
    if set(text_rows) != set(eval_pids):
        raise ValueError("H6_aligned と L6 再採点CSVの parent_id 集合が一致しません。")

    m1_long_by_pid = {}
    with (text_dir / "messages.jsonl").open(encoding="utf-8") as f:
        for line in f:
            msg = json.loads(line)
            if msg["condition"] != "long" or int(msg["turn"]) != 1:
                continue
            pid = msg["parent_id"]
            if pid in m1_long_by_pid:
                raise ValueError(f"親ID {pid} の long 条件の初回送信が重複しています。")
            m1_long_by_pid[pid] = {"received_text": msg["received_text"]}
    for pid in eval_pids:
        if pid not in m1_long_by_pid:
            raise ValueError(f"親ID {pid} の long 条件の初回送信がありません。")
    return text_rows, [m1_long_by_pid[pid] for pid in eval_pids]


def cmd_aligned_from_text(args: argparse.Namespace) -> int:
    """Build L6_aligned by pairing H6_aligned latent scores with saved L6 text results + aligned mixed runs."""
    from scripts import paired_analysis as _pa

    set_offline_env()
    h6_dir = Path(args.h6_dir)
    text_dir = Path(args.reuse_text_dir)
    out_dir = Path(args.out_dir)
    if out_dir.resolve() == (ROOT / "results" / "L6").resolve() or (out_dir / "L6_aligned.csv").exists():
        raise RuntimeError(f"既存の出力先 {out_dir} への上書きは禁止されています。")

    prereg_json_path = Path(args.prereg_config)
    prereg_md_path = Path(args.prereg_md)
    cfg_data = json.loads(prereg_json_path.read_text(encoding="utf-8"))
    prereg_json_sha = sha256_file(prereg_json_path)
    prereg_md_sha = sha256_file(prereg_md_path)

    verify_h6_source_for_l6(
        h6_dir,
        ckpt_path=h6_dir / "checkpoints" / "main_seed0.pt",
        expected_prereg_config_sha256=prereg_json_sha,
        expected_prereg_md_sha256=prereg_md_sha,
    )

    h6_scores = json.loads((h6_dir / "h6_parent_scores.json").read_text(encoding="utf-8"))
    eval_pids: list[str] = list(h6_scores["eval_parent_ids"])
    eval_strata: list[str] = list(h6_scores["eval_strata"])
    eval_bundle = d6.load_bundle_from_dir(DATA_DIR, "eval_h6", d6.DEFAULT_SEEDS["eval_h6"])
    parent_map = {p.parent_id: p for p in eval_bundle.parents}
    eval_parents = [parent_map[pid] for pid in eval_pids]
    q_by_p: dict[str, list[d6.PostCommQuestion]] = {}
    for q in eval_bundle.questions:
        if q.kind in ("subset", "complement"):
            q_by_p.setdefault(q.parent_id, []).append(q)

    # Resolve messages.jsonl directory and explicit or default v2-rescored CSV BEFORE GPU/model load.
    rescored_csv = resolve_rescored_csv_path(text_dir, getattr(args, "rescored_csv", None))
    text_rows, m1_long_list = _load_aligned_text_inputs(text_dir, rescored_csv, eval_pids)

    model_key = cfg_data["model_key"]
    use_chat = bool(cfg_data["use_chat"])
    batch_size = int(args.batch_size)
    t_all = time.perf_counter()

    with gpu_lock(label="study6_aligned", timeout_seconds=2400.0):
        torch.cuda.reset_peak_memory_stats()
        tok = load_tokenizer(model_key)
        model, _, meta = load_causal_lm(model_key, device="cuda", dtype="bfloat16", freeze_params=True)
        model.eval()
        btn_ids = resolve_button_token_ids(tok, ("A", "B"))
        mixed = _run_mixed_media_with_aligned_role(
            model=model,
            tok=tok,
            eval_parents=eval_parents,
            q_by_p=q_by_p,
            answer_keys=eval_bundle.answer_keys,
            btn_ids=btn_ids,
            use_chat=use_chat,
            m1_long_list=m1_long_list,
            ckpt_path=h6_dir / "checkpoints" / "main_seed0.pt",
            batch_size=batch_size,
        )
        peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024**2))

    l6_values = {
        "latent": h6_scores["latent_main"],
        "short": {pid: float(text_rows[pid]["short"]) for pid in eval_pids},
        "long": {pid: float(text_rows[pid]["long"]) for pid in eval_pids},
        "short_tokens": {pid: float(text_rows[pid]["short_tokens"]) for pid in eval_pids},
        "long_tokens": {pid: float(text_rows[pid]["long_tokens"]) for pid in eval_pids},
        "short_facts": {pid: float(text_rows[pid]["short_facts"]) for pid in eval_pids},
        "long_facts": {pid: float(text_rows[pid]["long_facts"]) for pid in eval_pids},
        "one_latent": h6_scores["one_latent_ow48"],
        "one_long": {pid: float(text_rows[pid]["one_long"]) for pid in eval_pids},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "L6_aligned.csv"
    ph.write_l6_csv(csv_path, eval_parents, l6_values)
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        pa_report = _pa.analyse(f, "L6")
    write_json(out_dir / "paired_analysis_L6_aligned.json", pa_report)

    extra_diffs = {
        "mixed_reply_text_minus_long": [
            mixed["mixed_reply_text"]["parent_scores"][pid] - l6_values["long"][pid] for pid in eval_pids
        ],
        "mixed_reply_latent_minus_long": [
            mixed["mixed_reply_latent"]["parent_scores"][pid] - l6_values["long"][pid] for pid in eval_pids
        ],
    }
    extra_ci = paired_bootstrap_ci(extra_diffs, eval_strata)
    mixed_clean = {k: {mk: mv for mk, mv in v.items() if mk != "parent_scores"} for k, v in mixed.items()}
    summary = {
        "run_id": f"{cfg_data['run_id_l6']}_aligned",
        "query_role_mode": "aligned",
        "extractor_version": fe.EXTRACTOR_VERSION_V2,
        "reused_messages_dir": str(text_dir),
        "reused_text_source": str(rescored_csv),
        "h6_aligned_source": str(h6_dir),
        "prereg_config_sha256": prereg_json_sha,
        "prereg_md_sha256": prereg_md_sha,
        "model_meta": meta,
        "eval_parents_count": len(eval_parents),
        "paired_analysis_candidate": pa_report["candidate"],
        "paired_analysis": pa_report,
        "mixed_media": mixed_clean,
        "extra_paired_bootstrap": extra_ci,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
    }
    write_json(out_dir / "l6_aligned_summary.json", summary)
    print(json.dumps({"candidate": pa_report["candidate"], "means": pa_report["means"], "mixed_media": mixed_clean, "elapsed_s": summary["total_elapsed_s"], "peak_vram_mib": summary["peak_vram_mib"]}, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="L6 natural-text, mixed-media, and oracle experiment runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe-dev")
    p_probe.add_argument("--model", default="QWEN_05B")
    p_probe.add_argument("--use-chat", action="store_true")

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--prereg-config", required=True)
    p_eval.add_argument("--prereg-md", default=str(ROOT / "records" / "preregistration_H6_L6.md"))
    p_eval.add_argument("--h6-dir", default=str(ROOT / "results" / "H6_aligned"))
    p_eval.add_argument("--out-dir", default=str(ROOT / "results" / "L6_v2"))
    p_eval.add_argument("--extractor-version", default=fe.EXTRACTOR_VERSION_V2)
    p_eval.add_argument("--batch-size-override", type=int, default=None)

    p_al = sub.add_parser("aligned-from-text")
    p_al.add_argument("--prereg-config", required=True)
    p_al.add_argument("--prereg-md", default=str(ROOT / "records" / "preregistration_H6_L6.md"))
    p_al.add_argument("--h6-dir", default=str(ROOT / "results" / "H6_aligned"))
    p_al.add_argument("--reuse-text-dir", default=str(ROOT / "results" / "L6"))
    p_al.add_argument("--rescored-csv", default=None, help="Path to rescored L6 CSV file or rescore output directory.")
    p_al.add_argument("--out-dir", default=str(ROOT / "results" / "L6_aligned"))
    p_al.add_argument("--batch-size", type=int, default=8)

    args = parser.parse_args(argv)
    if args.cmd == "probe-dev":
        return cmd_probe_dev(args)
    if args.cmd == "aligned-from-text":
        return cmd_aligned_from_text(args)
    return cmd_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())

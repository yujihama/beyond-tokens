"""GPU runner for Study 5 L5 (T21-T28): length limits, truncation checks, equal-token controls, blind extractors."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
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
    load_causal_lm,
    load_tokenizer,
    make_message_record,
    make_trial_record,
    set_offline_env,
    write_json,
)
from experiments.study5 import data_h5_l5 as d5
from experiments.study5 import l5_pipeline as l5p
from experiments.study5 import l5_text as t5
from experiments.study5.run_h5 import (
    DATA_DIR,
    _two_row_logits,
    build_receiver_post_ids,
    format_chat_user_prefix_and_suffix,
    select_stratified_eval_pairs,
    sha256_file,
    verify_single_digit_tokens,
)

OUT_DIR = ROOT / "results" / "L5"
DEFAULT_EVAL_OUT_DIR = ROOT / "results" / "L5_v3"
H5_OUT_DIR = ROOT / "results" / "H5"
PROTOCOL_VERSION = "l5_v1"


def sha256_lf_normalized(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def validate_l5_eval_args(extractor_version: str, out_dir: Path) -> None:
    """Reject legacy v1 extractor or overwriting existing results/L5 primary outputs."""
    if extractor_version == l5p.L5_EXTRACTOR_V1:
        raise RuntimeError(
            "l5_auto_blind_v1 は主集計記録版のため新規実行できません。"
            "l5_auto_blind_v3（既定）または l5_auto_blind_v2 を指定してください。"
        )
    if extractor_version not in (l5p.L5_EXTRACTOR_V2, l5p.L5_EXTRACTOR_V3):
        raise ValueError(f"未知の extractor_version です: {extractor_version!r}")
    resolved = Path(out_dir).resolve()
    if resolved == OUT_DIR.resolve():
        raise RuntimeError(
            "既存主集計ディレクトリ results/L5 への出力は禁止されています。別の --out-dir を指定してください。"
        )
    if (resolved / "L5.csv").exists() or (resolved / "l5_summary.json").exists():
        raise RuntimeError(
            f"出力先 {resolved} には既に L5.csv または l5_summary.json が存在します。上書きを拒否しました。"
        )


def verify_prereg_matches_h5(prereg_json: Path, h5_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Verify prereg_config.json against h5_summary BEFORE loading eval_pairs or GPU.

    Tolerates pure LF/CRLF line-ending differences (recording both raw and LF hashes),
    while rejecting any content mismatch (token limits, eval pair counts, model revision,
    prereg_md_sha256, or non-newline SHA difference).
    """
    prereg_json = Path(prereg_json)
    raw_bytes = prereg_json.read_bytes()
    raw_cfg_sha = hashlib.sha256(raw_bytes).hexdigest()
    lf_bytes = raw_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    lf_cfg_sha = hashlib.sha256(lf_bytes).hexdigest()
    crlf_cfg_sha = hashlib.sha256(lf_bytes.replace(b"\n", b"\r\n")).hexdigest()

    prereg_cfg = json.loads(raw_bytes.decode("utf-8"))
    prereg_md = ROOT / prereg_cfg["prereg_md_path"]
    raw_md_sha = sha256_file(prereg_md)
    lf_md_sha = sha256_lf_normalized(prereg_md)

    if prereg_cfg.get("prereg_md_sha256"):
        if raw_md_sha != prereg_cfg["prereg_md_sha256"] and lf_md_sha != prereg_cfg["prereg_md_sha256"]:
            raise ValueError("records/preregistration_H5_L5.md の SHA-256 が一致しません。")
    if h5_summary.get("prereg_md_sha256") and prereg_cfg.get("prereg_md_sha256"):
        if h5_summary["prereg_md_sha256"] != prereg_cfg["prereg_md_sha256"]:
            raise ValueError("prereg_md_sha256 が H5 集計と不一致です。")

    # Content-level verification against h5_summary.
    if int(prereg_cfg["eval_pairs_total"]) != int(h5_summary["eval_pairs_count"]):
        raise ValueError(
            f"評価対数が H5 集計と不一致です: {prereg_cfg['eval_pairs_total']} != {h5_summary['eval_pairs_count']}"
        )
    if int(prereg_cfg["eval_pairs_per_stratum"]) != int(h5_summary["eval_pairs_per_stratum"]):
        raise ValueError(
            f"層別評価対数が H5 集計と不一致です: {prereg_cfg['eval_pairs_per_stratum']} != {h5_summary['eval_pairs_per_stratum']}"
        )
    if str(prereg_cfg["model_revision"]) != str(h5_summary["model"]["model_revision"]):
        raise ValueError(
            f"model_revision が H5 集計と不一致です: {prereg_cfg['model_revision']} != {h5_summary['model']['model_revision']}"
        )
    for limit_key in ("l5_long_limit", "l5_specified_long_limit"):
        if limit_key in h5_summary and int(prereg_cfg[limit_key]) != int(h5_summary[limit_key]):
            raise ValueError(f"{limit_key} が H5 集計と不一致です。")

    h5_cfg_sha = str(h5_summary.get("prereg_config_sha256", ""))
    exact_raw_match = raw_cfg_sha == h5_cfg_sha
    newline_diff_only = (not exact_raw_match) and (h5_cfg_sha in (lf_cfg_sha, crlf_cfg_sha))
    if not exact_raw_match and not newline_diff_only:
        raise ValueError(
            f"prereg_config.json の SHA-256 が改行差を超えて H5 集計と不一致です: "
            f"raw={raw_cfg_sha}, lf={lf_cfg_sha}, crlf={crlf_cfg_sha}, h5={h5_cfg_sha}"
        )
    return {
        "raw_config_sha256": raw_cfg_sha,
        "lf_config_sha256": lf_cfg_sha,
        "h5_recorded_config_sha256": h5_cfg_sha,
        "exact_raw_match": exact_raw_match,
        "newline_diff_only": newline_diff_only,
        "raw_md_sha256": raw_md_sha,
        "lf_md_sha256": lf_md_sha,
        "prereg_cfg": prereg_cfg,
    }


def generate_batched_greedy(
    model,
    tokenizer,
    sender_rows: Sequence[Mapping[str, Any]],
    mode: str,
    max_new_tokens: int,
    batch_size: int = 16,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Deterministic greedy left-padded batched generation with exact token accounting."""
    import torch

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    results: list[dict[str, Any]] = []

    prompts = [format_chat_user_prefix_and_suffix(tokenizer, t5.build_sender_prompt(r["roads"], mode)) for r in sender_rows]
    # Audit zero leakage on the raw sender prompt prior to chat wrapping.
    for r in sender_rows:
        d5.audit_no_leak_in_sender_prompt(t5.build_sender_prompt(r["roads"], mode), forbidden_values=[r["world_id"]])

    try:
        with torch.inference_mode():
            for st in range(0, len(prompts), batch_size):
                batch_p = prompts[st:st + batch_size]
                batch_r = sender_rows[st:st + batch_size]
                enc = tokenizer(batch_p, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                in_len = int(enc["input_ids"].shape[1])
                t0 = time.perf_counter()
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_id,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(batch_p)
                for bi, row in enumerate(batch_r):
                    seq = gen[bi, in_len:].tolist()
                    # Trim padding / tokens after first EOS.
                    eos_pos = None
                    for idx, tid in enumerate(seq):
                        if tid == eos_id:
                            eos_pos = idx
                            break
                    if eos_pos is not None:
                        body_ids = seq[:eos_pos]
                        gen_len = eos_pos + 1
                        reached_limit = False
                        stop_reason = "eos"
                    else:
                        # Strip trailing pad tokens if batch finished via another sequence's EOS? No, generate pads with pad_id only after eos_id.
                        body_ids = seq
                        gen_len = len(seq)
                        reached_limit = len(seq) >= max_new_tokens
                        stop_reason = "length" if reached_limit else "eos"
                    text = tokenizer.decode(body_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    results.append({
                        "world_id": row["world_id"],
                        "mode": mode,
                        "limit": max_new_tokens,
                        "body_token_ids": body_ids,
                        "generated_tokens": gen_len,
                        "sent_tokens": len(body_ids),
                        "reached_limit": reached_limit,
                        "stop_reason": stop_reason,
                        "text": text,
                        "elapsed_ms": round(elapsed_ms, 2),
                    })
    finally:
        tokenizer.padding_side = orig_padding_side
    return results


def slice_gen_to_limit(rec: Mapping[str, Any], tokenizer, limit: int) -> dict[str, Any]:
    """Slice a long greedy generation to its first `limit` body tokens."""
    orig_ids = list(rec["body_token_ids"])
    if len(orig_ids) > limit:
        sliced = orig_ids[:limit]
        reached = True
        stop_reason = "length"
    elif len(orig_ids) == limit and rec["reached_limit"]:
        sliced = orig_ids
        reached = True
        stop_reason = "length"
    else:
        sliced = orig_ids
        reached = False
        stop_reason = rec["stop_reason"]
    text = tokenizer.decode(sliced, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return {
        "world_id": rec["world_id"],
        "mode": rec["mode"],
        "limit": limit,
        "body_token_ids": sliced,
        "generated_tokens": len(sliced),
        "sent_tokens": len(sliced),
        "reached_limit": reached,
        "stop_reason": stop_reason,
        "text": text,
    }


def score_receiver_with_texts(
    model,
    tokenizer,
    texts_by_wid: Mapping[str, str],
    q_rows: Sequence[Mapping[str, Any]],
    key_rows: Sequence[Mapping[str, Any]],
    tok0: int,
    tok1: int,
    batch_size: int = 16,
    device: str = "cuda",
    max_input_tokens: int = 3072,
) -> tuple[list[dict[str, Any]], int]:
    """Score receiver B on received text messages with 2-row lm_head; track truncation count."""
    import torch

    ans_by_q = {a["question_id"]: a for k in key_rows for a in k["answers"]}
    meta_by_w = {k["world_id"]: k for k in key_rows}
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    prompts = []
    meta = []
    truncated_cnt = 0
    for qr in q_rows:
        ids = build_receiver_post_ids(
            tokenizer, qr["area"], qr["question"], qr["buttons"], include_text=texts_by_wid[qr["world_id"]]
        )
        was_trunc = False
        if len(ids) > max_input_tokens:
            ids = ids[:max_input_tokens]
            truncated_cnt += 1
            was_trunc = True
        prompts.append(ids)
        meta.append((qr, ans_by_q[qr["question_id"]], meta_by_w[qr["world_id"]], was_trunc, len(ids)))

    preds: list[dict[str, Any]] = []
    with torch.inference_mode():
        for st in range(0, len(prompts), batch_size):
            bseqs = prompts[st:st + batch_size]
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
                qr, ans, wm, was_trunc, in_tok_len = meta[st + bi]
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
                    "receiver_truncated": was_trunc,
                    "receiver_input_tokens": in_tok_len,
                })
    return preds, truncated_cnt


def mode_dev():
    """Inspect a small batch of dev_pairs generations & blind-extractor outputs for manual audit."""
    import torch

    set_offline_env()
    ds = d5.read_dataset(DATA_DIR)
    sp = ds["splits"]["dev_pairs"]
    sample_pairs = sp["pairs"][:4]
    sel_w = {w for p in sample_pairs for w in (p["member_1_world_id"], p["member_2_world_id"])}
    senders = [s for s in sp["sender_A"] if s["world_id"] in sel_w]
    s_by_w = {s["world_id"]: s for s in senders}

    with gpu_lock("study5_l5_dev"):
        tokenizer = load_tokenizer("QWEN_15B")
        model, _, _ = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        gens_free = generate_batched_greedy(model, tokenizer, senders, "free", 512, batch_size=8)
        gens_spec = generate_batched_greedy(model, tokenizer, senders, "specified", 512, batch_size=8)
        torch.cuda.empty_cache()

    samples = []
    for mode_name, gens in (("free", gens_free), ("specified", gens_spec)):
        for g in gens[:4]:
            rev = l5p.review_received_text_blind(g["text"], gold_roads=s_by_w[g["world_id"]]["roads"])
            samples.append({
                "mode": mode_name,
                "world_id": g["world_id"],
                "sent_tokens": g["sent_tokens"],
                "reached_limit": g["reached_limit"],
                "stop_reason": g["stop_reason"],
                "text_excerpt": g["text"][:400],
                "fact_review": rev,
            })
    write_json(OUT_DIR / "dev_samples.json", {
        "reviewer_mode": "automated_extractors_not_human",
        "samples": samples,
    })
    print(json.dumps(samples, ensure_ascii=False, indent=2))


def mode_eval(args):
    """Run versioned L5 evaluation using the EXACT same eval_pairs subset as H5."""
    extractor_version = str(args.extractor_version)
    out_dir = Path(args.out_dir)
    validate_l5_eval_args(extractor_version, out_dir)

    prereg_json = Path(args.prereg)
    h5_summary = json.loads((H5_OUT_DIR / "h5_summary.json").read_text(encoding="utf-8"))
    prereg_check = verify_prereg_matches_h5(prereg_json, h5_summary)
    prereg_cfg = prereg_check["prereg_cfg"]
    actual_md_sha = prereg_check["raw_md_sha256"]
    actual_cfg_sha = prereg_check["raw_config_sha256"]

    import torch

    # Load H5 parent scores (`latent` = H5 main) so L5 pairs map 1-to-1 with H5!
    import csv
    h5_latent_by_parent: dict[str, tuple[str, float]] = {}
    with (H5_OUT_DIR / "H5.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            h5_latent_by_parent[row["parent_id"]] = (row["stratum"], float(row["main"]))

    set_offline_env()
    ds = d5.read_dataset(DATA_DIR)
    sp = ds["splits"]["eval_pairs"]
    pairs_per_stratum = int(prereg_cfg["eval_pairs_per_stratum"])
    selected_pairs = select_stratified_eval_pairs(sp["pairs"], pairs_per_stratum)
    sel_pids = sorted(p["parent_id"] for p in selected_pairs)
    if sel_pids != sorted(h5_latent_by_parent.keys()):
        raise ValueError("L5 と H5 の評価親事例集合が一致しません。")

    sel_wids = {w for p in selected_pairs for w in (p["member_1_world_id"], p["member_2_world_id"])}
    ev_senders = sorted([s for s in sp["sender_A"] if s["world_id"] in sel_wids], key=lambda x: x["world_id"])
    ev_s_by_w = {s["world_id"]: s for s in ev_senders}
    ev_extra_q = [q for q in sp["receiver_B"] if q["world_id"] in sel_wids and q["question_type"] == "extra"]
    ev_basic_q = [q for q in sp["receiver_B"] if q["world_id"] in sel_wids and q["question_type"] == "basic"]
    ev_all_q = ev_extra_q + ev_basic_q
    ev_keys = [k for k in sp["answer_key"] if k["world_id"] in sel_wids]
    ev_key_by_w = {k["world_id"]: k for k in ev_keys}

    t_all = time.perf_counter()
    max_new_long = int(prereg_cfg.get("l5_long_limit", 2048))
    gen_bs = int(prereg_cfg.get("l5_gen_batch_size", 16))
    t24_count = int(prereg_cfg.get("l5_t24_regen_maps", 16))

    with gpu_lock("study5_l5_eval"):
        env_meta = get_env_metadata()
        tokenizer = load_tokenizer("QWEN_15B")
        tok0, tok1 = verify_single_digit_tokens(tokenizer)
        model, _, model_meta = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        torch.cuda.reset_peak_memory_stats()

        # T21-T22: Generate `free` at long limit (2048) once and slice 32/128/512.
        print(f"[l5_eval] generating free ({max_new_long}) for {len(ev_senders)} maps bs={gen_bs}...", flush=True)
        free_long = generate_batched_greedy(model, tokenizer, ev_senders, "free", max_new_long, batch_size=gen_bs)
        print(f"[l5_eval] free done ({time.perf_counter()-t_all:.1f}s); mean_tokens={np.mean([g['sent_tokens'] for g in free_long]):.1f}", flush=True)
        spec_long_lim = int(prereg_cfg.get("l5_specified_long_limit", max_new_long))
        print(f"[l5_eval] generating specified ({spec_long_lim}) for {len(ev_senders)} maps bs={gen_bs}...", flush=True)
        spec_long = generate_batched_greedy(model, tokenizer, ev_senders, "specified", spec_long_lim, batch_size=gen_bs)
        print(f"[l5_eval] specified done ({time.perf_counter()-t_all:.1f}s); mean_tokens={np.mean([g['sent_tokens'] for g in spec_long]):.1f}", flush=True)

        # T24: Explicit short-limit regeneration on >= 16 maps (greedy single/batched consistency check).
        t24_senders = ev_senders[:t24_count]
        t24_checks: dict[str, Any] = {}
        for lim in (32, 128, 512):
            regen = generate_batched_greedy(model, tokenizer, t24_senders, "free", lim, batch_size=min(gen_bs, len(t24_senders)))
            matches = 0
            details = []
            for base_g, rg in zip(free_long[:t24_count], regen):
                chk = l5p.check_prefix_truncation_match(base_g["body_token_ids"], rg["body_token_ids"], lim, eos_token_id=tokenizer.eos_token_id)
                matches += int(chk["exact_match"])
                details.append({"world_id": base_g["world_id"], **chk})
            t24_checks[f"limit_{lim}"] = {
                "n_maps": t24_count,
                "exact_matches": matches,
                "match_rate": round(matches / t24_count, 6),
                "first_mismatch": next((d for d in details if not d["exact_match"]), None),
            }

        # Deterministic rule texts: full, presence, count.
        rule_texts = {s["world_id"]: t5.describe_rule_texts(s["roads"]) for s in ev_senders}
        full_texts = {w: rule_texts[w]["full"] for w in rule_texts}
        pres_texts = {w: rule_texts[w]["presence"] for w in rule_texts}
        cnt_texts = {w: rule_texts[w]["count"] for w in rule_texts}

        # Prepare sliced text conditions + T27 append conditions.
        cond_texts: dict[str, dict[str, str]] = {}
        cond_recs: dict[str, dict[str, dict[str, Any]]] = {}
        for lim in l5p.L5_TOKEN_LIMITS:
            cname = f"free_{lim}"
            sliced_list = [slice_gen_to_limit(g, tokenizer, lim) for g in free_long]
            cond_texts[cname] = {g["world_id"]: g["text"] for g in sliced_list}
            cond_recs[cname] = {g["world_id"]: g for g in sliced_list}
        for lim in (32, spec_long_lim):
            cname = f"specified_{lim}"
            sliced_list = [slice_gen_to_limit(g, tokenizer, lim) for g in spec_long]
            cond_texts[cname] = {g["world_id"]: g["text"] for g in sliced_list}
            cond_recs[cname] = {g["world_id"]: g for g in sliced_list}

        cond_texts["rule_full"] = full_texts
        cond_texts["rule_presence"] = pres_texts
        cond_texts["rule_count"] = cnt_texts

        # T27: missing-fact append vs equal-UTF-8-byte irrelevant append on presence rule text AND free_32!
        pres_plus_fact, pres_plus_irr = {}, {}
        f32_plus_fact, f32_plus_irr = {}, {}
        for pair in selected_pairs:
            t_area = pair["target_area"]
            for wid, sc in ((pair["member_1_world_id"], 1), (pair["member_2_world_id"], 2)):
                pf, pi = t5.append_fact_and_irrelevant(pres_texts[wid], t_area, sc)
                pres_plus_fact[wid], pres_plus_irr[wid] = pf, pi
                ff, fi = t5.append_fact_and_irrelevant(cond_texts["free_32"][wid], t_area, sc)
                f32_plus_fact[wid], f32_plus_irr[wid] = ff, fi
        cond_texts["append_pres_fact"] = pres_plus_fact
        cond_texts["append_pres_irr"] = pres_plus_irr
        cond_texts["append_free32_fact"] = f32_plus_fact
        cond_texts["append_free32_irr"] = f32_plus_irr

        # Score receiver B across all conditions + record JSONL messages/trials.
        msg_writer = JsonlWriter(out_dir / "messages.jsonl", mode="w").open()
        trial_writer = JsonlWriter(out_dir / "trials.jsonl", mode="w").open()
        cond_metrics: dict[str, Any] = {}
        fact_recall_by_cond_wid: dict[str, dict[str, float]] = defaultdict(dict)
        extra_corr_by_cond_wid: dict[str, dict[str, float]] = defaultdict(dict)

        try:
            for cname, texts_map in cond_texts.items():
                # Run blind automated fact extractors for main text conditions.
                run_review = cname in (
                    "free_32", "free_128", "free_512", "free_2048",
                    "specified_32", f"specified_{spec_long_lim}",
                    "rule_full", "rule_presence", "rule_count",
                )
                init_match_sum = 0
                disagree_n = 0
                recall_list = []
                route_rec_sum = 0
                route_tot_sum = 0
                route_add_sum = 0

                tok_lens = []
                reached_cnt = 0
                trunc_msg = 0
                for wid, txt in sorted(texts_map.items()):
                    if cname in cond_recs:
                        rec_info = cond_recs[cname][wid]
                        sent_toks = rec_info["sent_tokens"]
                        gen_toks = rec_info["generated_tokens"]
                        reached = rec_info["reached_limit"]
                        stop_r = rec_info["stop_reason"]
                        t_lim = rec_info["limit"]
                    else:
                        sent_toks = len(tokenizer.encode(txt, add_special_tokens=False))
                        gen_toks = sent_toks
                        reached = False
                        stop_r = "deterministic_rule"
                        t_lim = None
                    tok_lens.append(sent_toks)
                    reached_cnt += int(reached)
                    fr = None
                    if run_review:
                        fr_full = l5p.review_received_text_blind(
                            txt,
                            gold_roads=ev_s_by_w[wid]["roads"],
                            extractor_version=extractor_version,
                        )
                        fr = {k: v for k, v in fr_full.items() if k != "extractor_version"}
                        init_match_sum += int(fr["initial_matches"])
                        disagree_n += (3 - int(fr["initial_matches"]))
                        f_rec = float(fr["correct_after_freeze"]) / float(fr["n_facts"])
                        recall_list.append(f_rec)
                        fact_recall_by_cond_wid[cname][wid] = f_rec
                        route_rec_sum += int(fr["route_tuples_recovered"] or 0)
                        route_tot_sum += int(fr["route_tuples_total"] or 0)
                        route_add_sum += int(fr["route_tuples_added"] or 0)

                    msg_writer.write(make_message_record(
                        run_id="l5_eval",
                        protocol_version=PROTOCOL_VERSION,
                        experiment="L5",
                        split="eval_pairs",
                        parent_id=ev_key_by_w[wid]["parent_id"],
                        child_id=wid,
                        stratum=ev_key_by_w[wid]["stratum"],
                        condition=cname,
                        exchange_id=f"L5:{cname}:{wid}",
                        message_id=f"L5:{cname}:{wid}:m1",
                        turn=1,
                        sender="A",
                        receiver="B",
                        medium="text",
                        model_revision=model_meta["model_revision"],
                        decoding_settings=l5p.L5_DECODING_SETTINGS,
                        sender_private_inputs=["roads"],
                        receiver_private_inputs=[],
                        total_token_limit=t_lim,
                        turn_token_limit=t_lim,
                        generated_tokens=gen_toks,
                        sent_tokens=sent_toks,
                        received_tokens=sent_toks,
                        reached_limit=reached,
                        stop_reason=stop_r,
                        receiver_truncated=False,
                        sent_text=txt,
                        received_text=txt,
                        utf8_bytes=len(txt.encode("utf-8")),
                        tensor_match=None,
                        fact_review=fr,
                    ))

                # Evaluate receiver B on extra questions (+ basic on main conditions to keep runtime tight).
                eval_qs = ev_all_q if cname in ("free_32", "free_2048", "rule_full", "rule_presence", "rule_count") else ev_extra_q
                preds, trunc_cnt = score_receiver_with_texts(
                    model, tokenizer, texts_map, eval_qs, ev_keys, tok0, tok1, batch_size=16, device="cuda"
                )
                extra_p = [p for p in preds if p["question_type"] == "extra"]
                basic_p = [p for p in preds if p["question_type"] == "basic"]
                for p in extra_p:
                    extra_corr_by_cond_wid[cname][p["world_id"]] = float(p["correct"])
                for p in preds:
                    trial_writer.write(make_trial_record(
                        run_id="l5_eval",
                        experiment="L5",
                        split="eval_pairs",
                        protocol_version=PROTOCOL_VERSION,
                        model_revision=model_meta["model_revision"],
                        world_id=p["world_id"],
                        parent_world_id=p["parent_id"],
                        stratum=p["stratum"],
                        question_id=p["question_id"],
                        train_seed=0,
                        condition=cname,
                        message_id=f"L5:{cname}:{p['world_id']}:m1",
                        yes_button=p["yes_button"],
                        predicted_button=p["predicted_button"],
                        score_yes=p["score_yes"],
                        score_no=p["score_no"],
                        p_yes=p["p_yes"],
                        correct_button_after_scoring=p["correct_button"],
                    ))

                cond_metrics[cname] = {
                    "n_maps": len(texts_map),
                    "mean_sent_tokens": round(float(np.mean(tok_lens)), 2),
                    "min_sent_tokens": int(min(tok_lens)),
                    "max_sent_tokens": int(max(tok_lens)),
                    "reached_limit_rate": round(reached_cnt / len(texts_map), 6),
                    "receiver_truncated_questions": trunc_cnt,
                    "extra_accuracy": round(sum(p["correct"] for p in extra_p) / len(extra_p), 6),
                    "basic_accuracy": round(sum(p["correct"] for p in basic_p) / len(basic_p), 6) if basic_p else None,
                    "mean_fact_recall": round(float(np.mean(recall_list)), 6) if recall_list else None,
                    "extractor_initial_agreement_rate": round(init_match_sum / (3 * len(texts_map)), 6) if run_review else None,
                    "extractor_disagreements": disagree_n if run_review else None,
                    "route_tuples_recovered_total": route_rec_sum if run_review else None,
                    "route_tuples_expected_total": route_tot_sum if run_review else None,
                    "route_tuples_added_total": route_add_sum if run_review else None,
                }
                print(f"[l5_eval] scored {cname}: extra={cond_metrics[cname]['extra_accuracy']} toks={cond_metrics[cname]['mean_sent_tokens']} facts={cond_metrics[cname]['mean_fact_recall']}", flush=True)
        finally:
            msg_writer.close()
            trial_writer.close()

        # T25: Equal real token count check for rule_presence vs rule_count!
        eq_tok_pairs = []
        unmatched_tok_pairs = 0
        for pair in selected_pairs:
            w1, w2 = pair["member_1_world_id"], pair["member_2_world_id"]
            p1_len = len(tokenizer.encode(pres_texts[w1], add_special_tokens=False))
            c1_len = len(tokenizer.encode(cnt_texts[w1], add_special_tokens=False))
            p2_len = len(tokenizer.encode(pres_texts[w2], add_special_tokens=False))
            c2_len = len(tokenizer.encode(cnt_texts[w2], add_special_tokens=False))
            if p1_len == c1_len and p2_len == c2_len:
                eq_tok_pairs.append((pair, p1_len))
            else:
                unmatched_tok_pairs += 1
        t25_summary = {
            "total_pairs": len(selected_pairs),
            "equal_token_pairs": len(eq_tok_pairs),
            "unmatched_pairs": unmatched_tok_pairs,
            "presence_extra_acc_matched": round(float(np.mean([
                (extra_corr_by_cond_wid["rule_presence"][p["member_1_world_id"]] + extra_corr_by_cond_wid["rule_presence"][p["member_2_world_id"]]) / 2
                for p, _ in eq_tok_pairs
            ])), 6) if eq_tok_pairs else None,
            "count_extra_acc_matched": round(float(np.mean([
                (extra_corr_by_cond_wid["rule_count"][p["member_1_world_id"]] + extra_corr_by_cond_wid["rule_count"][p["member_2_world_id"]]) / 2
                for p, _ in eq_tok_pairs
            ])), 6) if eq_tok_pairs else None,
            "matched_token_counts_unique": sorted({l for _, l in eq_tok_pairs}),
        }

        # T26: Independent rule-text recovery vs receiver B reading.
        rule_dec_extra_ok = 0
        for pair in selected_pairs:
            t_area = pair["target_area"]
            if t5.independent_answer_from_full_text(full_texts[pair["member_1_world_id"]], t_area, "extra") is False:
                rule_dec_extra_ok += 1
            if t5.independent_answer_from_full_text(full_texts[pair["member_2_world_id"]], t_area, "extra") is True:
                rule_dec_extra_ok += 1
        t26_summary = {
            "rule_decoder_extra_accuracy": round(rule_dec_extra_ok / (2 * len(selected_pairs)), 6),
            "receiver_b_full_extra_accuracy": cond_metrics["rule_full"]["extra_accuracy"],
            "receiver_b_full_basic_accuracy": cond_metrics["rule_full"]["basic_accuracy"],
        }

        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    # Build L5.csv matching scripts/paired_analysis.py L5 schema (short=free_32, long=free_2048, latent=H5 main).
    l5_rows = []
    for pair in selected_pairs:
        pid = pair["parent_id"]
        st, lat_acc = h5_latent_by_parent[pid]
        w1, w2 = pair["member_1_world_id"], pair["member_2_world_id"]
        short_acc = (extra_corr_by_cond_wid["free_32"][w1] + extra_corr_by_cond_wid["free_32"][w2]) / 2.0
        long_acc = (extra_corr_by_cond_wid["free_2048"][w1] + extra_corr_by_cond_wid["free_2048"][w2]) / 2.0
        short_toks = (cond_recs["free_32"][w1]["sent_tokens"] + cond_recs["free_32"][w2]["sent_tokens"]) / 2.0
        long_toks = (cond_recs["free_2048"][w1]["sent_tokens"] + cond_recs["free_2048"][w2]["sent_tokens"]) / 2.0
        short_facts = (fact_recall_by_cond_wid["free_32"][w1] + fact_recall_by_cond_wid["free_32"][w2]) / 2.0
        long_facts = (fact_recall_by_cond_wid["free_2048"][w1] + fact_recall_by_cond_wid["free_2048"][w2]) / 2.0
        l5_rows.append({
            "parent_id": pid,
            "stratum": st,
            "latent": lat_acc,
            "short": short_acc,
            "long": long_acc,
            "short_tokens": short_toks,
            "long_tokens": long_toks,
            "short_facts": short_facts,
            "long_facts": long_facts,
        })
    l5_csv = l5p.write_l5_paired_csv(l5_rows, out_dir / "L5.csv")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "paired_analysis.py"), "L5", str(l5_csv)],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    paired_res = json.loads(proc.stdout)
    write_json(out_dir / "paired_analysis_L5.json", paired_res)

    summary = {
        "experiment": "L5",
        "protocol_version": PROTOCOL_VERSION,
        "extractor_version": extractor_version,
        "reviewer_mode": "automated_extractors_not_human_revised",
        "prereg_md_path": prereg_cfg["prereg_md_path"],
        "prereg_md_sha256": actual_md_sha,
        "prereg_config_path": str(prereg_json.resolve().relative_to(ROOT)).replace("\\", "/"),
        "prereg_config_sha256": actual_cfg_sha,
        "prereg_config_lf_sha256": prereg_check["lf_config_sha256"],
        "prereg_newline_diff_only": prereg_check["newline_diff_only"],
        "h5_prereg_config_sha256_match": prereg_check["exact_raw_match"],
        "env": env_meta,
        "model": model_meta,
        "eval_pairs_count": len(selected_pairs),
        "conditions": cond_metrics,
        "t24_prefix_truncation_check": t24_checks,
        "t25_equal_token_presence_vs_count": t25_summary,
        "t26_rule_decoder_vs_receiver_b": t26_summary,
        "t27_append_comparison": {
            "presence_plus_fact": cond_metrics["append_pres_fact"]["extra_accuracy"],
            "presence_plus_irrelevant": cond_metrics["append_pres_irr"]["extra_accuracy"],
            "free32_plus_fact": cond_metrics["append_free32_fact"]["extra_accuracy"],
            "free32_plus_irrelevant": cond_metrics["append_free32_irr"]["extra_accuracy"],
        },
        "paired_analysis": paired_res,
        "peak_vram_mib": peak_mib,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    write_json(out_dir / "l5_summary.json", summary)
    print(json.dumps({
        "eval_pairs": len(selected_pairs),
        "peak_vram_mib": peak_mib,
        "total_elapsed_s": summary["total_elapsed_s"],
        "paired_candidate": paired_res["candidate"],
        "checks": paired_res["checks"],
        "means": paired_res["means"],
    }, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Study 5 L5 GPU runner")
    ap.add_argument("--mode", choices=("dev", "eval"), required=True)
    ap.add_argument("--prereg", type=Path, default=H5_OUT_DIR / "prereg_config.json")
    ap.add_argument("--extractor-version", default=l5p.L5_EXTRACTOR_V3)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_EVAL_OUT_DIR)
    args = ap.parse_args()
    if args.mode == "dev":
        mode_dev()
    else:
        mode_eval(args)


if __name__ == "__main__":
    main()

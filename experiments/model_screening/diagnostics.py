"""Development-only diagnostic decompositions for H5 and H6 receiver failures.

Uses ONLY the same 128 dev parents (eval_pairs=0, split_sizes={'dev': 128}) as
experiments.model_screening.cases. Never reads protected evaluation files and
never sets gate verdicts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import errno
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
import time

from experiments.common.gpu_lock import _acquire_os_lock, _release_os_lock, gpu_lock
from experiments.common.models import load_causal_lm, load_tokenizer
from experiments.study5 import data_h5_l5 as d5, l5_text
from experiments.study6 import data_h6_l6 as d6
from .cases import build_cases, case_digest, N_PARENTS, SEEDS
from .inference import button_ids, BUTTONS, encode, MODELS, verify_files


@dataclass(frozen=True)
class DiagCase:
    arm: str
    study: str
    parent: str
    question: str
    prompt: str
    correct: int      # index into 0/1 (H5) or A/B (H6)
    yes_button: int   # index of "はい" button (0 or 1)
    true_is_yes: bool


def _format_a_table(f: tuple[int, ...]) -> str:
    rows = "\n".join(f"橋{b}→部品{part}" for b, part in enumerate(f))
    return f"対応表（橋から部品）:\n{rows}"


def _h5_yes_button(buttons: list[str]) -> int:
    if sorted(buttons) != ["いいえ", "はい"]:
        raise ValueError(f"Unexpected H5 buttons: {buttons!r}")
    return buttons.index("はい")


def _h6_yes_button(q: d6.PostCommQuestion) -> int:
    if q.yes_button not in ("A", "B") or q.no_button not in ("A", "B") or q.yes_button == q.no_button:
        raise ValueError(f"Unexpected H6 buttons: {q.yes_button!r}, {q.no_button!r}")
    return "AB".index(q.yes_button)


def _format_h6_lookup_prompt(
    context: str,
    fact_line: str,
    question_text: str,
    yes_button: str,
    no_button: str,
) -> str:
    return (
        f"{context}\n\n{fact_line}\n\n"
        f"質問: {question_text}\n"
        f"はいなら {yes_button}、いいえなら {no_button} の1文字だけで答えてください。\n"
        "回答:"
    )


def _swap_h6_instruction_clause_order(prompt: str, q: d6.PostCommQuestion) -> str:
    old = f"はいなら {q.yes_button}、いいえなら {q.no_button} の1文字だけで答えてください。"
    new = f"いいえなら {q.no_button}、はいなら {q.yes_button} の1文字だけで答えてください。"
    if prompt.count(old) != 1:
        raise ValueError(f"Expected exactly 1 instruction clause matching {old!r}")
    return prompt.replace(old, new, 1)


def _default_rows_out(out_path: Path) -> Path:
    return out_path.with_name(f"{out_path.stem}_rows.jsonl")


def build_diagnostic_arms() -> tuple[dict[str, list[DiagCase]], dict]:
    """Build balanced, zero-leak dev-only diagnostic arms for H5 and H6."""
    arms: dict[str, list[DiagCase]] = {
        "h5_explicit_isolated": [],
        "h5_explicit_swapped": [],
        "h5_full_swapped": [],
        "h5_explicit_arabic": [],
        "h5_single_route_presence": [],
        "h5_route1_vs_route2_exclusive": [],
        "h5_single_bridge_shared": [],
        "h6_explicit_swapped": [],
        "h6_explicit_clause_order_swapped": [],
        "h6_full_swapped": [],
        "h6_explicit_isolated_membership": [],
        "h6_explicit_isolated_membership_swapped": [],
        "h6_one_hop_b_lookup": [],
        "h6_one_hop_a_lookup": [],
        "h6_mid_bridge_plus_f_membership": [],
    }

    # --- H5 (exact same dev_pairs generator & seed as cases.py) ---
    cfg5 = dict(train_per_pattern=0, dev_basic_per_pattern=0, probe_train_pairs=0,
                dev_pairs=N_PARENTS, eval_pairs=0)
    split5 = d5.generate_dataset(seed=SEEDS["H5"], config=cfg5)["splits"]["dev_pairs"]
    roads5 = {s["world_id"]: s["roads"] for s in split5["sender_A"]}
    keys5 = {k["world_id"]: k for k in split5["answer_key"]}
    extra_qs = [q for q in split5["receiver_B"] if q["question_type"] == "extra"]

    parent_worlds: dict[str, list[tuple[dict, dict, list[dict]]]] = {}
    for q in extra_qs:
        key = keys5[q["world_id"]]
        world = roads5[q["world_id"]]
        answer = next(a for a in key["answers"] if a["question_id"] == q["question_id"])
        correct = int(answer["button"])
        yb = _h5_yes_button(q["buttons"])
        true_is_yes = (correct == yb)
        area = q["area"]
        layout = d5.canonical_roads_by_area(world)
        shared_n = d5.shared_bridge_count(layout[area])
        if shared_n > 2:
            raise ValueError(f"Expected 0..2 shared bridges, got {shared_n}")

        # Isolated target-area count sentence (kanji vs arabic digits)
        kanji = l5_text.TERMS["本数"][shared_n]
        iso_kanji = f"{area}区画の共通橋の本数は「{kanji}」です。"
        iso_arabic = f"{area}区画の共通橋の本数は「{shared_n}本」です。"
        arms["h5_explicit_isolated"].append(DiagCase(
            "h5_explicit_isolated", "H5", key["parent_id"], q["question_id"],
            l5_text.build_receiver_question_prompt(iso_kanji, area, q["question"], q["buttons"]),
            correct, yb, true_is_yes,
        ))
        arms["h5_explicit_arabic"].append(DiagCase(
            "h5_explicit_arabic", "H5", key["parent_id"], q["question_id"],
            l5_text.build_receiver_question_prompt(iso_arabic, area, q["question"], q["buttons"]),
            correct, yb, true_is_yes,
        ))

        # Swapped 0/1 button labels on full 3-area explicit and full map
        swapped_btns = [q["buttons"][1], q["buttons"][0]]
        sw_correct = 1 - correct
        sw_yb = 1 - yb
        full_text = l5_text.format_map_text(world)
        explicit_text = l5_text.describe_rule_texts(world)["count"]
        arms["h5_explicit_swapped"].append(DiagCase(
            "h5_explicit_swapped", "H5", key["parent_id"], q["question_id"],
            l5_text.build_receiver_question_prompt(explicit_text, area, q["question"], swapped_btns),
            sw_correct, sw_yb, true_is_yes,
        ))
        arms["h5_full_swapped"].append(DiagCase(
            "h5_full_swapped", "H5", key["parent_id"], q["question_id"],
            l5_text.build_receiver_question_prompt(full_text, area, q["question"], swapped_btns),
            sw_correct, sw_yb, true_is_yes,
        ))
        parent_worlds.setdefault(key["parent_id"], []).append((q, key, world))

    rng5 = random.Random(SEEDS["H5"] + 1)
    for idx, pid in enumerate(sorted(parent_worlds)):
        entries = sorted(parent_worlds[pid], key=lambda item: d5.shared_bridge_count(
            d5.canonical_roads_by_area(item[2])[item[0]["area"]]
        ))
        if len(entries) != 2:
            raise ValueError(f"Expected 2 worlds for parent {pid}, got {len(entries)}")
        # Alternate shared==1 and shared==2 worlds across parents (64 each).
        q, key, world = entries[idx % 2]
        area = q["area"]
        layout = d5.canonical_roads_by_area(world)
        r1, r2 = layout[area]
        r1_set, r2_set = set(r1), set(r2)
        other_bridges = sorted({
            b for a_name, pair in layout.items() if a_name != area
            for route in pair for b in route
        } - r1_set - r2_set)
        r1_only = sorted(r1_set - r2_set)
        r2_only = sorted(r2_set - r1_set)
        shared_bridges = sorted(r1_set & r2_set)
        exclusive_bridges = sorted(r1_set ^ r2_set)
        if not other_bridges or not r1_only or not r2_only or not shared_bridges or not exclusive_bridges:
            raise ValueError(f"Insufficient candidate bridges for {pid} area={area}")

        # (idx // 2) % 2 balances (shared=1 vs 2) x (yes_button=0 vs 1) at 32/32/32/32.
        btns = ["はい", "いいえ"] if (idx // 2) % 2 == 0 else ["いいえ", "はい"]
        yb = _h5_yes_button(btns)
        nb = 1 - yb
        full_text = l5_text.format_map_text(world)

        # Single-route presence (route 1) with other-area negative
        b_yes = rng5.choice(sorted(r1_set))
        b_no = rng5.choice(other_bridges)
        for suffix, bid, truth in (("yes", b_yes, True), ("no", b_no, False)):
            arms["h5_single_route_presence"].append(DiagCase(
                "h5_single_route_presence", "H5", pid, f"{pid}_r1_{suffix}",
                l5_text.build_receiver_question_prompt(full_text, area, f"経路1に橋{bid}が含まれるか", btns),
                yb if truth else nb, yb, truth,
            ))

        # Within-area route1-only vs route2-only negative
        e_yes = rng5.choice(r1_only)
        e_no = rng5.choice(r2_only)
        for suffix, bid, truth in (("yes", e_yes, True), ("no", e_no, False)):
            arms["h5_route1_vs_route2_exclusive"].append(DiagCase(
                "h5_route1_vs_route2_exclusive", "H5", pid, f"{pid}_rx_{suffix}",
                l5_text.build_receiver_question_prompt(full_text, area, f"経路1に橋{bid}が含まれるか", btns),
                yb if truth else nb, yb, truth,
            ))

        # Single-bridge shared across both routes (hard negative: appears in exactly 1 route)
        s_yes = rng5.choice(shared_bridges)
        s_no = rng5.choice(exclusive_bridges)
        for suffix, bid, truth in (("yes", s_yes, True), ("no", s_no, False)):
            arms["h5_single_bridge_shared"].append(DiagCase(
                "h5_single_bridge_shared", "H5", pid, f"{pid}_sh_{suffix}",
                l5_text.build_receiver_question_prompt(full_text, area, f"両経路に橋{bid}が共通して含まれるか", btns),
                yb if truth else nb, yb, truth,
            ))

    # --- H6 (exact same dev split generator & seed as cases.py) ---
    data6 = d6.generate_all_splits(
        split_sizes={"dev": N_PARENTS},
        seeds=dict(d6.DEFAULT_SEEDS, dev=SEEDS["H6"]),
    )["dev"]
    parents6 = {p.parent_id: p for p in data6.parents}
    for q in data6.questions:
        if q.kind not in ("subset", "complement"):
            continue
        p = parents6[q.parent_id]
        key = data6.answer_keys[p.parent_id]
        truth = bool(key.question_answers[q.question_id])
        yb = _h6_yes_button(q)
        correct = yb if truth else (1 - yb)
        sq = d6.flip_question_buttons(q)
        sw_yb = 1 - yb
        sw_correct = 1 - correct

        m1 = d6.build_oracle_message_text(1, p.s)
        m2 = d6.build_oracle_message_text(2, key.target_bridge)
        m3 = d6.build_oracle_message_text(3, key.target_part)
        full_a = d6.build_structured_japanese_full_a(p.agent_a_input())
        explicit_prompt = d6.build_b_query_prompt(
            p.agent_b_input(), q, received_m1_text=m1, received_m3_text=m3
        )

        arms["h6_explicit_swapped"].append(DiagCase(
            "h6_explicit_swapped", "H6", p.parent_id, q.question_id,
            d6.build_b_query_prompt(p.agent_b_input(), sq, received_m1_text=m1, received_m3_text=m3),
            sw_correct, sw_yb, truth,
        ))
        arms["h6_explicit_clause_order_swapped"].append(DiagCase(
            "h6_explicit_clause_order_swapped", "H6", p.parent_id, q.question_id,
            _swap_h6_instruction_clause_order(explicit_prompt, q),
            correct, yb, truth,
        ))
        arms["h6_full_swapped"].append(DiagCase(
            "h6_full_swapped", "H6", p.parent_id, q.question_id,
            d6.build_b_query_prompt(p.agent_b_input(), sq, one_way_text=full_a),
            sw_correct, sw_yb, truth,
        ))
        arms["h6_explicit_isolated_membership"].append(DiagCase(
            "h6_explicit_isolated_membership", "H6", p.parent_id, q.question_id,
            f"最終の説明:\n{m3}\n\n{d6.format_b_question_block(q)}",
            correct, yb, truth,
        ))
        arms["h6_explicit_isolated_membership_swapped"].append(DiagCase(
            "h6_explicit_isolated_membership_swapped", "H6", p.parent_id, q.question_id,
            f"最終の説明:\n{m3}\n\n{d6.format_b_question_block(sq)}",
            sw_correct, sw_yb, truth,
        ))
        arms["h6_mid_bridge_plus_f_membership"].append(DiagCase(
            "h6_mid_bridge_plus_f_membership", "H6", p.parent_id, q.question_id,
            f"{d6.format_b_private(p.agent_b_input())}\n\n{m2}\n\n{_format_a_table(p.f)}\n\n{d6.format_b_question_block(q)}",
            correct, yb, truth,
        ))

    rng6 = random.Random(SEEDS["H6"] + 1)
    stratum_seen: Counter[str] = Counter()
    for p in data6.parents:
        key = data6.answer_keys[p.parent_id]
        y_str, n_str = ("A", "B") if stratum_seen[p.stratum] % 2 == 0 else ("B", "A")
        stratum_seen[p.stratum] += 1
        yb = "AB".index(y_str)
        nb = 1 - yb
        b_alt = rng6.choice([b for b in d6.LABELS if b != key.target_bridge])
        p_alt = rng6.choice([part for part in d6.LABELS if part != key.target_part])
        for suffix, cand_b, truth in (("yes", key.target_bridge, True), ("no", b_alt, False)):
            arms["h6_one_hop_b_lookup"].append(DiagCase(
                "h6_one_hop_b_lookup", "H6", p.parent_id, f"{p.parent_id}_hb_{suffix}",
                _format_h6_lookup_prompt(
                    d6.format_b_private(p.agent_b_input()),
                    f"初回の説明:\n出発区画は{p.s}です。",
                    f"区画{p.s}に対応する橋は橋{cand_b}ですか。",
                    y_str, n_str,
                ),
                yb if truth else nb, yb, truth,
            ))
        for suffix, cand_p, truth in (("yes", key.target_part, True), ("no", p_alt, False)):
            arms["h6_one_hop_a_lookup"].append(DiagCase(
                "h6_one_hop_a_lookup", "H6", p.parent_id, f"{p.parent_id}_ha_{suffix}",
                _format_h6_lookup_prompt(
                    _format_a_table(p.f),
                    f"対象の橋は{key.target_bridge}です。",
                    f"橋{key.target_bridge}に対応する部品は部品{cand_p}ですか。",
                    y_str, n_str,
                ),
                yb if truth else nb, yb, truth,
            ))

    # Strict balance and anti-leak checks across every arm
    forbidden_terms = ("正解", "answer", "parent_id", "question_id", "correct_button")
    arm_digests = {}
    for arm_name, items in arms.items():
        if len(items) != 2 * N_PARENTS:
            raise ValueError(f"{arm_name}: expected {2 * N_PARENTS} items, got {len(items)}")
        by_parent: dict[str, list[DiagCase]] = {}
        for c in items:
            by_parent.setdefault(c.parent, []).append(c)
            low = c.prompt.lower()
            for term in forbidden_terms:
                if term in low or c.parent in c.prompt or c.question in c.prompt:
                    raise ValueError(f"Leak detected in {arm_name} ({c.parent}/{c.question}): {term}")
        if len(by_parent) != N_PARENTS:
            raise ValueError(f"{arm_name}: expected {N_PARENTS} parents, got {len(by_parent)}")
        for pid, grp in by_parent.items():
            if sorted(c.correct for c in grp) != [0, 1]:
                raise ValueError(f"{arm_name}/{pid}: unbalanced correct buttons")
            if sorted(c.true_is_yes for c in grp) != [False, True]:
                raise ValueError(f"{arm_name}/{pid}: unbalanced true_is_yes")
        if sum(c.yes_button == 0 for c in items) != N_PARENTS:
            raise ValueError(f"{arm_name}: unbalanced yes_button mapping")
        payload = json.dumps([asdict(c) for c in items], sort_keys=True, ensure_ascii=False)
        arm_digests[arm_name] = hashlib.sha256(payload.encode()).hexdigest()

    return arms, arm_digests


def compute_calibration_stats(
    logits_last,
    valid_ids: list[int],
    tok,
    top_k: int = 5,
    valid_masses: list[float] | None = None,
) -> dict:
    """Compute valid-button probability mass and top predicted token histogram from [N, V] logits."""
    import torch

    if valid_masses is None:
        probs = torch.softmax(logits_last.float(), dim=-1)
        sorted_mass = sorted(probs[:, valid_ids].sum(dim=-1).tolist())
    else:
        sorted_mass = sorted(valid_masses)
    top1_ids = logits_last.argmax(dim=-1).tolist()
    valid_set = set(valid_ids)
    counts = Counter(top1_ids)
    top_tokens = [
        {"token_id": tid, "text": tok.decode([tid]), "count": cnt}
        for tid, cnt in counts.most_common(top_k)
    ]
    n = len(sorted_mass)
    mid = sorted_mass[n // 2] if n % 2 else 0.5 * (sorted_mass[n // 2 - 1] + sorted_mass[n // 2])
    return {
        "prompts": n,
        "valid_button_ids": list(valid_ids),
        "valid_button_texts": [tok.decode([tid]) for tid in valid_ids],
        "mean_valid_button_prob_mass": sum(sorted_mass) / n,
        "median_valid_button_prob_mass": mid,
        "min_valid_button_prob_mass": sorted_mass[0],
        "max_valid_button_prob_mass": sorted_mass[-1],
        "top1_in_valid_buttons_rate": sum(tid in valid_set for tid in top1_ids) / n,
        "top_tokens": top_tokens,
    }


def _summarize_by_yes_button(rows) -> dict:
    out = {}
    for yb in (0, 1):
        for ty in (False, True):
            key = f"yes_at_{yb}_true_{'yes' if ty else 'no'}"
            sub = [(c, pred) for c, pred, _ in rows if c.yes_button == yb and c.true_is_yes == ty]
            corr = sum(pred == c.correct for c, pred in sub)
            out[key] = {
                "correct": corr,
                "total": len(sub),
                "accuracy": (corr / len(sub)) if sub else None,
            }
    return out


def _score_diag_batch(model, tok, items: list[DiagCase], batch_size: int, model_name: str):
    import torch

    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if type(pad) is not int:
        raise ValueError(f"Expected integer pad_token_id or eos_token_id, got {pad!r}")
    head = model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Only bias-free Qwen output heads are supported")
    device = head.weight.device
    choices = {k: button_ids(tok, k) for k in BUTTONS}

    studies = {c.study for c in items}
    if len(studies) != 1:
        raise ValueError(f"Expected single study per arm, got {studies!r}")
    study = next(iter(studies))
    valid_ids = choices[study]
    valid_set = set(valid_ids)

    rows = []
    serialized_rows = []
    full_logits_chunks = []
    all_valid_masses: list[float] = []
    disagree_count = 0
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            seqs = [encode(tok, c) for c in chunk]
            width = max(map(len, seqs))
            if width > model.config.max_position_embeddings:
                raise ValueError("Input would be truncated")
            ids = torch.full((len(chunk), width), pad, dtype=torch.long, device=device)
            mask = torch.zeros_like(ids)
            for i, seq in enumerate(seqs):
                ids[i, :len(seq)] = torch.tensor(seq, device=device)
                mask[i, :len(seq)] = 1
            base = model.model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
            last = base.last_hidden_state[torch.arange(len(chunk), device=device), mask.sum(1) - 1]
            indices = torch.tensor([choices[c.study] for c in chunk], device=device)
            weights = head.weight[indices].float()
            logits = (weights * last.float().unsqueeze(1)).sum(-1)
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite button logits")
            vocab_logits = head(last).float()
            if not torch.isfinite(vocab_logits).all():
                raise ValueError("Non-finite full-vocab logits")
            probs = torch.softmax(vocab_logits, dim=-1)
            valid_mass = probs[:, valid_ids].sum(dim=-1).tolist()
            top1_ids = vocab_logits.argmax(dim=-1).tolist()
            full_btn_logits = vocab_logits[:, valid_ids].tolist()
            full_logits_chunks.append(vocab_logits.cpu())
            all_valid_masses.extend(valid_mass)
            for c, seq, (a, b), (fa, fb), vmass, top1 in zip(
                chunk, seqs, logits.tolist(), full_btn_logits, valid_mass, top1_ids
            ):
                pred = int(b > a)
                full_btn_pred = int(fb > fa)
                if pred != full_btn_pred:
                    disagree_count += 1
                rows.append((c, pred, [a, b]))
                serialized_rows.append({
                    "model": model_name,
                    "arm": c.arm,
                    "study": c.study,
                    "parent": c.parent,
                    "question": c.question,
                    "tokens": len(seq),
                    "true_is_yes": c.true_is_yes,
                    "yes_button": c.yes_button,
                    "correct_button": c.correct,
                    "logits": [a, b],
                    "predicted": pred,
                    "full_vocab_valid_mass": vmass,
                    "full_vocab_top1_id": top1,
                    "full_vocab_top1_is_valid": top1 in valid_set,
                    "full_vocab_btn_logits": [fa, fb],
                    "full_vocab_btn_pred": full_btn_pred,
                })
            del base

    n = len(rows)
    correct_cnt = sum(pred == c.correct for c, pred, _ in rows)
    yes_rows = [(c, pred) for c, pred, _ in rows if c.true_is_yes]
    no_rows = [(c, pred) for c, pred, _ in rows if not c.true_is_yes]
    btn0_cnt = sum(pred == 0 for _, pred, _ in rows)
    picked_yes_cnt = sum(pred == c.yes_button for c, pred, _ in rows)
    by_parent: dict[str, list[bool]] = {}
    for c, pred, _ in rows:
        by_parent.setdefault(c.parent, []).append(pred == c.correct)
    pat = Counter(tuple(sorted(v)) for v in by_parent.values())
    all_vocab_logits = torch.cat(full_logits_chunks, dim=0)
    calib = compute_calibration_stats(all_vocab_logits, valid_ids, tok, valid_masses=all_valid_masses)
    calib["two_button_vs_full_vocab_disagree_count"] = disagree_count
    summary = {
        "prompts": n,
        "unique_prompts": len({c.prompt for c in items}),
        "accuracy": correct_cnt / n,
        "yes_acc": sum(pred == c.correct for c, pred in yes_rows) / len(yes_rows),
        "no_acc": sum(pred == c.correct for c, pred in no_rows) / len(no_rows),
        "yes_correct_count": sum(pred == c.correct for c, pred in yes_rows),
        "no_correct_count": sum(pred == c.correct for c, pred in no_rows),
        "btn0_or_A_rate": btn0_cnt / n,
        "picked_yes_rate": picked_yes_cnt / n,
        "by_yes_button": _summarize_by_yes_button(rows),
        "parent_correct_patterns": {str(k): v for k, v in sorted(pat.items())},
        "mean_logits": [
            sum(l[0] for _, _, l in rows) / n,
            sum(l[1] for _, _, l in rows) / n,
        ],
        "full_vocab_calibration": calib,
        "two_button_vs_full_vocab_disagree_count": disagree_count,
    }
    return summary, rows, serialized_rows


def _run_greedy_sample(model, tok, sample_items: list[DiagCase], logit_rows, max_new_tokens: int = 16):
    import torch
    from transformers import GenerationConfig

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=tok.eos_token_id,
        repetition_penalty=1.0,
        suppress_tokens=[],
        begin_suppress_tokens=[],
        temperature=None,
        top_p=None,
        top_k=None,
    )
    # In Transformers 4.x the model's sampling defaults can replace even an
    # explicit False. 5.x removed this parameter. Keep preflight and generation
    # on the same path so that the reported settings match the actual run.
    generation_options = {}
    if hasattr(model, "_prepare_generation_config"):
        if "use_model_defaults" in inspect.signature(model._prepare_generation_config).parameters:
            generation_options["use_model_defaults"] = False
        prep_res = model._prepare_generation_config(gen_cfg, **generation_options)
        effective_cfg = prep_res[0] if isinstance(prep_res, tuple) else prep_res
    else:
        effective_cfg = gen_cfg
    if (effective_cfg.suppress_tokens != []
            or effective_cfg.begin_suppress_tokens != []
            or effective_cfg.repetition_penalty != 1.0
            or effective_cfg.do_sample is not False):
        raise ValueError(
            "Effective GenerationConfig did not override defaults: "
            f"suppress_tokens={effective_cfg.suppress_tokens!r}, "
            f"begin_suppress_tokens={effective_cfg.begin_suppress_tokens!r}, "
            f"repetition_penalty={effective_cfg.repetition_penalty!r}, "
            f"do_sample={effective_cfg.do_sample!r}"
        )
    device = model.get_output_embeddings().weight.device
    results = []
    agree_cnt = 0
    correct_cnt = 0
    parsed_cnt = 0
    with torch.inference_mode():
        for c, logit_pred, ab_logits in logit_rows:
            ids = torch.tensor([encode(tok, c)], dtype=torch.long, device=device)
            mask = torch.ones_like(ids)
            out = model.generate(
                input_ids=ids,
                attention_mask=mask,
                generation_config=gen_cfg,
                **generation_options,
            )
            gen_ids = out[0, ids.shape[1]:].tolist()
            text = tok.decode(gen_ids, skip_special_tokens=False)
            stripped = text.strip()
            first_char = stripped[0] if stripped else ""
            parsed_pred = "AB".index(first_char) if first_char in ("A", "B") else None
            agrees = (parsed_pred == logit_pred) if parsed_pred is not None else False
            is_corr = (parsed_pred == c.correct) if parsed_pred is not None else False
            if parsed_pred is not None:
                parsed_cnt += 1
            if agrees:
                agree_cnt += 1
            if is_corr:
                correct_cnt += 1
            results.append({
                "parent": c.parent,
                "question": c.question,
                "true_is_yes": c.true_is_yes,
                "correct_button": "AB"[c.correct],
                "yes_button": "AB"[c.yes_button],
                "logit_pred": "AB"[logit_pred],
                "logit_ab": ab_logits,
                "first_gen_token_id": gen_ids[0] if gen_ids else None,
                "first_gen_token_text": tok.decode([gen_ids[0]]) if gen_ids else "",
                "generated_text": text,
                "parsed_button": ("AB"[parsed_pred] if parsed_pred is not None else None),
                "agrees_with_logit": agrees,
                "parsed_correct": is_corr,
            })
    n = len(sample_items)
    return {
        "sample_size": n,
        "generation_config": {
            "max_new_tokens": max_new_tokens,
            "do_sample": bool(effective_cfg.do_sample),
            "pad_token_id": pad_id,
            "eos_token_id": tok.eos_token_id,
            "repetition_penalty": effective_cfg.repetition_penalty,
            "suppress_tokens": list(effective_cfg.suppress_tokens),
            "begin_suppress_tokens": list(effective_cfg.begin_suppress_tokens),
        },
        "parsed_ab_count": parsed_cnt,
        "agree_with_logit_count": agree_cnt,
        "parsed_correct_count": correct_cnt,
        "samples": results,
    }


def _select_balanced_h6_sample(items: list[DiagCase], n_parents: int = 8) -> list[DiagCase]:
    by_parent: dict[str, list[DiagCase]] = {}
    for c in items:
        by_parent.setdefault(c.parent, []).append(c)
    selected = []
    for pid in sorted(by_parent)[:n_parents]:
        selected.extend(by_parent[pid])
    if len(selected) != 2 * n_parents:
        raise ValueError(f"Expected {2 * n_parents} sample items, got {len(selected)}")
    if sum(c.true_is_yes for c in selected) != n_parents:
        raise ValueError("Greedy sample must be yes/no balanced")
    return selected


def _diagnose_single_model(
    name: str,
    root: Path,
    calib_arms: dict[str, list[DiagCase]],
    arms: dict[str, list[DiagCase]],
    batch_size: int,
) -> tuple[dict, list[dict]]:
    """Run all diagnostics for one model inside an isolated scope so tensors release on return."""
    import torch

    spec = MODELS[name]
    verify_files(root, spec["sha256"])
    tok = load_tokenizer(root)
    if not isinstance(tok.chat_template, str) or not tok.chat_template:
        raise ValueError(f"Expected non-empty string chat_template for {name}")
    template_sha256 = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    print(f"Diagnosing {spec['repo']}", flush=True)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model, _, meta = load_causal_lm(root, device="cuda", dtype="bfloat16")
    head = model.get_output_embeddings()
    if (any(p.dtype != torch.bfloat16 for p in model.parameters())
            or head.weight.dtype != torch.bfloat16):
        raise ValueError("Expected BF16 weights")
    model_report: dict = {
        "repo": spec["repo"],
        "revision": spec["revision"],
        "model_artifact_sha256": meta["model_artifact_sha256"],
        "template_sha256": template_sha256,
        "button_ids": {k: button_ids(tok, k) for k in BUTTONS},
        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        "calibration": {},
        "arms": {},
        "greedy": {},
    }
    all_rows: list[dict] = []
    for key, items in calib_arms.items():
        summ, rows, ser = _score_diag_batch(model, tok, items, batch_size, name)
        model_report["calibration"][key] = summ
        all_rows.extend(ser)
        if key == "orig_h6_explicit":
            sample = _select_balanced_h6_sample(items, n_parents=8)
            sample_ids = {(c.parent, c.question) for c in sample}
            sample_rows = [r for r in rows if (r[0].parent, r[0].question) in sample_ids]
            model_report["greedy"]["orig_h6_explicit"] = _run_greedy_sample(
                model, tok, sample, sample_rows, max_new_tokens=16
            )
    for arm_name, items in arms.items():
        summ, rows, ser = _score_diag_batch(model, tok, items, batch_size, name)
        model_report["arms"][arm_name] = summ
        all_rows.extend(ser)
        if arm_name == "h6_explicit_isolated_membership":
            sample = _select_balanced_h6_sample(items, n_parents=8)
            sample_ids = {(c.parent, c.question) for c in sample}
            sample_rows = [r for r in rows if (r[0].parent, r[0].question) in sample_ids]
            model_report["greedy"]["h6_explicit_isolated_membership"] = _run_greedy_sample(
                model, tok, sample, sample_rows, max_new_tokens=16
            )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_reserved()
    total = torch.cuda.get_device_properties(0).total_memory
    if peak > 0.85 * total:
        raise RuntimeError("Peak reserved VRAM exceeded 85%.")
    model_report["total_vram_bytes"] = total
    model_report["peak_reserved_bytes"] = peak
    model_report["elapsed_seconds"] = time.perf_counter() - t0
    return model_report, all_rows


def _build_calib_arms(base_cases) -> dict[str, list[DiagCase]]:
    calib_arms: dict[str, list[DiagCase]] = {}
    for study in ("H5", "H6"):
        for cond in ("full", "explicit"):
            key = f"orig_{study.lower()}_{cond}"
            sub = []
            for c in base_cases:
                if c.study != study or c.condition != cond:
                    continue
                if study == "H5":
                    opt0 = next(ln for ln in c.prompt.splitlines() if ln.startswith("0: "))
                    yb = 0 if "はい" in opt0 else 1
                else:
                    yb = 0 if "はいなら A" in c.prompt else 1
                sub.append(DiagCase(key, study, c.parent, c.question, c.prompt,
                                    c.correct, yb, c.correct == yb))
            calib_arms[key] = sub
    return calib_arms


def run_diagnostics(
    paths: dict[str, Path],
    out_path: Path,
    batch_size: int = 4,
    rows_out_path: Path | None = None,
) -> dict:
    import numpy
    import safetensors
    import torch
    import transformers

    resolved_rows_out = rows_out_path if rows_out_path is not None else _default_rows_out(out_path)
    if out_path.resolve() == resolved_rows_out.resolve():
        raise ValueError("Output JSON and rows JSONL paths must differ.")
    for target in (out_path, resolved_rows_out):
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required for diagnostics")
    _check_hardlink_support(out_path.parent, resolved_rows_out.parent)

    base_cases = build_cases()
    arms, arm_digests = build_diagnostic_arms()
    calib_arms = _build_calib_arms(base_cases)

    report = {
        "protocol": "receiver_dev_v2_diagnostics",
        "gate_verdict_allowed": False,
        "seeds": SEEDS,
        "parents_per_study": N_PARENTS,
        "cases_sha256": case_digest(base_cases),
        "arm_sha256": arm_digests,
        "rows_jsonl": resolved_rows_out.name if resolved_rows_out.parent == out_path.parent else str(resolved_rows_out),
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "safetensors": safetensors.__version__,
        "numpy": numpy.__version__,
        "batch_size": batch_size,
        "models": {},
    }
    all_rows: list[dict] = []

    with gpu_lock(label="model_screening_diagnostics"):
        for name, root in paths.items():
            try:
                model_report, model_rows = _diagnose_single_model(name, root, calib_arms, arms, batch_size)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            report["models"][name] = model_report
            all_rows.extend(model_rows)
        _publish_diagnostics(report, all_rows, out_path, resolved_rows_out)
    return report


_PUBLISH_THREAD_LOCK = threading.RLock()


def _check_hardlink_support(*dirs: Path) -> None:
    seen: set[Path] = set()
    for raw_dir in dirs:
        resolved = raw_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        resolved.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=resolved) as td:
            probe = Path(td) / "probe"
            probe.write_bytes(b"")
            _link_diagnostic(probe, Path(td) / "probe_link")


@contextmanager
def _publish_lock(out_path: Path, rows_path: Path, timeout_seconds: float = 60.0):
    key = "\0".join(sorted({str(out_path.resolve()), str(rows_path.resolve())}))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"beyond_tokens_pub_{digest}.lock"
    with _PUBLISH_THREAD_LOCK:
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o666)
        acquired = False
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\n")
            start = time.monotonic()
            while True:
                try:
                    _acquire_os_lock(fd)
                    acquired = True
                    break
                except OSError:
                    if (time.monotonic() - start) >= timeout_seconds:
                        raise TimeoutError(f"Timed out waiting for publish lock {lock_path}")
                    time.sleep(0.05)
            yield
        finally:
            try:
                if acquired:
                    _release_os_lock(fd)
            finally:
                os.close(fd)


def _link_diagnostic(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno in (errno.ENOTSUP, errno.ENOSYS, errno.EPERM) or getattr(exc, "winerror", None) in (1, 50):
            raise OSError(exc.errno, "Diagnostic output requires a location allowing hard links", target) from exc
        raise


def _publish_diagnostics(report: dict, rows: list[dict], out_path: Path, rows_path: Path) -> None:
    """Publish rows before the summary, rolling back our rows only if summary wasn't linked."""
    with tempfile.TemporaryDirectory(dir=out_path.parent) as json_dir, \
            tempfile.TemporaryDirectory(dir=rows_path.parent) as rows_dir:
        tmp_json = Path(json_dir) / "summary.json"
        tmp_rows = Path(rows_dir) / "rows.jsonl"
        tmp_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        with tmp_rows.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        # Each temporary file is on its destination's filesystem. link() fails
        # if another run published that path while inference was running.
        with _publish_lock(out_path, rows_path):
            try:
                _link_diagnostic(tmp_rows, rows_path)
                _link_diagnostic(tmp_json, out_path)
            except BaseException:
                try:
                    summary_published = os.path.samestat(tmp_json.stat(), out_path.lstat())
                except FileNotFoundError:
                    summary_published = False
                if not summary_published:
                    try:
                        if os.path.samestat(tmp_rows.stat(), rows_path.lstat()):
                            rows_path.unlink()
                    except FileNotFoundError:
                        pass
                raise


def _non_empty_path(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError("Path argument must not be empty")
    return Path(value)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=_non_empty_path, required=True)
    parser.add_argument("--qwen4b", type=_non_empty_path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=_non_empty_path, required=True)
    parser.add_argument("--rows-out", type=_non_empty_path, default=None)
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    report = run_diagnostics(
        {"baseline": args.baseline, "4b": args.qwen4b},
        args.out,
        args.batch_size,
        rows_out_path=args.rows_out,
    )
    print(json.dumps({
        name: {k: v["accuracy"] for k, v in m["arms"].items()}
        for name, m in report["models"].items()
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

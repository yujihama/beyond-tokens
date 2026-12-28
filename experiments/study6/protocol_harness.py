"""CPU-side protocol harness connecting Study 6 data/extractors to experiments.common.

Pure CPU module (no PyTorch / GPU / LLM imports). Enforces:
- protocol/message_template.jsonl and protocol/trial_template.jsonl schemas
- H6 extraction coordinates (4 layers x 4 positions vs 4 layers x 12 positions)
- L6 three-turn token allocation and truncation accounting (no carryover)
- CSV export matching scripts/paired_analysis.py H6 and L6 modes
- Dev-split power estimation for H6 gate criteria
- Disjointness verification via experiments.common helpers
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.common import (
    JsonlWriter,
    canonical_table_signature,
    check_disjoint_splits,
    check_structural_overlap,
    layer_indices_by_fraction,
    make_message_record,
    make_trial_record,
    validate_jsonl_file,
    write_json,
)
from experiments.study6.data_h6_l6 import (
    DATA_GENERATOR_VERSION,
    PROMPT_VERSION,
    ParentCase,
    SplitBundle,
    allocate_turn_limits,
)
from experiments.study6.fact_extractor_l6 import L6FactReview

TAIL_SLOTS = 16
H6_MAIN_POSITIONS_1BASED = (4, 8, 12, 16)
H6_ONEWAY_48_POSITIONS_1BASED = tuple(range(5, 17))  # 12 tail positions -> 4x12 = 48
H6_ONEWAY_16_POSITIONS_1BASED = (4, 8, 12, 16)

H6_CSV_FIELDS = ("parent_id", "stratum", "main", "control1", "control2")
L6_CSV_FIELDS = (
    "parent_id",
    "stratum",
    "latent",
    "short",
    "long",
    "short_tokens",
    "long_tokens",
    "short_facts",
    "long_facts",
    "one_latent",
    "one_long",
)


def h6_extraction_spec(num_layers: int) -> dict[str, Any]:
    """Return exact extraction layer/position coordinates (0-based indices) for H6."""
    layers = layer_indices_by_fraction(num_layers, (0.25, 0.50, 0.75, 1.00))
    main_pos_0based = [p - 1 for p in H6_MAIN_POSITIONS_1BASED]
    oneway48_pos_0based = [p - 1 for p in H6_ONEWAY_48_POSITIONS_1BASED]
    oneway16_pos_0based = [p - 1 for p in H6_ONEWAY_16_POSITIONS_1BASED]
    return {
        "num_layers": num_layers,
        "tail_slots": TAIL_SLOTS,
        "layers_0based": layers,
        "element_order": "layer_asc,position_asc",
        "main_per_turn": {
            "layers": layers,
            "positions_1based": list(H6_MAIN_POSITIONS_1BASED),
            "positions_0based": main_pos_0based,
            "vectors_per_turn": len(layers) * len(main_pos_0based),
            "total_vectors_3turns": 3 * len(layers) * len(main_pos_0based),
        },
        "control1_oneway_48": {
            "layers": layers,
            "positions_1based": list(H6_ONEWAY_48_POSITIONS_1BASED),
            "positions_0based": oneway48_pos_0based,
            "total_vectors": len(layers) * len(oneway48_pos_0based),
        },
        "aux_oneway_16": {
            "layers": layers,
            "positions_1based": list(H6_ONEWAY_16_POSITIONS_1BASED),
            "positions_0based": oneway16_pos_0based,
            "total_vectors": len(layers) * len(oneway16_pos_0based),
        },
    }


def verify_splits_with_common(bundles: Mapping[str, SplitBundle]) -> dict[str, Any]:
    """Cross-check Study 6 split bundles using experiments.common helpers."""
    id_splits = {name: [p.parent_id for p in b.parents] for name, b in bundles.items()}
    sig_splits = {
        name: [canonical_table_signature(p.s, p.f, p.g) for p in b.parents]
        for name, b in bundles.items()
    }
    return {
        "parent_id_check": check_disjoint_splits(id_splits, label="parent_id"),
        "table_signature_check": check_structural_overlap(
            sig_splits, label="canonical_table_signature"
        ),
    }


ONE_WAY_CONDITIONS = frozenset(
    {
        "one_way",
        "one_way_text",
        "one_short",
        "one_mid128",
        "one_mid512",
        "one_long",
        "one_way_32",
        "one_way_128",
        "one_way_512",
        "one_way_2048",
        "one_latent",
        "one_way_48",
        "one_way_16",
        "one_way_compute_matched",
        "one_way_structured_full",
    }
)


def apply_turn_token_limit(
    generated_ids: Sequence[int],
    turn_limit: int,
    eos_reached: bool,
    receiver_context_cap: int | None = None,
) -> dict[str, Any]:
    """Account for generated, sent, and receiver-truncated token counts with no carryover."""
    if turn_limit < 1:
        raise ValueError(f"turn_limit must be >= 1, got {turn_limit}")
    gen = list(generated_ids)
    sent = gen[:turn_limit]
    # Cutting a longer generation (even one that ended with EOS later) hits the limit.
    reached_limit = (len(gen) > turn_limit) or (len(gen) == turn_limit and not eos_reached)
    if eos_reached and len(gen) <= turn_limit:
        stop_reason = "eos"
    elif len(gen) > turn_limit:
        stop_reason = "truncated_to_turn_limit"
    elif reached_limit:
        stop_reason = "length_limit"
    else:
        stop_reason = "stopped_before_limit"

    if receiver_context_cap is not None and len(sent) > receiver_context_cap:
        received = sent[:receiver_context_cap]
        receiver_truncated = True
    else:
        received = sent
        receiver_truncated = False

    return {
        "generated_tokens": len(gen),
        "sent_token_ids": sent,
        "sent_tokens": len(sent),
        "received_token_ids": received,
        "received_tokens": len(received),
        "reached_limit": reached_limit,
        "stop_reason": stop_reason,
        "receiver_truncated": receiver_truncated,
    }


def check_latent_tensor_transfer(
    sent_tensor: Any,
    received_tensor: Any,
    expected_shape: Sequence[int],
    expected_dtype: str,
    element_order: str,
) -> dict[str, Any]:
    """Verify shape, dtype, element order, and exact equality for latent tensors."""
    s_shape = list(sent_tensor.shape)
    r_shape = list(received_tensor.shape)
    s_dtype = str(sent_tensor.dtype)
    r_dtype = str(received_tensor.dtype)
    exp_shape = list(expected_shape)
    shape_ok = (s_shape == exp_shape) and (r_shape == exp_shape)
    dtype_ok = (s_dtype == expected_dtype) and (r_dtype == expected_dtype)
    if hasattr(sent_tensor, "detach") and hasattr(received_tensor, "detach"):
        import torch

        vals_ok = bool(shape_ok and dtype_ok and torch.equal(sent_tensor.detach().cpu(), received_tensor.detach().cpu()))
    else:
        vals_ok = bool(
            shape_ok
            and dtype_ok
            and np.array_equal(np.asarray(sent_tensor), np.asarray(received_tensor))
        )
    return {
        "tensor_match": vals_ok,
        "shape": s_shape,
        "dtype": s_dtype,
        "element_order": element_order,
        "shape_ok": shape_ok,
        "dtype_ok": dtype_ok,
    }


def l6_fact_review_dict_for_template(review: L6FactReview) -> dict[str, Any]:
    """Project L6FactReview strictly onto protocol/message_template.jsonl fact_review keys."""
    return {
        "targets": list(review.targets),
        "reviewer_1_values": list(review.reviewer_1_values),
        "reviewer_1_evidence": list(review.reviewer_1_evidence),
        "reviewer_2_values": list(review.reviewer_2_values),
        "reviewer_2_evidence": list(review.reviewer_2_evidence),
        "initial_matches": review.initial_matches,
        "disagreements": review.disagreements,
        "adjudicated_values": list(review.adjudicated_values),
        "adjudication_reasons": list(review.adjudication_reasons),
        "final_values": list(review.final_values),
        "correct_after_freeze": list(review.correct_after_freeze),
        "n_facts": review.n_facts,
        "route_tuples_recovered": None,
        "route_tuples_total": None,
        "route_tuples_added": None,
    }


def make_study6_message_record(
    *,
    run_id: str,
    experiment: str,
    parent: ParentCase,
    condition: str,
    exchange_id: str,
    message_id: str,
    turn: int,
    sender: str,
    receiver: str,
    medium: str,
    model_revision: str,
    tokenizer_revision: str,
    decoding_settings: dict[str, Any],
    sender_private_inputs: list[str],
    sender_visible_messages: list[str],
    receiver_private_inputs: list[str],
    receiver_visible_messages: list[str],
    seed: int | None = None,
    intervention: str | None = None,
    donor_message_id: str | None = None,
    total_token_limit: int | None = None,
    turn_token_limit: int | None = None,
    is_one_way: bool = False,
    fact_review: L6FactReview | None = None,
    **extra_template_fields: Any,
) -> dict[str, Any]:
    """Create a schema-validated message record for H6 or L6."""
    effective_one_way = is_one_way or (condition in ONE_WAY_CONDITIONS)
    if total_token_limit is not None:
        if effective_one_way:
            expected_turn_limit = total_token_limit
        else:
            alloc = allocate_turn_limits(total_token_limit)
            if turn not in (1, 2, 3):
                raise ValueError(f"turn must be 1..3 for 3-turn allocation, got {turn}")
            expected_turn_limit = alloc[turn - 1]
        if turn_token_limit is None:
            turn_token_limit = expected_turn_limit
        elif turn_token_limit != expected_turn_limit:
            mode_label = "one-way" if effective_one_way else f"3-turn(turn={turn})"
            raise ValueError(
                f"turn_token_limit mismatch for {mode_label} with total_token_limit={total_token_limit}: "
                f"got {turn_token_limit}, expected {expected_turn_limit}"
            )
    elif turn_token_limit is not None:
        raise ValueError("turn_token_limit cannot be specified without total_token_limit.")
    # Enforce explicit None (JSON null) unless the caller actually ran a tensor check.
    if "tensor_match" not in extra_template_fields:
        extra_template_fields["tensor_match"] = None
    fr_dict = None if fact_review is None else l6_fact_review_dict_for_template(fact_review)
    return make_message_record(
        fact_review=fr_dict,
        run_id=run_id,
        protocol_version=f"{DATA_GENERATOR_VERSION}:{PROMPT_VERSION}",
        experiment=experiment,
        split=parent.split,
        parent_id=parent.parent_id,
        child_id=parent.parent_id,
        stratum=parent.stratum,
        seed=seed,
        condition=condition,
        exchange_id=exchange_id,
        message_id=message_id,
        turn=turn,
        sender=sender,
        receiver=receiver,
        medium=medium,
        model_revision=model_revision,
        tokenizer_revision=tokenizer_revision,
        prompt_version=PROMPT_VERSION,
        decoding_settings=decoding_settings,
        sender_private_inputs=sender_private_inputs,
        sender_visible_messages=sender_visible_messages,
        receiver_private_inputs=receiver_private_inputs,
        receiver_visible_messages=receiver_visible_messages,
        intervention=intervention,
        donor_message_id=donor_message_id,
        total_token_limit=total_token_limit,
        turn_token_limit=turn_token_limit,
        **extra_template_fields,
    )


def make_study6_trial_record(
    *,
    run_id: str,
    experiment: str,
    parent: ParentCase,
    question_id: str,
    train_seed: int,
    condition: str,
    message_id: str,
    model_revision: str,
    yes_button: str,
    predicted_button: str,
    score_yes: float,
    score_no: float,
    p_yes: float,
    correct_button_after_scoring: str,
    intervention: str | None = None,
    donor_world_id: str | None = None,
    error_type: str | None = None,
    elapsed_ms: float | None = None,
    peak_memory_mib: float | None = None,
    wire_bytes: int | None = None,
    trace_location: str | None = None,
) -> dict[str, Any]:
    """Create a schema-validated trial record for H6 or L6."""
    return make_trial_record(
        run_id=run_id,
        experiment=experiment,
        split=parent.split,
        protocol_version=f"{DATA_GENERATOR_VERSION}:{PROMPT_VERSION}",
        model_revision=model_revision,
        dictionary_version=None,
        world_id=parent.parent_id,
        parent_world_id=parent.parent_id,
        stratum=parent.stratum,
        question_id=question_id,
        train_seed=train_seed,
        condition=condition,
        message_id=message_id,
        word_id=None,
        receiver_queries_before_send=0,
        intervention=intervention,
        layer=None,
        position=None,
        donor_world_id=donor_world_id,
        yes_button=yes_button,
        predicted_button=predicted_button,
        score_yes=score_yes,
        score_no=score_no,
        p_yes=p_yes,
        correct_button_after_scoring=correct_button_after_scoring,
        error_type=error_type,
        elapsed_ms=elapsed_ms,
        peak_memory_mib=peak_memory_mib,
        wire_bytes=wire_bytes,
        trace_location=trace_location,
    )


def write_h6_csv(
    path: Path,
    parents: Sequence[ParentCase],
    scores_by_arm: Mapping[str, Mapping[str, float]],
) -> None:
    """Write H6 paired CSV for scripts/paired_analysis.py H6."""
    required_arms = ("main", "control1", "control2")
    for arm in required_arms:
        if arm not in scores_by_arm:
            raise KeyError(f"H6 CSV に必要な条件が不足しています: {arm}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=H6_CSV_FIELDS)
        writer.writeheader()
        for p in parents:
            row = {"parent_id": p.parent_id, "stratum": p.stratum}
            for arm in required_arms:
                val = float(scores_by_arm[arm][p.parent_id])
                if not (0.0 <= val <= 1.0):
                    raise ValueError(f"H6 score out of [0,1]: {arm} {p.parent_id} {val}")
                row[arm] = f"{val:.12f}"
            writer.writerow(row)


def write_l6_csv(
    path: Path,
    parents: Sequence[ParentCase],
    values_by_col: Mapping[str, Mapping[str, float]],
) -> None:
    """Write L6 paired CSV for scripts/paired_analysis.py L6."""
    value_cols = L6_CSV_FIELDS[2:]
    for col in value_cols:
        if col not in values_by_col:
            raise KeyError(f"L6 CSV に必要な列が不足しています: {col}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=L6_CSV_FIELDS)
        writer.writeheader()
        for p in parents:
            row = {"parent_id": p.parent_id, "stratum": p.stratum}
            for col in value_cols:
                val = float(values_by_col[col][p.parent_id])
                if not np.isfinite(val) or val < 0.0 or (not col.endswith("_tokens") and val > 1.0):
                    raise ValueError(f"L6 value out of range: {col} {p.parent_id} {val}")
                row[col] = f"{val:.12f}"
            writer.writerow(row)


def estimate_power_h6(
    main_scores: Sequence[float],
    control1_scores: Sequence[float],
    control2_scores: Sequence[float],
    strata: Sequence[str],
    candidate_ns: Sequence[int] = (128, 256, 384, 512, 640, 768),
    target_power: float = 0.80,
    sim_reps: int = 400,
    ci_draws: int = 1000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """Estimate statistical power for H6 gate criteria from dev parent-level scores.

    Gate criterion (docs/plan.md / protocol/analysis.md):
      mean(main - control1) >= 0.05 and lower95(main - control1) > 0,
      mean(main - control2) >= 0.05 and lower95(main - control2) > 0.
    """
    main = np.asarray(main_scores, dtype=np.float64)
    c1 = np.asarray(control1_scores, dtype=np.float64)
    c2 = np.asarray(control2_scores, dtype=np.float64)
    n_dev = len(strata)
    if not (len(main) == len(c1) == len(c2) == n_dev):
        raise ValueError("All score arrays and strata must have identical length.")

    unique_strata = sorted(set(strata))
    stratum_indices = {
        s: np.asarray([i for i, v in enumerate(strata) if v == s], dtype=np.int64)
        for s in unique_strata
    }
    d1 = main - c1
    d2 = main - c2
    rng = np.random.default_rng(seed)

    curve = []
    recommended_n: int | None = None
    for total_n in candidate_ns:
        base = total_n // len(unique_strata)
        rem = total_n % len(unique_strata)
        alloc = {s: base + (1 if idx < rem else 0) for idx, s in enumerate(unique_strata)}
        passes = 0
        for _ in range(sim_reps):
            picked = np.concatenate(
                [
                    rng.choice(stratum_indices[s], size=alloc[s], replace=True)
                    for s in unique_strata
                ]
            )
            sd1 = d1[picked]
            sd2 = d2[picked]
            if float(sd1.mean()) < 0.05 or float(sd2.mean()) < 0.05:
                continue
            sum1 = np.zeros(ci_draws, dtype=np.float64)
            sum2 = np.zeros(ci_draws, dtype=np.float64)
            offset = 0
            for s in unique_strata:
                k = alloc[s]
                idx_mat = rng.integers(offset, offset + k, size=(ci_draws, k))
                sum1 += sd1[idx_mat].sum(axis=1)
                sum2 += sd2[idx_mat].sum(axis=1)
                offset += k
            lo1 = float(np.percentile(sum1 / total_n, 2.5, method="linear"))
            lo2 = float(np.percentile(sum2 / total_n, 2.5, method="linear"))
            if lo1 > 0.0 and lo2 > 0.0:
                passes += 1
        power = passes / sim_reps
        curve.append({"n_parents": int(total_n), "estimated_power": round(power, 4)})
        if recommended_n is None and power >= target_power:
            recommended_n = int(total_n)

    return {
        "dev_parents": int(n_dev),
        "dev_mean_main": round(float(main.mean()), 6),
        "dev_mean_control1": round(float(c1.mean()), 6),
        "dev_mean_control2": round(float(c2.mean()), 6),
        "target_power": target_power,
        "sim_reps": sim_reps,
        "ci_draws": ci_draws,
        "curve": curve,
        "recommended_n": recommended_n,
    }


INTEGRITY_ONE_WAY_CONDITIONS = ONE_WAY_CONDITIONS | frozenset({"control1", "aux_one_way_16"})
INTEGRITY_THREE_TURN_CONDITIONS = frozenset(
    {
        "main",
        "control2",
        "reply_zero",
        "reply_replaced_recompute",
        "reply_replaced_fixed_m3",
        "short",
        "mid128",
        "mid512",
        "long",
        "oracle_m1",
        "oracle_m1_m2",
        "oracle_m1_m2_m3",
        "mixed_reply_text",
        "mixed_reply_latent",
    }
)


def check_trial_message_integrity(
    trials: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    require_full_chain: bool = True,
) -> dict[str, Any]:
    """Verify full referential, metadata, final-turn, scope, turn-order, and donor integrity.

    Checks:
    (i)   Every trial's message_id exists, and (parent_id, seed, condition) match.
    (ii)  When require_full_chain=True:
          - Final turn matches the condition family (1 for one-way, 3 for three-turn).
          - Every ID in sender_visible_messages / receiver_visible_messages exists with
            valid turn order (sender: ref.turn < msg.turn; receiver: ref.turn <= msg.turn)
            and matching (parent_id, seed, condition, exchange_id).
          - Turn-3 messages transitively reference at least one turn-1 (receiver_visible)
            and turn-2 (sender_visible) message.
          - control2 turn-2 has sender_visible_messages == [].
          - Sole cross-condition visible exception: reply_replaced_fixed_m3 turn-3
            sender_visible_messages may reference same-(parent_id, seed) main turn-2.
    (iii) Replacement interventions have an existing donor_message_id with the same seed,
          turn == 2, parent_id != msg.parent_id, and parent_id == trial.donor_world_id.
    """
    msg_by_id: dict[str, Mapping[str, Any]] = {}
    for m in messages:
        mid = m.get("message_id")
        if mid is not None:
            msg_by_id[str(mid)] = m

    missing_ids: list[str] = []
    metadata_mismatches: list[str] = []
    chain_errors: list[str] = []
    donor_errors: list[str] = []
    matched = 0

    for t in trials:
        mid = t.get("message_id")
        if mid is None or str(mid) not in msg_by_id:
            missing_ids.append(str(mid))
            continue
        msg = msg_by_id[str(mid)]
        matched += 1

        t_parent = t.get("parent_world_id") or t.get("world_id")
        t_seed = t.get("train_seed")
        t_cond = t.get("condition")
        if (
            (t_parent is not None and msg.get("parent_id") != t_parent)
            or (t_seed is not None and msg.get("seed") != t_seed)
            or (t_cond is not None and msg.get("condition") != t_cond)
        ):
            metadata_mismatches.append(
                f"{mid}:trial=({t_parent},{t_seed},{t_cond})!=msg=({msg.get('parent_id')},{msg.get('seed')},{msg.get('condition')})"
            )

        if require_full_chain:
            m_cond = msg.get("condition")
            m_turn = msg.get("turn")
            expected_final_turn: int | None = None
            if m_cond in INTEGRITY_ONE_WAY_CONDITIONS:
                expected_final_turn = 1
            elif m_cond in INTEGRITY_THREE_TURN_CONDITIONS:
                expected_final_turn = 3
            if expected_final_turn is not None and m_turn != expected_final_turn:
                chain_errors.append(
                    f"{mid}:unexpected_final_turn(cond={m_cond},turn={m_turn},expected={expected_final_turn})"
                )

        if require_full_chain and msg.get("turn") == 3:
            r_vis = [str(x) for x in (msg.get("receiver_visible_messages") or [])]
            s_vis = [str(x) for x in (msg.get("sender_visible_messages") or [])]
            has_t1 = any(
                rid in msg_by_id and msg_by_id[rid].get("turn") == 1 for rid in r_vis
            )
            t2_refs = [
                msg_by_id[sid] for sid in s_vis
                if sid in msg_by_id and msg_by_id[sid].get("turn") == 2
            ]
            has_t2 = len(t2_refs) > 0
            if not (has_t1 and has_t2):
                chain_errors.append(f"{mid}:turn3_missing_chain(has_t1={has_t1},has_t2={has_t2})")
            else:
                for m2 in t2_refs:
                    m2_sv = [str(x) for x in (m2.get("sender_visible_messages") or [])]
                    if msg.get("condition") == "control2":
                        if m2_sv:
                            chain_errors.append(f"{mid}:control2_turn2_has_sender_visible_via_t3({m2_sv})")
                    else:
                        m2_has_t1 = any(
                            x in msg_by_id and msg_by_id[x].get("turn") == 1 for x in m2_sv
                        )
                        if not m2_has_t1:
                            chain_errors.append(f"{mid}:turn2_missing_turn1_sender_visible_via_t3({m2.get('message_id')})")

        t_intv = str(t.get("intervention") or "")
        if "replaced" in t_intv:
            donor_mid = msg.get("donor_message_id")
            t_donor = t.get("donor_world_id")
            if donor_mid is None or str(donor_mid) not in msg_by_id:
                donor_errors.append(f"{mid}:missing_donor_message_id={donor_mid}")
            else:
                dm = msg_by_id[str(donor_mid)]
                if dm.get("parent_id") == msg.get("parent_id"):
                    donor_errors.append(f"{mid}:donor_same_parent({dm.get('parent_id')})")
                if t_donor is not None and dm.get("parent_id") != t_donor:
                    donor_errors.append(
                        f"{mid}:donor_parent_mismatch({dm.get('parent_id')}!={t_donor})"
                    )
                if dm.get("turn") != 2:
                    donor_errors.append(f"{mid}:donor_bad_turn({dm.get('turn')})")
                if dm.get("seed") != msg.get("seed"):
                    donor_errors.append(f"{mid}:donor_seed_mismatch({dm.get('seed')}!={msg.get('seed')})")

    if require_full_chain:
        for mid, msg in msg_by_id.items():
            cur_turn = msg.get("turn")
            cur_parent = msg.get("parent_id")
            cur_seed = msg.get("seed")
            cur_cond = msg.get("condition")
            cur_ex = msg.get("exchange_id")
            cur_scope = (cur_parent, cur_seed, cur_cond, cur_ex)

            s_vis_list = list(msg.get("sender_visible_messages") or [])
            if cur_turn == 1 and s_vis_list:
                chain_errors.append(f"{mid}:turn1_has_sender_visible({s_vis_list})")
            if cur_turn == 2:
                if cur_cond == "control2":
                    if s_vis_list:
                        chain_errors.append(f"{mid}:control2_turn2_has_sender_visible({s_vis_list})")
                else:
                    has_t1_s = any(
                        str(sr) in msg_by_id and msg_by_id[str(sr)].get("turn") == 1
                        for sr in s_vis_list
                    )
                    if not has_t1_s:
                        chain_errors.append(f"{mid}:turn2_missing_turn1_sender_visible")

            for sref in s_vis_list:
                sr = str(sref)
                if sr not in msg_by_id:
                    chain_errors.append(f"{mid}:missing_sender_ref={sr}")
                    continue
                rm = msg_by_id[sr]
                if cur_turn is not None and rm.get("turn") is not None:
                    if int(rm["turn"]) >= int(cur_turn):
                        chain_errors.append(f"{mid}:bad_sender_turn_order({sr})")
                rm_scope = (rm.get("parent_id"), rm.get("seed"), rm.get("condition"), rm.get("exchange_id"))
                is_fixed_m3_exc = (
                    cur_cond == "reply_replaced_fixed_m3"
                    and cur_turn == 3
                    and rm.get("parent_id") == cur_parent
                    and rm.get("seed") == cur_seed
                    and rm.get("condition") == "main"
                    and rm.get("turn") == 2
                )
                if rm_scope != cur_scope and not is_fixed_m3_exc:
                    chain_errors.append(f"{mid}:sender_ref_scope_mismatch({sr}:{rm_scope}!={cur_scope})")

            for rref in (msg.get("receiver_visible_messages") or []):
                rr = str(rref)
                if rr not in msg_by_id:
                    chain_errors.append(f"{mid}:missing_receiver_ref={rr}")
                    continue
                rm = msg_by_id[rr]
                if cur_turn is not None and rm.get("turn") is not None:
                    if int(rm["turn"]) > int(cur_turn):
                        chain_errors.append(f"{mid}:bad_receiver_turn_order({rr})")
                rm_scope = (rm.get("parent_id"), rm.get("seed"), rm.get("condition"), rm.get("exchange_id"))
                if rm_scope != cur_scope:
                    chain_errors.append(f"{mid}:receiver_ref_scope_mismatch({rr}:{rm_scope}!={cur_scope})")

            dref = msg.get("donor_message_id")
            if dref is not None:
                if str(dref) not in msg_by_id:
                    donor_errors.append(f"{mid}:msg_missing_donor_ref={dref}")
                else:
                    dm = msg_by_id[str(dref)]
                    if dm.get("parent_id") == cur_parent:
                        donor_errors.append(f"{mid}:msg_donor_same_parent({dm.get('parent_id')})")
                    if dm.get("turn") != 2:
                        donor_errors.append(f"{mid}:msg_donor_bad_turn({dm.get('turn')})")
                    if dm.get("seed") != cur_seed:
                        donor_errors.append(f"{mid}:msg_donor_seed_mismatch({dm.get('seed')}!={cur_seed})")

    passed = (
        len(missing_ids) == 0
        and len(metadata_mismatches) == 0
        and len(chain_errors) == 0
        and len(donor_errors) == 0
    )
    return {
        "total_trials": len(trials),
        "total_messages": len(messages),
        "matched": matched,
        "missing_count": len(missing_ids),
        "missing_message_ids_sample": missing_ids[:10],
        "metadata_mismatch_count": len(metadata_mismatches),
        "metadata_mismatches_sample": metadata_mismatches[:10],
        "chain_error_count": len(chain_errors),
        "chain_errors_sample": chain_errors[:10],
        "donor_error_count": len(donor_errors),
        "donor_errors_sample": donor_errors[:10],
        "passed": passed,
    }


def write_and_validate_records(
    path: Path,
    records: Sequence[dict[str, Any]],
) -> int:
    """Write JSONL via common.JsonlWriter and immediately validate."""
    with JsonlWriter(path, mode="w") as writer:
        writer.write_all(records)
    return validate_jsonl_file(path)


__all__ = [
    "H6_CSV_FIELDS",
    "L6_CSV_FIELDS",
    "ONE_WAY_CONDITIONS",
    "TAIL_SLOTS",
    "apply_turn_token_limit",
    "check_latent_tensor_transfer",
    "check_trial_message_integrity",
    "estimate_power_h6",
    "h6_extraction_spec",
    "l6_fact_review_dict_for_template",
    "make_study6_message_record",
    "make_study6_trial_record",
    "verify_splits_with_common",
    "write_and_validate_records",
    "write_h6_csv",
    "write_json",
    "write_l6_csv",
]

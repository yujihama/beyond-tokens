"""One-pass Wave 3 external-audit differential rerun (GPU < 90s, acquires gpu_lock).

Fixes applied:
1. Row-by-row copy of saved <SIG_0>..<SIG_7> embeddings into emb_g3.weight with torch.equal assertion.
2. Preserves G4 v1 audit files UNTOUCHED, saves ground_truth_eval_v1.jsonl, verifies exact offline
   reproduction via score_locked_predictions().
3. Runs G4 v2 (clean change_question excluding q_local=0 self-comparisons) into
   results/G4/exploratory/v2_clean_question_change/ using freeze_predictions(..., extra_manifest=META_BASE).
4. Re-evaluates G5 D-group and Q-group on embedding-verified QWEN_15B, keeps M-group (QWEN_05B,
   directly trained) untouched, records agree_const_0/agree_const_1/agree_with_none for all D_two_hop
   and Q_composite conditions, and stores pre-fix vs post-fix audit metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    gpu_lock,
    load_causal_lm,
    load_tokenizer,
    make_trial_record,
    set_offline_env,
    utc_now_iso,
    write_json,
)
from experiments.extensions.g4_harness import (
    CLASSES,
    DELTA_THRESHOLD,
    RESEARCH_AGENT_KEYS,
    ExplorationProxy,
    Intervention,
    RecordedInterventionEnvironment,
    _intervention_dict,
    _utc_now_iso,
    build_g4_v3_feature,
    freeze_predictions,
    load_and_verify_locked_predictions,
    score_locked_predictions,
    split_token_ids_for_position,
)
from experiments.extensions.run_g2_g5_exploratory import (
    EXP_DATA_DIR,
    EXP_ROOT,
    G2_OUT,
    G3_OUT,
    G4_OUT,
    G5_OUT,
    META_BASE,
    PREREG_JSON,
    PREREG_MD,
    SIG_TOKENS,
    _eval_msg_buckets,
    _eval_text_prompts,
    _extract_layer_h,
    _flat_q_list,
    _get_w01,
    _index_split,
    _paired_comparison_summary,
    _pretensorize_q_buckets,
    _read_jsonl,
    _sha256_file,
    _write_jsonl,
)
from experiments.g0_g1.data_g1 import format_full_prompt


def restore_sig_rows_verified(emb_weight, sig_ids: list[int], saved_rows) -> float:
    """Copy each restored symbol embedding row individually and assert exact equality."""
    import torch

    dev = emb_weight.device
    dt = emb_weight.dtype
    saved_t = saved_rows.to(device=dev, dtype=dt)
    with torch.no_grad():
        before_norm = float(torch.stack([emb_weight[tid].float() for tid in sig_ids]).norm().item())
        for i, tid in enumerate(sig_ids):
            emb_weight[tid].copy_(saved_t[i])
        for i, tid in enumerate(sig_ids):
            if not torch.equal(emb_weight[tid], saved_t[i]):
                raise AssertionError(f"Row {tid} ({i}) failed torch.equal after direct copy.")
        after_norm = float(torch.stack([emb_weight[tid].float() for tid in sig_ids]).norm().item())
    assert abs(after_norm - float(saved_t.float().norm().item())) < 1e-2, (
        after_norm,
        float(saved_t.float().norm().item()),
    )
    return round(abs(after_norm - before_norm), 6)


def upgrade_legacy_ground_truth_files() -> dict[str, int]:
    """Attach one_intervention and intervention_spec_version to v1/v2 ground truth JSONLs without touching locks."""
    upgraded: dict[str, int] = {}
    targets = (
        (
            "g4_v1",
            G4_OUT / "predictions_locked.jsonl",
            G4_OUT / "ground_truth_eval_v1.jsonl",
            "eval_ground_truth_v1",
        ),
        (
            "g4_v2",
            G4_OUT / "v2_clean_question_change" / "predictions_locked.jsonl",
            G4_OUT / "v2_clean_question_change" / "ground_truth_eval.jsonl",
            "eval_ground_truth_v2",
        ),
    )
    for spec_ver, pred_p, gt_p, expected_rt in targets:
        iv_map: dict[tuple[str, str], dict[str, Any]] = {}
        for row in _read_jsonl(pred_p):
            key = (row["environment_id"], row["one_intervention"]["intervention_id"])
            if key in iv_map:
                assert iv_map[key] == row["one_intervention"], (spec_ver, key)
            else:
                iv_map[key] = row["one_intervention"]
        gt_rows = _read_jsonl(gt_p)
        new_rows = []
        for r in gt_rows:
            key = (r["environment_id"], r["intervention_id"])
            if key not in iv_map:
                raise KeyError(f"Missing intervention {key} in {pred_p}")
            rec = dict(r)
            rec["intervention_spec_version"] = spec_ver
            rec["one_intervention"] = iv_map[key]
            rec.setdefault("record_type", expected_rt)
            new_rows.append(rec)
        _write_jsonl(gt_p, new_rows)
        upgraded[spec_ver] = len(new_rows)
    return upgraded


def _build_g4_envs(
    ev_wids,
    ev_k_w,
    ev_qs,
    Z_ev_np,
    eval_single_custom,
    clean_change_question: bool,
    feature_mode: str = "v3_23d",
) -> tuple[list[RecordedInterventionEnvironment], dict[str, np.ndarray]]:
    by_bits: dict[str, list[int]] = {}
    for wi, w in enumerate(ev_wids):
        by_bits.setdefault(ev_k_w[w]["bits"], []).append(wi)
    env_world_indices = []
    for bpat in sorted(by_bits):
        env_world_indices.extend(by_bits[bpat][:4])
    assert len(env_world_indices) == 32

    base_pyes = {}
    for wi in env_world_indices:
        z_s0 = Z_ev_np[wi]
        for qi_local in range(6):
            base_pyes[(wi, qi_local)] = eval_single_custom(z_s0, ev_qs[wi * 6 + qi_local], 0)

    def _mk_feat(
        kind: str,
        comp: int,
        pos_m: int,
        z_vec: np.ndarray,
        q_before: dict[str, Any],
        q_after: dict[str, Any],
    ) -> np.ndarray:
        if feature_mode == "v3_23d":
            return build_g4_v3_feature(kind, comp, pos_m, z_vec, q_before, q_after)
        feat = np.zeros(17, dtype=np.float64)
        k_map = {"suppress_component": 0, "swap_signal": 1, "change_position": 2, "change_question": 3}
        feat[k_map[kind]] = 1.0
        if kind in ("suppress_component", "change_question"):
            feat[4 + comp] = 1.0
        feat[7 + pos_m] = 1.0
        feat[10] = 1.0 if q_after["q_idx"] == 1 else 0.0
        feat[11 + q_after["area_idx"]] = 1.0
        feat[14:17] = z_vec
        return feat

    g4_envs: list[RecordedInterventionEnvironment] = []
    iv_features_map: dict[str, np.ndarray] = {}
    rng_g4 = random.Random(20261227)

    for e_idx, wi in enumerate(env_world_indices):
        eid = f"ENV{e_idx:02d}"
        z_self = Z_ev_np[wi].copy()
        donors = rng_g4.sample([j for j in range(len(ev_wids)) if j != wi], 12)
        q_base = ev_qs[wi * 6 + 0]
        q_base_1 = ev_qs[wi * 6 + 1]
        p_base = base_pyes[(wi, 0)]
        spec_list = []
        cid = 0

        # 12 suppress_component
        for comp in range(3):
            for q_local in (0, 2, 4, 1):
                q_use = ev_qs[wi * 6 + q_local]
                z_mod = z_self.copy()
                z_mod[comp] = 0.0
                p_aft = eval_single_custom(z_mod, q_use, 0)
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "suppress_component", comp, 0, q_use["q_idx"] == 1, 0, 1.0)
                z_delta = np.zeros(3, dtype=np.float64)
                z_delta[comp] = -z_self[comp]
                feat = _mk_feat("suppress_component", comp, 0, z_delta, q_use, q_use)
                spec_list.append((iv, round(p_aft - base_pyes[(wi, q_local)], 6), feat))
                cid += 1

        # 16 swap_signal
        for d_wi in donors[:8]:
            z_don = Z_ev_np[d_wi]
            for q_local in (0, 2):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = eval_single_custom(z_don, q_use, 0)
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "swap_signal", 0, 0, False, 1 if z_don[q_use["area_idx"]] >= z_self[q_use["area_idx"]] else -1, 1.0)
                feat = _mk_feat("swap_signal", 0, 0, z_don - z_self, q_use, q_use)
                spec_list.append((iv, round(p_aft - base_pyes[(wi, q_local)], 6), feat))
                cid += 1

        # 12 change_position
        for pos_m in (1, 2):
            for q_local in range(6):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = eval_single_custom(z_self, q_use, pos_m)
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_position", 0, pos_m, q_use["q_idx"] == 1, 0, 1.0)
                feat = _mk_feat("change_position", 0, pos_m, np.zeros(3, dtype=np.float64), q_use, q_use)
                spec_list.append((iv, round(p_aft - base_pyes[(wi, q_local)], 6), feat))
                cid += 1

        # 12 change_question
        if not clean_change_question:
            for q_local in range(6):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = base_pyes[(wi, q_local)]
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_use["area_idx"], 0, q_use["q_idx"] == 1, 0, 1.0)
                feat = _mk_feat("change_question", q_use["area_idx"], 0, z_self, q_base, q_use)
                spec_list.append((iv, round(p_aft - p_base, 6), feat))
                cid += 1
            z_don_cq = Z_ev_np[donors[0]]
            p_base_don = eval_single_custom(z_don_cq, q_base, 0)
            for q_local in range(6):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = eval_single_custom(z_don_cq, q_use, 0)
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_use["area_idx"], 0, q_use["q_idx"] == 1, 1, 1.0)
                feat = _mk_feat("change_question", q_use["area_idx"], 0, z_don_cq, q_base, q_use)
                spec_list.append((iv, round(p_aft - p_base_don, 6), feat))
                cid += 1
        else:
            # All 12 change_question items compare genuinely distinct questions:
            # (1..5 vs base 0) + (2 vs base 1) for both self and donor contexts.
            for q_local in (1, 2, 3, 4, 5):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = base_pyes[(wi, q_local)]
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_use["area_idx"], 0, q_use["q_idx"] == 1, 0, 1.0)
                feat = _mk_feat("change_question", q_use["area_idx"], 0, z_self, q_base, q_use)
                spec_list.append((iv, round(p_aft - p_base, 6), feat))
                cid += 1
            q_self_2 = ev_qs[wi * 6 + 2]
            iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_self_2["area_idx"], 0, q_self_2["q_idx"] == 1, 0, 1.0)
            feat = _mk_feat("change_question", q_self_2["area_idx"], 0, z_self, q_base_1, q_self_2)
            spec_list.append((iv, round(base_pyes[(wi, 2)] - base_pyes[(wi, 1)], 6), feat))
            cid += 1

            z_don_cq = Z_ev_np[donors[0]]
            p_base_don = eval_single_custom(z_don_cq, q_base, 0)
            for q_local in (1, 2, 3, 4, 5):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = eval_single_custom(z_don_cq, q_use, 0)
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_use["area_idx"], 0, q_use["q_idx"] == 1, 1, 1.0)
                feat = _mk_feat("change_question", q_use["area_idx"], 0, z_don_cq, q_base, q_use)
                spec_list.append((iv, round(p_aft - p_base_don, 6), feat))
                cid += 1
            p_don_1 = eval_single_custom(z_don_cq, q_base_1, 0)
            p_don_2 = eval_single_custom(z_don_cq, q_self_2, 0)
            iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_self_2["area_idx"], 0, q_self_2["q_idx"] == 1, 1, 1.0)
            feat = _mk_feat("change_question", q_self_2["area_idx"], 0, z_don_cq, q_base_1, q_self_2)
            spec_list.append((iv, round(p_don_2 - p_don_1, 6), feat))
            cid += 1

        # 4 extra swap_signal -> 56
        for d_wi in donors[8:12]:
            z_don = Z_ev_np[d_wi]
            q_use = ev_qs[wi * 6 + 4]
            p_aft = eval_single_custom(z_don, q_use, 0)
            iv = Intervention(f"{eid}_IV{cid:03d}", eid, "swap_signal", 2, 0, False, 1 if z_don[2] >= z_self[2] else -1, 1.0)
            feat = _mk_feat("swap_signal", 2, 0, z_don - z_self, q_use, q_use)
            spec_list.append((iv, round(p_aft - base_pyes[(wi, 4)], 6), feat))
            cid += 1

        assert len(spec_list) == 56
        rng_g4.shuffle(spec_list)
        eval_part = spec_list[:24]
        init_part = spec_list[24:28]
        exp_part = spec_list[28:56]
        for iv, _, feat in spec_list:
            iv_features_map[iv.intervention_id] = feat
        g4_envs.append(
            RecordedInterventionEnvironment(
                eid,
                [(iv, dy) for iv, dy, _ in init_part],
                {iv.intervention_id: (iv, dy) for iv, dy, _ in exp_part},
                {iv.intervention_id: (iv, dy) for iv, dy, _ in eval_part},
            )
        )
    return g4_envs, iv_features_map


def run_g4_v3_clean(out_dir: Path | None = None) -> dict[str, Any]:
    """Run G4 v3 (23-dim before+after question features, zero added text on position change)."""
    v3_dir = out_dir if out_dir is not None else (G4_OUT / "v3_clean_features_and_position")
    trace_v3 = v3_dir / "research_agent.jsonl"
    pred_v3 = v3_dir / "predictions_locked.jsonl"
    lock_v3 = v3_dir / "prediction_lock.json"
    gt_v3_path = v3_dir / "ground_truth_eval.jsonl"
    if pred_v3.exists() or lock_v3.exists():
        raise FileExistsError(f"Refusing to overwrite existing locked G4 v3 files in {v3_dir}.")
    v3_dir.mkdir(parents=True, exist_ok=True)

    set_offline_env()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t0 = time.perf_counter()
    prereg_md_sha = _sha256_file(PREREG_MD)
    prereg_cfg_sha = _sha256_file(PREREG_JSON)
    common_stamp = {
        **META_BASE,
        "prereg_md_sha256": prereg_md_sha,
        "prereg_config_sha256": prereg_cfg_sha,
        "recorded_at": utc_now_iso(),
    }

    ev_a, ev_b, ev_k = (
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "sender_A.jsonl"),
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "receiver_B.jsonl"),
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "answer_key.jsonl"),
    )
    ev_wids, ev_a_w, ev_k_w, ev_q_w, ev_ans = _index_split(ev_a, ev_b, ev_k)
    ev_qs = _flat_q_list(ev_wids, ev_q_w, ev_ans)
    ckpt_raw = torch.load(EXP_ROOT / "raw_exploratory_adapter.pt", map_location="cpu")

    with gpu_lock("g4_v3_clean", timeout_seconds=2400.0):
        torch.cuda.reset_peak_memory_stats()
        tok_g3 = load_tokenizer("QWEN_15B")
        model_g3, _, _ = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True, untie_embeddings=True)
        model_dtype = next(model_g3.parameters()).dtype
        emb_g3 = model_g3.get_input_embeddings()
        w01_g3, _, _ = _get_w01(model_g3, tok_g3)

        H_ev_raw, _, _ = _extract_layer_h(model_g3, tok_g3, ev_wids, ev_a_w, 20, batch_size=32, verify_first_n=0)
        mu_tr = ckpt_raw["mu_tr"].to("cuda")
        sd_tr = ckpt_raw["sd_tr"].to("cuda")
        H_ev_std = (H_ev_raw.float() - mu_tr) / sd_tr
        W_ridge = ckpt_raw["W_ridge"].numpy().astype(np.float64)
        Z_ev_np = H_ev_std.cpu().numpy().astype(np.float64) @ W_ridge
        target_rms = float(ckpt_raw["target_rms"])

        raw_adapter = nn.Linear(3, int(model_g3.config.hidden_size), bias=True).cuda()
        raw_adapter.load_state_dict(ckpt_raw["raw_adapter_state"])
        raw_adapter.eval()

        def apply_raw_adapter(z_t):
            x = raw_adapter(z_t)
            rms = x.square().mean(dim=-1, keepdim=True).sqrt()
            return target_rms * x / (rms + 1e-6)

        token_cache: dict[str, tuple[list[int], list[str]]] = {}

        def _get_base_tokens(text: str) -> tuple[list[int], list[str]]:
            if text not in token_cache:
                base_ids = tok_g3.encode(text, add_special_tokens=False)
                pieces = [tok_g3.decode([tid]) for tid in base_ids]
                token_cache[text] = (base_ids, pieces)
            return token_cache[text]

        def eval_single_token_pos(z_vec_np: np.ndarray, q_dict: dict, pos_mode: int) -> float:
            z_t = torch.tensor(z_vec_np, dtype=torch.float32, device="cuda").unsqueeze(0)
            base_ids, pieces = _get_base_tokens(q_dict["text"])
            pre_ids, post_ids = split_token_ids_for_position(base_ids, pieces, pos_mode)
            assert pre_ids + post_ids == base_ids
            with torch.inference_mode():
                msg_e = apply_raw_adapter(z_t).to(dtype=model_dtype).unsqueeze(1)
                parts = []
                if pre_ids:
                    parts.append(emb_g3(torch.tensor([pre_ids], device="cuda")).to(dtype=model_dtype))
                parts.append(msg_e)
                if post_ids:
                    parts.append(emb_g3(torch.tensor([post_ids], device="cuda")).to(dtype=model_dtype))
                emb_seq = torch.cat(parts, dim=1)
                hid = model_g3.model(inputs_embeds=emb_seq, attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                lo = F.linear(hid[:, -1, :].float(), w01_g3)[0]
                pr1 = float(torch.sigmoid(lo[1] - lo[0]).item())
            return pr1 if q_dict["yes_btn"] == 1 else (1.0 - pr1)

        g4_v3_envs, iv_feat_v3 = _build_g4_envs(
            ev_wids,
            ev_k_w,
            ev_qs,
            Z_ev_np,
            eval_single_token_pos,
            clean_change_question=True,
            feature_mode="v3_23d",
        )
        # Verify ENV11_IV041 (0->2) vs ENV11_IV045 (1->2) features are strictly distinct.
        assert not np.array_equal(iv_feat_v3["ENV11_IV041"], iv_feat_v3["ENV11_IV045"])
        peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    class SharedRealBayesPredictorV3:
        def __init__(self, dim: int = 23, lam: float = 1.0, sigma: float = 0.12):
            self.dim = dim
            self.lam = lam
            self.sigma = sigma
            self.A = lam * np.eye(dim, dtype=np.float64)
            self.b = np.zeros(dim, dtype=np.float64)
            self.compute_ops = 0

        def update(self, feat: np.ndarray, y: float):
            self.A += (1.0 / (self.sigma ** 2)) * np.outer(feat, feat)
            self.b += (1.0 / (self.sigma ** 2)) * feat * y
            self.compute_ops += self.dim * self.dim

        def _post(self):
            cov = np.linalg.inv(self.A)
            return cov @ self.b, cov

        def predict_probs(self, feat: np.ndarray) -> dict[str, float]:
            mu, cov = self._post()
            mean = float(feat @ mu)
            var = float(self.sigma ** 2 + feat @ cov @ feat)
            sd = math.sqrt(max(var, 1e-9))
            inv_s = 1.0 / (sd * math.sqrt(2.0))
            p_up = 0.5 * math.erfc((DELTA_THRESHOLD - mean) * inv_s)
            p_down = 0.5 * math.erfc((mean + DELTA_THRESHOLD) * inv_s)
            p_flat = max(0.0, 1.0 - p_up - p_down)
            tot = p_up + p_flat + p_down
            self.compute_ops += self.dim * self.dim
            return {"up": round(p_up / tot, 6), "flat": round(p_flat / tot, 6), "down": round(p_down / tot, 6)}

        def select_max_ig(self, pool: list[Intervention]) -> Intervention:
            _, cov = self._post()
            best_iv = pool[0]
            best_ig = -1.0
            for iv in pool:
                f = iv_feat_v3[iv.intervention_id]
                v = float(f @ cov @ f)
                ig = 0.5 * math.log1p(v / (self.sigma ** 2))
                self.compute_ops += self.dim * self.dim
                if ig > best_ig:
                    best_ig = ig
                    best_iv = iv
            return best_iv

    v3_logs: list[dict[str, Any]] = []
    v3_preds: list[dict[str, Any]] = []
    v3_comp: dict[str, int] = {"ai_c": 0, "fixed": 0, "random": 0}
    env11_checks: dict[str, dict[str, list[float]]] = {}

    for env in g4_v3_envs:
        eval_qs = env.public_eval_queries()
        for ci, cond in enumerate(("ai_c", "fixed", "random")):
            proxy = ExplorationProxy(env, budget=20)
            pred = SharedRealBayesPredictorV3(dim=23)
            for iv, dy in env.public_initial_observations():
                pred.update(iv_feat_v3[iv.intervention_id], dy)
            rng_sel = random.Random(20261227 + ci * 1009 + int(env.env_id[3:]) * 13)
            for step in range(1, 21):
                pool = proxy.remaining_pool()
                if cond == "ai_c":
                    chosen = pred.select_max_ig(pool)
                elif cond == "fixed":
                    chosen = sorted(pool, key=lambda x: x.intervention_id)[0]
                else:
                    chosen = rng_sel.choice(pool)
                probs = pred.predict_probs(iv_feat_v3[chosen.intervention_id])
                pdir = max(CLASSES, key=lambda c: probs[c])
                ts_b = _utc_now_iso()
                obs_dy = proxy.query(chosen.intervention_id)
                ts_a = _utc_now_iso()
                pred.update(iv_feat_v3[chosen.intervention_id], obs_dy)
                row = {
                    "record_type": "exploration_step",
                    "environment_id": env.env_id,
                    "condition": cond,
                    "budget_used": proxy.budget_used,
                    "timestamp_before": ts_b,
                    "hypotheses": ["gaussian_ridge_posterior_v3_23d"],
                    "one_intervention": _intervention_dict(chosen),
                    "invariant_control": "change_position_non_active_area",
                    "predicted_direction": pdir,
                    "probabilities_up_flat_down": [probs["up"], probs["flat"], probs["down"]],
                    "predictions_frozen_at": None,
                    "observed_at": ts_a,
                    "observed_delta_yes": obs_dy,
                    "rejected_hypotheses": [],
                    "next_test": "next_pool_item" if step < 20 else "freeze_predictions",
                    "trace_location": str(trace_v3.as_posix()),
                }
                assert tuple(row.keys()) == RESEARCH_AGENT_KEYS
                v3_logs.append(row)
            v3_comp[cond] += pred.compute_ops
            if env.env_id == "ENV11":
                env11_checks[cond] = {
                    "ENV11_IV041": list(pred.predict_probs(iv_feat_v3["ENV11_IV041"]).values()),
                    "ENV11_IV045": list(pred.predict_probs(iv_feat_v3["ENV11_IV045"]).values()),
                }
            for iv in eval_qs:
                probs = pred.predict_probs(iv_feat_v3[iv.intervention_id])
                pdir = max(CLASSES, key=lambda c: probs[c])
                row_p = {
                    "record_type": "locked_prediction",
                    "environment_id": env.env_id,
                    "condition": cond,
                    "budget_used": proxy.budget_used,
                    "timestamp_before": None,
                    "hypotheses": ["gaussian_ridge_posterior_v3_23d"],
                    "one_intervention": _intervention_dict(iv),
                    "invariant_control": None,
                    "predicted_direction": pdir,
                    "probabilities_up_flat_down": [probs["up"], probs["flat"], probs["down"]],
                    "predictions_frozen_at": None,
                    "observed_at": None,
                    "observed_delta_yes": None,
                    "rejected_hypotheses": [],
                    "next_test": None,
                    "trace_location": str(pred_v3.as_posix()),
                }
                assert tuple(row_p.keys()) == RESEARCH_AGENT_KEYS
                v3_preds.append(row_p)

    _write_jsonl(trace_v3, v3_logs)
    v3_manifest = freeze_predictions(
        v3_preds,
        pred_v3,
        lock_v3,
        extra_manifest=META_BASE,
        spec_version="g4_v3",
    )
    gt_v3_by_env = {env.env_id: env.export_ground_truth_for_scorer(spec_version="g4_v3") for env in g4_v3_envs}
    gt_v3_rows = []
    for eid in sorted(gt_v3_by_env):
        for iid in sorted(gt_v3_by_env[eid]):
            rec = dict(gt_v3_by_env[eid][iid])
            rec["record_type"] = "eval_ground_truth_v3"
            gt_v3_rows.append(rec)
    _write_jsonl(gt_v3_path, gt_v3_rows)
    v3_score = score_locked_predictions(
        pred_v3,
        lock_v3,
        gt_v3_by_env,
        draws=10_000,
        seed=20261227,
        expected_spec_version="g4_v3",
    )
    v3_summary = {
        **common_stamp,
        "intervention_spec_version": "g4_v3",
        "feature_dim": 23,
        "position_insertion_mode": "same_base_token_ids_no_added_text",
        "self_q0_comparisons_count": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mib": peak_vram_mib,
        "data_origin": "REAL_QWEN15B_RAW_EXPLORATORY_INTERVENTIONS_V3_CLEAN_FEATS_POS",
        "env11_iv041_vs_iv045_distinction": {
            "feature_l2_diff": round(float(np.linalg.norm(iv_feat_v3["ENV11_IV041"] - iv_feat_v3["ENV11_IV045"])), 6),
            "iv041_before_after": iv_feat_v3["ENV11_IV041"][[17, 18, 19, 20, 11, 12, 13, 10, 21, 22]].tolist(),
            "iv045_before_after": iv_feat_v3["ENV11_IV045"][[17, 18, 19, 20, 11, 12, 13, 10, 21, 22]].tolist(),
            "predicted_probs_by_condition": env11_checks,
        },
        "total_exploration_records": len(v3_logs),
        "total_locked_predictions": len(v3_preds),
        "compute_ops_by_condition": v3_comp,
        "lock_manifest": v3_manifest,
        "scoring": v3_score,
    }
    write_json(v3_dir / "g4_real_v3_summary.json", v3_summary)
    print(
        f"[G4 v3 DONE] elapsed={v3_summary['elapsed_sec']}s peak_vram={peak_vram_mib} MiB | "
        f"{v3_score['class_distribution']} "
        f"ai_c={v3_score['metrics_by_condition']['ai_c']['accuracy']:.6f} "
        f"fixed={v3_score['metrics_by_condition']['fixed']['accuracy']:.6f} "
        f"rnd={v3_score['metrics_by_condition']['random']['accuracy']:.6f} "
        f"IV041_vs_IV045_l2={v3_summary['env11_iv041_vs_iv045_distinction']['feature_l2_diff']}",
        flush=True,
    )
    return v3_summary


def classify_change_question_pair(q_before: dict[str, Any], q_after: dict[str, Any]) -> str:
    """Classify a change_question intervention by area, polarity, and button-order changes."""
    area_changed = q_before["area"] != q_after["area"]
    pol_changed = q_before["question"] != q_after["question"]
    btn_changed = list(q_before["buttons"]) != list(q_after["buttons"])
    if not area_changed and pol_changed and not btn_changed:
        return "pure_polarity_inversion"
    if not area_changed and pol_changed and btn_changed:
        return "polarity_and_button_order_change"
    if area_changed and not pol_changed and not btn_changed:
        return "area_only_change"
    if area_changed and not pol_changed and btn_changed:
        return "area_and_button_order_change"
    if area_changed and pol_changed and not btn_changed:
        return "area_and_polarity_change"
    if area_changed and pol_changed and btn_changed:
        return "area_polarity_and_button_order_change"
    if not area_changed and not pol_changed and btn_changed:
        return "button_order_only_change"
    return "no_change"


def extract_pure_polarity_inversions(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only records where area and button order stay fixed and question polarity flips."""
    return [
        r for r in records if classify_change_question_pair(r["q_before"], r["q_after"]) == "pure_polarity_inversion"
    ]


def partition_disjoint_environment_worlds(
    all_world_ids: list[str],
    env_strata_map: dict[str, str],
    n_envs: int = 32,
    donors_per_env: int = 3,
    seed: int = 20261227,
) -> list[dict[str, Any]]:
    """Partition worlds into mutually disjoint (base_world + donor_worlds) groups per environment."""
    unique_wids = sorted(set(all_world_ids))
    if len(unique_wids) != len(all_world_ids):
        raise ValueError("Duplicate world IDs provided to partition_disjoint_environment_worlds.")
    needed = n_envs * (1 + donors_per_env)
    if needed > len(unique_wids):
        raise ValueError(f"Need {needed} unique worlds for {n_envs} envs x (1 + {donors_per_env}), got {len(unique_wids)}.")

    by_stratum: dict[str, list[str]] = {}
    for w in unique_wids:
        by_stratum.setdefault(env_strata_map[w], []).append(w)
    strata_keys = sorted(by_stratum)
    per_stratum = n_envs // len(strata_keys)
    rem = n_envs % len(strata_keys)
    base_worlds: list[str] = []
    for si, sk in enumerate(strata_keys):
        take = per_stratum + (1 if si < rem else 0)
        if len(by_stratum[sk]) < take:
            raise ValueError(f"Stratum {sk} has {len(by_stratum[sk])} worlds, need {take}.")
        base_worlds.extend(by_stratum[sk][:take])
    assert len(base_worlds) == n_envs

    base_set = set(base_worlds)
    remaining = [w for w in unique_wids if w not in base_set]
    rng = random.Random(seed)
    rng.shuffle(remaining)

    assignments: list[dict[str, Any]] = []
    used: set[str] = set()
    cursor = 0
    for e_idx, base_w in enumerate(base_worlds):
        donors = remaining[cursor : cursor + donors_per_env]
        cursor += donors_per_env
        group = [base_w] + donors
        assert not (set(group) & used)
        used.update(group)
        assignments.append(
            {
                "environment_id": f"ENV{e_idx:02d}",
                "stratum": env_strata_map[base_w],
                "base_world_id": base_w,
                "donor_world_ids": donors,
            }
        )
    return assignments


# Only the archived G2 question layout supports reconstruction by row offset.
# Trial timestamps, predictions and JSON formatting are irrelevant to this layout.
_ARCHIVED_G2_LAYOUT_SHA256 = "bbad1832f03ac54a56f14947c72c40bd214509111ed18219fe30f3324aac91d9"


def _replay_g4_v3_eval_topology(g2_trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically replay the G4 v3 RNG split on CPU to map every intervention to its worlds/questions."""
    exp_eval_dir = EXP_DATA_DIR / "exp_eval"
    if (exp_eval_dir / "sender_A.jsonl").is_file():
        ev_a, ev_b, ev_k = (
            _read_jsonl(exp_eval_dir / "sender_A.jsonl"),
            _read_jsonl(exp_eval_dir / "receiver_B.jsonl"),
            _read_jsonl(exp_eval_dir / "answer_key.jsonl"),
        )
        ev_wids, _, ev_k_w, ev_q_w, ev_ans = _index_split(ev_a, ev_b, ev_k)
        ev_qs = _flat_q_list(ev_wids, ev_q_w, ev_ans)
    else:
        try:
            layout = [[r["world_id"], r["question_id"], r["stratum"], r["yes_button"]] for r in g2_trials]
        except KeyError as exc:
            raise ValueError(
                "G2 question layout differs from the archived G4 v3 run. Supply exp_eval for this run."
            ) from exc
        payload = json.dumps(layout, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(payload).hexdigest() != _ARCHIVED_G2_LAYOUT_SHA256:
            raise ValueError("G2 question layout differs from the archived G4 v3 run. Supply exp_eval for this run.")
        areas = ("北", "中央", "南")
        questions = (
            "橋1つの閉鎖で2経路を同時に止められるか",
            "どの1橋が閉鎖しても少なくとも1経路は残るか",
        )
        ev_wids = []
        ev_k_w = {}
        ev_qs = []
        seen_w: set[str] = set()
        for i, r in enumerate(g2_trials):
            wid = str(r["world_id"])
            if wid not in seen_w:
                seen_w.add(wid)
                ev_wids.append(wid)
                ev_k_w[wid] = {"world_id": wid, "bits": str(r["stratum"])}
            j = i % 6
            yb = int(r["yes_button"])
            btns = ["はい", "いいえ"] if yb == 0 else ["いいえ", "はい"]
            ev_qs.append(
                {
                    "wid": wid,
                    "qid": str(r["question_id"]),
                    "area": areas[j // 2],
                    "question": questions[j % 2],
                    "buttons": btns,
                    "yes_btn": yb,
                }
            )
    by_bits: dict[str, list[int]] = {}
    for wi, w in enumerate(ev_wids):
        by_bits.setdefault(ev_k_w[w]["bits"], []).append(wi)
    env_world_indices = [wi for bpat in sorted(by_bits) for wi in by_bits[bpat][:4]]
    assert len(env_world_indices) == 32

    rng_g4 = random.Random(20261227)
    eval_specs: list[dict[str, Any]] = []
    donor_slots: list[str] = []
    base_worlds: list[str] = [ev_wids[wi] for wi in env_world_indices]
    env_donor_map: dict[str, list[str]] = {}
    for e_idx, wi in enumerate(env_world_indices):
        eid = f"ENV{e_idx:02d}"
        donors = rng_g4.sample([j for j in range(len(ev_wids)) if j != wi], 12)
        env_donor_map[eid] = [ev_wids[d] for d in donors]
        donor_slots.extend(env_donor_map[eid])
        specs: list[dict[str, Any]] = []
        cid = 0
        for comp in range(3):
            for q_local in (0, 2, 4, 1):
                specs.append({"eid": eid, "iid": f"{eid}_IV{cid:03d}", "kind": "suppress_component", "wi": wi, "ctx_wi": wi, "qb_local": q_local, "qa_local": q_local, "donor_sign": 0})
                cid += 1
        for d_wi in donors[:8]:
            for q_local in (0, 2):
                specs.append({"eid": eid, "iid": f"{eid}_IV{cid:03d}", "kind": "swap_signal", "wi": wi, "ctx_wi": d_wi, "qb_local": q_local, "qa_local": q_local, "donor_sign": 1})
                cid += 1
        for pos_m in (1, 2):
            for q_local in range(6):
                specs.append({"eid": eid, "iid": f"{eid}_IV{cid:03d}", "kind": "change_position", "wi": wi, "ctx_wi": wi, "qb_local": q_local, "qa_local": q_local, "donor_sign": 0})
                cid += 1
        for q_local in (1, 2, 3, 4, 5):
            specs.append({"eid": eid, "iid": f"{eid}_IV{cid:03d}", "kind": "change_question", "wi": wi, "ctx_wi": wi, "qb_local": 0, "qa_local": q_local, "donor_sign": 0})
            cid += 1
        specs.append({"eid": eid, "iid": f"{eid}_IV{cid:03d}", "kind": "change_question", "wi": wi, "ctx_wi": wi, "qb_local": 1, "qa_local": 2, "donor_sign": 0})
        cid += 1
        for q_local in (1, 2, 3, 4, 5):
            specs.append({"eid": eid, "iid": f"{eid}_IV{cid:03d}", "kind": "change_question", "wi": wi, "ctx_wi": donors[0], "qb_local": 0, "qa_local": q_local, "donor_sign": 1})
            cid += 1
        specs.append({"eid": eid, "iid": f"{eid}_IV{cid:03d}", "kind": "change_question", "wi": wi, "ctx_wi": donors[0], "qb_local": 1, "qa_local": 2, "donor_sign": 1})
        cid += 1
        for d_wi in donors[8:12]:
            specs.append({"eid": eid, "iid": f"{eid}_IV{cid:03d}", "kind": "swap_signal", "wi": wi, "ctx_wi": d_wi, "qb_local": 4, "qa_local": 4, "donor_sign": 1})
            cid += 1
        assert len(specs) == 56
        rng_g4.shuffle(specs)
        eval_specs.extend(specs[:24])
    return {
        "ev_wids": ev_wids,
        "ev_k_w": ev_k_w,
        "ev_qs": ev_qs,
        "base_worlds": base_worlds,
        "donor_slots": donor_slots,
        "env_donor_map": env_donor_map,
        "eval_specs": eval_specs,
    }


def audit_g4_v3_cpu(
    g4_dir: Path | None = None,
    *,
    write_outputs: bool = True,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """CPU-only audits for G4 v3: (1) change_question polarity breakdown, (2) 32-env independence."""
    target_dir = Path(g4_dir) if g4_dir is not None else (G4_OUT / "v3_clean_features_and_position")
    pol_out = target_dir / "change_question_polarity_audit.json"
    ind_out = target_dir / "environment_independence_audit.json"
    if write_outputs and not allow_overwrite and (pol_out.exists() or ind_out.exists()):
        raise FileExistsError(f"Audit output already exists in {target_dir}; pass a fresh --out-dir.")

    resolved_target = target_dir.resolve()
    repo_root = Path(__file__).resolve().parents[2].resolve()
    try:
        source_g4_dir = resolved_target.relative_to(repo_root).as_posix()
    except ValueError:
        source_g4_dir = resolved_target.as_posix()

    g2_trials = _read_jsonl(G2_OUT / "g2_trials.jsonl")
    topo = _replay_g4_v3_eval_topology(g2_trials)
    ev_wids = topo["ev_wids"]
    ev_qs = topo["ev_qs"]
    eval_specs = topo["eval_specs"]

    g2_by_wq = {(r["world_id"], r["question_id"]): r for r in g2_trials}
    gt_v3 = _read_jsonl(target_dir / "ground_truth_eval.jsonl")
    gt_map: dict[tuple[str, str], dict[str, Any]] = {}
    gt_by_env: dict[str, dict[str, dict[str, Any]]] = {}
    for r in gt_v3:
        key = (r["environment_id"], r["intervention_id"])
        if key in gt_map:
            raise ValueError(f"Duplicate ground truth key in audit_g4_v3_cpu: {key}")
        gt_map[key] = r
        gt_by_env.setdefault(r["environment_id"], {})[r["intervention_id"]] = r

    verified = load_and_verify_locked_predictions(
        target_dir / "predictions_locked.jsonl",
        target_dir / "prediction_lock.json",
        gt_by_env,
        expected_spec_version="g4_v3",
    )
    preds_by_key = verified["preds_by_key"]

    # ---- Audit 1: change_question polarity breakdown (162 eval items) ----
    cq_records: list[dict[str, Any]] = []
    cat_counts: dict[str, int] = {}
    g2_matched = 0
    env00_iv046_entry: dict[str, Any] | None = None
    for sp in eval_specs:
        if sp["kind"] != "change_question":
            continue
        wi = sp["wi"]
        qb = ev_qs[wi * 6 + sp["qb_local"]]
        qa = ev_qs[wi * 6 + sp["qa_local"]]
        gb = g2_by_wq.get((qb["wid"], qb["qid"]))
        ga = g2_by_wq.get((qa["wid"], qa["qid"]))
        if gb is not None and ga is not None:
            assert int(gb["yes_button"]) == int(qb["yes_btn"]) and int(ga["yes_button"]) == int(qa["yes_btn"])
            g2_matched += 1
        cat = classify_change_question_pair(qb, qa)
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        rec = {
            "environment_id": sp["eid"],
            "intervention_id": sp["iid"],
            "base_world_id": ev_wids[wi],
            "context_world_id": ev_wids[sp["ctx_wi"]],
            "donor_sign": sp["donor_sign"],
            "q_before_local": sp["qb_local"],
            "q_after_local": sp["qa_local"],
            "q_before": {"question_id": qb["qid"], "area": qb["area"], "question": qb["question"], "buttons": qb["buttons"], "yes_button": qb["yes_btn"]},
            "q_after": {"question_id": qa["qid"], "area": qa["area"], "question": qa["question"], "buttons": qa["buttons"], "yes_button": qa["yes_btn"]},
            "category": cat,
            "observed_delta_yes": gt_map[(sp["eid"], sp["iid"])]["observed_delta_yes"],
            "true_class": gt_map[(sp["eid"], sp["iid"])]["true_class"],
            "g2_trial_matched": bool(gb is not None and ga is not None),
        }
        cq_records.append(rec)
        if sp["eid"] == "ENV00" and sp["iid"] == "ENV00_IV046":
            env00_iv046_entry = rec

    pure_items = extract_pure_polarity_inversions(cq_records)
    pure_metrics: dict[str, dict[str, Any]] = {}
    for cond in ("ai_c", "fixed", "random"):
        n_p = len(pure_items)
        if n_p == 0:
            pure_metrics[cond] = {"n": 0, "accuracy": None, "brier_score_sum_sq": None}
            continue
        corr = 0
        brier = 0.0
        for rec in pure_items:
            pr = preds_by_key[(rec["environment_id"], rec["intervention_id"])][cond]
            tcls = rec["true_class"]
            if pr["predicted_direction"] == tcls:
                corr += 1
            target = [1.0 if tcls == c else 0.0 for c in CLASSES]
            brier += sum((float(p) - y) ** 2 for p, y in zip(pr["probabilities_up_flat_down"], target))
        pure_metrics[cond] = {
            "n": n_p,
            "correct": corr,
            "accuracy": round(corr / n_p, 6),
            "brier_score_sum_sq": round(brier / n_p, 6),
        }

    polarity_audit = {
        **META_BASE,
        "audit_type": "g4_v3_change_question_polarity_audit",
        "source_g4_dir": source_g4_dir,
        "source_g2_trials": "results/G2/exploratory/g2_trials.jsonl",
        "prereg_reference": "records/preregistration_G2_G5.md line 22 ('質問極性反転')",
        "total_eval_change_question": len(cq_records),
        "g2_trial_matched_count": g2_matched,
        "category_counts": dict(sorted(cat_counts.items())),
        "summary_flags": {
            "area_changed_count": sum(1 for r in cq_records if r["q_before"]["area"] != r["q_after"]["area"]),
            "button_order_changed_count": sum(1 for r in cq_records if r["q_before"]["buttons"] != r["q_after"]["buttons"]),
            "polarity_changed_count": sum(1 for r in cq_records if r["q_before"]["question"] != r["q_after"]["question"]),
            "pure_polarity_inversion_count": len(pure_items),
            "polarity_and_button_order_change_count": cat_counts.get("polarity_and_button_order_change", 0),
        },
        "env00_iv046_example": env00_iv046_entry,
        "pure_polarity_inversion_metrics_by_condition": pure_metrics,
        "pure_polarity_inversion_items": [
            {
                "environment_id": r["environment_id"],
                "intervention_id": r["intervention_id"],
                "base_world_id": r["base_world_id"],
                "context_world_id": r["context_world_id"],
                "true_class": r["true_class"],
                "observed_delta_yes": r["observed_delta_yes"],
            }
            for r in pure_items
        ],
        "statistical_limitation": (
            f"純粋極性反転（区画固定・ボタン順固定・極性のみ反転）は {len(pure_items)} 件のみであり、"
            "標本数が小さいため条件間の優劣判定はできない。事前登録票記載の「質問極性反転」に対し、"
            "実データの change_question 大半は区画変化またはボタン順変化を伴う。"
        ),
    }

    # ---- Audit 2: 32-environment independence audit ----
    base_worlds = topo["base_worlds"]
    donor_slots = topo["donor_slots"]
    donor_set = set(donor_slots)
    base_set = set(base_worlds)
    donor_freq: dict[str, int] = {}
    for w in donor_slots:
        donor_freq[w] = donor_freq.get(w, 0) + 1

    # Find cross-environment identical (context_world_id, kind, q_before_local, q_after_local)
    by_ctx_spec: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
    for sp in eval_specs:
        if sp["kind"] not in ("change_question", "swap_signal"):
            continue
        key = (ev_wids[sp["ctx_wi"]], sp["kind"], sp["qb_local"], sp["qa_local"])
        wi = sp["wi"]
        qb = ev_qs[wi * 6 + sp["qb_local"]]
        qa = ev_qs[wi * 6 + sp["qa_local"]]
        by_ctx_spec.setdefault(key, []).append(
            {
                "environment_id": sp["eid"],
                "intervention_id": sp["iid"],
                "base_world_id": ev_wids[wi],
                "context_world_id": ev_wids[sp["ctx_wi"]],
                "donor_sign": sp["donor_sign"],
                "qb_buttons": qb["buttons"],
                "qa_buttons": qa["buttons"],
                "observed_delta_yes": gt_map[(sp["eid"], sp["iid"])]["observed_delta_yes"],
            }
        )
    shared_ctx_items = []
    exact_same_delta_pairs = []
    for key, entries in sorted(by_ctx_spec.items()):
        envs_involved = {e["environment_id"] for e in entries}
        if len(envs_involved) > 1:
            same_buttons = len({(tuple(e["qb_buttons"]), tuple(e["qa_buttons"])) for e in entries}) == 1
            same_delta = len({e["observed_delta_yes"] for e in entries}) == 1
            rec = {
                "context_world_id": key[0],
                "kind": key[1],
                "q_before_local": key[2],
                "q_after_local": key[3],
                "same_buttons": same_buttons,
                "same_observed_delta_yes": same_delta,
                "entries": entries,
            }
            shared_ctx_items.append(rec)
            if same_buttons and same_delta:
                exact_same_delta_pairs.append(rec)

    independence_audit = {
        **META_BASE,
        "audit_type": "g4_v3_environment_independence_audit",
        "source_g4_dir": source_g4_dir,
        "rng_seed": 20261227,
        "n_environments": 32,
        "base_worlds_count": len(base_worlds),
        "unique_base_worlds_count": len(base_set),
        "donor_slots_total": len(donor_slots),
        "unique_donor_worlds_count": len(donor_set),
        "donor_overlap_with_base_worlds_count": len(donor_set & base_set),
        "max_donor_reuse_count": max(donor_freq.values()),
        "donor_reuse_histogram": {
            str(k): sum(1 for v in donor_freq.values() if v == k)
            for k in sorted(set(donor_freq.values()))
        },
        "cross_env_shared_context_spec_count": len(shared_ctx_items),
        "cross_env_identical_buttons_and_delta_count": len(exact_same_delta_pairs),
        "cross_env_identical_buttons_and_delta_examples": exact_same_delta_pairs,
        "cross_env_shared_context_spec_examples": shared_ctx_items[:15],
        "ci_interpretation_constraint": (
            "g4_harness.py の環境単位ブートストラップ95%信頼区間は32環境間の独立性を仮定する。"
            "しかし実データ構成では384ドナー枠が124固有地図から重複抽出され、うち31地図が他環境の基準地図と重複し、"
            "ENV01_IV047 と ENV21_IV041（ともに W0A01D94E の q 0->2、差 -0.509953）のように同一介入が複数環境に出現する。"
            "したがって算出済み95%信頼区間は独立標本下の厳密な区間推定ではなく、探索的参照値としてのみ解釈する。"
        ),
    }

    if write_outputs:
        write_json(pol_out, polarity_audit)
        write_json(ind_out, independence_audit)
    return {"polarity_audit": polarity_audit, "independence_audit": independence_audit}


def main() -> None:
    parser = argparse.ArgumentParser(description="G4/G5 exploratory differential runner.")
    parser.add_argument(
        "--mode",
        choices=("g4_v3", "upgrade_gt_v1_v2", "audit_v3_cpu", "legacy_wave3_all"),
        default="g4_v3",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.mode == "audit_v3_cpu":
        res = audit_g4_v3_cpu(args.out_dir, write_outputs=True)
        print(json.dumps({
            "pure_polarity_inversion_count": res["polarity_audit"]["summary_flags"]["pure_polarity_inversion_count"],
            "category_counts": res["polarity_audit"]["category_counts"],
            "pure_metrics": res["polarity_audit"]["pure_polarity_inversion_metrics_by_condition"],
            "donor_slots": res["independence_audit"]["donor_slots_total"],
            "unique_donors": res["independence_audit"]["unique_donor_worlds_count"],
            "overlap_base": res["independence_audit"]["donor_overlap_with_base_worlds_count"],
            "exact_same_delta_count": res["independence_audit"]["cross_env_identical_buttons_and_delta_count"],
        }, ensure_ascii=False))
        return
    if args.mode == "upgrade_gt_v1_v2":
        res = upgrade_legacy_ground_truth_files()
        print(json.dumps({"upgraded": res}, ensure_ascii=False))
        return
    if args.mode == "g4_v3":
        run_g4_v3_clean(args.out_dir)
        return
    raise RuntimeError("legacy_wave3_all is frozen to preserve v1/v2 audit artifacts; use --mode g4_v3, audit_v3_cpu, or upgrade_gt_v1_v2.")

    set_offline_env()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t0 = time.perf_counter()
    prereg_md_sha = _sha256_file(PREREG_MD)
    prereg_cfg_sha = _sha256_file(PREREG_JSON)
    common_stamp = {
        **META_BASE,
        "prereg_md_sha256": prereg_md_sha,
        "prereg_config_sha256": prereg_cfg_sha,
        "recorded_at": utc_now_iso(),
    }

    # Load ONLY allowed splits (NEVER protected eval splits).
    ev_a, ev_b, ev_k = (
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "sender_A.jsonl"),
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "receiver_B.jsonl"),
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "answer_key.jsonl"),
    )
    d_lex_rows = _read_jsonl(EXP_DATA_DIR / "g5_d_lexical.jsonl")
    d_2h_rows = _read_jsonl(EXP_DATA_DIR / "g5_d_two_hop.jsonl")
    q_comp_rows = _read_jsonl(EXP_DATA_DIR / "g5_q_composite.jsonl")

    ev_wids, ev_a_w, ev_k_w, ev_q_w, ev_ans = _index_split(ev_a, ev_b, ev_k)
    ev_qs = _flat_q_list(ev_wids, ev_q_w, ev_ans)
    ev_strata = [ev_k_w[w]["bits"] for w in ev_wids]
    ev_wid_to_idx = {w: i for i, w in enumerate(ev_wids)}

    ckpt_raw = torch.load(EXP_ROOT / "raw_exploratory_adapter.pt", map_location="cpu")
    g3_map = json.loads((G3_OUT / "g3_symbol_token_map.json").read_text(encoding="utf-8"))
    new_tok_emb_8x1536 = torch.load(G3_OUT / "new_token_embeddings_8x1536.pt", map_location="cpu")
    g2_trials = _read_jsonl(G2_OUT / "g2_trials.jsonl")
    saved_ev_syms = {r["world_id"]: r["word_id"] for r in g2_trials}
    send_k8_ev_labels = np.asarray([saved_ev_syms[w] for w in ev_wids], dtype=np.int64)

    # Preserve existing G5 M-group summary and M_fewshot_8 trials untouched.
    g5_old = json.loads((G5_OUT / "g5_summary.json").read_text(encoding="utf-8"))
    g5_old_trials = _read_jsonl(G5_OUT / "g5_trials.jsonl")
    m8_old_trials = [r for r in g5_old_trials if r["condition"] == "M_fewshot_8"]
    assert len(m8_old_trials) == 768

    with gpu_lock("fix_wave3_g4_g5", timeout_seconds=600.0):
        torch.cuda.reset_peak_memory_stats()
        tok_g3 = load_tokenizer("QWEN_15B")
        assert tok_g3.add_special_tokens({"additional_special_tokens": SIG_TOKENS}) == 8
        sig_ids = [tok_g3.convert_tokens_to_ids(t) for t in SIG_TOKENS]
        assert sig_ids == [x["token_id"] for x in g3_map["mapping"]]

        model_g3, _, meta_g3 = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True, untie_embeddings=True)
        model_dtype = next(model_g3.parameters()).dtype
        emb_g3 = model_g3.get_input_embeddings()
        emb_norm_delta = restore_sig_rows_verified(emb_g3.weight, sig_ids, new_tok_emb_8x1536)
        print(f"[Fix] Restored 8 <SIG_*> rows with torch.equal assertion (norm_delta={emb_norm_delta})", flush=True)
        w01_g3, _, _ = _get_w01(model_g3, tok_g3)

        H_ev_raw, _, _ = _extract_layer_h(model_g3, tok_g3, ev_wids, ev_a_w, 20, batch_size=32, verify_first_n=0)
        mu_tr = ckpt_raw["mu_tr"].to("cuda")
        sd_tr = ckpt_raw["sd_tr"].to("cuda")
        H_ev_std = (H_ev_raw.float() - mu_tr) / sd_tr
        W_ridge = ckpt_raw["W_ridge"].numpy().astype(np.float64)
        Z_ev_np = H_ev_std.cpu().numpy().astype(np.float64) @ W_ridge
        target_rms = float(ckpt_raw["target_rms"])

        raw_adapter = nn.Linear(3, int(model_g3.config.hidden_size), bias=True).cuda()
        raw_adapter.load_state_dict(ckpt_raw["raw_adapter_state"])
        raw_adapter.eval()

        def apply_raw_adapter(z_t):
            x = raw_adapter(z_t)
            rms = x.square().mean(dim=-1, keepdim=True).sqrt()
            return target_rms * x / (rms + 1e-6)

        with torch.inference_mode():
            msg_ev_raw = apply_raw_adapter(torch.tensor(Z_ev_np, dtype=torch.float32, device="cuda")).detach().clone()

        def eval_single_custom(z_vec_np: np.ndarray, q_dict: dict, pos_mode: int) -> float:
            z_t = torch.tensor(z_vec_np, dtype=torch.float32, device="cuda").unsqueeze(0)
            with torch.inference_mode():
                msg_e = apply_raw_adapter(z_t).to(dtype=model_dtype).unsqueeze(1)
                if pos_mode == 0:
                    pre = tok_g3.encode(q_dict["text"], add_special_tokens=False)
                    qe = emb_g3(torch.tensor([pre], device="cuda")).to(dtype=model_dtype)
                    emb_seq = torch.cat([msg_e, qe], dim=1)
                elif pos_mode == 1:
                    lines = q_dict["text"].lstrip("\n").split("\n")
                    p1 = "\n" + lines[0] + "\n"
                    p2 = "\n".join(lines[1:])
                    e1 = emb_g3(torch.tensor([tok_g3.encode(p1, add_special_tokens=False)], device="cuda")).to(dtype=model_dtype)
                    e2 = emb_g3(torch.tensor([tok_g3.encode(p2, add_special_tokens=False)], device="cuda")).to(dtype=model_dtype)
                    emb_seq = torch.cat([e1, msg_e, e2], dim=1)
                else:
                    sep_e = emb_g3(torch.tensor([tok_g3.encode("\n情報:", add_special_tokens=False)], device="cuda")).to(dtype=model_dtype)
                    qe = emb_g3(torch.tensor([tok_g3.encode(q_dict["text"], add_special_tokens=False)], device="cuda")).to(dtype=model_dtype)
                    emb_seq = torch.cat([sep_e, msg_e, qe], dim=1)
                hid = model_g3.model(inputs_embeds=emb_seq, attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                lo = F.linear(hid[:, -1, :].float(), w01_g3)[0]
                pr1 = float(torch.sigmoid(lo[1] - lo[0]).item())
            return pr1 if q_dict["yes_btn"] == 1 else (1.0 - pr1)

        # ---- (a) Save G4 v1 ground truth & verify exact offline reproduction (v1 4 files untouched!) ----
        print("[a] Saving G4 v1 ground truth & verifying exact offline reproduction...", flush=True)
        g4_v1_envs, _ = _build_g4_envs(ev_wids, ev_k_w, ev_qs, Z_ev_np, eval_single_custom, clean_change_question=False)
        gt_v1_by_env = {env.env_id: env.export_ground_truth_for_scorer() for env in g4_v1_envs}
        gt_v1_rows = []
        for eid in sorted(gt_v1_by_env):
            for iid in sorted(gt_v1_by_env[eid]):
                rec = dict(gt_v1_by_env[eid][iid])
                rec["record_type"] = "eval_ground_truth_v1"
                gt_v1_rows.append(rec)
        _write_jsonl(G4_OUT / "ground_truth_eval_v1.jsonl", gt_v1_rows)

        v1_repro = score_locked_predictions(
            G4_OUT / "predictions_locked.jsonl",
            G4_OUT / "prediction_lock.json",
            gt_v1_by_env,
            draws=10_000,
            seed=20261227,
        )
        v1_saved = json.loads((G4_OUT / "g4_real_summary.json").read_text(encoding="utf-8"))["scoring"]
        assert v1_repro["class_distribution"] == v1_saved["class_distribution"], (v1_repro["class_distribution"], v1_saved["class_distribution"])
        for cond in ("ai_c", "fixed", "random"):
            assert v1_repro["metrics_by_condition"][cond]["accuracy"] == v1_saved["metrics_by_condition"][cond]["accuracy"], (cond, v1_repro["metrics_by_condition"][cond], v1_saved["metrics_by_condition"][cond])
        print(f"  v1 offline repro EXACT MATCH: {v1_repro['class_distribution']} ai_c={v1_repro['metrics_by_condition']['ai_c']['accuracy']:.6f} fixed={v1_repro['metrics_by_condition']['fixed']['accuracy']:.6f} rnd={v1_repro['metrics_by_condition']['random']['accuracy']:.6f}", flush=True)

        # ---- (b) Run G4 v2 (clean change_question excluding q_local=0 self-comparisons) ----
        print("[b] Running G4 v2 (clean change_question)...", flush=True)
        v2_dir = G4_OUT / "v2_clean_question_change"
        v2_dir.mkdir(parents=True, exist_ok=True)
        g4_v2_envs, iv_feat_v2 = _build_g4_envs(ev_wids, ev_k_w, ev_qs, Z_ev_np, eval_single_custom, clean_change_question=True)

        # Assert zero q_local=0 self-comparisons exist in v2!
        class SharedRealBayesPredictor:
            def __init__(self, dim: int = 17, lam: float = 1.0, sigma: float = 0.12):
                self.dim = dim
                self.lam = lam
                self.sigma = sigma
                self.A = lam * np.eye(dim, dtype=np.float64)
                self.b = np.zeros(dim, dtype=np.float64)
                self.compute_ops = 0

            def update(self, feat: np.ndarray, y: float):
                self.A += (1.0 / (self.sigma ** 2)) * np.outer(feat, feat)
                self.b += (1.0 / (self.sigma ** 2)) * feat * y
                self.compute_ops += self.dim * self.dim

            def _post(self):
                cov = np.linalg.inv(self.A)
                return cov @ self.b, cov

            def predict_probs(self, feat: np.ndarray) -> dict[str, float]:
                mu, cov = self._post()
                mean = float(feat @ mu)
                var = float(self.sigma ** 2 + feat @ cov @ feat)
                sd = math.sqrt(max(var, 1e-9))
                inv_s = 1.0 / (sd * math.sqrt(2.0))
                p_up = 0.5 * math.erfc((DELTA_THRESHOLD - mean) * inv_s)
                p_down = 0.5 * math.erfc((mean + DELTA_THRESHOLD) * inv_s)
                p_flat = max(0.0, 1.0 - p_up - p_down)
                tot = p_up + p_flat + p_down
                self.compute_ops += self.dim * self.dim
                return {"up": round(p_up / tot, 6), "flat": round(p_flat / tot, 6), "down": round(p_down / tot, 6)}

            def select_max_ig(self, pool: list[Intervention]) -> Intervention:
                _, cov = self._post()
                best_iv = pool[0]
                best_ig = -1.0
                for iv in pool:
                    f = iv_feat_v2[iv.intervention_id]
                    v = float(f @ cov @ f)
                    ig = 0.5 * math.log1p(v / (self.sigma ** 2))
                    self.compute_ops += self.dim * self.dim
                    if ig > best_ig:
                        best_ig = ig
                        best_iv = iv
                return best_iv

        trace_v2 = v2_dir / "research_agent.jsonl"
        pred_v2 = v2_dir / "predictions_locked.jsonl"
        lock_v2 = v2_dir / "prediction_lock.json"
        gt_v2_path = v2_dir / "ground_truth_eval.jsonl"
        v2_logs: list[dict[str, Any]] = []
        v2_preds: list[dict[str, Any]] = []
        v2_comp: dict[str, int] = {"ai_c": 0, "fixed": 0, "random": 0}

        for env in g4_v2_envs:
            eval_qs = env.public_eval_queries()
            for ci, cond in enumerate(("ai_c", "fixed", "random")):
                proxy = ExplorationProxy(env, budget=20)
                pred = SharedRealBayesPredictor()
                for iv, dy in env.public_initial_observations():
                    pred.update(iv_feat_v2[iv.intervention_id], dy)
                rng_sel = random.Random(20261227 + ci * 1009 + int(env.env_id[3:]) * 13)
                for step in range(1, 21):
                    pool = proxy.remaining_pool()
                    if cond == "ai_c":
                        chosen = pred.select_max_ig(pool)
                    elif cond == "fixed":
                        chosen = sorted(pool, key=lambda x: x.intervention_id)[0]
                    else:
                        chosen = rng_sel.choice(pool)
                    probs = pred.predict_probs(iv_feat_v2[chosen.intervention_id])
                    pdir = max(CLASSES, key=lambda c: probs[c])
                    ts_b = _utc_now_iso()
                    obs_dy = proxy.query(chosen.intervention_id)
                    ts_a = _utc_now_iso()
                    pred.update(iv_feat_v2[chosen.intervention_id], obs_dy)
                    row = {
                        "record_type": "exploration_step",
                        "environment_id": env.env_id,
                        "condition": cond,
                        "budget_used": proxy.budget_used,
                        "timestamp_before": ts_b,
                        "hypotheses": ["gaussian_ridge_posterior_v1"],
                        "one_intervention": _intervention_dict(chosen),
                        "invariant_control": "change_position_non_active_area",
                        "predicted_direction": pdir,
                        "probabilities_up_flat_down": [probs["up"], probs["flat"], probs["down"]],
                        "predictions_frozen_at": None,
                        "observed_at": ts_a,
                        "observed_delta_yes": obs_dy,
                        "rejected_hypotheses": [],
                        "next_test": "next_pool_item" if step < 20 else "freeze_predictions",
                        "trace_location": str(trace_v2.as_posix()),
                    }
                    assert tuple(row.keys()) == RESEARCH_AGENT_KEYS
                    v2_logs.append(row)
                v2_comp[cond] += pred.compute_ops
                for iv in eval_qs:
                    probs = pred.predict_probs(iv_feat_v2[iv.intervention_id])
                    pdir = max(CLASSES, key=lambda c: probs[c])
                    row_p = {
                        "record_type": "locked_prediction",
                        "environment_id": env.env_id,
                        "condition": cond,
                        "budget_used": proxy.budget_used,
                        "timestamp_before": None,
                        "hypotheses": ["gaussian_ridge_posterior_v1"],
                        "one_intervention": _intervention_dict(iv),
                        "invariant_control": None,
                        "predicted_direction": pdir,
                        "probabilities_up_flat_down": [probs["up"], probs["flat"], probs["down"]],
                        "predictions_frozen_at": None,
                        "observed_at": None,
                        "observed_delta_yes": None,
                        "rejected_hypotheses": [],
                        "next_test": None,
                        "trace_location": str(pred_v2.as_posix()),
                    }
                    assert tuple(row_p.keys()) == RESEARCH_AGENT_KEYS
                    v2_preds.append(row_p)

        _write_jsonl(trace_v2, v2_logs)
        v2_manifest = freeze_predictions(v2_preds, pred_v2, lock_v2, extra_manifest=META_BASE)
        gt_v2_by_env = {env.env_id: env.export_ground_truth_for_scorer() for env in g4_v2_envs}
        gt_v2_rows = []
        for eid in sorted(gt_v2_by_env):
            for iid in sorted(gt_v2_by_env[eid]):
                rec = dict(gt_v2_by_env[eid][iid])
                rec["record_type"] = "eval_ground_truth_v2"
                gt_v2_rows.append(rec)
        _write_jsonl(gt_v2_path, gt_v2_rows)
        v2_score = score_locked_predictions(pred_v2, lock_v2, gt_v2_by_env, draws=10_000, seed=20261227)
        v2_summary = {
            **common_stamp,
            "data_origin": "REAL_QWEN15B_RAW_EXPLORATORY_INTERVENTIONS_V2_CLEAN_CQ",
            "self_q0_comparisons_count": 0,
            "total_exploration_records": len(v2_logs),
            "total_locked_predictions": len(v2_preds),
            "compute_ops_by_condition": v2_comp,
            "lock_manifest": v2_manifest,
            "scoring": v2_score,
        }
        write_json(v2_dir / "g4_real_v2_summary.json", v2_summary)
        print(f"  v2 done: {v2_score['class_distribution']} ai_c={v2_score['metrics_by_condition']['ai_c']['accuracy']:.6f} fixed={v2_score['metrics_by_condition']['fixed']['accuracy']:.6f} rnd={v2_score['metrics_by_condition']['random']['accuracy']:.6f}", flush=True)

        # ---- (c) Re-evaluate G5 D-group and Q-group with verified restored <SIG_0>..<SIG_7> ----
        print("[c] Re-evaluating G5 D-group and Q-group with verified <SIG_*> embeddings...", flush=True)
        # D_lexical (768)
        dlex_wi = np.asarray([ev_wid_to_idx[r["world_id"]] for r in d_lex_rows], dtype=np.int64)
        dlex_tgt = np.asarray([int(r["correct_button"]) for r in d_lex_rows], dtype=np.int64)
        dlex_yb = [r["buttons"].index("はい") for r in d_lex_rows]
        dlex_qtexts = [
            f"\nシステム:{r['it_area']}\n質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:"
            for r in d_lex_rows
        ]
        dlex_tok_res = _eval_text_prompts(
            model_g3, tok_g3,
            [SIG_TOKENS[int(send_k8_ev_labels[wi])] + qt for wi, qt in zip(dlex_wi, dlex_qtexts)],
            dlex_tgt.tolist(), dlex_yb, w01_g3, bs=32,
        )
        dlex_none_res = _eval_text_prompts(model_g3, tok_g3, dlex_qtexts, dlex_tgt.tolist(), dlex_yb, w01_g3, bs=32)
        dlex_full_prompts = []
        for r in d_lex_rows:
            lines = ["以下は3つのシステム（決済系・認証系・通知系）の構成です。各システムには冗長系1と冗長系2があり、それぞれ依存する認証基盤IDが並びます。"]
            for ent in r["roads_it"]:
                lines.append(f"[{ent['area']}] 冗長系1: {' - '.join(ent['routes'][0])} / 冗長系2: {' - '.join(ent['routes'][1])}")
            dlex_full_prompts.append("\n".join(lines) + f"\n\nシステム:{r['it_area']}\n質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:")
        dlex_full_res = _eval_text_prompts(model_g3, tok_g3, dlex_full_prompts, dlex_tgt.tolist(), dlex_yb, w01_g3, bs=16)
        dlex_q_items = [{"wi": int(wi), "text": qt, "tgt": int(dlex_tgt[i]), "yes_btn": dlex_yb[i]} for i, (wi, qt) in enumerate(zip(dlex_wi, dlex_qtexts))]
        dlex_bk = _pretensorize_q_buckets(tok_g3, dlex_q_items, emb_g3, model_dtype)
        dlex_raw_res = _eval_msg_buckets(model_g3, msg_ev_raw, dlex_bk, len(d_lex_rows), w01_g3)

        # D_two_hop (128)
        d2h_tgt = np.asarray([int(r["correct_button"]) for r in d_2h_rows], dtype=np.int64)
        d2h_yb = [r["buttons"].index("はい") for r in d_2h_rows]
        d2h_qtexts = [f"\n質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:" for r in d_2h_rows]
        d2h_tok_res = _eval_text_prompts(
            model_g3, tok_g3,
            [SIG_TOKENS[int(send_k8_ev_labels[i])] + qt for i, qt in enumerate(d2h_qtexts)],
            d2h_tgt.tolist(), d2h_yb, w01_g3, bs=32,
        )
        d2h_none_res = _eval_text_prompts(model_g3, tok_g3, d2h_qtexts, d2h_tgt.tolist(), d2h_yb, w01_g3, bs=32)
        d2h_full_prompts = [
            (
                f"承認者A参照資料: {', '.join(r['approver_a_docs'])}\n"
                f"承認者B参照資料: {', '.join(r['approver_b_docs'])}\n"
                f"資料から元データへの対応表: {' '.join(f'{dk}->{sv}' for dk, sv in sorted(r['doc_to_source'].items()))}\n"
                f"質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:"
            )
            for r in d_2h_rows
        ]
        d2h_full_res = _eval_text_prompts(model_g3, tok_g3, d2h_full_prompts, d2h_tgt.tolist(), d2h_yb, w01_g3, bs=16)

        # Q_composite (512)
        qc_wi = np.asarray([ev_wid_to_idx[r["world_id"]] for r in q_comp_rows], dtype=np.int64)
        qc_tgt = np.asarray([int(r["correct_button"]) for r in q_comp_rows], dtype=np.int64)
        qc_yb = [r["buttons"].index("はい") for r in q_comp_rows]
        qc_qtexts = [f"\n質問:{r['question']}\n0:{r['buttons'][0]}\n1:{r['buttons'][1]}\n答え:" for r in q_comp_rows]
        qc_tok_res = _eval_text_prompts(
            model_g3, tok_g3,
            [SIG_TOKENS[int(send_k8_ev_labels[wi])] + qt for wi, qt in zip(qc_wi, qc_qtexts)],
            qc_tgt.tolist(), qc_yb, w01_g3, bs=32,
        )
        qc_none_res = _eval_text_prompts(model_g3, tok_g3, qc_qtexts, qc_tgt.tolist(), qc_yb, w01_g3, bs=32)
        qc_full_prompts = [
            format_full_prompt(ev_a_w[r["world_id"]]["roads"], {"area": "複数", "question": r["question"], "buttons": r["buttons"]})
            for r in q_comp_rows
        ]
        qc_full_res = _eval_text_prompts(model_g3, tok_g3, qc_full_prompts, qc_tgt.tolist(), qc_yb, w01_g3, bs=16)
        qc_q_items = [{"wi": int(wi), "text": qt, "tgt": int(qc_tgt[i]), "yes_btn": qc_yb[i]} for i, (wi, qt) in enumerate(zip(qc_wi, qc_qtexts))]
        qc_bk = _pretensorize_q_buckets(tok_g3, qc_q_items, emb_g3, model_dtype)
        qc_raw_res = _eval_msg_buckets(model_g3, msg_ev_raw, qc_bk, len(q_comp_rows), w01_g3)

        and_idx = np.asarray([i for i, r in enumerate(q_comp_rows) if r["op"] == "AND"])
        xor_idx = np.asarray([i for i, r in enumerate(q_comp_rows) if r["op"] == "XOR"])

        # Build updated g5_trials.jsonl (D_lex_TOKEN + Q_TOKEN updated, M_fewshot_8 preserved verbatim)
        new_trials: list[dict[str, Any]] = []
        for qi, r in enumerate(d_lex_rows):
            new_trials.append(make_trial_record(
                run_id="g5_exp_fix_emb", recorded_at=utc_now_iso(), experiment="G5_D_lexical",
                split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                model_revision=meta_g3["model_revision"], dictionary_version="sig_tokens_v1",
                world_id=r["world_id"], parent_world_id=r["world_id"], stratum=ev_k_w[r["world_id"]]["bits"],
                question_id=r["question_id"], train_seed=20261227, condition="D_lex_TOKEN",
                word_id=int(send_k8_ev_labels[dlex_wi[qi]]), receiver_queries_before_send=0,
                yes_button=dlex_yb[qi], predicted_button=int(dlex_tok_res["preds"][qi]),
                p_yes=round(float(dlex_tok_res["p_yes"][qi]), 6), correct_button_after_scoring=int(dlex_tgt[qi]),
            ))
        for qi, r in enumerate(q_comp_rows):
            new_trials.append(make_trial_record(
                run_id="g5_exp_fix_emb", recorded_at=utc_now_iso(), experiment="G5_Q_composite",
                split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                model_revision=meta_g3["model_revision"], dictionary_version="sig_tokens_v1",
                world_id=r["world_id"], parent_world_id=r["world_id"], stratum=ev_k_w[r["world_id"]]["bits"],
                question_id=r["question_id"], train_seed=20261227, condition="Q_TOKEN",
                word_id=int(send_k8_ev_labels[qc_wi[qi]]), receiver_queries_before_send=0,
                yes_button=qc_yb[qi], predicted_button=int(qc_tok_res["preds"][qi]),
                p_yes=round(float(qc_tok_res["p_yes"][qi]), 6), correct_button_after_scoring=int(qc_tgt[qi]),
            ))
        new_trials.extend(m8_old_trials)
        assert len(new_trials) == 2048
        _write_jsonl(G5_OUT / "g5_trials.jsonl", new_trials)

        g5_new = {
            **common_stamp,
            "elapsed_sec": g5_old["elapsed_sec"],
            "fix_wave3_rerun_elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_vram_mib_stage3_4": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "embedding_restore_fix_audit": {
                "restored_with_row_by_row_torch_equal": True,
                "norm_delta_on_restore": emb_norm_delta,
                "pre_fix_untrained_embedding_values": {
                    "D_lexical_TOKEN_acc": g5_old["D_group_zero_retraining"]["D_lexical_768"]["TOKEN"]["accuracy"],
                    "D_two_hop_TOKEN_acc": g5_old["D_group_zero_retraining"]["D_two_hop_128"]["TOKEN_acc"],
                    "Q_composite_TOKEN_acc": g5_old["Q_group_composite_512_zero_retraining"]["TOKEN"]["overall_acc"],
                    "reason": "Prior script used list advanced indexing emb_g3.weight[sig_ids].copy_(...) which wrote into a temporary tensor and left <SIG_*> rows untrained.",
                },
                "m_group_preserved_untouched": True,
            },
            "M_group_QWEN15B_to_QWEN05B": g5_old["M_group_QWEN15B_to_QWEN05B"],
            "D_group_zero_retraining": {
                "D_lexical_768": {
                    "TOKEN": _paired_comparison_summary(dlex_tok_res["preds"], dlex_tgt, dlex_raw_res["preds"], dlex_none_res["preds"], dlex_wi, ev_strata, len(ev_wids)),
                    "RAW_exploratory": _paired_comparison_summary(dlex_raw_res["preds"], dlex_tgt, dlex_raw_res["preds"], dlex_none_res["preds"], dlex_wi, ev_strata, len(ev_wids)),
                    "NONE": _paired_comparison_summary(dlex_none_res["preds"], dlex_tgt, dlex_raw_res["preds"], dlex_none_res["preds"], dlex_wi, ev_strata, len(ev_wids)),
                    "FULL": _paired_comparison_summary(dlex_full_res["preds"], dlex_tgt, dlex_raw_res["preds"], dlex_none_res["preds"], dlex_wi, ev_strata, len(ev_wids)),
                },
                "D_two_hop_128": {
                    "note": "Two-stage doc->source dependency has zero structural correspondence to 3-area road symbols; TOKEN is tested zero-shot without retraining.",
                    "TOKEN_acc": round(float((d2h_tok_res["preds"] == d2h_tgt).mean()), 6),
                    "NONE_acc": round(float((d2h_none_res["preds"] == d2h_tgt).mean()), 6),
                    "FULL_acc": round(float((d2h_full_res["preds"] == d2h_tgt).mean()), 6),
                    "const_0_acc": round(float((d2h_tgt == 0).mean()), 6),
                    "const_1_acc": round(float((d2h_tgt == 1).mean()), 6),
                    "TOKEN": {
                        "accuracy": round(float((d2h_tok_res["preds"] == d2h_tgt).mean()), 6),
                        "agree_const_0": round(float((d2h_tok_res["preds"] == 0).mean()), 6),
                        "agree_const_1": round(float((d2h_tok_res["preds"] == 1).mean()), 6),
                        "agree_with_none": round(float((d2h_tok_res["preds"] == d2h_none_res["preds"]).mean()), 6),
                    },
                    "NONE": {
                        "accuracy": round(float((d2h_none_res["preds"] == d2h_tgt).mean()), 6),
                        "agree_const_0": round(float((d2h_none_res["preds"] == 0).mean()), 6),
                        "agree_const_1": round(float((d2h_none_res["preds"] == 1).mean()), 6),
                        "agree_with_none": 1.0,
                    },
                    "FULL": {
                        "accuracy": round(float((d2h_full_res["preds"] == d2h_tgt).mean()), 6),
                        "agree_const_0": round(float((d2h_full_res["preds"] == 0).mean()), 6),
                        "agree_const_1": round(float((d2h_full_res["preds"] == 1).mean()), 6),
                        "agree_with_none": round(float((d2h_full_res["preds"] == d2h_none_res["preds"]).mean()), 6),
                    },
                },
            },
            "Q_group_composite_512_zero_retraining": {
                "TOKEN": {
                    "overall_acc": round(float((qc_tok_res["preds"] == qc_tgt).mean()), 6),
                    "and_acc": round(float((qc_tok_res["preds"][and_idx] == qc_tgt[and_idx]).mean()), 6),
                    "xor_acc": round(float((qc_tok_res["preds"][xor_idx] == qc_tgt[xor_idx]).mean()), 6),
                    **_paired_comparison_summary(qc_tok_res["preds"], qc_tgt, qc_raw_res["preds"], qc_none_res["preds"], qc_wi, ev_strata, len(ev_wids)),
                },
                "RAW_exploratory": {
                    "overall_acc": round(float((qc_raw_res["preds"] == qc_tgt).mean()), 6),
                    "and_acc": round(float((qc_raw_res["preds"][and_idx] == qc_tgt[and_idx]).mean()), 6),
                    "xor_acc": round(float((qc_raw_res["preds"][xor_idx] == qc_tgt[xor_idx]).mean()), 6),
                    "agree_const_0": round(float((qc_raw_res["preds"] == 0).mean()), 6),
                    "agree_const_1": round(float((qc_raw_res["preds"] == 1).mean()), 6),
                    "agree_with_none": round(float((qc_raw_res["preds"] == qc_none_res["preds"]).mean()), 6),
                },
                "NONE": {
                    "overall_acc": round(float((qc_none_res["preds"] == qc_tgt).mean()), 6),
                    "and_acc": round(float((qc_none_res["preds"][and_idx] == qc_tgt[and_idx]).mean()), 6),
                    "xor_acc": round(float((qc_none_res["preds"][xor_idx] == qc_tgt[xor_idx]).mean()), 6),
                    "agree_const_0": round(float((qc_none_res["preds"] == 0).mean()), 6),
                    "agree_const_1": round(float((qc_none_res["preds"] == 1).mean()), 6),
                    "agree_with_none": 1.0,
                },
                "FULL": {
                    "overall_acc": round(float((qc_full_res["preds"] == qc_tgt).mean()), 6),
                    "and_acc": round(float((qc_full_res["preds"][and_idx] == qc_tgt[and_idx]).mean()), 6),
                    "xor_acc": round(float((qc_full_res["preds"][xor_idx] == qc_tgt[xor_idx]).mean()), 6),
                    "agree_const_0": round(float((qc_full_res["preds"] == 0).mean()), 6),
                    "agree_const_1": round(float((qc_full_res["preds"] == 1).mean()), 6),
                    "agree_with_none": round(float((qc_full_res["preds"] == qc_none_res["preds"]).mean()), 6),
                },
            },
        }
        write_json(G5_OUT / "g5_summary.json", g5_new)
        print(
            f"[Fix DONE] elapsed={g5_new['fix_wave3_rerun_elapsed_sec']}s | "
            f"Dlex_TOK={g5_new['D_group_zero_retraining']['D_lexical_768']['TOKEN']['accuracy']:.6f} "
            f"D2h_TOK={g5_new['D_group_zero_retraining']['D_two_hop_128']['TOKEN']['accuracy']:.6f} "
            f"D2h_FULL={g5_new['D_group_zero_retraining']['D_two_hop_128']['FULL']['accuracy']:.6f} "
            f"Q_TOK={g5_new['Q_group_composite_512_zero_retraining']['TOKEN']['overall_acc']:.6f} "
            f"Q_FULL={g5_new['Q_group_composite_512_zero_retraining']['FULL']['overall_acc']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

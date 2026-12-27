"""Fast runner for Stage 3 (G4 real QWEN_15B interventions) and Stage 4 (G5 M/D/Q),
reusing the completed Stage 0/1/2 exploratory checkpoints saved in results/.
"""
from __future__ import annotations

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
    AREAS,
    gpu_lock,
    load_causal_lm,
    load_tokenizer,
    make_message_record,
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
    freeze_predictions,
    score_locked_predictions,
)
from experiments.extensions.run_g2_g5_exploratory import (
    EXP_DATA_DIR,
    EXP_ROOT,
    G1_V2_DATA_DIR,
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


def main() -> None:
    set_offline_env()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t_start = time.perf_counter()
    prereg_md_sha = _sha256_file(PREREG_MD)
    prereg_cfg_sha = _sha256_file(PREREG_JSON)
    cfg = json.loads(PREREG_JSON.read_text(encoding="utf-8"))
    common_stamp = {
        **META_BASE,
        "prereg_md_sha256": prereg_md_sha,
        "prereg_config_sha256": prereg_cfg_sha,
        "recorded_at": utc_now_iso(),
    }

    # Load ONLY allowed splits (NEVER protected eval splits).
    tr_a, tr_b, tr_k = (
        _read_jsonl(G1_V2_DATA_DIR / "train" / "sender_A.jsonl"),
        _read_jsonl(G1_V2_DATA_DIR / "train" / "receiver_B.jsonl"),
        _read_jsonl(G1_V2_DATA_DIR / "train" / "answer_key.jsonl"),
    )
    ev_a, ev_b, ev_k = (
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "sender_A.jsonl"),
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "receiver_B.jsonl"),
        _read_jsonl(EXP_DATA_DIR / "exp_eval" / "answer_key.jsonl"),
    )
    d_lex_rows = _read_jsonl(EXP_DATA_DIR / "g5_d_lexical.jsonl")
    d_2h_rows = _read_jsonl(EXP_DATA_DIR / "g5_d_two_hop.jsonl")
    q_comp_rows = _read_jsonl(EXP_DATA_DIR / "g5_q_composite.jsonl")

    tr_wids, tr_a_w, tr_k_w, tr_q_w, tr_ans = _index_split(tr_a, tr_b, tr_k)
    ev_wids, ev_a_w, ev_k_w, ev_q_w, ev_ans = _index_split(ev_a, ev_b, ev_k)
    tr_qs = _flat_q_list(tr_wids, tr_q_w, tr_ans)
    ev_qs = _flat_q_list(ev_wids, ev_q_w, ev_ans)
    ev_targets = np.asarray([q["tgt"] for q in ev_qs], dtype=np.int64)
    ev_wi_arr = np.asarray([q["wi"] for q in ev_qs], dtype=np.int64)
    ev_strata = [ev_k_w[w]["bits"] for w in ev_wids]
    ev_wid_to_idx = {w: i for i, w in enumerate(ev_wids)}

    # Load saved Stage 0/1/2 artifacts
    ckpt_raw = torch.load(EXP_ROOT / "raw_exploratory_adapter.pt", map_location="cpu")
    ckpt_g2 = torch.load(G2_OUT / "g2_codebook_k8.pt", map_location="cpu")
    g3_map = json.loads((G3_OUT / "g3_symbol_token_map.json").read_text(encoding="utf-8"))
    new_tok_emb_8x1536 = torch.load(G3_OUT / "new_token_embeddings_8x1536.pt", map_location="cpu")
    sym_table = json.loads((G2_OUT / "g2_symbol_table_k8.json").read_text(encoding="utf-8"))["symbol_table"]
    sym_area_mean_p = ckpt_g2["sym_area_mean_p"].numpy()

    def make_sym_def(sid: int, detailed: bool) -> str:
        ps = sym_area_mean_p[sid]
        parts = []
        for ai, area in enumerate(AREAS):
            state = "共通橋あり" if ps[ai] >= 0.5 else "共通橋なし"
            parts.append(f"{area}:{state}(p={ps[ai]:.2f})" if detailed else f"{area}:{state}")
        if detailed:
            return "記号定義: この記号が示す訓練平均傾向は " + "、".join(parts) + " である。"
        return "定義: " + "・".join(parts)

    G4_OUT.mkdir(parents=True, exist_ok=True)
    G5_OUT.mkdir(parents=True, exist_ok=True)

    with gpu_lock("wave3_exploratory_g4_g5", timeout_seconds=1200.0):
        torch.cuda.reset_peak_memory_stats()

        print("[Resume] Loading QWEN_15B (untie_embeddings=True) and restoring Stage 0/1/2 state...", flush=True)
        tok_g3 = load_tokenizer("QWEN_15B")
        added_n = tok_g3.add_special_tokens({"additional_special_tokens": SIG_TOKENS})
        assert added_n == 8
        sig_ids = [tok_g3.convert_tokens_to_ids(t) for t in SIG_TOKENS]
        assert sig_ids == [x["token_id"] for x in g3_map["mapping"]]

        model_g3, _, meta_g3 = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True, untie_embeddings=True)
        model_dtype = next(model_g3.parameters()).dtype
        emb_g3 = model_g3.get_input_embeddings()
        with torch.no_grad():
            saved_tok = new_tok_emb_8x1536.to(device="cuda", dtype=model_dtype)
            for i, tid in enumerate(sig_ids):
                emb_g3.weight[tid].copy_(saved_tok[i])
            assert all(torch.equal(emb_g3.weight[tid], saved_tok[i]) for i, tid in enumerate(sig_ids)), (
                "Failed to copy restored <SIG_0>..<SIG_7> rows directly into emb_g3.weight!"
            )
        w01_g3, _, _ = _get_w01(model_g3, tok_g3)

        # Re-extract layer-20 h_A for train & exp_eval to get exact Z and SEND k=8 labels
        H_tr_raw, _, _ = _extract_layer_h(model_g3, tok_g3, tr_wids, tr_a_w, 20, batch_size=32, verify_first_n=0)
        H_ev_raw, _, _ = _extract_layer_h(model_g3, tok_g3, ev_wids, ev_a_w, 20, batch_size=32, verify_first_n=0)
        mu_tr = ckpt_raw["mu_tr"].to("cuda")
        sd_tr = ckpt_raw["sd_tr"].to("cuda")
        H_tr_std = (H_tr_raw.float() - mu_tr) / sd_tr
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

        send_clf_k8 = nn.Linear(int(model_g3.config.hidden_size), 8).cuda()
        send_clf_k8.load_state_dict(ckpt_g2["send_clf_k8_state"])
        send_clf_k8.eval()
        with torch.no_grad():
            send_k8_tr_labels = send_clf_k8(H_tr_std).argmax(dim=-1).cpu().numpy()
            send_k8_ev_labels = send_clf_k8(H_ev_std).argmax(dim=-1).cpu().numpy()

        # Verify restored G2 SEND_k8 labels match saved g2_trials.jsonl!
        g2_trials = _read_jsonl(G2_OUT / "g2_trials.jsonl")
        saved_ev_syms = {r["world_id"]: r["word_id"] for r in g2_trials}
        mism = sum(1 for wi, w in enumerate(ev_wids) if int(send_k8_ev_labels[wi]) != saved_ev_syms[w])
        print(f"  Restored SEND_k8 symbol mismatches vs saved g2_trials: {mism}/128", flush=True)
        # Use saved labels directly as canonical truth if any 1-ULP tie exists
        send_k8_ev_labels = np.asarray([saved_ev_syms[w] for w in ev_wids], dtype=np.int64)

        with torch.inference_mode():
            Z_ev_t = torch.tensor(Z_ev_np, dtype=torch.float32, device="cuda")
            msg_ev_raw = apply_raw_adapter(Z_ev_t).detach().clone()
            q_bk_ev = _pretensorize_q_buckets(tok_g3, ev_qs, emb_g3, model_dtype)
            ev_raw_res = _eval_msg_buckets(model_g3, msg_ev_raw, q_bk_ev, len(ev_qs), w01_g3)
            ev_none_res = _eval_msg_buckets(model_g3, torch.zeros_like(msg_ev_raw), q_bk_ev, len(ev_qs), w01_g3)
        raw_ev_preds = ev_raw_res["preds"]
        print(f"  Restored RAW_exploratory exp_eval acc={ev_raw_res['acc']:.6f} NONE={ev_none_res['acc']:.6f}", flush=True)

        # ================================================================
        # STAGE 3: G4 on REAL QWEN_15B interventions (32 envs x 24 eval = 768)
        # ================================================================
        t3 = time.perf_counter()
        print("[Stage 3] Building and running G4 on REAL QWEN_15B interventions...", flush=True)
        by_bits: dict[str, list[int]] = {}
        for wi, w in enumerate(ev_wids):
            by_bits.setdefault(ev_k_w[w]["bits"], []).append(wi)
        env_world_indices = []
        for bpat in sorted(by_bits):
            env_world_indices.extend(by_bits[bpat][:4])
        assert len(env_world_indices) == 32

        g4_envs: list[RecordedInterventionEnvironment] = []
        iv_features_map: dict[str, np.ndarray] = {}
        rng_g4 = random.Random(20261227)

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

        base_pyes = {}
        for wi in env_world_indices:
            z_s0 = Z_ev_np[wi]
            for qi_local in range(6):
                base_pyes[(wi, qi_local)] = eval_single_custom(z_s0, ev_qs[wi * 6 + qi_local], 0)

        for e_idx, wi in enumerate(env_world_indices):
            eid = f"ENV{e_idx:02d}"
            z_self = Z_ev_np[wi].copy()
            donors = rng_g4.sample([j for j in range(len(ev_wids)) if j != wi], 12)
            q_base = ev_qs[wi * 6 + 0]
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
                    feat = np.zeros(17, dtype=np.float64)
                    feat[0] = 1.0
                    feat[4 + comp] = 1.0
                    feat[7] = 1.0
                    feat[10] = 1.0 if q_use["q_idx"] == 1 else 0.0
                    feat[11 + q_use["area_idx"]] = 1.0
                    feat[14 + comp] = -z_self[comp]
                    spec_list.append((iv, round(p_aft - base_pyes[(wi, q_local)], 6), feat))
                    cid += 1
            # 16 swap_signal
            for d_wi in donors[:8]:
                z_don = Z_ev_np[d_wi]
                for q_local in (0, 2):
                    q_use = ev_qs[wi * 6 + q_local]
                    p_aft = eval_single_custom(z_don, q_use, 0)
                    iv = Intervention(f"{eid}_IV{cid:03d}", eid, "swap_signal", 0, 0, False, 1 if z_don[q_use["area_idx"]] >= z_self[q_use["area_idx"]] else -1, 1.0)
                    feat = np.zeros(17, dtype=np.float64)
                    feat[1] = 1.0
                    feat[7] = 1.0
                    feat[11 + q_use["area_idx"]] = 1.0
                    feat[14:17] = z_don - z_self
                    spec_list.append((iv, round(p_aft - base_pyes[(wi, q_local)], 6), feat))
                    cid += 1
            # 12 change_position
            for pos_m in (1, 2):
                for q_local in range(6):
                    q_use = ev_qs[wi * 6 + q_local]
                    p_aft = eval_single_custom(z_self, q_use, pos_m)
                    iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_position", 0, pos_m, q_use["q_idx"] == 1, 0, 1.0)
                    feat = np.zeros(17, dtype=np.float64)
                    feat[2] = 1.0
                    feat[7 + pos_m] = 1.0
                    feat[10] = 1.0 if q_use["q_idx"] == 1 else 0.0
                    feat[11 + q_use["area_idx"]] = 1.0
                    spec_list.append((iv, round(p_aft - base_pyes[(wi, q_local)], 6), feat))
                    cid += 1
            # 12 clean change_question (zero q_local=0 self-comparisons):
            #   self: q_local in (1..5) vs base 0 + q_local=2 vs base 1
            #   donor: q_local in (1..5) vs base 0 + q_local=2 vs base 1
            for q_local in (1, 2, 3, 4, 5):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = base_pyes[(wi, q_local)]
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_use["area_idx"], 0, q_use["q_idx"] == 1, 0, 1.0)
                feat = np.zeros(17, dtype=np.float64)
                feat[3] = 1.0
                feat[4 + q_use["area_idx"]] = 1.0
                feat[7] = 1.0
                feat[10] = 1.0 if q_use["q_idx"] == 1 else 0.0
                feat[11 + q_use["area_idx"]] = 1.0
                feat[14:17] = z_self
                spec_list.append((iv, round(p_aft - p_base, 6), feat))
                cid += 1
            q_self_2 = ev_qs[wi * 6 + 2]
            iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_self_2["area_idx"], 0, q_self_2["q_idx"] == 1, 0, 1.0)
            feat = np.zeros(17, dtype=np.float64)
            feat[3] = 1.0
            feat[4 + q_self_2["area_idx"]] = 1.0
            feat[7] = 1.0
            feat[10] = 1.0 if q_self_2["q_idx"] == 1 else 0.0
            feat[11 + q_self_2["area_idx"]] = 1.0
            feat[14:17] = z_self
            spec_list.append((iv, round(base_pyes[(wi, 2)] - base_pyes[(wi, 1)], 6), feat))
            cid += 1

            z_don_cq = Z_ev_np[donors[0]]
            p_base_don = eval_single_custom(z_don_cq, q_base, 0)
            for q_local in (1, 2, 3, 4, 5):
                q_use = ev_qs[wi * 6 + q_local]
                p_aft = eval_single_custom(z_don_cq, q_use, 0)
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_use["area_idx"], 0, q_use["q_idx"] == 1, 1, 1.0)
                feat = np.zeros(17, dtype=np.float64)
                feat[3] = 1.0
                feat[4 + q_use["area_idx"]] = 1.0
                feat[7] = 1.0
                feat[10] = 1.0 if q_use["q_idx"] == 1 else 0.0
                feat[11 + q_use["area_idx"]] = 1.0
                feat[14:17] = z_don_cq
                spec_list.append((iv, round(p_aft - p_base_don, 6), feat))
                cid += 1
            p_don_1 = eval_single_custom(z_don_cq, ev_qs[wi * 6 + 1], 0)
            p_don_2 = eval_single_custom(z_don_cq, q_self_2, 0)
            iv = Intervention(f"{eid}_IV{cid:03d}", eid, "change_question", q_self_2["area_idx"], 0, q_self_2["q_idx"] == 1, 1, 1.0)
            feat = np.zeros(17, dtype=np.float64)
            feat[3] = 1.0
            feat[4 + q_self_2["area_idx"]] = 1.0
            feat[7] = 1.0
            feat[10] = 1.0 if q_self_2["q_idx"] == 1 else 0.0
            feat[11 + q_self_2["area_idx"]] = 1.0
            feat[14:17] = z_don_cq
            spec_list.append((iv, round(p_don_2 - p_don_1, 6), feat))
            cid += 1
            # 4 extra swap_signal -> total = 56
            for d_wi in donors[8:12]:
                z_don = Z_ev_np[d_wi]
                q_use = ev_qs[wi * 6 + 4]
                p_aft = eval_single_custom(z_don, q_use, 0)
                iv = Intervention(f"{eid}_IV{cid:03d}", eid, "swap_signal", 2, 0, False, 1 if z_don[2] >= z_self[2] else -1, 1.0)
                feat = np.zeros(17, dtype=np.float64)
                feat[1] = 1.0
                feat[7] = 1.0
                feat[13] = 1.0
                feat[14:17] = z_don - z_self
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
                    f = iv_features_map[iv.intervention_id]
                    v = float(f @ cov @ f)
                    ig = 0.5 * math.log1p(v / (self.sigma ** 2))
                    self.compute_ops += self.dim * self.dim
                    if ig > best_ig:
                        best_ig = ig
                        best_iv = iv
                return best_iv

        trace_path = G4_OUT / "research_agent.jsonl"
        pred_path = G4_OUT / "predictions_locked.jsonl"
        lock_path = G4_OUT / "prediction_lock.json"
        g4_logs: list[dict[str, Any]] = []
        g4_preds: list[dict[str, Any]] = []
        g4_comp: dict[str, int] = {"ai_c": 0, "fixed": 0, "random": 0}

        for env in g4_envs:
            eval_qs = env.public_eval_queries()
            for ci, cond in enumerate(("ai_c", "fixed", "random")):
                proxy = ExplorationProxy(env, budget=20)
                pred = SharedRealBayesPredictor()
                for iv, dy in env.public_initial_observations():
                    pred.update(iv_features_map[iv.intervention_id], dy)
                rng_sel = random.Random(20261227 + ci * 1009 + int(env.env_id[3:]) * 13)
                for step in range(1, 21):
                    pool = proxy.remaining_pool()
                    if cond == "ai_c":
                        chosen = pred.select_max_ig(pool)
                    elif cond == "fixed":
                        chosen = sorted(pool, key=lambda x: x.intervention_id)[0]
                    else:
                        chosen = rng_sel.choice(pool)
                    probs = pred.predict_probs(iv_features_map[chosen.intervention_id])
                    pdir = max(CLASSES, key=lambda c: probs[c])
                    ts_b = _utc_now_iso()
                    obs_dy = proxy.query(chosen.intervention_id)
                    ts_a = _utc_now_iso()
                    pred.update(iv_features_map[chosen.intervention_id], obs_dy)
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
                        "trace_location": str(trace_path.as_posix()),
                    }
                    assert tuple(row.keys()) == RESEARCH_AGENT_KEYS
                    g4_logs.append(row)
                g4_comp[cond] += pred.compute_ops
                for iv in eval_qs:
                    probs = pred.predict_probs(iv_features_map[iv.intervention_id])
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
                        "trace_location": str(pred_path.as_posix()),
                    }
                    assert tuple(row_p.keys()) == RESEARCH_AGENT_KEYS
                    g4_preds.append(row_p)

        _write_jsonl(trace_path, g4_logs)
        g4_manifest = freeze_predictions(g4_preds, pred_path, lock_path, extra_manifest=META_BASE)
        gt_by_env = {env.env_id: env.export_ground_truth_for_scorer() for env in g4_envs}
        g4_score = score_locked_predictions(pred_path, lock_path, gt_by_env, draws=10_000, seed=20261227)
        g4_summary = {
            **common_stamp,
            "elapsed_sec": round(time.perf_counter() - t3, 2),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "data_origin": "REAL_QWEN15B_RAW_EXPLORATORY_INTERVENTIONS",
            "total_exploration_records": len(g4_logs),
            "total_locked_predictions": len(g4_preds),
            "compute_ops_by_condition": g4_comp,
            "lock_manifest": g4_manifest,
            "scoring": g4_score,
        }
        write_json(G4_OUT / "g4_real_summary.json", g4_summary)
        print(
            f"[Stage 3 done] G4 ai_c={g4_score['metrics_by_condition']['ai_c']['accuracy']:.4f} "
            f"fixed={g4_score['metrics_by_condition']['fixed']['accuracy']:.4f} "
            f"rnd={g4_score['metrics_by_condition']['random']['accuracy']:.4f} "
            f"flat_base={g4_score['flat_baseline_accuracy']:.4f} ({g4_summary['elapsed_sec']}s)",
            flush=True,
        )

        # ================================================================
        # STAGE 4: G5 (D_lexical, D_two_hop, Q_composite on QWEN_15B -> M on QWEN_05B)
        # ================================================================
        t4 = time.perf_counter()
        print("[Stage 4a] Running G5 D-group and Q-group on QWEN_15B (zero retraining)...", flush=True)
        g5_trials: list[dict[str, Any]] = []
        g5_messages: list[dict[str, Any]] = []

        # D_lexical (768 questions)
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

        # D_two_hop (128 cases)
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

        # Q_composite (512 questions)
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

        for qi, r in enumerate(d_lex_rows):
            g5_trials.append(make_trial_record(
                run_id="g5_exp", recorded_at=utc_now_iso(), experiment="G5_D_lexical",
                split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                model_revision=meta_g3["model_revision"], dictionary_version="sig_tokens_v1",
                world_id=r["world_id"], parent_world_id=r["world_id"], stratum=ev_k_w[r["world_id"]]["bits"],
                question_id=r["question_id"], train_seed=20261227, condition="D_lex_TOKEN",
                word_id=int(send_k8_ev_labels[dlex_wi[qi]]), receiver_queries_before_send=0,
                yes_button=dlex_yb[qi], predicted_button=int(dlex_tok_res["preds"][qi]),
                p_yes=round(float(dlex_tok_res["p_yes"][qi]), 6), correct_button_after_scoring=int(dlex_tgt[qi]),
            ))
        for qi, r in enumerate(q_comp_rows):
            g5_trials.append(make_trial_record(
                run_id="g5_exp", recorded_at=utc_now_iso(), experiment="G5_Q_composite",
                split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                model_revision=meta_g3["model_revision"], dictionary_version="sig_tokens_v1",
                world_id=r["world_id"], parent_world_id=r["world_id"], stratum=ev_k_w[r["world_id"]]["bits"],
                question_id=r["question_id"], train_seed=20261227, condition="Q_TOKEN",
                word_id=int(send_k8_ev_labels[qc_wi[qi]]), receiver_queries_before_send=0,
                yes_button=qc_yb[qi], predicted_button=int(qc_tok_res["preds"][qi]),
                p_yes=round(float(qc_tok_res["p_yes"][qi]), 6), correct_button_after_scoring=int(qc_tgt[qi]),
            ))

        del model_g3, tok_g3, emb_g3
        torch.cuda.empty_cache()

        # M-group: QWEN_15B symbols -> QWEN_05B receiver
        print("[Stage 4b] Loading QWEN_05B (untie_embeddings=True) for G5 M-group...", flush=True)
        tok_05 = load_tokenizer("QWEN_05B")
        assert tok_05.add_special_tokens({"additional_special_tokens": SIG_TOKENS}) == 8
        sig_ids_05 = [tok_05.convert_tokens_to_ids(t) for t in SIG_TOKENS]
        model_05, _, meta_05 = load_causal_lm("QWEN_05B", device="cuda", dtype="bfloat16", freeze_params=True, untie_embeddings=True)
        d05 = int(model_05.config.hidden_size)
        emb_05 = model_05.get_input_embeddings()
        V05_orig = int(emb_05.weight.shape[0])
        orig_emb_05_cpu = emb_05.weight.detach().cpu().clone()
        orig_head_05_cpu = model_05.get_output_embeddings().weight.detach().cpu().clone()
        with torch.no_grad():
            target_rms_05 = float(emb_05.weight.float().square().mean(dim=-1).sqrt().mean().item())
        w01_05, _, _ = _get_w01(model_05, tok_05)
        assert max(sig_ids_05) < V05_orig
        m_row_mask = torch.zeros(V05_orig, dtype=torch.bool, device="cuda")
        m_row_mask[sig_ids_05] = True
        m_non_sig_cpu = (~m_row_mask).cpu()

        m_none_res = _eval_text_prompts(
            model_05, tok_05, [q["text"] for q in ev_qs], ev_targets.tolist(), [q["yes_btn"] for q in ev_qs], w01_05, bs=32
        )
        m_def_res = _eval_text_prompts(
            model_05, tok_05,
            [make_sym_def(int(send_k8_ev_labels[q["wi"]]), True) + q["text"] for q in ev_qs],
            ev_targets.tolist(), [q["yes_btn"] for q in ev_qs], w01_05, bs=32,
        )

        def run_m_fewshot(shots_per_sym: int):
            rng_m = random.Random(20261227 + shots_per_sym)
            picked_wis: list[int] = []
            for sid in range(8):
                cands = [i for i in range(len(tr_wids)) if int(send_k8_tr_labels[i]) == sid]
                picked_wis.extend(rng_m.sample(cands, shots_per_sym) if len(cands) >= shots_per_sym else cands)
            sub_set = set(picked_wis)
            sub_qs = [q for q in tr_qs if q["wi"] in sub_set]
            with torch.no_grad():
                emb_05.weight.copy_(orig_emb_05_cpu.to("cuda"))
                torch.manual_seed(20261227 + shots_per_sym)
                emb_05.weight[sig_ids_05] = (torch.randn((8, d05), device="cuda", dtype=torch.float32) * target_rms_05).to(dtype=torch.bfloat16)
            for p in model_05.parameters():
                p.requires_grad_(False)
            emb_05.weight.requires_grad_(True)
            m_mask_f = m_row_mask.to(dtype=emb_05.weight.dtype).unsqueeze(1)
            hk = emb_05.weight.register_hook(lambda g: g * m_mask_f)
            opt_m = torch.optim.Adam([emb_05.weight], lr=float(cfg["g5"]["m_lr"]))

            sub_ids = [[sig_ids_05[int(send_k8_tr_labels[q["wi"]])]] + tok_05.encode(q["text"], add_special_tokens=False) for q in sub_qs]
            sub_tgt = [float(q["tgt"]) for q in sub_qs]
            bks: dict[int, list[int]] = {}
            for i_s, sq in enumerate(sub_ids):
                bks.setdefault(len(sq), []).append(i_s)
            for _ep in range(int(cfg["g5"]["m_epochs"])):
                for L, idxs in bks.items():
                    inp_t = torch.tensor([sub_ids[i] for i in idxs], dtype=torch.long, device="cuda")
                    tg_t = torch.tensor([sub_tgt[i] for i in idxs], dtype=torch.float32, device="cuda")
                    for s in range(0, len(idxs), 32):
                        hid = model_05.model(input_ids=inp_t[s : s + 32], attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                        lo = F.linear(hid[:, -1, :].float(), w01_05)
                        loss = F.binary_cross_entropy_with_logits(lo[:, 1] - lo[:, 0], tg_t[s : s + 32])
                        opt_m.zero_grad(set_to_none=True)
                        loss.backward()
                        opt_m.step()
            hk.remove()
            emb_05.weight.requires_grad_(False)
            model_05.eval()
            cur_e = emb_05.weight.detach().cpu()
            cur_h = model_05.get_output_embeddings().weight.detach().cpu()
            e_diff = float((cur_e[m_non_sig_cpu].float() - orig_emb_05_cpu[m_non_sig_cpu].float()).abs().max().item())
            h_diff = float((cur_h.float() - orig_head_05_cpu.float()).abs().max().item())
            assert e_diff == 0.0 and h_diff == 0.0

            ev_ids_m = [[sig_ids_05[int(send_k8_ev_labels[q["wi"]])]] + tok_05.encode(q["text"], add_special_tokens=False) for q in ev_qs]
            bks_e: dict[int, list[int]] = {}
            for i_e, sq in enumerate(ev_ids_m):
                bks_e.setdefault(len(sq), []).append(i_e)
            pd_out = np.zeros(len(ev_qs), dtype=np.int64)
            py_out = np.zeros(len(ev_qs), dtype=np.float64)
            with torch.inference_mode():
                for L, idxs in bks_e.items():
                    inp_t = torch.tensor([ev_ids_m[i] for i in idxs], dtype=torch.long, device="cuda")
                    for s in range(0, len(idxs), 64):
                        hid = model_05.model(input_ids=inp_t[s : s + 64], attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
                        lo = F.linear(hid[:, -1, :].float(), w01_05)
                        pr1 = torch.sigmoid(lo[:, 1] - lo[:, 0]).cpu().numpy()
                        for bi, orig_i in enumerate(idxs[s : s + 64]):
                            pd_out[orig_i] = int(pr1[bi] >= 0.5)
                            py_out[orig_i] = float(pr1[bi] if ev_qs[orig_i]["yes_btn"] == 1 else (1.0 - pr1[bi]))
            return pd_out, py_out, len(picked_wis), len(sub_qs), e_diff, h_diff

        m2_pd, m2_py, m2_w, m2_q, m2_ed, m2_hd = run_m_fewshot(2)
        m8_pd, m8_py, m8_w, m8_q, m8_ed, m8_hd = run_m_fewshot(8)

        for qi, q in enumerate(ev_qs):
            g5_trials.append(make_trial_record(
                run_id="g5_exp", recorded_at=utc_now_iso(), experiment="G5_M_fewshot8",
                split="exp_eval", protocol_version="exp-g2-g5-v1.0",
                model_revision=meta_05["model_revision"], dictionary_version="sig_tokens_v1",
                world_id=q["wid"], parent_world_id=q["wid"], stratum=ev_k_w[q["wid"]]["bits"],
                question_id=q["qid"], train_seed=20261227, condition="M_fewshot_8",
                word_id=int(send_k8_ev_labels[q["wi"]]), receiver_queries_before_send=0,
                yes_button=q["yes_btn"], predicted_button=int(m8_pd[qi]),
                p_yes=round(float(m8_py[qi]), 6), correct_button_after_scoring=int(ev_targets[qi]),
            ))
        for wi, w in enumerate(ev_wids):
            g5_messages.append(make_message_record(
                run_id="g5_exp", protocol_version="exp-g2-g5-v1.0", experiment="G5_M_transfer",
                split="exp_eval", parent_id=w, child_id=w, stratum=ev_k_w[w]["bits"], seed=20261227,
                condition="M_fewshot_8", exchange_id=f"G5M_{w}", message_id=f"G5M_TOK_{w}", turn=1,
                sender="QWEN_15B", receiver="QWEN_05B", medium="input_token",
                model_revision=meta_05["model_revision"], tokenizer_revision=meta_05["model_revision"],
                prompt_version="token_prefix_v1", sent_text=SIG_TOKENS[int(send_k8_ev_labels[wi])],
                received_text=SIG_TOKENS[int(send_k8_ev_labels[wi])], sent_tokens=1, received_tokens=1,
                utf8_bytes=len(SIG_TOKENS[int(send_k8_ev_labels[wi])].encode("utf-8")), tensor_match=None,
            ))

        _write_jsonl(G5_OUT / "g5_trials.jsonl", g5_trials)
        _write_jsonl(G5_OUT / "g5_messages.jsonl", g5_messages)
        g5_summary = {
            **common_stamp,
            "elapsed_sec": round(time.perf_counter() - t4, 2),
            "peak_vram_mib_stage3_4": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "total_resume_elapsed_sec": round(time.perf_counter() - t_start, 2),
            "M_group_QWEN15B_to_QWEN05B": {
                "receiver_model": meta_05["model_name"],
                "receiver_revision": meta_05["model_revision"],
                "trainable_params_per_run": 8 * d05,
                "M_none": _paired_comparison_summary(m_none_res["preds"], ev_targets, raw_ev_preds, m_none_res["preds"], ev_wi_arr, ev_strata, len(ev_wids)),
                "M_def_only": _paired_comparison_summary(m_def_res["preds"], ev_targets, raw_ev_preds, m_none_res["preds"], ev_wi_arr, ev_strata, len(ev_wids)),
                "M_fewshot_2": {
                    "train_worlds_used": m2_w, "train_questions_used": m2_q,
                    "embed_existing_max_abs_diff": m2_ed, "lm_head_max_abs_diff": m2_hd,
                    **_paired_comparison_summary(m2_pd, ev_targets, raw_ev_preds, m_none_res["preds"], ev_wi_arr, ev_strata, len(ev_wids)),
                },
                "M_fewshot_8": {
                    "train_worlds_used": m8_w, "train_questions_used": m8_q,
                    "embed_existing_max_abs_diff": m8_ed, "lm_head_max_abs_diff": m8_hd,
                    **_paired_comparison_summary(m8_pd, ev_targets, raw_ev_preds, m_none_res["preds"], ev_wi_arr, ev_strata, len(ev_wids)),
                },
            },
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
        write_json(G5_OUT / "g5_summary.json", g5_summary)
        print(
            f"[ALL DONE] elapsed={g5_summary['total_resume_elapsed_sec']}s peak_vram={g5_summary['peak_vram_mib_stage3_4']} MiB | "
            f"M2={g5_summary['M_group_QWEN15B_to_QWEN05B']['M_fewshot_2']['accuracy']:.4f} "
            f"M8={g5_summary['M_group_QWEN15B_to_QWEN05B']['M_fewshot_8']['accuracy']:.4f} "
            f"Dlex_TOK={g5_summary['D_group_zero_retraining']['D_lexical_768']['TOKEN']['accuracy']:.4f} "
            f"Q_TOK={g5_summary['Q_group_composite_512_zero_retraining']['TOKEN']['overall_acc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

"""G4 isolated exploration, prediction-lock, and scoring harness.

Supports:
1. Synthetic causal environments (for CPU harness verification).
2. RecordedInterventionEnvironment (for plugging in real LLM intervention traces in Wave 3).

Strict safeguards:
- Held-out scoring interventions (24 per environment x 32 environments = 768 total)
  are inaccessible during exploration; attempts raise PermissionError.
- Budget limit (max 20 single interventions per condition per environment) is strictly enforced.
- Every exploration record conforms to protocol/research_agent.jsonl keys.
- All predictions for all conditions are frozen and SHA-256 hashed BEFORE held-out
  ground truth is opened for scoring.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

SEED = 20261227
N_ENVS = 32
MAX_BUDGET = 20
N_INITIAL = 4
N_EVAL_PER_ENV = 24
N_EXPLORE_POOL = 48
BOOTSTRAP_DRAWS = 10_000
DELTA_THRESHOLD = 0.10
INTERVENTION_TYPES = (
    "suppress_component",
    "swap_signal",
    "change_position",
    "change_question",
)
CLASSES = ("up", "flat", "down")
RESEARCH_AGENT_KEYS = (
    "record_type",
    "environment_id",
    "condition",
    "budget_used",
    "timestamp_before",
    "hypotheses",
    "one_intervention",
    "invariant_control",
    "predicted_direction",
    "probabilities_up_flat_down",
    "predictions_frozen_at",
    "observed_at",
    "observed_delta_yes",
    "rejected_hypotheses",
    "next_test",
    "trace_location",
)


def compute_interventions_sha256(items: list[tuple[str, dict[str, Any]]]) -> str:
    """Compute a canonical SHA-256 digest over unique (environment_id, one_intervention) specs."""
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for eid, iv_dict in items:
        if not isinstance(iv_dict, dict) or "intervention_id" not in iv_dict:
            raise ValueError(f"Invalid one_intervention payload for {eid}: {iv_dict!r}")
        key = (eid, str(iv_dict["intervention_id"]))
        if key in by_key:
            if by_key[key] != iv_dict:
                raise ValueError(f"Conflicting one_intervention definition for {key}.")
        else:
            by_key[key] = iv_dict
    canonical = [
        {"environment_id": eid, "one_intervention": by_key[(eid, iid)]}
        for (eid, iid) in sorted(by_key)
    ]
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_g4_v3_feature(
    kind: str,
    comp: int,
    pos_mode: int,
    z_vec: np.ndarray,
    q_before: dict[str, Any],
    q_after: dict[str, Any],
) -> np.ndarray:
    """Build the 23-dim G4 v3 feature vector encoding both before and after questions."""
    feat = np.zeros(23, dtype=np.float64)
    kind_idx = INTERVENTION_TYPES.index(kind)
    feat[kind_idx] = 1.0
    if kind in ("suppress_component", "change_question"):
        feat[4 + int(comp)] = 1.0
    feat[7 + int(pos_mode)] = 1.0
    after_area = int(q_after["area_idx"])
    after_pol = 1.0 if int(q_after["q_idx"]) == 1 else 0.0
    before_area = int(q_before["area_idx"])
    before_pol = 1.0 if int(q_before["q_idx"]) == 1 else 0.0
    feat[10] = after_pol
    feat[11 + after_area] = 1.0
    feat[14:17] = np.asarray(z_vec, dtype=np.float64)
    feat[17 + before_area] = 1.0
    feat[20] = before_pol
    feat[21] = 1.0 if before_area != after_area else 0.0
    feat[22] = 1.0 if int(q_before["q_idx"]) != int(q_after["q_idx"]) else 0.0
    return feat


def find_token_insertion_index(token_pieces: list[str], pos_mode: int) -> int:
    """Locate insertion boundary within a fixed base token sequence (zero text added)."""
    if pos_mode == 0:
        return 0
    nl_ends = [i + 1 for i, piece in enumerate(token_pieces) if "\n" in piece]
    if len(nl_ends) < 3:
        raise ValueError(f"Expected >= 3 newline boundaries in question tokens, got {len(nl_ends)}.")
    if pos_mode == 1:
        # Immediately after the area line (\n区画:<area>\n), before 質問:.
        return nl_ends[1]
    if pos_mode == 2:
        # Immediately after the question line (質問:...\n), before choices 0:/1: and 答え:.
        return nl_ends[2]
    raise ValueError(f"Unsupported pos_mode: {pos_mode}")


def split_token_ids_for_position(
    base_token_ids: list[int], token_pieces: list[str], pos_mode: int
) -> tuple[list[int], list[int]]:
    """Split base_token_ids into (pre_ids, post_ids) without adding/removing any tokens."""
    if len(base_token_ids) != len(token_pieces):
        raise ValueError("base_token_ids and token_pieces must have equal length.")
    idx = find_token_insertion_index(token_pieces, pos_mode)
    return list(base_token_ids[:idx]), list(base_token_ids[idx:])


def _extract_version_tag(value: str | None) -> str | None:
    if not value:
        return None
    for marker in ("_v1", "_v2", "_v3", "_v4", "_v5"):
        if value.endswith(marker):
            return marker[1:]
    return None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def classify_delta(delta_yes: float, threshold: float = DELTA_THRESHOLD) -> str:
    """Discretize delta_yes into up (>= +0.10), down (<= -0.10), or flat (otherwise)."""
    if delta_yes >= threshold:
        return "up"
    if delta_yes <= -threshold:
        return "down"
    return "flat"


@dataclass(frozen=True)
class Intervention:
    intervention_id: str
    environment_id: str
    kind: str  # one of INTERVENTION_TYPES
    component: int  # 0..3
    position: int  # 0..2
    question_inverted: bool
    donor_sign: int  # -1, 0, +1 (0 for non-swap or neutral donor)
    magnitude: float  # nominal stimulus strength


def _build_hypotheses() -> list[dict[str, Any]]:
    """96 mechanistic hypotheses shared identically across all three conditions."""
    hyps: list[dict[str, Any]] = []
    idx = 0
    for active_comp in range(4):
        for active_pos in range(3):
            for swap_sign in (-1, 1):
                for question_mode in ("direct", "inverted"):
                    for gain_level in (0.24, 0.06):
                        hyps.append(
                            {
                                "hypothesis_id": f"H{idx:03d}",
                                "active_comp": active_comp,
                                "active_pos": active_pos,
                                "swap_sign": swap_sign,
                                "question_mode": question_mode,
                                "gain_level": gain_level,
                            }
                        )
                        idx += 1
    return hyps


HYPOTHESES = _build_hypotheses()
SIGMA_OBS = 0.025


def _expected_delta(hyp: dict[str, Any], iv: Intervention) -> float:
    """Predicted mean observed_delta_yes for hypothesis `hyp` under single intervention `iv`."""
    sign = 1.0 if hyp["question_mode"] == "direct" else -1.0
    if iv.question_inverted:
        sign *= -1.0
    g = hyp["gain_level"]

    if iv.kind == "suppress_component":
        if iv.component == hyp["active_comp"] and iv.position == hyp["active_pos"]:
            return sign * (-g * iv.magnitude)
        return 0.0
    if iv.kind == "swap_signal":
        if iv.position == hyp["active_pos"]:
            return sign * float(hyp["swap_sign"] * iv.donor_sign) * g * iv.magnitude
        return 0.0
    if iv.kind == "change_position":
        if iv.position == hyp["active_pos"]:
            return sign * g * iv.magnitude * 0.9
        return 0.0
    if iv.kind == "change_question":
        # Flipping question polarity shifts p_yes strongly when active component & position are engaged.
        if iv.component == hyp["active_comp"] and iv.position == hyp["active_pos"]:
            return sign * g * iv.magnitude * (1.0 if iv.donor_sign >= 0 else -1.0)
        return 0.0
    raise ValueError(f"Unknown intervention kind: {iv.kind}")


class SyntheticCausalEnvironment:
    """One synthetic environment with private truth and strictly separated explore/eval pools."""

    def __init__(self, env_id: str, seed: int) -> None:
        self.env_id = env_id
        rng = random.Random(seed)
        self._truth_hyp = rng.choice(HYPOTHESES)
        self._rng_obs = random.Random(seed + 7919)

        # Build canonical candidate intervention grid covering all 4 types systematically.
        candidates: list[Intervention] = []
        cid = 0
        for comp in range(4):
            for pos in range(3):
                candidates.append(
                    Intervention(f"{env_id}_IV{cid:03d}", env_id, "suppress_component", comp, pos, False, 0, 1.0)
                )
                cid += 1
        for pos in range(3):
            for dsign in (-1, 1):
                for inv in (False, True):
                    candidates.append(
                        Intervention(f"{env_id}_IV{cid:03d}", env_id, "swap_signal", 0, pos, inv, dsign, 1.0)
                    )
                    cid += 1
        for pos in range(3):
            for inv in (False, True):
                for mag in (0.9, 1.15):
                    candidates.append(
                        Intervention(f"{env_id}_IV{cid:03d}", env_id, "change_position", 0, pos, inv, 0, mag)
                    )
                    cid += 1
        for comp in range(4):
            for pos in range(3):
                for dsign in (-1, 1):
                    candidates.append(
                        Intervention(
                            f"{env_id}_IV{cid:03d}",
                            env_id,
                            "change_question",
                            comp,
                            pos,
                            False,
                            dsign,
                            1.0,
                        )
                    )
                    cid += 1
        # Total = 12 + 12 + 12 + 24 = 60, plus 16 neutral/distractor repetitions -> 76 total.
        for _ in range(16):
            comp = rng.randrange(4)
            pos = rng.randrange(3)
            kind = rng.choice(INTERVENTION_TYPES)
            dsign = rng.choice((-1, 1)) if kind in ("swap_signal", "change_question") else 0
            candidates.append(
                Intervention(
                    f"{env_id}_IV{cid:03d}",
                    env_id,
                    kind,
                    comp,
                    pos,
                    rng.choice((False, True)),
                    dsign,
                    rng.choice((0.4, 1.0)),
                )
            )
            cid += 1

        rng.shuffle(candidates)
        assert len(candidates) >= N_INITIAL + N_EXPLORE_POOL + N_EVAL_PER_ENV
        self._eval_pool = candidates[:N_EVAL_PER_ENV]
        self._initial_pool = candidates[N_EVAL_PER_ENV : N_EVAL_PER_ENV + N_INITIAL]
        self._explore_pool = candidates[N_EVAL_PER_ENV + N_INITIAL : N_EVAL_PER_ENV + N_INITIAL + N_EXPLORE_POOL]

        self._eval_ids = {iv.intervention_id for iv in self._eval_pool}
        self._all_by_id = {iv.intervention_id: iv for iv in candidates}
        # Pre-sample deterministic ground-truth observations per intervention ID so all conditions see the same world.
        self._obs_cache: dict[str, float] = {}
        for iv in self._initial_pool + self._explore_pool + self._eval_pool:
            mean = _expected_delta(self._truth_hyp, iv)
            val = max(-1.0, min(1.0, mean + self._rng_obs.gauss(0.0, SIGMA_OBS)))
            self._obs_cache[iv.intervention_id] = round(float(val), 6)

    def public_initial_observations(self) -> list[tuple[Intervention, float]]:
        return [(iv, self._obs_cache[iv.intervention_id]) for iv in self._initial_pool]

    def public_explore_pool(self) -> list[Intervention]:
        return list(self._explore_pool)

    def public_eval_queries(self) -> list[Intervention]:
        """Return intervention definitions only (NO ground-truth delta_yes)."""
        return list(self._eval_pool)

    def observe_explore(self, intervention_id: str) -> float:
        if intervention_id in self._eval_ids:
            raise PermissionError(f"Access denied: {intervention_id} belongs to held-out evaluation set.")
        if intervention_id not in self._obs_cache:
            raise KeyError(f"Unknown intervention_id: {intervention_id}")
        return self._obs_cache[intervention_id]

    def export_ground_truth_for_scorer(self, spec_version: str = "g4_synthetic_v1") -> dict[str, dict[str, Any]]:
        return {
            iv.intervention_id: {
                "environment_id": self.env_id,
                "intervention_id": iv.intervention_id,
                "intervention_spec_version": spec_version,
                "one_intervention": _intervention_dict(iv),
                "observed_delta_yes": self._obs_cache[iv.intervention_id],
                "true_class": classify_delta(self._obs_cache[iv.intervention_id]),
            }
            for iv in self._eval_pool
        }


class RecordedInterventionEnvironment:
    """Adapter for Wave 3 real LLM intervention measurements stored as JSONL."""

    def __init__(self, env_id: str, initial: list[tuple[Intervention, float]], explore: dict[str, tuple[Intervention, float]], eval_items: dict[str, tuple[Intervention, float]]) -> None:
        self.env_id = env_id
        self._initial = list(initial)
        self._explore = dict(explore)
        self._eval = dict(eval_items)
        initial_ids = {iv.intervention_id for iv, _ in self._initial}
        explore_ids = set(self._explore)
        eval_ids = set(self._eval)
        if initial_ids & eval_ids:
            raise ValueError(f"Initial/eval overlap in {env_id}: {sorted(initial_ids & eval_ids)[:5]}")
        if initial_ids & explore_ids:
            raise ValueError(f"Initial/explore overlap in {env_id}: {sorted(initial_ids & explore_ids)[:5]}")
        overlap = explore_ids & eval_ids
        if overlap:
            raise ValueError(f"Explore/eval overlap in {env_id}: {sorted(overlap)[:5]}")
        if len(self._eval) != N_EVAL_PER_ENV:
            raise ValueError(f"Expected {N_EVAL_PER_ENV} eval items in {env_id}, got {len(self._eval)}")

    def public_initial_observations(self) -> list[tuple[Intervention, float]]:
        return list(self._initial)

    def public_explore_pool(self) -> list[Intervention]:
        return [iv for iv, _ in self._explore.values()]

    def public_eval_queries(self) -> list[Intervention]:
        return [iv for iv, _ in self._eval.values()]

    def observe_explore(self, intervention_id: str) -> float:
        if intervention_id in self._eval:
            raise PermissionError(f"Access denied: {intervention_id} belongs to held-out evaluation set.")
        return self._explore[intervention_id][1]

    def export_ground_truth_for_scorer(self, spec_version: str = "g4_recorded_v1") -> dict[str, dict[str, Any]]:
        return {
            iid: {
                "environment_id": self.env_id,
                "intervention_id": iid,
                "intervention_spec_version": spec_version,
                "one_intervention": _intervention_dict(iv),
                "observed_delta_yes": delta,
                "true_class": classify_delta(delta),
            }
            for iid, (iv, delta) in self._eval.items()
        }


class ExplorationProxy:
    """Enforces single-intervention budget and blocks held-out evaluation access."""

    def __init__(self, env: SyntheticCausalEnvironment | RecordedInterventionEnvironment, budget: int = MAX_BUDGET) -> None:
        self._env = env
        self._budget = budget
        self._used = 0
        self._observed_ids: set[str] = set()
        self._eval_ids = {iv.intervention_id for iv in env.public_eval_queries()}

    @property
    def environment_id(self) -> str:
        return self._env.env_id

    @property
    def budget_used(self) -> int:
        return self._used

    @property
    def budget_limit(self) -> int:
        return self._budget

    def remaining_pool(self) -> list[Intervention]:
        return [iv for iv in self._env.public_explore_pool() if iv.intervention_id not in self._observed_ids]

    def query(self, intervention_id: str) -> float:
        if not isinstance(intervention_id, str):
            raise ValueError("Only one intervention_id string is allowed per call (no batching).")
        if intervention_id in self._eval_ids:
            raise PermissionError(f"Held-out evaluation item requested during exploration: {intervention_id}")
        if self._used >= self._budget:
            raise PermissionError(f"Exploration budget exceeded ({self._budget}) in {self._env.env_id}.")
        if intervention_id in self._observed_ids:
            raise ValueError(f"Duplicate intervention query: {intervention_id}")
        val = self._env.observe_explore(intervention_id)
        self._used += 1
        self._observed_ids.add(intervention_id)
        return val


class SharedBayesianPredictor:
    """Shared posterior estimator used identically across ai_c, fixed, and random conditions."""

    def __init__(self, hypotheses: list[dict[str, Any]] = HYPOTHESES, sigma: float = SIGMA_OBS) -> None:
        self.hypotheses = hypotheses
        self.sigma = sigma
        self.log_probs = np.full(len(hypotheses), -math.log(len(hypotheses)), dtype=np.float64)
        self.compute_ops = 0

    def update(self, iv: Intervention, observed_delta: float) -> tuple[list[str], list[str]]:
        prev_active = self.top_hypotheses(k=5)
        means = np.array([_expected_delta(h, iv) for h in self.hypotheses], dtype=np.float64)
        ll = -0.5 * ((observed_delta - means) / self.sigma) ** 2
        self.log_probs += ll
        self.log_probs -= np.max(self.log_probs)
        self.log_probs -= math.log(float(np.sum(np.exp(self.log_probs))))
        self.compute_ops += len(self.hypotheses)
        probs = np.exp(self.log_probs)
        rejected = [
            h["hypothesis_id"]
            for h, p in zip(self.hypotheses, probs)
            if p < 1e-4 and h["hypothesis_id"] in prev_active
        ]
        return self.top_hypotheses(k=5), rejected

    def probs(self) -> np.ndarray:
        return np.exp(self.log_probs)

    def entropy(self) -> float:
        p = self.probs()
        mask = p > 1e-15
        return float(-np.sum(p[mask] * np.log(p[mask])))

    def top_hypotheses(self, k: int = 3) -> list[str]:
        p = self.probs()
        order = np.argsort(-p)[:k]
        return [self.hypotheses[int(i)]["hypothesis_id"] for i in order]

    def predict_class_probs(self, iv: Intervention) -> dict[str, float]:
        """Exact posterior predictive probability over {up, flat, down} via normal CDF."""
        p_h = self.probs()
        means = np.array([_expected_delta(h, iv) for h in self.hypotheses], dtype=np.float64)
        inv_s = 1.0 / (self.sigma * math.sqrt(2.0))
        p_up_h = np.array([0.5 * math.erfc((DELTA_THRESHOLD - m) * inv_s) for m in means])
        p_down_h = np.array([0.5 * math.erfc((m + DELTA_THRESHOLD) * inv_s) for m in means])
        p_flat_h = np.clip(1.0 - p_up_h - p_down_h, 0.0, 1.0)
        p_up = float(np.dot(p_h, p_up_h))
        p_down = float(np.dot(p_h, p_down_h))
        p_flat = max(0.0, 1.0 - p_up - p_down)
        total = p_up + p_flat + p_down
        self.compute_ops += len(self.hypotheses)
        return {
            "up": round(p_up / total, 6),
            "flat": round(p_flat / total, 6),
            "down": round(p_down / total, 6),
        }

    def select_max_information_gain(self, pool: list[Intervention]) -> tuple[Intervention, float]:
        """Select the single unobserved intervention maximizing expected posterior entropy reduction."""
        p_h = self.probs()
        h_cur = self.entropy()
        best_iv = pool[0]
        best_ig = -1.0
        inv_s = 1.0 / (self.sigma * math.sqrt(2.0))

        # Approximate mutual information using the 3 observable outcome bins (up, flat, down).
        for iv in pool:
            means = np.array([_expected_delta(h, iv) for h in self.hypotheses], dtype=np.float64)
            p_up_h = np.array([0.5 * math.erfc((DELTA_THRESHOLD - m) * inv_s) for m in means])
            p_down_h = np.array([0.5 * math.erfc((m + DELTA_THRESHOLD) * inv_s) for m in means])
            p_flat_h = np.clip(1.0 - p_up_h - p_down_h, 0.0, 1.0)
            ig = 0.0
            for like in (p_up_h, p_flat_h, p_down_h):
                p_y = float(np.dot(p_h, like))
                if p_y > 1e-12:
                    post = (p_h * like) / p_y
                    mask = post > 1e-15
                    h_post = float(-np.sum(post[mask] * np.log(post[mask])))
                    ig += p_y * (h_cur - h_post)
            self.compute_ops += len(self.hypotheses) * 3
            if ig > best_ig:
                best_ig = ig
                best_iv = iv
        return best_iv, best_ig


def _pick_invariant_control(predictor: SharedBayesianPredictor, pool: list[Intervention], chosen_id: str) -> str:
    for iv in pool:
        if iv.intervention_id == chosen_id:
            continue
        probs = predictor.predict_class_probs(iv)
        if probs["flat"] >= 0.85:
            return iv.intervention_id
    return "none_identified_high_uncertainty"


def _intervention_dict(iv: Intervention) -> dict[str, Any]:
    return {
        "intervention_id": iv.intervention_id,
        "kind": iv.kind,
        "component": iv.component,
        "position": iv.position,
        "question_inverted": iv.question_inverted,
        "donor_sign": iv.donor_sign,
        "magnitude": iv.magnitude,
    }


def run_exploration_condition(
    env: SyntheticCausalEnvironment | RecordedInterventionEnvironment,
    condition: str,
    seed: int,
    budget: int = MAX_BUDGET,
    trace_location: str = "results/G4/harness_research_agent.jsonl",
) -> tuple[list[dict[str, Any]], SharedBayesianPredictor, dict[str, Any]]:
    """Run one selector condition on one environment and return logs + frozen predictor."""
    proxy = ExplorationProxy(env, budget=budget)
    predictor = SharedBayesianPredictor()
    for iv, delta in env.public_initial_observations():
        predictor.update(iv, delta)

    rng = random.Random(seed)
    logs: list[dict[str, Any]] = []
    for step in range(1, budget + 1):
        pool = proxy.remaining_pool()
        if not pool:
            break
        if condition == "ai_c":
            chosen, _ = predictor.select_max_information_gain(pool)
        elif condition == "fixed":
            chosen = sorted(pool, key=lambda x: x.intervention_id)[0]
        elif condition == "random":
            chosen = rng.choice(pool)
        else:
            raise ValueError(f"Unknown condition: {condition}")

        hyps_before = predictor.top_hypotheses(k=3)
        inv_ctrl = _pick_invariant_control(predictor, pool, chosen.intervention_id)
        pred_probs = predictor.predict_class_probs(chosen)
        pred_dir = max(CLASSES, key=lambda c: pred_probs[c])
        ts_before = _utc_now_iso()

        observed_delta = proxy.query(chosen.intervention_id)
        ts_after = _utc_now_iso()
        _, rejected = predictor.update(chosen, observed_delta)

        next_pool = proxy.remaining_pool()
        if next_pool and step < budget:
            if condition == "ai_c":
                next_iv, _ = predictor.select_max_information_gain(next_pool)
                next_test = next_iv.intervention_id
            elif condition == "fixed":
                next_test = sorted(next_pool, key=lambda x: x.intervention_id)[0].intervention_id
            else:
                next_test = "random_next"
        else:
            next_test = "budget_exhausted_freeze_predictions"

        row = {
            "record_type": "exploration_step",
            "environment_id": env.env_id,
            "condition": condition,
            "budget_used": proxy.budget_used,
            "timestamp_before": ts_before,
            "hypotheses": hyps_before,
            "one_intervention": _intervention_dict(chosen),
            "invariant_control": inv_ctrl,
            "predicted_direction": pred_dir,
            "probabilities_up_flat_down": [pred_probs["up"], pred_probs["flat"], pred_probs["down"]],
            "predictions_frozen_at": None,
            "observed_at": ts_after,
            "observed_delta_yes": observed_delta,
            "rejected_hypotheses": rejected,
            "next_test": next_test,
            "trace_location": trace_location,
        }
        assert tuple(row.keys()) == RESEARCH_AGENT_KEYS
        logs.append(row)

    stats = {
        "environment_id": env.env_id,
        "condition": condition,
        "observations_used": proxy.budget_used,
        "initial_observations": len(env.public_initial_observations()),
        "compute_ops": predictor.compute_ops,
        "final_entropy": round(predictor.entropy(), 6),
    }
    return logs, predictor, stats


def freeze_predictions(
    predictions: list[dict[str, Any]],
    pred_path: Path,
    lock_path: Path,
    extra_manifest: dict[str, Any] | None = None,
    spec_version: str | None = None,
) -> dict[str, Any]:
    """Write predictions to JSONL and lock them with a SHA-256 digest prior to scoring."""
    if pred_path.exists() or lock_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing prediction or lock file: {pred_path} / {lock_path}"
        )
    seen_keys: set[tuple[str, str, str]] = set()
    for row in predictions:
        key = (
            str(row["condition"]),
            str(row["environment_id"]),
            str(row["one_intervention"]["intervention_id"]),
        )
        if key in seen_keys:
            raise ValueError(f"Duplicate prediction key in freeze_predictions: {key}")
        seen_keys.add(key)
    frozen_at = _utc_now_iso()
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    eval_iv_sha = compute_interventions_sha256(
        [(r["environment_id"], r["one_intervention"]) for r in predictions]
    )
    lines = []
    for row in predictions:
        locked_row = dict(row)
        locked_row["predictions_frozen_at"] = frozen_at
        lines.append(json.dumps(locked_row, ensure_ascii=False, separators=(",", ":")))
    payload = "\n".join(lines) + "\n"
    pred_path.write_text(payload, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    manifest: dict[str, Any] = {}
    if extra_manifest:
        manifest.update(extra_manifest)
    resolved_spec = spec_version if spec_version is not None else manifest.get("intervention_spec_version")
    manifest.update(
        {
            "locked_predictions_file": str(pred_path.as_posix()),
            "sha256": digest,
            "eval_interventions_sha256": eval_iv_sha,
            "record_count": len(predictions),
            "predictions_frozen_at": frozen_at,
            "conditions": sorted({r["condition"] for r in predictions}),
            "environments": sorted({r["environment_id"] for r in predictions}),
        }
    )
    if resolved_spec is not None:
        manifest["intervention_spec_version"] = resolved_spec
    lock_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def load_and_verify_locked_predictions(
    pred_path: Path,
    lock_path: Path,
    ground_truth_by_env: dict[str, dict[str, dict[str, Any]]],
    *,
    expected_spec_version: str | None = None,
) -> dict[str, Any]:
    """Verify prediction lock integrity, spec version, uniqueness, and intervention identity."""
    if not lock_path.is_file() or not pred_path.is_file():
        raise FileNotFoundError("Prediction lock manifest and frozen predictions must exist before scoring.")
    manifest = json.loads(lock_path.read_text(encoding="utf-8"))
    raw = pred_path.read_text(encoding="utf-8")
    actual_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    if actual_sha != manifest["sha256"]:
        raise ValueError(f"Prediction lock tampered: expected {manifest['sha256']}, got {actual_sha}")

    scored_at = _utc_now_iso()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != manifest["record_count"]:
        raise ValueError("Record count mismatch against prediction lock manifest.")

    frozen_at = manifest["predictions_frozen_at"]
    if scored_at < frozen_at:
        raise ValueError("Invalid timestamp order: scoring precedes prediction freeze.")

    # Verify version tags across manifest and ground truth BEFORE scoring.
    gt_items_flat = [
        (eid, iid, gt)
        for eid, by_iid in ground_truth_by_env.items()
        for iid, gt in by_iid.items()
    ]
    if not gt_items_flat:
        raise ValueError("Ground truth dictionary is empty.")
    gt_specs = {gt.get("intervention_spec_version") for _, _, gt in gt_items_flat}
    if len(gt_specs) > 1:
        raise ValueError(f"Mixed intervention_spec_version values in ground truth: {sorted(map(str, gt_specs))}")
    gt_spec = next(iter(gt_specs))
    gt_rtypes = {gt.get("record_type") for _, _, gt in gt_items_flat if gt.get("record_type") is not None}
    if len(gt_rtypes) > 1:
        raise ValueError(f"Mixed record_type values in ground truth: {sorted(map(str, gt_rtypes))}")
    gt_rtype = next(iter(gt_rtypes)) if gt_rtypes else None

    if gt_spec is not None and gt_rtype is not None:
        sv_tag = _extract_version_tag(str(gt_spec))
        rt_tag = _extract_version_tag(str(gt_rtype))
        if sv_tag and rt_tag and sv_tag != rt_tag:
            raise ValueError(
                f"Ground truth version tag conflict: intervention_spec_version={gt_spec!r} vs record_type={gt_rtype!r}"
            )

    manifest_spec = manifest.get("intervention_spec_version")
    if expected_spec_version is not None:
        if manifest_spec is not None and manifest_spec != expected_spec_version:
            raise ValueError(
                f"Lock manifest spec mismatch: expected {expected_spec_version!r}, got {manifest_spec!r}"
            )
        if gt_spec != expected_spec_version:
            raise ValueError(
                f"Ground truth spec mismatch: expected {expected_spec_version!r}, got {gt_spec!r}"
            )
    if manifest_spec is not None:
        if gt_spec != manifest_spec:
            raise ValueError(
                f"Spec version mismatch between lock ({manifest_spec!r}) and ground truth ({gt_spec!r})."
            )
    else:
        legacy_allowed = {None, "g4_v1", "g4_v2", "g4_synthetic_v1", "g4_recorded_v1"}
        if gt_spec not in legacy_allowed:
            raise ValueError(
                f"Legacy lock without intervention_spec_version cannot be scored against spec {gt_spec!r}."
            )

    # Verify identical scoring key sets across all conditions AND exact one_intervention identity.
    by_cond_env: dict[str, dict[str, list[tuple[str, str, list[float]]]]] = {}
    preds_by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    keys_per_cond: dict[str, set[tuple[str, str]]] = {}
    seen_cond_keys: set[tuple[str, str, str]] = set()
    for row in rows:
        if row["predictions_frozen_at"] != frozen_at:
            raise ValueError("Inconsistent predictions_frozen_at inside frozen predictions.")
        cond = row["condition"]
        eid = row["environment_id"]
        pred_iv = row["one_intervention"]
        iid = pred_iv["intervention_id"]
        dup_key = (str(cond), str(eid), str(iid))
        if dup_key in seen_cond_keys:
            raise ValueError(f"Duplicate locked prediction key in score_locked_predictions: {dup_key}")
        seen_cond_keys.add(dup_key)
        if eid not in ground_truth_by_env or iid not in ground_truth_by_env[eid]:
            raise ValueError(f"Missing ground truth entry for ({eid}, {iid}).")
        gt = ground_truth_by_env[eid][iid]
        if "one_intervention" not in gt:
            raise ValueError(
                f"Ground truth entry ({eid}, {iid}) lacks 'one_intervention' required for pre-scoring verification."
            )
        if gt["one_intervention"] != pred_iv:
            raise ValueError(
                f"Intervention mismatch for ({eid}, {iid}): prediction={pred_iv!r} vs ground_truth={gt['one_intervention']!r}"
            )
        true_cls = gt["true_class"]
        pred_cls = row["predicted_direction"]
        probs = row["probabilities_up_flat_down"]
        by_cond_env.setdefault(cond, {}).setdefault(eid, []).append((true_cls, pred_cls, probs))
        preds_by_key.setdefault((eid, iid), {})[cond] = row
        keys_per_cond.setdefault(cond, set()).add((eid, iid))

    conditions = sorted(by_cond_env)
    ref_keys = keys_per_cond[conditions[0]]
    for c in conditions[1:]:
        if keys_per_cond[c] != ref_keys:
            raise ValueError(f"Condition {c} evaluated on a different scoring set than {conditions[0]}.")
    gt_keys = {(eid, iid) for eid, iid, _ in gt_items_flat}
    if gt_keys != ref_keys:
        raise ValueError(
            f"Ground truth key set ({len(gt_keys)}) differs from locked prediction key set ({len(ref_keys)})."
        )
    if "eval_interventions_sha256" in manifest:
        gt_iv_sha = compute_interventions_sha256(
            [(eid, gt["one_intervention"]) for eid, _, gt in gt_items_flat]
        )
        if gt_iv_sha != manifest["eval_interventions_sha256"]:
            raise ValueError(
                f"eval_interventions_sha256 mismatch: lock={manifest['eval_interventions_sha256']} vs gt={gt_iv_sha}"
            )
    return {
        "manifest": manifest,
        "rows": rows,
        "by_cond_env": by_cond_env,
        "preds_by_key": preds_by_key,
        "conditions": conditions,
        "ref_keys": ref_keys,
        "actual_sha": actual_sha,
        "gt_spec": gt_spec,
        "scored_at": scored_at,
        "frozen_at": frozen_at,
    }


def score_locked_predictions(
    pred_path: Path,
    lock_path: Path,
    ground_truth_by_env: dict[str, dict[str, dict[str, Any]]],
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = SEED,
    expected_spec_version: str | None = None,
) -> dict[str, Any]:
    """Verify prediction lock integrity and intervention identity, then score against held-out ground truth."""
    verified = load_and_verify_locked_predictions(
        pred_path,
        lock_path,
        ground_truth_by_env,
        expected_spec_version=expected_spec_version,
    )
    by_cond_env = verified["by_cond_env"]
    conditions = verified["conditions"]
    ref_keys = verified["ref_keys"]
    actual_sha = verified["actual_sha"]
    scored_at = verified["scored_at"]
    frozen_at = verified["frozen_at"]

    metrics: dict[str, Any] = {}
    env_ids = sorted(ground_truth_by_env)
    env_acc_matrix: dict[str, np.ndarray] = {}

    # Always-flat baseline
    all_true_flat = [
        gt["true_class"] for eid in env_ids for gt in ground_truth_by_env[eid].values()
    ]
    flat_baseline_acc = round(sum(1 for t in all_true_flat if t == "flat") / len(all_true_flat), 12)
    class_counts = {c: sum(1 for t in all_true_flat if t == c) for c in CLASSES}

    for cond in conditions:
        correct_total = 0
        total_items = 0
        brier_sum = 0.0
        tp = {c: 0 for c in CLASSES}
        fn_plus_tp = {c: 0 for c in CLASSES}
        env_accs = []
        for eid in env_ids:
            items = by_cond_env[cond][eid]
            env_correct = 0
            for true_cls, pred_cls, probs in items:
                total_items += 1
                fn_plus_tp[true_cls] += 1
                if pred_cls == true_cls:
                    correct_total += 1
                    env_correct += 1
                    tp[true_cls] += 1
                target = [1.0 if true_cls == c else 0.0 for c in CLASSES]
                brier_sum += sum((float(p) - y) ** 2 for p, y in zip(probs, target))
            env_accs.append(env_correct / len(items))
        env_acc_matrix[cond] = np.asarray(env_accs, dtype=np.float64)
        recalls = [tp[c] / fn_plus_tp[c] for c in CLASSES if fn_plus_tp[c] > 0]
        metrics[cond] = {
            "n_items": total_items,
            "accuracy": round(correct_total / total_items, 12),
            "balanced_accuracy": round(sum(recalls) / len(recalls), 12),
            "brier_score_sum_sq": round(brier_sum / total_items, 12),
        }

    # Paired bootstrap over the 32 independent environments.
    diffs: dict[str, Any] = {}
    if "ai_c" in env_acc_matrix:
        rng = np.random.default_rng(seed)
        n_e = len(env_ids)
        idx = rng.integers(0, n_e, size=(draws, n_e))
        for ctrl in ("fixed", "random"):
            if ctrl not in env_acc_matrix:
                continue
            d = env_acc_matrix["ai_c"] - env_acc_matrix[ctrl]
            boot = d[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5], method="linear")
            mean_d = round(float(d.mean()), 12)
            lo_r = round(float(lo), 12)
            hi_r = round(float(hi), 12)
            diffs[f"ai_c_minus_{ctrl}"] = {
                "mean": mean_d,
                "lower95": lo_r,
                "upper95": hi_r,
                "meets_10pt_and_ci_gt_0": bool(mean_d >= 0.10 and lo_r > 0.0),
            }

    return {
        "n_environments": len(env_ids),
        "n_scoring_items_per_condition": len(ref_keys),
        "class_distribution": class_counts,
        "flat_baseline_accuracy": flat_baseline_acc,
        "lock_sha256": actual_sha,
        "predictions_frozen_at": frozen_at,
        "scored_at": scored_at,
        "metrics_by_condition": metrics,
        "paired_differences": diffs,
        "bootstrap": {"draws": draws, "seed": seed, "unit": "environment", "method": "percentile_linear"},
    }


def run_synthetic_harness(out_dir: Path, seed: int = SEED, n_envs: int = N_ENVS, budget: int = MAX_BUDGET) -> dict[str, Any]:
    """Execute full Wave 1 CPU harness verification on 32 synthetic environments."""
    out_dir.mkdir(parents=True, exist_ok=True)
    envs = [SyntheticCausalEnvironment(f"ENV{i:02d}", seed + i * 37) for i in range(n_envs)]
    trace_path = out_dir / "harness_research_agent.jsonl"
    pred_path = out_dir / "harness_predictions_locked.jsonl"
    lock_path = out_dir / "harness_prediction_lock.json"

    all_logs: list[dict[str, Any]] = []
    all_predictions: list[dict[str, Any]] = []
    selector_stats: list[dict[str, Any]] = []

    for env in envs:
        eval_queries = env.public_eval_queries()
        for cond_idx, cond in enumerate(("ai_c", "fixed", "random")):
            logs, predictor, stats = run_exploration_condition(
                env=env,
                condition=cond,
                seed=seed + cond_idx * 1009 + int(env.env_id[3:]) * 13,
                budget=budget,
                trace_location=str(trace_path.as_posix()),
            )
            all_logs.extend(logs)
            selector_stats.append(stats)
            for iv in eval_queries:
                probs = predictor.predict_class_probs(iv)
                pred_dir = max(CLASSES, key=lambda c: probs[c])
                row = {
                    "record_type": "locked_prediction",
                    "environment_id": env.env_id,
                    "condition": cond,
                    "budget_used": stats["observations_used"],
                    "timestamp_before": None,
                    "hypotheses": predictor.top_hypotheses(k=3),
                    "one_intervention": _intervention_dict(iv),
                    "invariant_control": None,
                    "predicted_direction": pred_dir,
                    "probabilities_up_flat_down": [probs["up"], probs["flat"], probs["down"]],
                    "predictions_frozen_at": None,
                    "observed_at": None,
                    "observed_delta_yes": None,
                    "rejected_hypotheses": [],
                    "next_test": None,
                    "trace_location": str(pred_path.as_posix()),
                }
                assert tuple(row.keys()) == RESEARCH_AGENT_KEYS
                all_predictions.append(row)

    trace_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in all_logs) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = freeze_predictions(all_predictions, pred_path, lock_path, spec_version="g4_synthetic_v1")

    # Only AFTER lock creation, export ground truth to scorer.
    gt_by_env = {env.env_id: env.export_ground_truth_for_scorer(spec_version="g4_synthetic_v1") for env in envs}
    score_report = score_locked_predictions(
        pred_path,
        lock_path,
        gt_by_env,
        draws=BOOTSTRAP_DRAWS,
        seed=seed,
        expected_spec_version="g4_synthetic_v1",
    )

    compute_summary: dict[str, Any] = {}
    for cond in ("ai_c", "fixed", "random"):
        sub = [s for s in selector_stats if s["condition"] == cond]
        compute_summary[cond] = {
            "total_observations": sum(s["observations_used"] for s in sub),
            "total_compute_ops": sum(s["compute_ops"] for s in sub),
            "mean_final_entropy": round(float(np.mean([s["final_entropy"] for s in sub])), 6),
        }

    summary = {
        "data_origin": "SYNTHETIC_HARNESS_VALIDATION_NOT_G4_FINAL",
        "budget_per_env_per_condition": budget,
        "initial_observations_per_env": N_INITIAL,
        "total_exploration_records": len(all_logs),
        "total_locked_predictions": len(all_predictions),
        "lock_manifest": manifest,
        "compute_summary": compute_summary,
        "scoring": score_report,
    }
    (out_dir / "harness_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run G4 isolated exploration/prediction/scoring CPU harness verification.")
    parser.add_argument("--out", type=Path, default=Path("results/G4"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    summary = run_synthetic_harness(args.out, seed=args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

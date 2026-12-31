"""CPU unit tests for experiments/vision/colab_v5.py and models_colab.json."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedConfig
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForConditionalGeneration
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from experiments.vision import colab_v5 as cv5


def _make_tiny_qwen35():
    cfg = Qwen3_5Config(
        text_config=dict(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
            pad_token_id=0, eos_token_id=2,
        ),
        vision_config=dict(
            depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
            num_position_embeddings=16, deepstack_visual_indexes=[],
        ),
        image_token_id=3, video_token_id=4, vision_start_token_id=1, vision_end_token_id=2,
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(11)
        model = Qwen3_5ForConditionalGeneration(cfg).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        ids = torch.tensor([[7, 1, 3, 3, 3, 3, 2, 16, 17, 18, 19, 8]])
        pv1 = torch.zeros(16, 1536)
        pv1[:4] = 1.5
        pv2 = torch.zeros(16, 1536)
        pv2[12:] = 1.5
        batch1 = {
            "input_ids": ids, "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": (ids == 3).long(),
            "image_grid_thw": torch.tensor([[1, 4, 4]]), "pixel_values": pv1,
        }
        batch2 = dict(batch1, pixel_values=pv2)
    grid_spec = {
        "grid_hw": [2, 2], "valid_image_tokens": 4, "padding_image_tokens": 0,
        "cuts_4x4": [0, 1, 2], "cuts_2x2": [0, 1, 2],
    }
    return model, batch1, batch2, grid_spec, [7, 8, 9, 10]


def _make_tiny_gemma4():
    cfg = Gemma4UnifiedConfig(
        text_config=dict(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            final_logit_softcapping=30.0, use_bidirectional_attention="vision",
            sliding_window=16,
            rope_parameters={
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "default", "rope_theta": 1000000.0},
            },
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ),
        vision_config=dict(
            patch_size=2, pooling_kernel_size=2, mm_embed_dim=32, mm_posemb_size=16,
            output_proj_dims=32,
        ),
        image_token_id=3, video_token_id=4, audio_token_id=5, boi_token_id=1, eoi_token_id=2, boa_token_id=1, eoa_token_index=2,
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(17)
        model = Gemma4UnifiedForConditionalGeneration(cfg).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        ids = torch.tensor([[7, 1, 3, 3, 3, 3, 2, 16, 17, 18, 19, 8]])
        pos_g = torch.tensor([[[0, 0], [1, 0], [0, 1], [1, 1], [-1, -1], [-1, -1]]])
        pv1 = torch.randn(1, 6, 48) * 0.2
        pv2 = pv1.clone()
        pv1[0, 0, ::3] = 2.5
        pv2[0, 3, ::3] = 2.5
        batch1 = {
            "input_ids": ids, "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": (ids == 3).long(),
            "pixel_values": pv1, "image_position_ids": pos_g,
        }
        batch2 = dict(batch1, pixel_values=pv2)
    grid_spec = {
        "grid_hw": [2, 2], "valid_image_tokens": 4, "padding_image_tokens": 2,
        "cuts_4x4": [0, 1, 2], "cuts_2x2": [0, 1, 2],
    }
    return model, batch1, batch2, grid_spec, [7, 8, 9, 10]


class _StubTokenizer:
    def __init__(self, mapping: dict[str, list[int]], all_special_ids: list[int] | None = None):
        self._mapping = mapping
        self.all_special_ids = all_special_ids or []
        self.unk_token_id = -1
        self.eos_token_id = 99
        self.pad_token_id = 0
        self.bos_token_id = 98

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._mapping:
            return list(self._mapping[text])
        return [ord(ch) % 50 + 10 for ch in text]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(f"<{i}>" for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._mapping.get(tok, [-1])[0]


def _make_oracle(winners: dict[str, str], redness_vals: dict[str, float] | None = None) -> dict:
    out = {}
    for feat in cv5.FEATURES:
        if feat == "redness" and redness_vals is not None:
            vals = dict(redness_vals)
        else:
            vals = {q: (0.8 if q == winners[feat] else 0.2) for q in cv5.QUADRANTS}
        mx = max(vals.values())
        ranked = sorted(vals.values(), reverse=True)
        out[feat] = {
            "values": vals,
            "argmax": max(cv5.QUADRANTS, key=lambda q: vals[q]),
            "tie": False,
            "top1_minus_top2": float(ranked[0] - ranked[1]),
        }
    return out


class TestModelsColabJson(unittest.TestCase):
    def test_models_colab_metadata_and_lf(self):
        raw = cv5.DEFAULT_MODELS_JSON.read_bytes()
        self.assertNotIn(b"\r", raw)
        cat = json.loads(raw.decode("utf-8"))
        self.assertEqual(set(cat), {"gemma4_12b", "qwen38_27b"})
        self.assertEqual(cat["qwen38_27b"]["bf16_weight_bytes"], 55563006776)
        self.assertEqual(cat["qwen38_27b"]["num_weight_shards"], 18)
        self.assertEqual(cat["qwen38_27b"]["capture_layers_1based"], [16, 32, 48, 64])
        self.assertEqual(cat["qwen38_27b"]["answer_token_ids"], [32, 33, 34, 35])
        self.assertEqual(cat["qwen38_27b"]["post_image_tail_token_ids"], [28452, 100045, 172808, 1710])
        self.assertEqual(cat["gemma4_12b"]["bf16_weight_bytes"], 23919549408)
        self.assertEqual(cat["gemma4_12b"]["num_weight_shards"], 1)
        self.assertEqual(cat["gemma4_12b"]["capture_layers_1based"], [12, 24, 36, 48])
        self.assertEqual(cat["gemma4_12b"]["answer_token_ids"], [236776, 236799, 236780, 236796])
        self.assertEqual(cat["gemma4_12b"]["post_image_tail_token_ids"], [237051, 87173, 49391, 236924])
        self.assertIn("-1〜1", cv5.STRUCTURED_JA_PROMPT_V2)
        self.assertIn("0〜1", cv5.STRUCTURED_JA_PROMPT_V2)

    def test_vram_budget_rejects_underprovisioned_gpu(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError):
                cv5.verify_colab_snapshot(Path(td), "qwen38_27b", capacity_bytes=40 * 2**30)


class TestTinyBothArchitectures(unittest.TestCase):
    def _assert_arch_checks(self, factory, expected_scale: float, expect_softcap: bool):
        model, b1, b2, gspec, tail_idx = factory()
        # 1) Pre-norm hook capture != post-norm hidden_states[-1], and hooks removed cleanly.
        sigs, meta = cv5.extract_sender_signals(
            model, None, b1, [1, 2, 3, 4], gspec, tail_indices=tail_idx, n_tail=4
        )
        self.assertTrue(meta["pre_norm_hook"])
        self.assertIsNotNone(meta["last_layer_pre_vs_post_norm_max_abs_diff"])
        self.assertGreater(meta["last_layer_pre_vs_post_norm_max_abs_diff"], 0.0)
        for layer in model.model.language_model.layers:
            self.assertEqual(len(layer._forward_hooks), 0)
        self.assertEqual(tuple(sigs["vision_input_4x4"].shape), (4, 32))
        self.assertEqual(tuple(sigs["post_image_tail_4x4"].shape), (16, 32))
        self.assertEqual(tuple(sigs["decoder_4layer_2x2"].shape), (16, 32))
        self.assertEqual(meta["padding_image_tokens"], gspec["padding_image_tokens"])

        # 2) Scalar embed scale & final logit softcapping check.
        self.assertAlmostEqual(cv5.get_embed_scale(model), expected_scale, places=5)
        raw_rms = float(model.get_input_embeddings().weight.float().pow(2).mean().sqrt().item())
        self.assertAlmostEqual(cv5.get_scaled_emb_rms(model), raw_rms * expected_scale, places=5)
        ids = torch.tensor([[7, 8, 9]])
        pos = cv5.make_text_position_ids(model, 1, 3, "cpu")
        with torch.inference_mode():
            lg_model = cv5.forward_last_logits(model, input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=pos)
            inner_out = model.model(
                input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=pos,
                mm_token_type_ids=None, cache=None, use_cache=False, return_dict=True,
            )
            bare_lm_head = model.lm_head(inner_out.last_hidden_state[:, -1, :]).float()
        if expect_softcap:
            cap = float(model.config.text_config.final_logit_softcapping)
            expected_sc = torch.tanh(bare_lm_head / cap) * cap
            self.assertTrue(torch.allclose(lg_model, expected_sc, atol=1e-5))
            # Amplify logits to ensure softcap actually changes values from bare lm_head.
            self.assertTrue(torch.all(lg_model.abs() <= cap + 1e-6))
            amp_raw = bare_lm_head * 50.0
            self.assertGreater(float((amp_raw - torch.tanh(amp_raw / cap) * cap).abs().max().item()), 1.0)
        else:
            self.assertTrue(torch.allclose(lg_model, bare_lm_head, atol=1e-5))

        # 3) inject_slots identity, 1-shift negative control, cross-call A->B invariance (forward AND generate).
        inj = cv5._verify_injection_and_isolation_core(
            model, b1, b2, [1, 2, 3, 4], gspec,
            processor=None, device="cpu", n_slots=4, tail_indices=tail_idx,
            eos_ids=[2] if cv5.is_qwen35_model(model) else [1],
        )
        self.assertEqual(inj["identity_max_abs_logit_diff"], 0.0)
        self.assertGreater(inj["slot_row_1shift_negative_control_diff"], 0.0)
        self.assertGreater(inj["slot_span_1shift_negative_control_diff"], 0.0)
        self.assertEqual(inj["cross_call_b_invariance"]["after_a_forward_max_abs_logit_diff"], 0.0)
        self.assertEqual(inj["cross_call_b_invariance"]["after_a_generate_max_abs_logit_diff"], 0.0)
        self.assertEqual(inj["cross_call_b_invariance"]["forward_vs_generate_max_abs_logit_diff"], 0.0)

        # 4) Linear adapter training smoke (backbone stays frozen, adapter weights update).
        e1 = {"child_id": "c1", "oracles": _make_oracle({f: "top_left" for f in cv5.FEATURES})}
        e2 = {"child_id": "c2", "oracles": _make_oracle({f: "bottom_right" for f in cv5.FEATURES})}
        s2, _ = cv5.extract_sender_signals(model, None, b2, [1, 2, 3, 4], gspec, tail_indices=tail_idx, n_tail=4)
        bundle, tmeta = cv5.train_linear_adapter(
            model, None, [20, 21, 22, 23], 10, 4, 32,
            [e1, e2], [e1],
            {"c1": sigs["vision_input_4x4"], "c2": s2["vision_input_4x4"]},
            {"c1": sigs["vision_input_4x4"]},
            micro_batch=2, eff_batch=2, max_epochs=2, patience=2, device="cpu",
        )
        self.assertEqual(tmeta["epochs_run"], 2)
        self.assertTrue(tmeta["logits_via_model_softcapping"])
        self.assertAlmostEqual(tmeta["scalar_embed_scale"], expected_scale, places=5)
        self.assertTrue(torch.all(torch.isfinite(bundle[0].weight)))
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_qwen35_tiny(self):
        self._assert_arch_checks(_make_tiny_qwen35, expected_scale=1.0, expect_softcap=False)

    def test_gemma4_tiny(self):
        self._assert_arch_checks(_make_tiny_gemma4, expected_scale=math.sqrt(32), expect_softcap=True)


class TestPromptMatchedTailAndTokens(unittest.TestCase):
    def test_tail_extraction_excludes_think_and_channel_and_turn_end(self):
        tail_ids_q = [28452, 100045, 172808, 1710]
        tok_q = _StubTokenizer(
            {
                cv5.POST_IMAGE_TAIL_SUFFIX: tail_ids_q,
                cv5.POST_IMAGE_TAIL_PROMPT: [901, 902, *tail_ids_q],
                "<|im_end|>": [248046], "<|im_start|>": [248045],
                "<think>": [248050], "</think>": [248051],
            },
            all_special_ids=[248046, 248045, 248050, 248051, 248053, 248054, 248056],
        )
        seq_q = [248045, 100, 248053, 248056, 248056, 248054, 901, 902, *tail_ids_q, 248046, 198, 248045, 200, 198, 248050, 248051]
        forb_q = {248046, 248045, 248050, 248051, 248053, 248054, 248056}
        idx_q = cv5.resolve_post_image_tail_indices(
            seq_q, tok_q, image_token_id=248056, forbidden_ids=forb_q, vision_boundary_ids={248053, 248054}
        )
        self.assertEqual(idx_q, [8, 9, 10, 11])
        self.assertEqual([seq_q[i] for i in idx_q], tail_ids_q)

        # Reject if only thinking/template tokens exist after image
        bad_seq = [248045, 248056, 248054, 248046, 198, 248050, 248051]
        with self.assertRaises(ValueError):
            cv5.resolve_post_image_tail_indices(
                bad_seq, tok_q, image_token_id=248056, forbidden_ids=forb_q, vision_boundary_ids={248053, 248054}
            )

        # Gemma4-style sequence with <|channel>thought\n<channel|>
        tail_ids_g = [237051, 87173, 49391, 236924]
        tok_g = _StubTokenizer(
            {cv5.POST_IMAGE_TAIL_SUFFIX: tail_ids_g, cv5.POST_IMAGE_TAIL_PROMPT: [500, *tail_ids_g]},
            all_special_ids=[106, 105, 110, 111, 255999, 258882, 258880],
        )
        seq_g = [105, 255999, 258880, 258880, 258882, 500, *tail_ids_g, 106, 107, 105, 110, 111]
        forb_g = {106, 105, 110, 111, 255999, 258882, 258880}
        idx_g = cv5.resolve_post_image_tail_indices(
            seq_g, tok_g, image_token_id=258880, forbidden_ids=forb_g, vision_boundary_ids={255999, 258882}
        )
        self.assertEqual(idx_g, [6, 7, 8, 9])

    def test_sender_vs_receiver_length_and_matched_pairs(self):
        tok = _StubTokenizer({"赤みは右上です。": [1, 2, 3, 4, 5, 6, 7]})
        tok.decode = lambda ids, skip_special_tokens=True: "赤みは右上です。" if list(ids) == [1, 2, 3, 4, 5, 6, 7] else ""
        gen_rec = {
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 99],
            "generated_tokens": 8,
            "text": "赤みは右上です。",
            "stop_reason": "eos",
            "sender_forward_calls": 1,
        }
        v = cv5._message_variant(tok, gen_rec, token_limit=256, eos_token_ids=[99])
        self.assertEqual(v["sender_generated_token_ids_len"], 8)
        self.assertEqual(v["receiver_body_tokens"], 7)
        self.assertTrue(v["sender_ended_with_eos"])
        self.assertFalse(v["body_truncated_for_delivery"])

        # Matched receiver length pairs
        entries = [{"child_id": "a"}, {"child_id": "b"}]
        ja_maps = {
            "free_ja_256": {"a": {"receiver_body_tokens": 100}, "b": {"receiver_body_tokens": 100}},
            "structured_ja_256": {"a": {"receiver_body_tokens": 102}, "b": {"receiver_body_tokens": 200}},
        }
        arm_recs = {
            "free_ja_256": [{"child_id": cid, "feature": f, "score": 0.25} for cid in ("a", "b") for f in cv5.FEATURES],
            "structured_ja_256": [{"child_id": cid, "feature": f, "score": 0.75} for cid in ("a", "b") for f in cv5.FEATURES],
        }
        mp = cv5.compute_matched_receiver_length_pairs(entries, ja_maps, arm_recs)
        item = mp["structured_ja_256_vs_free_ja_256"]
        self.assertEqual(item["matched_count"], 1)
        self.assertEqual(item["unmatched_count"], 1)
        self.assertAlmostEqual(item["matched_structured_minus_free"], 0.5)


class TestSignedRednessWinnerQuantProbeAndV6(unittest.TestCase):
    def test_signed_redness_and_constant_template(self):
        oracle = _make_oracle(
            {"redness": "top_left", "brightness": "top_right", "contrast": "bottom_left", "detail": "bottom_right"},
            redness_vals={"top_left": 0.25, "top_right": -0.10, "bottom_left": -0.352703, "bottom_right": -0.50},
        )
        for minus in ("-", "－", "−", "﹣"):
            fa = cv5.audit_japanese_text_facts(f"左下の赤みは{minus}0.352703。", oracle)
            self.assertEqual(fa["numeric_claims"], 1)
            self.assertLess(fa["numeric_mean_abs_error"], 1e-6)
        # Out-of-range brightness (-0.5) must be ignored
        fa_bad = cv5.audit_japanese_text_facts("左下の明るさは-0.500。", oracle)
        self.assertEqual(fa_bad["numeric_claims"], 0)

        # Verifier bug 1a: bare integer '1' in prose must NOT be parsed as 1.0
        fa_int = cv5.audit_japanese_text_facts("### 左上\n- 明るさの目安は1つ目の領域で0.45です。", oracle)
        self.assertEqual(fa_int["numeric_claims"], 1)
        self.assertAlmostEqual(fa_int["numeric_mean_abs_error"], abs(0.45 - 0.2), places=6)

        # Verifier bug 1b: R−B / R-B hyphen must NOT stop inline/context scan before signed redness value
        for dash in ("−", "-"):
            fa_rb = cv5.audit_japanese_text_facts(f"左下の赤み（R{dash}B平均）は-0.352703。", oracle)
            self.assertEqual(fa_rb["numeric_claims"], 1)
            self.assertLess(fa_rb["numeric_mean_abs_error"], 1e-6)
            fa_rb_ctx = cv5.audit_japanese_text_facts(f"### 左下\n- 赤み（R{dash}B平均）は-0.352703。", oracle)
            self.assertEqual(fa_rb_ctx["numeric_claims"], 1)
            self.assertLess(fa_rb_ctx["numeric_mean_abs_error"], 1e-6)

        # Start-check none_text band check (reject collapsed <0.15 or biased >0.35 or CI lower >0.25)
        self.assertEqual(cv5._none_text_start_ok(0.25, 0.25, 0.20), (True, True, True))
        self.assertEqual(cv5._none_text_start_ok(0.10, 0.10, 0.05), (False, False, True))
        self.assertEqual(cv5._none_text_start_ok(0.28, 0.28, 0.26), (False, True, False))

        # Constant median template across all 4 quadrants -> tied_winner == 1.0, identifiable == 0.0, acc == 0.0
        const_txt = "\n".join(
            f"### {ja}\n- 赤み: 0.047\n- 明るさ: 0.456\n- 明暗差: 0.193\n- 細かい濃淡: 0.045"
            for _, ja in cv5.QUADRANTS_JA
        )
        wr = cv5.audit_japanese_text_winner_recovery(const_txt, oracle)
        self.assertEqual(wr["unique_winner_identifiable_rate"], 0.0)
        self.assertEqual(wr["unique_winner_accuracy"], 0.0)
        self.assertEqual(wr["tied_winner_rate"], 1.0)

        # Multi-feature single clauses must scope each numeric value to its paired feature (no cross-bleed).
        multi = (
            "左上の赤み0.9、明るさ0.1。"
            "右上の赤み0.1、明るさ0.9。"
            "左下の赤み0、明るさ0。"
            "右下の赤み-1、明るさ0。"
        )
        _, m_nums = cv5._extract_feature_claims_from_text(multi)
        self.assertEqual(m_nums["redness"], {"top_left": [0.9], "top_right": [0.1], "bottom_left": [0.0], "bottom_right": [-1.0]})
        self.assertEqual(m_nums["brightness"], {"top_left": [0.1], "top_right": [0.9], "bottom_left": [0.0], "bottom_right": [0.0]})
        wr_m = cv5.audit_japanese_text_winner_recovery(multi, oracle)
        self.assertEqual(wr_m["per_feature"]["redness"]["status"], "unique_winner")
        self.assertEqual(wr_m["per_feature"]["redness"]["pred_winner"], "top_left")
        self.assertEqual(wr_m["per_feature"]["brightness"]["status"], "unique_winner")
        self.assertEqual(wr_m["per_feature"]["brightness"]["pred_winner"], "top_right")

        # Integer boundary values (-1, 0, 1) with ASCII/fullwidth/math minus signs; ignore prompt scale '-1〜1'/'0〜1'.
        for minus in ("-", "−", "－"):
            _, b_nums = cv5._extract_feature_claims_from_text(
                f"### 左上\n- 赤み（{minus}1〜1）: {minus}1\n- 明るさ（0〜1）: 1\n- 明暗差: 0"
            )
            self.assertEqual(b_nums["redness"]["top_left"], [-1.0], repr(minus))
            self.assertEqual(b_nums["brightness"]["top_left"], [1.0], repr(minus))
            self.assertEqual(b_nums["contrast"]["top_left"], [0.0], repr(minus))
        # Preserve actual model estimate intervals like '0.8〜0.9'.
        _, intv_nums = cv5._extract_feature_claims_from_text("### 左上\n- 赤み: 0.8〜0.9")
        self.assertEqual(intv_nums["redness"]["top_left"], [0.8, 0.9])

        # Leading value before subsequent inline quadrants must NOT be dropped (Astra R2 #4).
        mixed_lead = "左上は赤み0.9、右上0.1、左下0.2、右下0.3。"
        _, ml_nums = cv5._extract_feature_claims_from_text(mixed_lead)
        self.assertEqual(
            ml_nums["redness"],
            {"top_left": [0.9], "top_right": [0.1], "bottom_left": [0.2], "bottom_right": [0.3]},
        )
        # ASCII hyphen/から ranges, spaced counters, and level markers must be ignored (Fable R2 #4).
        _, f_rng = cv5._extract_feature_claims_from_text(
            "### 左上\n- 赤み: 0-1 の目安で 0.3\n- 明暗差: 0.3 と 1 枚の壁\n- 赤み: レベル1\n- 明るさ: 0から1で0.6"
        )
        self.assertEqual(f_rng["redness"]["top_left"], [0.3])
        self.assertEqual(f_rng["contrast"]["top_left"], [0.3])
        self.assertEqual(f_rng["brightness"]["top_left"], [0.6])

    def test_canonical_gloss_roundtrip_clause_superlatives_and_polarity(self):
        # Round-trip across all 128 v5_eval controlled_768 entries of v5_colab_v2_manifest.json.
        repo_root = Path(__file__).resolve().parents[1]
        man_path = repo_root / "experiments" / "vision" / "v5_colab_v2_manifest.json"
        if man_path.is_file():
            _, entries, _ = cv5.load_colab_manifest(man_path, task_filter="controlled_768")
            ev_entries = [e for e in entries if e["split"] == "v5_eval"]
            self.assertEqual(len(ev_entries), 128)
            for e in ev_entries:
                wr = cv5.audit_japanese_text_winner_recovery(
                    cv5.build_numeric_table_text(e["oracles"]), e["oracles"]
                )
                self.assertEqual(wr["unique_winner_identifiable_rate"], 1.0, e["child_id"])
                self.assertEqual(wr["unique_winner_accuracy"], 1.0, e["child_id"])

        # Non-canonical parenthetical gloss without quadrant suppresses inner feature word,
        # without advancing f_end past numeric estimates like "赤み（0.4）".
        _, num_paren = cv5._extract_feature_claims_from_text("### 左上\n- 赤み（0.4）\n- 明暗差（輝度を参照）: 0.7")
        self.assertEqual(num_paren["redness"]["top_left"], [0.4])
        self.assertEqual(num_paren["contrast"]["top_left"], [0.7])
        self.assertEqual(num_paren["brightness"]["top_left"], [])

        # Forward and backward clause-scoped superlatives (no cross-comma bleed).
        for sent in (
            "最も赤みが強いのは左上、最も明るいのは右下です。",
            "左上が最も赤みが強く、右下が最も明るいです。",
        ):
            sup, _ = cv5._extract_feature_claims_from_text(sent)
            self.assertEqual(sup["redness"], [frozenset({"top_left"})], sent)
            self.assertEqual(sup["brightness"], [frozenset({"bottom_right"})], sent)
            self.assertEqual(sup["contrast"], [], sent)
            self.assertEqual(sup["detail"], [], sent)

        # Negative polarity and minimum extremum must emit zero comparative claims (missing_winner).
        oracle = _make_oracle({f: "top_left" for f in cv5.FEATURES})
        for neg_sent in (
            "最も赤みが弱いのは右下です。",
            "右下が一番暗い領域です。",
            "明暗差が最小なのは右上です。",
            "最も細かい濃淡が少ないのは左下です。",
        ):
            wr_n = cv5.audit_japanese_text_winner_recovery(neg_sent, oracle)
            fa_n = cv5.audit_japanese_text_facts(neg_sent, oracle)
            self.assertEqual(fa_n["comparative_claims"], 0, neg_sent)
            self.assertEqual(wr_n["missing_winner_rate"], 1.0, neg_sent)

        # Mixed positive + negative claims for same feature keep only positive unique winner.
        wr_mix = cv5.audit_japanese_text_winner_recovery(
            "最も赤みが強いのは左上、最も赤みが弱いのは右下です。", oracle
        )
        self.assertEqual(wr_mix["per_feature"]["redness"]["status"], "unique_winner")
        self.assertEqual(wr_mix["per_feature"]["redness"]["pred_winner"], "top_left")

        # Round 1 & 2 (Astra P2-1 / R2 #1 / Fable R2 P3-2): negated quadrants, adversatives, and topic/predicate nuances.
        for sent, exp in (
            ("最も赤みが強いのは左上ではなく右下です。", {"redness": [frozenset({"bottom_right"})]}),
            ("左上ではなく右下が最も赤みが強い。", {"redness": [frozenset({"bottom_right"})]}),
            ("最も赤みが強いのは左上ではありません。", {}),
            ("左上が最も明るいが右下が最も赤みが強い。", {"brightness": [frozenset({"top_left"})], "redness": [frozenset({"bottom_right"})]}),
            ("最も赤みが強いのは左上だが最も明るいのは右下です。", {"redness": [frozenset({"top_left"})], "brightness": [frozenset({"bottom_right"})]}),
            ("最も明るいのは左上ではありませんが右下は暗いです。", {}),
            ("右下の近くが最も赤みが強い。", {"redness": [frozenset({"bottom_right"})]}),
            ("赤みの度合いが最も強いのは右下です。", {"redness": [frozenset({"bottom_right"})]}),
            ("最も明るい領域は画面の右上が該当します。", {"brightness": [frozenset({"top_right"})]}),
            ("最も赤みが強いのは左上ではなく、右下です。", {"redness": [frozenset({"bottom_right"})]}),
        ):
            sup_r, _ = cv5._extract_feature_claims_from_text(sent)
            self.assertEqual({k: v for k, v in sup_r.items() if v}, exp, sent)

        # F1: coordinated ties, repeated contradictory superlatives, and explanatory/partial negation (ja_winner_recovery_v6).
        self.assertEqual(cv5.JA_SCORER_VERSION, "ja_winner_recovery_v6")
        for sent, exp_status, exp_pred in (
            ("最も明るいのは左上と右下です。", "tied_winner", None),
            ("左上と右下が最も明るい。", "tied_winner", None),
            ("左上が最も明るい。右下が最も明るい。", "contradictory_winner", None),
            ("左上が最も明るいわけではありません。", "missing_winner", None),
            ("左上が最も明るいとは言えません。", "missing_winner", None),
            ("最も明るいのは左上と右下ではありません。", "missing_winner", None),
            ("左上ではなく右下が最も明るい。", "unique_winner", "bottom_right"),
        ):
            wr_f1 = cv5.audit_japanese_text_winner_recovery(sent, oracle)
            self.assertEqual(wr_f1["per_feature"]["brightness"]["status"], exp_status, sent)
            self.assertEqual(wr_f1["per_feature"]["brightness"]["pred_winner"], exp_pred, sent)
        self.assertEqual(cv5.audit_japanese_text_facts("最も明るいのは左上と右下です。", oracle)["comparative_claims"], 0)
        wr_tie_match = cv5.audit_japanese_text_winner_recovery(
            "最も明るいのは左上と右下です。\n### 左上\n- 明るさ: 0.8\n### 右上\n- 明るさ: 0.2\n### 左下\n- 明るさ: 0.2\n### 右下\n- 明るさ: 0.8",
            oracle,
        )
        self.assertEqual(wr_tie_match["per_feature"]["brightness"]["status"], "tied_winner")
        wr_tie_mismatch = cv5.audit_japanese_text_winner_recovery(
            "最も明るいのは左上と右下です。\n### 左上\n- 明るさ: 0.8\n### 右上\n- 明るさ: 0.8\n### 左下\n- 明るさ: 0.2\n### 右下\n- 明るさ: 0.2",
            oracle,
        )
        self.assertEqual(wr_tie_mismatch["per_feature"]["brightness"]["status"], "contradictory_winner")
        # Round 1 JA auxiliary scoring refinements (ja_winner_recovery_v6):
        for sent, exp_status, exp_pred in (
            ("最も明るいのは左上というわけではありません。", "missing_winner", None),
            ("最も明るいのは左上とは言えません。", "missing_winner", None),
            ("最も明るいのは左上とは限りません。", "missing_winner", None),
            ("最も明るいのは左上と右下というわけではありません。", "missing_winner", None),
            ("左上が最も明るいことは間違いありません。", "unique_winner", "top_left"),
            ("左上が最も明るいのではないでしょうか。", "unique_winner", "top_left"),
            ("左上が最も明るいものの影も少ない。", "unique_winner", "top_left"),
            # Round 2 Delta closing sentences (Fable B1 + Astra #3; ja_winner_recovery_v6 retained with 0/384 frozen diffs):
            ("左上が最も明るいとは思えない。", "missing_winner", None),
            ("左上が最も明るいとは断言できない。", "missing_winner", None),
            ("左上が最も明るいとは考えられない。", "missing_winner", None),
            ("左上が最も明るいようには見えない。", "missing_winner", None),
            ("左上が最も明るいわけがない。", "missing_winner", None),
            ("左上が最も明るいはずがない。", "missing_winner", None),
            ("左上が最も明るいとは必ずしも言えない。", "missing_winner", None),
            ("最も明るいのは左上とは思えない。", "missing_winner", None),
            ("左上が最も明るいことは間違いない。", "unique_winner", "top_left"),
        ):
            wr_r1 = cv5.audit_japanese_text_winner_recovery(sent, oracle)
            self.assertEqual(wr_r1["per_feature"]["brightness"]["status"], exp_status, sent)
            self.assertEqual(wr_r1["per_feature"]["brightness"]["pred_winner"], exp_pred, sent)

    def test_quant_packet_exact_bytes_and_probe(self):
        rng = np.random.default_rng(7)
        train_x = rng.normal(size=(40, 16, 128)).astype(np.float32)
        for k_dim, exp_bytes in ((32, 520), (128, 2056)):
            codec = cv5.fit_train_pca_quant_codec(train_x, k_dim)
            _, _, pkts, stats = cv5.apply_pca_quant_codec(train_x[:5], codec)
            self.assertEqual({len(p) for p in pkts}, {exp_bytes})
            self.assertGreater(stats["mean_cosine"], 0.5)

        # Synthetic linearly recoverable signal -> probe gets 1.0 accuracy
        n_tr, n_ev = 64, 24
        y_vals = rng.uniform(0.0, 1.0, size=(n_tr + n_ev, 16))
        w = rng.normal(size=(16, 32))
        x_all = (y_vals @ w).reshape(n_tr + n_ev, 1, 32)
        entries = []
        for i in range(n_tr + n_ev):
            orac = {}
            for fi, feat in enumerate(cv5.FEATURES):
                vals = {q: float(y_vals[i, fi * 4 + qi]) for qi, q in enumerate(cv5.QUADRANTS)}
                orac[feat] = {"values": vals, "argmax": max(cv5.QUADRANTS, key=lambda q: vals[q]), "tie": False, "top1_minus_top2": 0.1}
            entries.append({"child_id": f"p{i}", "oracles": orac})
        pr = cv5.fit_and_eval_linear_probe(
            x_all[:n_tr], entries[:n_tr], x_all[n_tr:], entries[n_tr:], ridge_alpha=0.01
        )
        self.assertGreater(pr["overall_argmax_accuracy"], 0.90)

    def test_v6_eligibility_flags(self):
        boot_elig_only = {
            "m_bonferroni": 6,
            "bonf_lower_key": "lower99_17",
            "differences": {
                "best_decoder_minus_none": {"mean": 0.15, "lower99_17": 0.05},
                "best_decoder_minus_swapped": {"mean": 0.12, "lower99_17": 0.02},
                "best_decoder_minus_best_ja": {"mean": 0.02, "lower99_17": -0.01},
            },
        }
        e1 = cv5.compute_v6_eligibility(boot_elig_only, start_conditions_met=True)
        self.assertTrue(e1["eligible_for_v6"])
        self.assertFalse(e1["beats_best_ja_separate_criterion"])

        boot_both = {
            "m_bonferroni": 6,
            "bonf_lower_key": "lower99_17",
            "differences": {
                "best_decoder_minus_none": {"mean": 0.15, "lower99_17": 0.05},
                "best_decoder_minus_swapped": {"mean": 0.12, "lower99_17": 0.02},
                "best_decoder_minus_best_ja": {"mean": 0.08, "lower99_17": 0.01},
            },
        }
        e2 = cv5.compute_v6_eligibility(boot_both, start_conditions_met=True)
        self.assertTrue(e2["eligible_for_v6"])
        self.assertTrue(e2["beats_best_ja_separate_criterion"])

        e3 = cv5.compute_v6_eligibility(boot_both, start_conditions_met=False)
        self.assertFalse(e3["eligible_for_v6"])

    def test_payload_script_has_markers_and_no_secrets(self):
        s = cv5.build_colab_payload_script(
            stage="preflight", model_key="gemma4_12b", model_dir="/content/m",
            manifest="/content/v5_colab_manifest.json", image_dir="/content/img",
        )
        self.assertIn("===METRICS_JSON_START===", s)
        self.assertIn("===METRICS_JSON_END===", s)
        self.assertNotIn("HF_TOKEN", s)
        self.assertNotIn("Bearer ", s)


class TestVerifyColabSummaryAndTamper(unittest.TestCase):
    def _build_fixture(self, root: Path):
        catalog = cv5.load_models_catalog()
        mk = "gemma4_12b"
        exp_id = "v5c_r1"
        task = "controlled_768"
        exp_model_dir = root / exp_id / mk
        sum_dir = exp_model_dir / task
        sum_dir.mkdir(parents=True, exist_ok=True)
        strata = ["indoor", "street", "nature"] * 4
        pids = [f"P_{i:03d}" for i in range(len(strata))]
        arm_names = sorted([
            "vision_input_4x4_raw", "vision_input_4x4_linear", "vision_input_4x4_swapped",
            "decoder_1layer_4x4_raw", "decoder_1layer_4x4_linear", "decoder_1layer_4x4_swapped",
            "decoder_4layer_2x2_raw", "decoder_4layer_2x2_linear", "decoder_4layer_2x2_swapped",
            "post_image_tail_4x4_raw", "post_image_tail_4x4_linear", "post_image_tail_4x4_swapped",
            "zero_slots", "const_slots", "none_text", "dev_question_prior_rule",
            *cv5.JA_ARM_NAMES, *cv5.JA_EMBED_CANDIDATES, "quant_32_linear", "quant_128_linear",
        ])
        orac = _make_oracle({f: "top_left" for f in cv5.FEATURES})
        manifest_obj = {
            "splits": {
                "v5_eval": [
                    {
                        "child_id": f"{p}_c0", "parent_id": p, "split": "v5_eval",
                        "stratum": s, "tier": "tier2_moderate", "task": task, "resolution": 768, "oracles": orac,
                    }
                    for p, s in zip(pids, strata)
                ]
            }
        }
        manifest_path = root / "manifest.json"
        m_sha = cv5._write_json_lf(manifest_path, manifest_obj)

        start_check = {
            "protocol": cv5.START_CHECK_PROTOCOL,
            "gate_verdict_allowed": False,
            "exp_id": exp_id,
            "model_key": mk,
            "manifest_sha256": m_sha,
            "tasks": {
                task: {
                    "task": task,
                    "gate_verdict_allowed": False,
                    "adopted": True,
                }
            },
        }
        sc_path = exp_model_dir / "dev_start_check.json"
        sc_sha = cv5._write_json_lf(sc_path, start_check)

        parent_by_arm = {}
        csv_rows = []
        for idx, (p, s) in enumerate(zip(pids, strata)):
            row = {"parent_id": p, "stratum": s, "tier": "tier2_moderate"}
            for an in arm_names:
                val = 0.50 if an == "post_image_tail_4x4_linear" else (0.25 if an in ("none_text", "post_image_tail_4x4_swapped") else 0.30)
                if an == "post_image_tail_4x4_linear" and idx % 2 == 0:
                    val = 0.625
                parent_by_arm.setdefault(an, {})[p] = {"mean_score": val, "stratum": s}
                row[an] = f"{val:.12f}"
            csv_rows.append(row)
        csv_path = sum_dir / "eval_parents.csv"
        csv_sha = cv5._write_csv_lf(csv_path, ["parent_id", "stratum", "tier", *arm_names], csv_rows)

        adapters_sha = "a" * 64
        dev_sel = {
            "protocol": cv5.DEV_SELECTION_PROTOCOL,
            "model_key": mk, "task": task, "manifest_sha256": m_sha,
            "adapters_sha256": adapters_sha,
            "best_1layer_key": "decoder_layer36_4x4",
            "best_decoder_arm": "post_image_tail_4x4_linear",
            "best_decoder_swapped_arm": "post_image_tail_4x4_swapped",
            "best_ja_arm": "structured_ja_2048",
            "best_ja_embed_arm": "structured_ja_256_embed_linear",
            "arm_summaries_dev": {
                "free_ja_256_embed_linear": {"accuracy": 0.30},
                "structured_ja_256_embed_linear": {"accuracy": 0.40},
            },
        }
        dev_sel_path = sum_dir / "dev_selection.json"
        dev_sel_sha = cv5._write_json_lf(dev_sel_path, dev_sel)

        prereg_path = root / "prereg.md"
        prereg_text = (
            f"# Prereg\n"
            f"- num_adopted_pairs=2\n"
            f"- bonferroni_m=6\n"
            f"- dev_start_check: {sc_sha}\n"
            f"- dev_selection: {dev_sel_sha}\n"
            f"- adapters: {adapters_sha}\n"
            f"- best_1layer_key: decoder_layer36_4x4\n"
            f"- best_decoder_arm: post_image_tail_4x4_linear\n"
            f"- best_decoder_swapped_arm: post_image_tail_4x4_swapped\n"
            f"- best_ja_arm: structured_ja_2048\n"
            f"- best_ja_embed_arm: structured_ja_256_embed_linear\n"
        )
        prereg_path.write_bytes(prereg_text.encode("utf-8"))
        prereg_sha = cv5._sha256_file(prereg_path)

        msg_path = sum_dir / "message_stats.json"
        msg_sha = cv5._write_json_lf(msg_path, {
            "protocol": cv5.MESSAGE_STATS_PROTOCOL,
            "gate_verdict_allowed": False,
            "message_stats": {},
        })

        diffs = cv5._build_diffs_from_parents(
            parent_by_arm, pids,
            best_dec="post_image_tail_4x4_linear", best_swap="post_image_tail_4x4_swapped",
            best_ja="structured_ja_2048", best_ja_emb="structured_ja_256_embed_linear",
        )
        boot = cv5.stratified_paired_bootstrap_bonferroni(
            diffs, strata, primary_keys=cv5.PRIMARY_DIFF_KEYS,
            draws=cv5.BOOTSTRAP_DRAWS, seed=cv5.BOOTSTRAP_SEED, m_bonferroni=6,
        )
        arms_meta = {
            an: {
                "accuracy": sum(parent_by_arm[an][p]["mean_score"] for p in pids) / len(pids),
                "parent_mean_accuracy": sum(parent_by_arm[an][p]["mean_score"] for p in pids) / len(pids),
                "strict_valid_accuracy": sum(parent_by_arm[an][p]["mean_score"] for p in pids) / len(pids),
                "strict_valid_parent_mean_accuracy": sum(parent_by_arm[an][p]["mean_score"] for p in pids) / len(pids),
                "full_vocab_top1_is_valid_rate": 1.0,
            }
            for an in arm_names
        }
        total_v = 40 * 2**30
        limit_v = total_v * 85 // 100
        summary = {
            "protocol": cv5.PROTOCOL_VERSION, "gate_verdict_allowed": False,
            "exp_id": exp_id, "model_key": mk, "model_sha256": catalog[mk]["sha256"],
            "task": task, "start_conditions_met": True, "adoption_status": "adopted",
            "num_adopted_pairs": 2, "m_bonferroni": 6,
            "manifest_sha256": m_sha, "prereg_path": prereg_path.as_posix(), "prereg_sha256": prereg_sha,
            "dev_selection_file": "dev_selection.json", "dev_selection_sha256": dev_sel_sha,
            "adapters_sha256": adapters_sha,
            "best_1layer_key": "decoder_layer36_4x4",
            "best_decoder_arm": "post_image_tail_4x4_linear",
            "best_decoder_swapped_arm": "post_image_tail_4x4_swapped",
            "best_ja_arm": "structured_ja_2048",
            "best_ja_embed_arm": "structured_ja_256_embed_linear",
            "parents_csv": "eval_parents.csv", "parents_csv_sha256": csv_sha,
            "message_stats_file": "message_stats.json", "message_stats_sha256": msg_sha,
            "arms": arms_meta,
            "quant_stats": {
                "quant_32_linear": {"packet_bytes": 520, "wire_bits": 4160},
                "quant_128_linear": {"packet_bytes": 2056, "wire_bits": 16448},
            },
            "bootstrap": boot, "strict_valid_bootstrap": boot,
            "v6_eligibility": cv5.compute_v6_eligibility(boot, start_conditions_met=True),
            "total_vram_bytes": total_v, "peak_reserved_bytes": limit_v // 2, "limit_bytes": limit_v,
        }
        summary_path = sum_dir / "summary.json"
        cv5._write_json_lf(summary_path, summary)
        return summary_path, manifest_path, dev_sel_path, csv_path, summary

    def test_round_trip_and_tamper_rejections(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sp, mp, dsp, cp, base = self._build_fixture(root)
            res = cv5.verify_colab_summary(sp, manifest_path=mp)
            self.assertTrue(res["verified"])
            self.assertFalse(res["gate_verdict_allowed"])
            self.assertTrue(res["eligible_for_v6"])

            # Empty prereg_path
            for bad in ("", None):
                s2 = dict(base, prereg_path=bad)
                cv5._write_json_lf(sp, s2)
                with self.assertRaises(ValueError):
                    cv5.verify_colab_summary(sp, manifest_path=mp)

            # Swapped best_ja_arm
            s2 = dict(base, best_ja_arm="free_ja_32")
            cv5._write_json_lf(sp, s2)
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)

            # Wrong dev_selection SHA
            s2 = dict(base, dev_selection_sha256="b" * 64)
            cv5._write_json_lf(sp, s2)
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)

            # Wrong m_bonferroni (both standalone and paired with num_adopted_pairs=1 vs prereg 2/6)
            for tamper in ({"m_bonferroni": 3}, {"num_adopted_pairs": 1, "m_bonferroni": 3}):
                s2 = dict(base, **tamper)
                cv5._write_json_lf(sp, s2)
                with self.assertRaises(ValueError):
                    cv5.verify_colab_summary(sp, manifest_path=mp)

            # Tampered arms[k]["accuracy"] != parent_mean_accuracy
            bad_arms = {k: dict(v) for k, v in base["arms"].items()}
            bad_arms["none_text"]["accuracy"] = 0.99
            cv5._write_json_lf(sp, dict(base, arms=bad_arms))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)

            # Tampered strict_valid_bootstrap mean
            bad_svb = json.loads(json.dumps(base["strict_valid_bootstrap"]))
            bad_svb["differences"]["best_decoder_minus_none"]["mean"] = -0.9
            cv5._write_json_lf(sp, dict(base, strict_valid_bootstrap=bad_svb))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)

            # Tampered message_stats_sha256 (all zeros)
            cv5._write_json_lf(sp, dict(base, message_stats_sha256="0" * 64))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)

            # Missing message_stats.json on disk
            sp_nm, mp_nm, _, _, _ = self._build_fixture(root / "no_msg_stats")
            (sp_nm.parent / "message_stats.json").unlink()
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp_nm, manifest_path=mp_nm)

            # Tampered eval_reference_ceilings.json gate_verdict_allowed=True / missing arm / wrong task / wrong split / mismatched none_text
            sp_rc, mp_rc, _, _, base_rc = self._build_fixture(root / "bad_ceil")
            good_none = base_rc["arms"]["none_text"]
            good_ceil = {
                "gate_verdict_allowed": False, "manifest_sha256": base_rc["manifest_sha256"],
                "task": base_rc["task"], "split": "v5_eval",
                "direct_image": dict(good_none), "numeric_table": dict(good_none), "none_text": dict(good_none),
            }
            cv5._write_json_lf(sp_rc.parent / "eval_reference_ceilings.json", good_ceil)
            self.assertTrue(cv5.verify_colab_summary(sp_rc, manifest_path=mp_rc)["verified"])
            for bad_c in (
                dict(good_ceil, gate_verdict_allowed=True),
                {k: v for k, v in good_ceil.items() if k != "direct_image"},
                dict(good_ceil, task="natural_768"),
                dict(good_ceil, split="dev"),
                dict(good_ceil, none_text=dict(good_none, accuracy=0.5, parent_mean_accuracy=0.5)),
            ):
                cv5._write_json_lf(sp_rc.parent / "eval_reference_ceilings.json", bad_c)
                with self.assertRaises(ValueError):
                    cv5.verify_colab_summary(sp_rc, manifest_path=mp_rc)

            # Empty arms dict & inverted CI bounds (lower > upper) rejected (Astra R2 #3, Fable R2 #1)
            cv5._write_json_lf(sp, dict(base, arms={}))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)
            bad_ci_svb = json.loads(json.dumps(base["strict_valid_bootstrap"]))
            bad_ci_svb["differences"]["best_decoder_minus_none"]["lower95"] = 0.9
            bad_ci_svb["differences"]["best_decoder_minus_none"]["upper95"] = -0.9
            cv5._write_json_lf(sp, dict(base, strict_valid_bootstrap=bad_ci_svb))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)

            # Committed fe101599 summary.json + eval_reference_ceilings.json SHA-256 pinned check (Fable R2 #2)
            repo_root = Path(__file__).resolve().parents[1]
            real_sum = repo_root / "results" / "vision" / "v5_colab" / "v5c_r2" / "gemma4_12b" / "controlled_768" / "summary.json"
            real_man = repo_root / "experiments" / "vision" / "v5_colab_v2_manifest.json"
            if real_sum.is_file() and real_man.is_file():
                real_ceil = real_sum.parent / "eval_reference_ceilings.json"
                self.assertEqual(
                    cv5._sha256_file(real_ceil),
                    "78cc09513d1ec047daffb7b68953cbb688a6e1712afc2a96520119a5b3d8d253",
                )
                r_real = cv5.verify_colab_summary(real_sum, manifest_path=real_man)
                self.assertTrue(r_real["verified"])
                self.assertEqual(r_real["m_bonferroni"], 6)
                self.assertFalse(r_real["eligible_for_v6"])

            # Wrong quant packet bytes
            s2 = dict(base, quant_stats={"quant_32_linear": {"packet_bytes": 512, "wire_bits": 4096}, "quant_128_linear": {"packet_bytes": 2056, "wire_bits": 16448}})
            cv5._write_json_lf(sp, s2)
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)

            # Gate verdict allowed = True
            s2 = dict(base, gate_verdict_allowed=True)
            cv5._write_json_lf(sp, s2)
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)

            # Restore clean summary and tamper dev_selection.json on disk
            cv5._write_json_lf(sp, base)
            ds = json.loads(dsp.read_text(encoding="utf-8"))
            ds["best_ja_arm"] = "free_ja_2048"
            cv5._write_json_lf(dsp, ds)
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)

            # Missing candidate inside arm_summaries_dev must fail (no silent bypass)
            sp_m, mp_m, dsp_m, _, base_m = self._build_fixture(root / "missing_emb_cand")
            ds_m = json.loads(dsp_m.read_text(encoding="utf-8"))
            del ds_m["arm_summaries_dev"]["free_ja_256_embed_linear"]
            new_ds_sha = cv5._write_json_lf(dsp_m, ds_m)
            pr_m = Path(base_m["prereg_path"])
            pr_m.write_bytes(pr_m.read_text(encoding="utf-8").replace(base_m["dev_selection_sha256"], new_ds_sha).encode("utf-8"))
            base_m2 = dict(base_m, dev_selection_sha256=new_ds_sha, prereg_sha256=cv5._sha256_file(pr_m))
            cv5._write_json_lf(sp_m, base_m2)
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp_m, manifest_path=mp_m)

            # Stale generation row & incomplete signal metadata helpers reject mismatches
            esig = {"python": "3.13", "torch": "2.11", "transformers": "5.27.1", "gpu_name": "cpu"}
            ph = cv5._prompt_hashes()
            entry = {"child_id": "c1", "parent_id": "p1", "image_sha256": "f" * 64}
            good_row = {
                "gen_format_version": cv5.GEN_FORMAT_VERSION, "manifest_sha256": "m",
                "model_key": "gemma4_12b", "revision": "r", "task": "controlled_768",
                "prompt_hashes": ph, "env_sig": esig, "child_id": "c1", "image_sha256": "f" * 64,
            }
            self.assertTrue(cv5._gen_row_matches_context(
                good_row, manifest_sha="m", model_key="gemma4_12b", revision="r",
                task="controlled_768", prompt_hashes=ph, esig=esig, expected_entry=entry,
            ))
            for k, bad_v in (("manifest_sha256", "x"), ("image_sha256", "0" * 64), ("prompt_hashes", {}), ("env_sig", {})):
                bad_row = dict(good_row, **{k: bad_v})
                self.assertFalse(cv5._gen_row_matches_context(
                    bad_row, manifest_sha="m", model_key="gemma4_12b", revision="r",
                    task="controlled_768", prompt_hashes=ph, esig=esig, expected_entry=entry,
                ))
            good_sig = {
                "_meta_match": {
                    "child_id": "c1", "parent_id": "p1", "task": "controlled_768",
                    "image_sha256": "f" * 64, "model_key": "gemma4_12b", "revision": "r",
                    "layer_indices_1based": [12, 24, 36, 48], "tail_extraction_mode": "prompt_matched_v2",
                    "pre_norm_hook": True, "prompt_sha256": ph["post_image_tail"], "env_sig": esig,
                },
                "_extract_meta": {"tail_token_ids": [237051, 87173, 49391, 236924]},
            }
            self.assertTrue(cv5._signal_obj_matches_context(
                good_sig, entry=entry, model_key="gemma4_12b", revision="r", task="controlled_768",
                layer_indices=[12, 24, 36, 48], expected_tail_ids=[237051, 87173, 49391, 236924],
                post_image_tail_sha=ph["post_image_tail"], esig=esig,
            )[0])
            bad_sig = dict(good_sig, _extract_meta={"tail_token_ids": [1, 2, 3, 4]})
            self.assertFalse(cv5._signal_obj_matches_context(
                bad_sig, entry=entry, model_key="gemma4_12b", revision="r", task="controlled_768",
                layer_indices=[12, 24, 36, 48], expected_tail_ids=[237051, 87173, 49391, 236924],
                post_image_tail_sha=ph["post_image_tail"], esig=esig,
            )[0])
            bad_sig2 = dict(good_sig, _meta_match=dict(good_sig["_meta_match"], layer_indices_1based=[1, 2, 3, 4]))
            self.assertFalse(cv5._signal_obj_matches_context(
                bad_sig2, entry=entry, model_key="gemma4_12b", revision="r", task="controlled_768",
                layer_indices=[12, 24, 36, 48], expected_tail_ids=[237051, 87173, 49391, 236924],
                post_image_tail_sha=ph["post_image_tail"], esig=esig,
            )[0])

            # CRLF byte in CSV rejected
            sp2, mp2, _, cp2, _ = self._build_fixture(root / "crlf_case")
            cp2.write_bytes(cp2.read_bytes().replace(b"\n", b"\r\n"))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp2, manifest_path=mp2)

            # RC 5103905008: start_conditions_met strict bool & dev_start_check.json binding
            for bad_scm in ("false", 1, 0, None):
                s2 = dict(base, start_conditions_met=bad_scm)
                cv5._write_json_lf(sp, s2)
                with self.assertRaises(ValueError):
                    cv5.verify_colab_summary(sp, manifest_path=mp)
            cv5._write_json_lf(sp, dict(base, adoption_status="diagnostic_non_adopted"))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=mp)
            cv5._write_json_lf(sp, base)

            sp_sc, mp_sc, _, _, base_sc = self._build_fixture(root / "bad_sc")
            sc_p = sp_sc.parent.parent / "dev_start_check.json"
            orig_sc = json.loads(sc_p.read_text(encoding="utf-8"))
            for bad_sc in (
                dict(orig_sc, exp_id="wrong_exp"),
                dict(orig_sc, model_key="qwen38_27b"),
                dict(orig_sc, manifest_sha256="c" * 64),
                dict(orig_sc, tasks={"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": False}}),
            ):
                new_sc_sha = cv5._write_json_lf(sc_p, bad_sc)
                pr_sc = Path(base_sc["prereg_path"])
                pr_sc.write_bytes((pr_sc.read_text(encoding="utf-8") + f"\n- swapped_sc: {new_sc_sha}\n").encode("utf-8"))
                cv5._write_json_lf(sp_sc, dict(base_sc, prereg_sha256=cv5._sha256_file(pr_sc)))
                with self.assertRaises(ValueError):
                    cv5.verify_colab_summary(sp_sc, manifest_path=mp_sc)
            # Missing dev_start_check.json SHA in preregistration markdown
            cv5._write_json_lf(sc_p, orig_sc)
            pr_sc = Path(base_sc["prereg_path"])
            pr_sc.write_bytes(pr_sc.read_text(encoding="utf-8").replace(cv5._sha256_file(sc_p), "d" * 64).encode("utf-8"))
            cv5._write_json_lf(sp_sc, dict(base_sc, prereg_sha256=cv5._sha256_file(pr_sc)))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp_sc, manifest_path=mp_sc)

            # RC 5103905016: mandatory manifest & exact (parent_id, stratum, tier) match
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp, manifest_path=None)
            with self.assertRaises(FileNotFoundError):
                cv5.verify_colab_summary(sp, manifest_path=root / "missing_manifest.json")
            with self.assertRaises(FileNotFoundError):
                cv5.main(["--verify", str(sp), "--manifest", str(root / "missing_manifest.json")], return_result=True)
            with self.assertRaises(SystemExit):
                cv5.main(["--verify", str(sp)], return_result=True)

            # Missing task key in dev_start_check.json tasks[task] rejected (no default fallback).
            sp_mt, mp_mt, _, _, base_mt = self._build_fixture(root / "sc_missing_task")
            sc_mt_p = sp_mt.parent.parent / "dev_start_check.json"
            sc_mt = json.loads(sc_mt_p.read_text(encoding="utf-8"))
            del sc_mt["tasks"]["controlled_768"]["task"]
            new_mt_sha = cv5._write_json_lf(sc_mt_p, sc_mt)
            pr_mt = Path(base_mt["prereg_path"])
            pr_mt.write_bytes((pr_mt.read_text(encoding="utf-8") + f"\n- mt_sc: {new_mt_sha}\n").encode("utf-8"))
            cv5._write_json_lf(sp_mt, dict(base_mt, prereg_sha256=cv5._sha256_file(pr_mt)))
            with self.assertRaisesRegex(ValueError, "task mismatch"):
                cv5.verify_colab_summary(sp_mt, manifest_path=mp_mt)

            # Swap parent_id (eval -> dev) with updated CSV SHA
            sp_sw, mp_sw, _, cp_sw, base_sw = self._build_fixture(root / "csv_swap")
            raw_csv = cp_sw.read_text(encoding="utf-8").replace("P_000,", "P_dev_000,", 1)
            cp_sw.write_bytes(raw_csv.encode("utf-8"))
            cv5._write_json_lf(sp_sw, dict(base_sw, parents_csv_sha256=cv5._sha256_file(cp_sw)))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp_sw, manifest_path=mp_sw)

            # Duplicate parent_id in CSV with updated CSV SHA
            sp_dp, mp_dp, _, cp_dp, base_dp = self._build_fixture(root / "csv_dup")
            lines_dp = cp_dp.read_text(encoding="utf-8").splitlines()
            lines_dp[2] = lines_dp[1].replace("street", "indoor", 1)
            cp_dp.write_bytes(("\n".join(lines_dp) + "\n").encode("utf-8"))
            cv5._write_json_lf(sp_dp, dict(base_dp, parents_csv_sha256=cv5._sha256_file(cp_dp)))
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sp_dp, manifest_path=mp_dp)

            # Tampered stratum and tampered tier with updated CSV SHA
            for old_tok, new_tok in ((",indoor,", ",nature,"), (",tier2_moderate,", ",tier3_clear,")):
                sp_tm, mp_tm, _, cp_tm, base_tm = self._build_fixture(root / f"csv_tm_{new_tok.strip(',')}")
                cp_tm.write_bytes(cp_tm.read_text(encoding="utf-8").replace(old_tok, new_tok, 1).encode("utf-8"))
                cv5._write_json_lf(sp_tm, dict(base_tm, parents_csv_sha256=cv5._sha256_file(cp_tm)))
                with self.assertRaises(ValueError):
                    cv5.verify_colab_summary(sp_tm, manifest_path=mp_tm)

    def test_cache_keys_and_unified_v5_eval_prereqs(self):
        import torch
        from unittest.mock import patch

        esig = {"python": "3.13", "torch": "2.11", "transformers": "5.27.1", "gpu_name": "cpu"}
        ph = cv5._prompt_hashes()
        entry = {"child_id": "c1", "parent_id": "p1", "image_sha256": "f" * 64}
        row = {
            "gen_format_version": cv5.GEN_FORMAT_VERSION, "gen_batch_size": 4,
            "manifest_sha256": "m", "model_key": "gemma4_12b", "revision": "r",
            "task": "controlled_768", "prompt_hashes": ph, "env_sig": esig,
            "child_id": "c1", "image_sha256": "f" * 64,
        }
        self.assertTrue(cv5._gen_row_matches_context(
            row, manifest_sha="m", model_key="gemma4_12b", revision="r",
            task="controlled_768", prompt_hashes=ph, esig=esig, expected_entry=entry, gen_batch_size=4,
        ))
        self.assertFalse(cv5._gen_row_matches_context(
            row, manifest_sha="m", model_key="gemma4_12b", revision="r",
            task="controlled_768", prompt_hashes=ph, esig=esig, expected_entry=entry, gen_batch_size=1,
        ))
        row_no_bs = {k: v for k, v in row.items() if k != "gen_batch_size"}
        self.assertFalse(cv5._gen_row_matches_context(
            row_no_bs, manifest_sha="m", model_key="gemma4_12b", revision="r",
            task="controlled_768", prompt_hashes=ph, esig=esig, expected_entry=entry, gen_batch_size=4,
        ))

        cm4 = cv5._build_arm_ckpt_meta(
            env_sig=esig, manifest_sha256="m", model_key="gemma4_12b", task="controlled_768",
            revision="r", split_mode="dev", prereg_sha256=None, adapters_sha256=None,
            eval_batch_size=4, recv_bs=4,
        )
        cm16 = cv5._build_arm_ckpt_meta(
            env_sig=esig, manifest_sha256="m", model_key="gemma4_12b", task="controlled_768",
            revision="r", split_mode="dev", prereg_sha256=None, adapters_sha256=None,
            eval_batch_size=16, recv_bs=16,
        )
        cm4_r8 = cv5._build_arm_ckpt_meta(
            env_sig=esig, manifest_sha256="m", model_key="gemma4_12b", task="controlled_768",
            revision="r", split_mode="dev", prereg_sha256=None, adapters_sha256=None,
            eval_batch_size=4, recv_bs=8,
        )
        cm4_g4 = cv5._build_arm_ckpt_meta(
            env_sig=esig, manifest_sha256="m", model_key="gemma4_12b", task="controlled_768",
            revision="r", split_mode="dev", prereg_sha256=None, adapters_sha256=None,
            eval_batch_size=4, recv_bs=4, gen_batch_size=4,
        )
        self.assertNotEqual(cm4, cm16)
        self.assertNotEqual(cm4, cm4_r8)
        self.assertNotEqual(cm4, cm4_g4)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_model = root / "out" / "v5c_r2" / "gemma4_12b"
            out_dir = out_model / "controlled_768"
            out_dir.mkdir(parents=True)
            cache_dir = root / "cache" / "v5c_r2" / "gemma4_12b" / "controlled_768"
            cache_dir.mkdir(parents=True)
            adapter_p = cache_dir / "adapters_gemma4_12b_controlled_768.pt"
            man_obj = {
                "splits": {
                    "v5_eval": [
                        {
                            "child_id": "P_000_c0", "parent_id": "P_000", "split": "v5_eval",
                            "stratum": "indoor", "task": "controlled_768", "resolution": 768,
                            "oracles": _make_oracle({f: "top_left" for f in cv5.FEATURES}),
                        },
                        {
                            "child_id": "P_001_c0", "parent_id": "P_001", "split": "v5_eval",
                            "stratum": "street", "task": "controlled_768", "resolution": 768,
                            "oracles": _make_oracle({f: "top_right" for f in cv5.FEATURES}),
                        },
                    ]
                }
            }
            man_p = root / "man.json"
            m_sha = cv5._write_json_lf(man_p, man_obj)
            adapter_payload = {
                "manifest_sha256": m_sha, "model_key": "gemma4_12b", "task": "controlled_768",
                "best_1layer_key": "decoder_layer12_4x4", "best_decoder_arm": "decoder_1layer_4x4_linear",
                "best_ja_arm": "structured_ja_2048", "best_ja_embed_arm": "structured_ja_256_embed_linear",
            }
            torch.save(adapter_payload, adapter_p)
            good_sha = cv5._sha256_file(adapter_p)
            dev_sel = {
                "manifest_sha256": m_sha, "model_key": "gemma4_12b", "task": "controlled_768",
                "adapters_sha256": good_sha,
                "best_1layer_key": "decoder_layer12_4x4", "best_decoder_arm": "decoder_1layer_4x4_linear",
                "best_decoder_swapped_arm": "decoder_1layer_4x4_swapped",
                "best_ja_arm": "structured_ja_2048", "best_ja_embed_arm": "structured_ja_256_embed_linear",
                "arm_summaries_dev": {
                    "free_ja_256_embed_linear": {"accuracy": 0.30},
                    "structured_ja_256_embed_linear": {"accuracy": 0.40},
                },
            }
            ds_sha = cv5._write_json_lf(out_dir / "dev_selection.json", dev_sel)
            stale_p = root / "stale.pt"
            torch.save(adapter_payload | {"note": "stale"}, stale_p)
            stale_sha = cv5._sha256_file(stale_p)
            pr_p = root / "prereg.md"
            sc_p = out_model / "dev_start_check.json"
            arm_lines = (
                "decoder_layer12_4x4\n"
                "decoder_1layer_4x4_linear\n"
                "decoder_1layer_4x4_swapped\n"
                "structured_ja_2048\n"
                "structured_ja_256_embed_linear\n"
                "num_adopted_pairs=1\n"
                "bonferroni_m=3\n"
            )

            def _write_sc(
                adopted_val,
                *,
                exp_id="v5c_r2",
                model_key="gemma4_12b",
                manifest_sha256=m_sha,
                include_sha=True,
                include_arms_and_bonf=True,
            ):
                sc_sha = cv5._write_json_lf(sc_p, {
                    "protocol": cv5.START_CHECK_PROTOCOL,
                    "gate_verdict_allowed": False,
                    "exp_id": exp_id,
                    "model_key": model_key,
                    "manifest_sha256": manifest_sha256,
                    "tasks": {"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": adopted_val}},
                })
                extra = f"sc={sc_sha}\n" if include_sha else ""
                tail = arm_lines if include_arms_and_bonf else ""
                pr_p.write_bytes(f"ds={ds_sha}\nadapters={good_sha}\nstale={stale_sha}\n{extra}{tail}".encode("utf-8"))
                return sc_sha

            _write_sc(True)
            sc_p.unlink()

            # 1) Missing dev_start_check.json rejected
            with self.assertRaises(RuntimeError):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                    exp_id="v5c_r2",
                )
            # 2) adopted=False raises RuntimeError; non-bool ("false"/1/None) raises ValueError
            _write_sc(False)
            with self.assertRaises(RuntimeError):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                    exp_id="v5c_r2",
                )
            for bad_adopted in ("false", 1, None):
                _write_sc(bad_adopted)
                with self.assertRaises(ValueError):
                    cv5._check_v5_eval_prereqs(
                        out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                        manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                        exp_id="v5c_r2",
                    )
            # Wrong exp_id / model_key / manifest_sha256 / missing SHA rejected
            for kw in ({"exp_id": "other"}, {"model_key": "qwen38_27b"}, {"manifest_sha256": "0" * 64}, {"include_sha": False}):
                _write_sc(True, **kw)
                with self.assertRaises(ValueError):
                    cv5._check_v5_eval_prereqs(
                        out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                        manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                        exp_id="v5c_r2",
                    )
            # 3) adopted=True + valid adapter passes
            _write_sc(True)
            ok = cv5._check_v5_eval_prereqs(
                out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                exp_id="v5c_r2",
            )
            self.assertEqual(ok["adapters_sha"], good_sha)
            # H3b (a): hash-only prereg markdown missing selected arm names or num_adopted_pairs/bonferroni_m rejected
            _write_sc(True, include_arms_and_bonf=False)
            with self.assertRaisesRegex(ValueError, "missing from preregistration"):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                    exp_id="v5c_r2",
                )
            sc_h3 = _write_sc(True)
            pr_p.write_bytes((f"sc={sc_h3}\nds={ds_sha}\nadapters={good_sha}\n" + "\n".join(arm_lines.splitlines()[:-2]) + "\n").encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "num_adopted_pairs"):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                    exp_id="v5c_r2",
                )
            # When num_adopted_pairs=None (extract-and-generate default), arm names pass without num_adopted_pairs/bonferroni_m.
            ok_no_m = cv5._check_v5_eval_prereqs(
                out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                exp_id="v5c_r2", num_adopted_pairs=None,
            )
            self.assertEqual(ok_no_m["adapters_sha"], good_sha)
            # H3b (b): force_diagnostic=True with missing dev_start_check.json still rejected
            sc_p.unlink()
            with self.assertRaises(RuntimeError):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                    exp_id="v5c_r2", force_diagnostic=True,
                )
            # H3b (c): best_ja_embed_arm inconsistency against arm_summaries_dev rejected
            bad_ds = dict(dev_sel, arm_summaries_dev={
                "free_ja_256_embed_linear": {"accuracy": 0.60},
                "structured_ja_256_embed_linear": {"accuracy": 0.40},
            })
            bad_ds_sha = cv5._write_json_lf(out_dir / "dev_selection.json", bad_ds)
            sc_h3b = _write_sc(True)
            pr_p.write_bytes(f"sc={sc_h3b}\nds={bad_ds_sha}\nadapters={good_sha}\n{arm_lines}".encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "best_ja_embed_arm mismatch"):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                    exp_id="v5c_r2",
                )
            # Restore clean dev_selection.json + prereg.md
            cv5._write_json_lf(out_dir / "dev_selection.json", dev_sel)
            _write_sc(True)
            # 4) Missing adapters.pt rejected
            with self.assertRaises(FileNotFoundError):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=root / "absent.pt",
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                    exp_id="v5c_r2",
                )
            # 5) Stale adapter rejected even though stale_sha appears in prereg_text
            with self.assertRaisesRegex(ValueError, "mismatch against dev_selection.json"):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=stale_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                    exp_id="v5c_r2",
                )
            # 6) Both CLI stage handlers gate before loading model
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                sc_p.unlink()
                with self.assertRaises(RuntimeError):
                    cv5.main([
                        "--stage", "extract-and-generate", "--exp-id", "v5c_r2", "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--splits", "v5_eval", "--prereg-path", str(pr_p),
                    ], return_result=True)
                _write_sc(True)
                adapter_p.write_bytes(stale_p.read_bytes())
                with self.assertRaisesRegex(ValueError, "mismatch against dev_selection.json"):
                    cv5.main([
                        "--stage", "train-and-eval", "--exp-id", "v5c_r2", "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--split", "v5_eval", "--prereg-path", str(pr_p),
                    ], return_result=True)

            # 7) train-and-eval enforces gen_batch_size against messages.jsonl before loading model (Astra R2 #1)
            gen_dir = cache_dir / "generations"
            gen_dir.mkdir(parents=True, exist_ok=True)
            cat_rev = cv5.load_models_catalog()["gemma4_12b"]["revision"]
            adapter_p.write_bytes(good_raw := (lambda: (torch.save(adapter_payload, adapter_p), adapter_p.read_bytes())[1])())
            dev_sel["adapters_sha256"] = cv5._sha256_bytes(good_raw)
            ds_sha2 = cv5._write_json_lf(out_dir / "dev_selection.json", dev_sel)
            pr_p.write_bytes(f"ds={ds_sha2}\nadapters={dev_sel['adapters_sha256']}\n".encode("utf-8"))
            # Write ONLY gen_batch_size=1 rows; requesting --gen-batch-size 4 must fail with KeyError before loading model.
            man_train_obj = {
                "splits": {
                    "train": [{
                        "child_id": "T_000_c0", "parent_id": "T_000", "split": "train",
                        "stratum": "indoor", "task": "controlled_768", "resolution": 768,
                        "image_sha256": "1" * 64,
                        "oracles": _make_oracle({f: "top_left" for f in cv5.FEATURES}),
                    }],
                    "v5_eval": [
                        {
                            "child_id": "P_000_c0", "parent_id": "P_000", "split": "v5_eval",
                            "stratum": "indoor", "task": "controlled_768", "resolution": 768,
                            "image_sha256": "2" * 64,
                            "oracles": _make_oracle({f: "top_left" for f in cv5.FEATURES}),
                        },
                        {
                            "child_id": "P_001_c0", "parent_id": "P_001", "split": "v5_eval",
                            "stratum": "street", "task": "controlled_768", "resolution": 768,
                            "image_sha256": "3" * 64,
                            "oracles": _make_oracle({f: "top_right" for f in cv5.FEATURES}),
                        },
                    ],
                }
            }
            m2_sha = cv5._write_json_lf(man_p, man_train_obj)
            adapter_payload["manifest_sha256"] = m2_sha
            torch.save(adapter_payload, adapter_p)
            dev_sel["manifest_sha256"] = m2_sha
            dev_sel["adapters_sha256"] = cv5._sha256_file(adapter_p)
            ds_sha3 = cv5._write_json_lf(out_dir / "dev_selection.json", dev_sel)
            sc2_sha = cv5._write_json_lf(sc_p, {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": "v5c_r2", "model_key": "gemma4_12b", "manifest_sha256": m2_sha,
                "tasks": {"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": True}},
            })
            pr_p.write_bytes(f"sc={sc2_sha}\nds={ds_sha3}\nadapters={dev_sel['adapters_sha256']}\n{arm_lines}".encode("utf-8"))
            esig_now = cv5.env_signature()
            (gen_dir / "messages.jsonl").write_text(
                "\n".join(
                    json.dumps({
                        "gen_format_version": cv5.GEN_FORMAT_VERSION, "gen_batch_size": 1,
                        "manifest_sha256": m2_sha, "model_key": "gemma4_12b", "revision": cat_rev,
                        "task": "controlled_768", "prompt_hashes": ph, "env_sig": esig_now,
                        "child_id": cid, "image_sha256": isha,
                    })
                    for cid, isha in (("T_000_c0", "1" * 64), ("P_000_c0", "2" * 64), ("P_001_c0", "3" * 64))
                ) + "\n",
                encoding="utf-8",
            )
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                with self.assertRaises(KeyError):
                    cv5.main([
                        "--stage", "train-and-eval", "--exp-id", "v5c_r2", "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--split", "v5_eval", "--prereg-path", str(pr_p), "--gen-batch-size", "4",
                    ], return_result=True)

            # 8) RC 5103905022: train-and-eval rejects gen_batch_size=4 row with actual_gen_batch_size=1
            pr_sha_r2 = cv5._sha256_file(pr_p)
            (gen_dir / "messages.jsonl").write_text(
                "\n".join(
                    json.dumps({
                        "gen_format_version": cv5.GEN_FORMAT_VERSION, "gen_batch_size": 4,
                        "actual_gen_batch_size": 1, "gen_batch_index": 0, "gen_batch_child_ids": [cid],
                        "manifest_sha256": m2_sha, "model_key": "gemma4_12b", "revision": cat_rev,
                        "task": "controlled_768", "prompt_hashes": ph, "env_sig": esig_now,
                        "child_id": cid, "image_sha256": isha,
                        **({"prereg_sha256": pr_sha_r2} if cid.startswith("P_") else {}),
                    })
                    for cid, isha in (("T_000_c0", "1" * 64), ("P_000_c0", "2" * 64), ("P_001_c0", "3" * 64))
                ) + "\n",
                encoding="utf-8",
            )
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                with self.assertRaisesRegex(ValueError, "actual_gen_batch_size"):
                    cv5.main([
                        "--stage", "train-and-eval", "--exp-id", "v5c_r2", "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--split", "v5_eval", "--prereg-path", str(pr_p), "--gen-batch-size", "4",
                    ], return_result=True)

    def test_message_variant_limit_vs_wire_stripped(self):
        class _FakeTok:
            def decode(self, ids, skip_special_tokens=True):
                return "x" * len(ids)

            def encode(self, text, add_special_tokens=False):
                return [10] * len(text.encode("utf-8"))

        tok = _FakeTok()
        regen32 = cv5._message_variant(
            tok,
            {"token_ids": [10] * 32, "text": "x" * 32, "generated_tokens": 32, "stop_reason": "max_new_tokens", "sender_forward_calls": 2},
            token_limit=32, eos_token_ids=[99],
        )
        ms_regen = cv5._summarize_message_map({"c0": regen32})
        self.assertEqual(ms_regen["hit_generation_limit_rate"], 1.0)
        self.assertEqual(ms_regen["sender_body_stripped_rate"], 0.0)
        self.assertEqual(ms_regen["wire_bytes_truncated_rate"], 0.0)
        self.assertEqual(ms_regen["body_truncated_rate"], 1.0)

        tok_strip = cv5._message_variant(
            tok,
            {"token_ids": [10] * 40 + [99], "text": "x" * 40, "generated_tokens": 41, "stop_reason": "eos", "sender_forward_calls": 1},
            token_limit=32, eos_token_ids=[99],
        )
        ms_strip = cv5._summarize_message_map({"c0": tok_strip})
        self.assertEqual(ms_strip["hit_generation_limit_rate"], 0.0)
        self.assertEqual(ms_strip["sender_body_stripped_rate"], 1.0)
        self.assertEqual(ms_strip["wire_bytes_truncated_rate"], 0.0)

        byte_strip = cv5._message_variant(
            tok,
            {"token_ids": [10] * 20 + [99], "text": "a" * 600, "generated_tokens": 21, "stop_reason": "eos", "sender_forward_calls": 1},
            byte_limit=520, eos_token_ids=[99],
        )
        ms_byte = cv5._summarize_message_map({"c0": byte_strip})
        self.assertEqual(ms_byte["hit_generation_limit_rate"], 0.0)
        self.assertEqual(ms_byte["sender_body_stripped_rate"], 1.0)
        self.assertEqual(ms_byte["wire_bytes_truncated_rate"], 1.0)


class TestBatchedGenerationAndEvalCLI(unittest.TestCase):
    def test_generate_batch_early_eos_and_zero_padding_check(self) -> None:
        import torch

        class _FakeTok:
            def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return "<PROMPT>"

            def decode(self, ids, skip_special_tokens=True):
                return "|".join(str(i) for i in ids)

        class _FakeProc:
            def __init__(self, mask_val=1):
                self.tokenizer = _FakeTok()
                self._mask_val = mask_val

            def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return "<PROMPT>"

            def __call__(self, text, images, return_tensors="pt"):
                assert images == [[x] for x in ("img0", "img1")], images
                b = len(text)
                mask = torch.full((b, 3), self._mask_val, dtype=torch.long)
                if self._mask_val == 0:
                    mask[0, 0] = 0
                return {
                    "input_ids": torch.tensor([[10, 11, 12]] * b, dtype=torch.long),
                    "attention_mask": mask,
                }

        class _FakeInner:
            rope_deltas = 5

        class _FakeModel:
            def __init__(self):
                self.model = _FakeInner()
                self.last_kwargs = None

            def generate(self, **kwargs):
                self.last_kwargs = kwargs
                # Row 0 hits EOS (99) at index 1; Row 1 hits max_new_tokens (no EOS).
                return torch.tensor([
                    [10, 11, 12, 21, 99, 23, 24],
                    [10, 11, 12, 31, 32, 33, 34],
                ], dtype=torch.long)

        fm = _FakeModel()
        out = cv5._generate_batch_greedy_nocache(
            fm, _FakeProc(mask_val=1), ["img0", "img1"], "説明してください", 4, [99],
            sender_forward_calls=2, device="cpu",
        )
        self.assertIsNone(fm.model.rope_deltas)
        self.assertIsNone(fm.last_kwargs["cache"])
        self.assertTrue(fm.last_kwargs["use_cache"])
        self.assertFalse(fm.last_kwargs["do_sample"])
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0], {
            "prompt_tokens": 3, "generated_tokens": 2, "token_ids": [21, 99],
            "text": "21", "stop_reason": "eos", "sender_forward_calls": 2,
        })
        self.assertEqual(out[1], {
            "prompt_tokens": 3, "generated_tokens": 4, "token_ids": [31, 32, 33, 34],
            "text": "31|32|33|34", "stop_reason": "max_new_tokens", "sender_forward_calls": 2,
        })
        with self.assertRaises(ValueError):
            cv5._generate_batch_greedy_nocache(
                fm, _FakeProc(mask_val=0), ["img0", "img1"], "説明してください", 4, [99], device="cpu",
            )

    def test_payload_and_cli_batch_size_flags(self) -> None:
        s_ext = cv5.build_colab_payload_script(
            stage="extract-and-generate", model_key="gemma4_12b", model_dir="/m",
            manifest="/man.json", image_dir="/img", gen_batch_size=8, force_diagnostic=True,
        )
        self.assertIn("--gen-batch-size", s_ext)
        self.assertIn('"8"', s_ext)
        self.assertIn("--force-diagnostic", s_ext)
        s_tr = cv5.build_colab_payload_script(
            stage="train-and-eval", model_key="gemma4_12b", model_dir="/m",
            manifest="/man.json", image_dir="/img", eval_batch_size=16, gen_batch_size=4,
        )
        self.assertIn("--eval-batch-size", s_tr)
        self.assertIn('"16"', s_tr)
        self.assertIn("--gen-batch-size", s_tr)
        self.assertIn('"4"', s_tr)
        with self.assertRaises(SystemExit):
            cv5.main(["--stage", "emit-payload", "--gen-batch-size", "0"])
        with self.assertRaises(SystemExit):
            cv5.main(["--stage", "emit-payload", "--eval-batch-size", "-1"])

    def test_atomic_planned_batch_resume_ja_cache_invalidation_and_vram_enforcement(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        class _FakeTok:
            def decode(self, ids, skip_special_tokens=True):
                return "".join(chr(int(i)) for i in ids)

            def encode(self, text, add_special_tokens=False):
                return [ord(ch) for ch in text]

        class _FakeProc:
            def __init__(self):
                self.tokenizer = _FakeTok()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            orac = _make_oracle({f: "top_left" for f in cv5.FEATURES})
            train_entries = [
                {
                    "child_id": f"T_{i:02d}_c0", "parent_id": f"T_{i:02d}", "split": "train",
                    "stratum": "indoor", "tier": "tier2_moderate", "task": "controlled_768",
                    "resolution": 768, "image_sha256": f"{i + 1:064x}", "oracles": orac,
                }
                for i in range(4)
            ]
            dev_entries = [
                {
                    "child_id": f"D_{i:02d}_c0", "parent_id": f"D_{i:02d}", "split": "dev",
                    "stratum": "street", "tier": "tier2_moderate", "task": "controlled_768",
                    "resolution": 768, "image_sha256": f"{i + 20:064x}", "oracles": orac,
                }
                for i in range(4)
            ]
            man_p = root / "man.json"
            m_sha = cv5._write_json_lf(man_p, {"splits": {"train": train_entries, "dev": dev_entries}})
            cat = cv5.load_models_catalog()["gemma4_12b"]
            tail_ids = [int(x) for x in cat["post_image_tail_token_ids"]]
            spec = dict(cat, capture_layers_1based=[12, 24, 36, 48], hidden_size=8,
                        post_image_tail_token_ids=tail_ids,
                        grid_specs={"768": {"grid_hw": [2, 2], "valid_image_tokens": 4, "padding_image_tokens": 0, "cuts_4x4": [0, 1, 2], "cuts_2x2": [0, 1, 2]}})
            snap = {"limit_bytes": 40_000_000_000 * 85 // 100, "total_vram_bytes": 40_000_000_000, "sha256": cat["sha256"]}
            esig = cv5.env_signature()
            ph = cv5._prompt_hashes()
            cache_root = root / "cache" / "v5c_r9" / "gemma4_12b" / "controlled_768"
            sig_dir = cache_root / "signals"
            gen_dir = cache_root / "generations"
            sig_dir.mkdir(parents=True)
            gen_dir.mkdir(parents=True)

            # Pre-populate signals for all 8 entries.
            for e in train_entries + dev_entries:
                meta_m = {
                    "child_id": e["child_id"], "parent_id": e["parent_id"], "task": "controlled_768",
                    "image_sha256": e["image_sha256"], "model_key": "gemma4_12b", "revision": cat["revision"],
                    "layer_indices_1based": [12, 24, 36, 48], "tail_extraction_mode": "prompt_matched_v2",
                    "pre_norm_hook": True, "prompt_sha256": ph["post_image_tail"], "env_sig": esig,
                }
                sigs = {
                    k: torch.zeros(16, 8, dtype=torch.bfloat16)
                    for k in ("vision_input_4x4", "decoder_layer12_4x4", "decoder_layer24_4x4",
                              "decoder_layer36_4x4", "decoder_layer48_4x4", "decoder_4layer_2x2", "post_image_tail_4x4")
                }
                torch.save({"_meta_match": meta_m, "_extract_meta": {"tail_token_ids": tail_ids, "step_peak_reserved_bytes": 1_000}, **sigs}, sig_dir / f"{e['child_id']}.pt")

            # --- Part A (RC 5103905022): Simulate interrupted 4-item train batch (3 of 4 rows written) ---
            train_cids = [e["child_id"] for e in train_entries]
            dev_cids = [e["child_id"] for e in dev_entries]

            def _mk_gen_rec(txt: str, calls: int = 1):
                tids = [ord(c) for c in txt]
                return {"prompt_tokens": 2, "generated_tokens": len(tids), "token_ids": tids, "text": txt, "stop_reason": "eos", "sender_forward_calls": calls}

            partial_rows = [
                {
                    "gen_format_version": cv5.GEN_FORMAT_VERSION,
                    "gen_batch_size": 4, "actual_gen_batch_size": 4, "gen_batch_index": 0,
                    "gen_batch_child_ids": train_cids, "step_peak_reserved_bytes": 2_000,
                    "manifest_sha256": m_sha, "env_sig": esig, "prompt_hashes": ph,
                    "child_id": e["child_id"], "parent_id": e["parent_id"], "split": "train", "task": "controlled_768",
                    "image_sha256": e["image_sha256"], "model_key": "gemma4_12b", "revision": cat["revision"],
                    "free_ja": _mk_gen_rec("元の説明"), "structured_ja": _mk_gen_rec("構造の説明"),
                    "free_ja_regen_32": None, "free_ja_regen_256": None,
                    "structured_ja_regen_32": None, "structured_ja_regen_256": None,
                }
                for e in train_entries[:3]
            ]
            # Write a complete dev batch too so resume only needs the train batch.
            dev_rows = [
                {
                    "gen_format_version": cv5.GEN_FORMAT_VERSION,
                    "gen_batch_size": 4, "actual_gen_batch_size": 4, "gen_batch_index": 0,
                    "gen_batch_child_ids": dev_cids, "step_peak_reserved_bytes": 2_000,
                    "manifest_sha256": m_sha, "env_sig": esig, "prompt_hashes": ph,
                    "child_id": e["child_id"], "parent_id": e["parent_id"], "split": "dev", "task": "controlled_768",
                    "image_sha256": e["image_sha256"], "model_key": "gemma4_12b", "revision": cat["revision"],
                    "free_ja": _mk_gen_rec("元の説明"), "structured_ja": _mk_gen_rec("構造の説明"),
                    "free_ja_regen_32": _mk_gen_rec("短", 2), "free_ja_regen_256": _mk_gen_rec("中", 2),
                    "structured_ja_regen_32": _mk_gen_rec("構短", 2), "structured_ja_regen_256": _mk_gen_rec("構中", 2),
                }
                for e in dev_entries
            ]
            cv5._write_jsonl_lf_atomic(gen_dir / "messages.jsonl", partial_rows + dev_rows)
            seen_batch_lens: list[int] = []

            def _fake_gen_batch(model, processor, rgbs, prompt, max_new, eos_ids, *, sender_forward_calls=1, device="cuda"):
                seen_batch_lens.append(len(rgbs))
                return [_mk_gen_rec("再生成", sender_forward_calls) for _ in rgbs]

            fake_args_ext = SimpleNamespace(
                exp_id="v5c_r9", model_key="gemma4_12b", model_dir=str(root / "m"), models_json=cv5.DEFAULT_MODELS_JSON,
                manifest=man_p, image_dir=root / "img", out_dir=root / "out", cache_dir=root / "cache",
                task="controlled_768", splits=["train", "dev"], prereg_path=None, force_diagnostic=False,
                skip_shard_hash=True, gen_batch_size=4,
            )
            with patch.object(cv5, "_load_colab_model", return_value=(object(), _FakeProc(), snap, spec)), \
                 patch.object(cv5, "_eos_token_ids", return_value=[99]), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_generate_batch_greedy_nocache", side_effect=_fake_gen_batch), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                ext_res = cv5._run_extract_and_generate(fake_args_ext)

            self.assertEqual(seen_batch_lens, [4, 4])  # free_ja + structured_ja for ALL 4 train items
            self.assertEqual(ext_res["actual_gen_batch_sizes"], {"4": 8})
            all_lines = [json.loads(ln) for ln in (gen_dir / "messages.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(all_lines), 8)
            self.assertEqual(len({r["child_id"] for r in all_lines}), 8)
            for r in all_lines:
                self.assertEqual(r["actual_gen_batch_size"], 4)
                if r["split"] == "train":
                    self.assertEqual(r["gen_batch_child_ids"], train_cids)
                else:
                    self.assertEqual(r["gen_batch_child_ids"], dev_cids)

            # --- Part B (RC 5103905027 & RC 5103905030): JA cache invalidation + pre-save VRAM + peak aggregation ---
            eval_calls: list[str] = []

            def _fake_recs(subset):
                return [
                    {"child_id": e["child_id"], "parent_id": e["parent_id"], "stratum": e["stratum"],
                     "tier": e["tier"], "feature": f, "gold_quadrant": "top_left",
                     "score": 0.5, "p0_score": 0.5, "mean_shift_score": 0.5,
                     "strict_valid_score": 0.5, "strict_mean_shift_score": 0.5,
                     "flip_rate": 0.0, "pred_quadrant": "top_left",
                     "full_vocab_top1_is_valid": True, "full_vocab_valid_mass": 0.99}
                    for e in subset for f in cv5.FEATURES
                ]

            class _FakeBundle:
                def __init__(self, in_d):
                    self.in_d = in_d

            def _fake_train(model, processor, sym_ids, slot_id, n_slots, in_dim, tr_e, dv_e, tr_s, dv_s, **kw):
                eval_calls.append(f"train_{in_dim}_{len(tr_e)}")
                return _FakeBundle(in_dim), {"epochs_run": 1, "in_dim": in_dim}

            def _fake_ser(b):
                return {"in_d": b.in_d}

            def _fake_deser(sb, device="cuda"):
                return _FakeBundle(sb["in_d"])

            def _fake_apply(b, smap, **kw):
                return {cid: torch.zeros(16, 8, dtype=torch.bfloat16) for cid in smap}

            def _fake_eval_recv(model, processor, sym_ids, slot_id, n_slots, subset, emb_map, batch_size=1):
                eval_calls.append(f"recv_{len(subset)}")
                return _fake_recs(subset)

            def _fake_eval_txt(model, processor, sym_ids, subset, prefixes, batch_size=1):
                first_p = next(iter(prefixes.values()))
                eval_calls.append("txt_none" if first_p == "" else f"txt_{first_p[:20]}")
                return _fake_recs(subset), [10] * len(subset)

            def _fake_mean_emb(model, processor, text, device="cuda"):
                eval_calls.append("mean_emb")
                return torch.zeros(16, 8, dtype=torch.bfloat16)

            def _fake_probe(tr_x, tr_e, tg_x, tg_e):
                return {"overall_argmax_accuracy": 0.5}

            fake_args_tr = SimpleNamespace(
                exp_id="v5c_r9", model_key="gemma4_12b", model_dir=str(root / "m"), models_json=cv5.DEFAULT_MODELS_JSON,
                manifest=man_p, out_dir=root / "out", cache_dir=root / "cache",
                task="controlled_768", split="dev", prereg_path=None, force_diagnostic=False,
                skip_shard_hash=True, eval_batch_size=1, gen_batch_size=4, num_adopted_pairs=1,
            )

            def _run_tr(vram_val=24_000_000_000, vram_side_effect=None):
                eval_calls.clear()
                orig_sched = cv5._receiver_input_schedule_signature
                vpatch = patch.object(cv5, "_check_vram", side_effect=vram_side_effect) if vram_side_effect else patch.object(cv5, "_check_vram", return_value=vram_val)
                with patch.object(cv5, "_load_colab_model", return_value=(object(), _FakeProc(), snap, spec)), \
                     patch.object(cv5, "_receiver_input_schedule_signature", side_effect=lambda *a, **k: orig_sched(*a, allow_stub_tokenizer=True, **k)), \
                     patch.object(cv5, "_check_answer_tokens", return_value=[1, 2, 3, 4]), \
                     patch.object(cv5, "_eos_token_ids", return_value=[99]), \
                     patch.object(cv5, "_select_slot_token_id", return_value=5), \
                     patch.object(cv5, "train_linear_adapter", side_effect=_fake_train), \
                     patch.object(cv5, "_serialize_bundle", side_effect=_fake_ser), \
                     patch.object(cv5, "_deserialize_bundle", side_effect=_fake_deser), \
                     patch.object(cv5, "_apply_adapter_map", side_effect=_fake_apply), \
                     patch.object(cv5, "_eval_receiver_embeds", side_effect=_fake_eval_recv), \
                     patch.object(cv5, "_eval_text_prompts_records", side_effect=_fake_eval_txt), \
                     patch.object(cv5, "_compute_text_mean_embed", side_effect=_fake_mean_emb), \
                     patch.object(cv5, "fit_train_pca_quant_codec", return_value={"k_dim": 32, "n_slots": 16, "d_dim": 8, "mu": np.zeros(8, np.float32), "sd": np.ones(8, np.float32), "basis": np.zeros((32, 8), np.float32)}), \
                     patch.object(cv5, "apply_pca_quant_codec", side_effect=lambda arr, c: (np.zeros((arr.shape[0], 16, c["k_dim"]), np.float32), arr, [b"x" * cv5.EXPECTED_QUANT_PACKET_BYTES[c["k_dim"]]] * arr.shape[0], {"recon_mse": 0.0, "mean_cosine": 1.0})), \
                     patch.object(cv5, "fit_and_eval_linear_probe", side_effect=_fake_probe), \
                     vpatch, \
                     patch("torch.cuda.empty_cache"):
                    return cv5._run_train_and_eval(fake_args_tr)

            # First: over-limit step raises RuntimeError BEFORE writing s1 checkpoint or adapters.pt.
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                with self.assertRaises(RuntimeError):
                    _run_tr(vram_side_effect=RuntimeError("VRAM exceeded"))
            ckpt_dir = cache_root / "arm_ckpts_dev"
            self.assertFalse((ckpt_dir / "s1_decoder_layer12_4x4.pt").exists())
            self.assertFalse((cache_root / "adapters_gemma4_12b_controlled_768.pt").exists())

            # Full clean dev run with high legal peak 30_000_000_000.
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                res1 = _run_tr(vram_val=30_000_000_000)
            self.assertEqual(res1["peak_reserved_bytes"], 30_000_000_000)
            self.assertTrue((ckpt_dir / "s3_free_ja_256.json").is_file())
            self.assertTrue((ckpt_dir / "s4_free_ja_256_embed_linear.pt").is_file())

            # Over-limit specifically before saving adapters.pt must prevent writing adapters.pt.
            adapter_p = cache_root / "adapters_gemma4_12b_controlled_768.pt"
            adapter_p.unlink()

            def _fail_on_adapters(limit_bytes, label):
                if label.endswith("_adapters"):
                    raise RuntimeError("VRAM exceeded before adapters")
                return 24_000_000_000

            with patch.object(cv5, "QUANT_DIMS", (32,)):
                with self.assertRaisesRegex(RuntimeError, "adapters"):
                    _run_tr(vram_side_effect=_fail_on_adapters)
            self.assertFalse(adapter_p.exists())

            # Identical rerun with lower live peak 24_000_000_000 reuses ALL checkpoints and reports 30_000_000_000!
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                res2 = _run_tr(vram_val=24_000_000_000)
            self.assertEqual(eval_calls, [])
            self.assertEqual(res2["peak_reserved_bytes"], 30_000_000_000)

            # Modify free_ja text and token_ids in messages.jsonl -> invalidates ONLY s3_free_ja_{lim/bytes} & s4_free_ja_256_embed_linear.
            rows_mod = [json.loads(ln) for ln in (gen_dir / "messages.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            for r in rows_mod:
                if r["split"] == "dev":
                    r["free_ja"] = _mk_gen_rec("変更後の説明テキスト")
            cv5._write_jsonl_lf_atomic(gen_dir / "messages.jsonl", rows_mod)
            s3_struct_mtime = (ckpt_dir / "s3_structured_ja_256.json").stat().st_mtime_ns
            s4_struct_mtime = (ckpt_dir / "s4_structured_ja_256_embed_linear.pt").stat().st_mtime_ns
            s1_mtime = (ckpt_dir / "s1_decoder_layer12_4x4.pt").stat().st_mtime_ns
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                _run_tr(vram_val=24_000_000_000)
            self.assertEqual((ckpt_dir / "s3_structured_ja_256.json").stat().st_mtime_ns, s3_struct_mtime)
            self.assertEqual((ckpt_dir / "s4_structured_ja_256_embed_linear.pt").stat().st_mtime_ns, s4_struct_mtime)
            self.assertEqual((ckpt_dir / "s1_decoder_layer12_4x4.pt").stat().st_mtime_ns, s1_mtime)
            self.assertIn("mean_emb", eval_calls)
            self.assertEqual(sum(1 for c in eval_calls if c.startswith("txt_送信者")), 6)  # 4 token limits + 2 byte budgets for free_ja

            # Bumping JA_SCORER_VERSION invalidates and recomputes s3_* while reusing s1/s2.
            s1_mtime2 = (ckpt_dir / "s1_decoder_layer12_4x4.pt").stat().st_mtime_ns
            with patch.object(cv5, "QUANT_DIMS", (32,)), patch.object(cv5, "JA_SCORER_VERSION", "ja_winner_recovery_v7"):
                _run_tr(vram_val=24_000_000_000)
            self.assertEqual((ckpt_dir / "s1_decoder_layer12_4x4.pt").stat().st_mtime_ns, s1_mtime2)
            self.assertEqual(sum(1 for c in eval_calls if c.startswith("txt_送信者")), len(cv5.JA_ARM_NAMES))

            # Round 1 (Astra P2-2 / Fable P3-5): mutating FEATURE_JA or JA_SENDER_HEADER invalidates s3*/s4* hashes & cache.
            orig_b = cv5.FEATURE_JA["brightness"]
            with patch.dict(cv5.FEATURE_JA, {"brightness": "変更後の明るさ（輝度平均）"}):
                cm_old = cv5._build_arm_ckpt_meta(
                    env_sig=esig, manifest_sha256=m_sha, model_key="gemma4_12b", task="controlled_768",
                    revision=cat["revision"], split_mode="dev", prereg_sha256=None, adapters_sha256=None,
                    eval_batch_size=1, recv_bs=4, gen_batch_size=4,
                )
                s3_before = json.loads((ckpt_dir / "s3_free_ja_256.json").read_text(encoding="utf-8"))
                s4_before = torch.load(ckpt_dir / "s4_free_ja_256_embed_linear.pt", map_location="cpu", weights_only=True)
                self.assertNotEqual(cm_old["question_bank_sha256"], s3_before["ckpt_meta"]["question_bank_sha256"])
                with patch.object(cv5, "QUANT_DIMS", (32,)):
                    _run_tr(vram_val=24_000_000_000)
                s3_after = json.loads((ckpt_dir / "s3_free_ja_256.json").read_text(encoding="utf-8"))
                s4_after = torch.load(ckpt_dir / "s4_free_ja_256_embed_linear.pt", map_location="cpu", weights_only=True)
                self.assertNotEqual(s3_after["ja_arm_input_sha256"], s3_before["ja_arm_input_sha256"])
                self.assertNotEqual(s4_after["ja_embed_input_sha256"], s4_before["ja_embed_input_sha256"])
                self.assertIn("mean_emb", eval_calls)
            self.assertEqual(cv5.FEATURE_JA["brightness"], orig_b)
            # Re-run clean to refresh cache under original FEATURE_JA, then mutate JA_SENDER_HEADER.
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                _run_tr(vram_val=24_000_000_000)
            s1_mtime3 = (ckpt_dir / "s1_decoder_layer12_4x4.pt").stat().st_mtime_ns
            s3_hdr_before = json.loads((ckpt_dir / "s3_free_ja_256.json").read_text(encoding="utf-8"))["ja_arm_input_sha256"]
            with patch.object(cv5, "QUANT_DIMS", (32,)), patch.object(cv5, "JA_SENDER_HEADER", "説明ヘッダー変更:\n"):
                _run_tr(vram_val=24_000_000_000)
            self.assertEqual((ckpt_dir / "s1_decoder_layer12_4x4.pt").stat().st_mtime_ns, s1_mtime3)
            s3_hdr_after = json.loads((ckpt_dir / "s3_free_ja_256.json").read_text(encoding="utf-8"))["ja_arm_input_sha256"]
            self.assertNotEqual(s3_hdr_after, s3_hdr_before)
            self.assertEqual(sum(1 for c in eval_calls if c.startswith("txt_説明ヘッダー")), len(cv5.JA_ARM_NAMES))

            # Re-run clean under default header before step_peak / H1 / H2 tests.
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                _run_tr(vram_val=24_000_000_000)

            # H1: changing POST_IMAGE_TAIL_PROMPT + regenerating signals & messages prompt_hashes invalidates s2_post_image_tail_4x4.pt.
            s2_pit_path = ckpt_dir / "s2_post_image_tail_4x4.pt"
            s2_pit_obj = torch.load(s2_pit_path, map_location="cpu", weights_only=True)
            for r in s2_pit_obj["linear"]:
                r["score"] = 0.0
            torch.save(s2_pit_obj, s2_pit_path)
            orig_gen_for_h1 = (gen_dir / "messages.jsonl").read_bytes()
            with patch.object(cv5, "POST_IMAGE_TAIL_PROMPT", "別プロンプトで各領域の特徴を把握してください。"):
                new_ph = cv5._prompt_hashes()
                new_pit_sha = new_ph["post_image_tail"]
                self.assertNotEqual(new_pit_sha, ph["post_image_tail"])
                rows_h1 = [json.loads(ln) for ln in orig_gen_for_h1.decode("utf-8").splitlines() if ln.strip()]
                for r in rows_h1:
                    r["prompt_hashes"] = new_ph
                cv5._write_jsonl_lf_atomic(gen_dir / "messages.jsonl", rows_h1)
                for e in train_entries + dev_entries:
                    sp_p = sig_dir / f"{e['child_id']}.pt"
                    so = torch.load(sp_p, map_location="cpu", weights_only=True)
                    so["_meta_match"]["prompt_sha256"] = new_pit_sha
                    torch.save(so, sp_p)
                with patch.object(cv5, "QUANT_DIMS", (32,)):
                    res_h1 = _run_tr(vram_val=24_000_000_000)
                self.assertEqual(res_h1["arm_summaries_dev"]["post_image_tail_4x4_linear"]["accuracy"], 0.5)
                s2_pit_after = torch.load(s2_pit_path, map_location="cpu", weights_only=True)
                self.assertEqual(s2_pit_after["ckpt_meta"]["post_image_tail_sha256"], new_pit_sha)
            # Restore original prompt_sha256 on signals & messages.jsonl and refresh cache.
            (gen_dir / "messages.jsonl").write_bytes(orig_gen_for_h1)
            for e in train_entries + dev_entries:
                sp_p = sig_dir / f"{e['child_id']}.pt"
                so = torch.load(sp_p, map_location="cpu", weights_only=True)
                so["_meta_match"]["prompt_sha256"] = ph["post_image_tail"]
                torch.save(so, sp_p)
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                _run_tr(vram_val=24_000_000_000)

            # H2: direct train-and-eval resume rejects missing (ValueError) and over-limit (RuntimeError)
            # step_peak_reserved_bytes for BOTH messages.jsonl and signals/*.pt.
            orig_gen_bytes = (gen_dir / "messages.jsonl").read_bytes()
            rows_good = [json.loads(ln) for ln in orig_gen_bytes.decode("utf-8").splitlines() if ln.strip()]
            # (a) messages.jsonl missing step_peak_reserved_bytes
            rows_miss = [dict(r) for r in rows_good]
            rows_miss[0].pop("step_peak_reserved_bytes", None)
            cv5._write_jsonl_lf_atomic(gen_dir / "messages.jsonl", rows_miss)
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                with self.assertRaisesRegex(ValueError, "regenerate messages.jsonl"):
                    _run_tr(vram_val=24_000_000_000)
            # (b) messages.jsonl limit_bytes + 1
            rows_over = [dict(r) for r in rows_good]
            rows_over[0]["step_peak_reserved_bytes"] = snap["limit_bytes"] + 1
            cv5._write_jsonl_lf_atomic(gen_dir / "messages.jsonl", rows_over)
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                with self.assertRaises(RuntimeError):
                    _run_tr(vram_val=24_000_000_000)
            (gen_dir / "messages.jsonl").write_bytes(orig_gen_bytes)
            # (c) signal .pt missing step_peak_reserved_bytes
            sig_chk_p = sig_dir / f"{train_entries[0]['child_id']}.pt"
            sig_chk_orig = sig_chk_p.read_bytes()
            sig_miss = torch.load(sig_chk_p, map_location="cpu", weights_only=True)
            sig_miss["_extract_meta"].pop("step_peak_reserved_bytes", None)
            torch.save(sig_miss, sig_chk_p)
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                with self.assertRaisesRegex(ValueError, "regenerate signals"):
                    _run_tr(vram_val=24_000_000_000)
            # (d) signal .pt limit_bytes + 1
            sig_over = torch.load(sig_chk_p, map_location="cpu", weights_only=True)
            sig_over["_extract_meta"]["step_peak_reserved_bytes"] = snap["limit_bytes"] + 1
            torch.save(sig_over, sig_chk_p)
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                with self.assertRaises(RuntimeError):
                    _run_tr(vram_val=24_000_000_000)
            sig_chk_p.write_bytes(sig_chk_orig)

            # Round 1 (Astra P2-4 / Fable P3-4): missing step_peak_reserved_bytes recomputes cleanly in s1 and s3.
            s1_path = ckpt_dir / "s1_decoder_layer12_4x4.pt"
            s1_obj = torch.load(s1_path, map_location="cpu", weights_only=True)
            del s1_obj["step_peak_reserved_bytes"]
            torch.save(s1_obj, s1_path)
            s3_path = ckpt_dir / "s3_free_ja_256.json"
            s3_obj = json.loads(s3_path.read_text(encoding="utf-8"))
            del s3_obj["step_peak_reserved_bytes"]
            cv5._write_json_lf(s3_path, s3_obj)
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                _run_tr(vram_val=25_000_000_000)
            self.assertEqual(torch.load(s1_path, map_location="cpu", weights_only=True)["step_peak_reserved_bytes"], 25_000_000_000)
            self.assertEqual(json.loads(s3_path.read_text(encoding="utf-8"))["step_peak_reserved_bytes"], 25_000_000_000)

            # Checkpoint with step_peak_reserved_bytes > limit_bytes raises RuntimeError on resume.
            s1_obj = torch.load(s1_path, map_location="cpu", weights_only=True)
            s1_obj["step_peak_reserved_bytes"] = snap["limit_bytes"] + 1
            torch.save(s1_obj, s1_path)
            with patch.object(cv5, "QUANT_DIMS", (32,)):
                with self.assertRaises(RuntimeError):
                    _run_tr(vram_val=24_000_000_000)

            # Round 1 (Astra P2-3 / Fable P2-1 / Fable P3-3 / Astra P2-4):
            # (a) Truncated final JSON line recovers cleanly and re-runs full 4-item batch;
            # (b) pre-existing gen_batch_size=1 rows are preserved when running --gen-batch-size 4;
            # (c) missing step_peak_reserved_bytes in cached signal .pt & messages.jsonl recomputes cleanly.
            legacy_bs1_row = {
                "gen_format_version": cv5.GEN_FORMAT_VERSION,
                "gen_batch_size": 1, "actual_gen_batch_size": 1, "gen_batch_index": 0,
                "gen_batch_child_ids": [train_entries[0]["child_id"]],
                "manifest_sha256": m_sha, "env_sig": esig, "prompt_hashes": ph,
                "child_id": train_entries[0]["child_id"], "parent_id": train_entries[0]["parent_id"],
                "split": "train", "task": "controlled_768", "image_sha256": train_entries[0]["image_sha256"],
                "model_key": "gemma4_12b", "revision": cat["revision"],
                "free_ja": _mk_gen_rec("bs1保存済み"), "structured_ja": _mk_gen_rec("bs1構造"),
                "free_ja_regen_32": None, "free_ja_regen_256": None,
                "structured_ja_regen_32": None, "structured_ja_regen_256": None,
            }
            dev_no_peak = [dict(r) for r in dev_rows]
            for r in dev_no_peak:
                r.pop("step_peak_reserved_bytes", None)
            (gen_dir / "messages.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in [legacy_bs1_row, *partial_rows, *dev_no_peak])
                + "\n{\"child_id\": \"T_03_c0\", \"trunc",
                encoding="utf-8",
            )
            sig0_path = sig_dir / f"{train_entries[0]['child_id']}.pt"
            sig0_obj = torch.load(sig0_path, map_location="cpu", weights_only=True)
            sig0_obj["_extract_meta"].pop("step_peak_reserved_bytes", None)
            torch.save(sig0_obj, sig0_path)
            seen_batch_lens.clear()
            sig_extract_calls = []

            def _fake_extract_sigs(model, processor, batch, layer_indices, grid_spec):
                sig_extract_calls.append(1)
                return (
                    {
                        k: torch.zeros(16, 8, dtype=torch.bfloat16)
                        for k in ("vision_input_4x4", "decoder_layer12_4x4", "decoder_layer24_4x4",
                                  "decoder_layer36_4x4", "decoder_layer48_4x4", "decoder_4layer_2x2", "post_image_tail_4x4")
                    },
                    {"tail_token_ids": tail_ids},
                )

            with patch.object(cv5, "_load_colab_model", return_value=(object(), _FakeProc(), snap, spec)), \
                 patch.object(cv5, "_eos_token_ids", return_value=[99]), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_sender_signals", side_effect=_fake_extract_sigs), \
                 patch.object(cv5, "_generate_batch_greedy_nocache", side_effect=_fake_gen_batch), \
                 patch.object(cv5, "_check_vram", return_value=21_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                cv5._run_extract_and_generate(fake_args_ext)

            self.assertEqual(len(sig_extract_calls), 1)
            self.assertEqual(
                torch.load(sig0_path, map_location="cpu", weights_only=True)["_extract_meta"]["step_peak_reserved_bytes"],
                21_000_000_000,
            )
            # Full train batch (2 prompts) + full dev batch (6 prompts), all size 4.
            self.assertEqual(seen_batch_lens, [4, 4, 4, 4, 4, 4, 4, 4])
            final_rows = [json.loads(ln) for ln in (gen_dir / "messages.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(final_rows), 9)  # 1 preserved bs=1 row + 8 bs=4 rows
            self.assertEqual(sum(1 for r in final_rows if r["gen_batch_size"] == 1 and r["free_ja"]["text"] == "bs1保存済み"), 1)
            bs4_rows = [r for r in final_rows if r["gen_batch_size"] == 4]
            self.assertEqual(len(bs4_rows), 8)
            self.assertEqual(len({r["child_id"] for r in bs4_rows}), 8)
            self.assertTrue(all(r["step_peak_reserved_bytes"] == 21_000_000_000 for r in bs4_rows))

            # Round 2 (Astra R2 #2 / Fable R2 P3-1): truncated incomplete UTF-8 tail bytes recover cleanly.
            valid_dev_bytes = "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in bs4_rows if r["split"] == "dev"
            ).encode("utf-8")
            (gen_dir / "messages.jsonl").write_bytes(valid_dev_bytes + b'{"child_id":"P_003_c0","text":"\xe3\x81')
            seen_batch_lens.clear()
            with patch.object(cv5, "_load_colab_model", return_value=(object(), _FakeProc(), snap, spec)), \
                 patch.object(cv5, "_eos_token_ids", return_value=[99]), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_generate_batch_greedy_nocache", side_effect=_fake_gen_batch), \
                 patch.object(cv5, "_check_vram", return_value=21_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                cv5._run_extract_and_generate(fake_args_ext)
            self.assertEqual(seen_batch_lens, [4, 4])  # full train batch re-run; dev reused

            # Round 2 (Astra R2 #3): [None, None, None, limit + 1] raises RuntimeError before regeneration overwrites it.
            mixed_peak_rows = [dict(r) for r in bs4_rows if r["split"] == "train"]
            for i in range(3):
                mixed_peak_rows[i].pop("step_peak_reserved_bytes", None)
            mixed_peak_rows[3]["step_peak_reserved_bytes"] = snap["limit_bytes"] + 1
            mixed_raw = ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed_peak_rows)).encode("utf-8")
            (gen_dir / "messages.jsonl").write_bytes(mixed_raw)
            seen_batch_lens.clear()
            with patch.object(cv5, "_load_colab_model", return_value=(object(), _FakeProc(), snap, spec)), \
                 patch.object(cv5, "_eos_token_ids", return_value=[99]), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_generate_batch_greedy_nocache", side_effect=_fake_gen_batch), \
                 patch.object(cv5, "_check_vram", return_value=21_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                with self.assertRaises(RuntimeError):
                    cv5._run_extract_and_generate(fake_args_ext)
            self.assertEqual(seen_batch_lens, [])
            self.assertEqual((gen_dir / "messages.jsonl").read_bytes(), mixed_raw)

            # Round 2 (Astra R2 #4): changing _regen_prompt changes _prompt_hashes(), invalidates old rows, and triggers regen.
            cv5._write_jsonl_lf_atomic(gen_dir / "messages.jsonl", bs4_rows)
            old_ph = cv5._prompt_hashes()
            with patch.object(cv5, "_regen_prompt", side_effect=lambda lim, bp: f"別文言{lim}、{bp}"):
                new_ph = cv5._prompt_hashes()
                self.assertNotEqual(new_ph["free_ja_regen_32"], old_ph["free_ja_regen_32"])
                self.assertNotEqual(new_ph["structured_ja_regen_256"], old_ph["structured_ja_regen_256"])
                self.assertFalse(cv5._gen_row_matches_context(
                    bs4_rows[0], manifest_sha=m_sha, model_key="gemma4_12b", revision=cat["revision"],
                    task="controlled_768", prompt_hashes=new_ph, esig=esig, expected_entry=train_entries[0],
                    gen_batch_size=4,
                ))
                seen_batch_lens.clear()
                with patch.object(cv5, "_load_colab_model", return_value=(object(), _FakeProc(), snap, spec)), \
                     patch.object(cv5, "_eos_token_ids", return_value=[99]), \
                     patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                     patch.object(cv5, "_generate_batch_greedy_nocache", side_effect=_fake_gen_batch), \
                     patch.object(cv5, "_check_vram", return_value=21_000_000_000), \
                     patch("torch.cuda.empty_cache"):
                    cv5._run_extract_and_generate(fake_args_ext)
                self.assertEqual(seen_batch_lens, [4, 4, 4, 4, 4, 4, 4, 4])


class TestBottleneckCompareHarness(unittest.TestCase):
    def test_derangement_ridge_table_formatting_and_cli_helpers(self) -> None:
        # 128-image 43/43/42 cross-parent, cross-stratum bijective derangement.
        strata = (["indoor"] * 43) + (["street"] * 43) + (["nature"] * 42)
        entries = [
            {"child_id": f"E_{i:03d}_c0", "parent_id": f"E_{i:03d}", "split": "v5_eval", "stratum": st}
            for i, st in enumerate(strata)
        ]
        d1 = cv5.build_cross_parent_derangement_map(entries, seed=cv5.DERANGEMENT_SEED)
        d2 = cv5.build_cross_parent_derangement_map(entries, seed=cv5.DERANGEMENT_SEED)
        self.assertEqual(d1, d2)
        ids = {e["child_id"] for e in entries}
        parent_of = {e["child_id"]: e["parent_id"] for e in entries}
        stratum_of = {e["child_id"]: e["stratum"] for e in entries}
        self.assertEqual(set(d1.keys()), ids)
        self.assertEqual(set(d1.values()), ids)
        for cid, dcid in d1.items():
            self.assertNotEqual(cid, dcid)
            self.assertNotEqual(parent_of[cid], parent_of[dcid])
            self.assertNotEqual(stratum_of[cid], stratum_of[dcid])

        with self.assertRaises(RuntimeError):
            cv5.build_cross_parent_derangement_map([
                {"child_id": "a", "parent_id": "P", "stratum": "s"},
                {"child_id": "b", "parent_id": "P", "stratum": "s"},
                {"child_id": "c", "parent_id": "Q", "stratum": "s"},
            ])

        # Ridge predictor matches fit_and_eval_linear_probe and table formatter does not clamp.
        rng = np.random.default_rng(19)
        y = rng.uniform(-0.8, 0.8, size=(32, 16))
        w = rng.normal(size=(16, 12))
        x = y @ w
        tr_e = []
        sig_m = {}
        for i in range(32):
            orac = {}
            for fi, f in enumerate(cv5.FEATURES):
                vals = {q: float(y[i, fi * 4 + qi]) for qi, q in enumerate(cv5.QUADRANTS)}
                orac[f] = {"values": vals, "argmax": max(cv5.QUADRANTS, key=lambda q: vals[q]), "tie": False, "top1_minus_top2": 0.1}
            cid = f"T_{i:02d}_c0"
            tr_e.append({"child_id": cid, "parent_id": f"T_{i:02d}", "stratum": "indoor", "oracles": orac})
            sig_m[cid] = x[i].reshape(1, 12)
        pred_obj = cv5.fit_train_ridge_predictor(
            {e["child_id"]: sig_m[e["child_id"]] for e in tr_e[:24]}, tr_e[:24], ridge_alpha=0.1,
        )
        preds = cv5.predict_ridge_values(pred_obj, {e["child_id"]: sig_m[e["child_id"]] for e in tr_e[24:]})
        _, r_met = cv5._summarize_ridge_records_and_metrics(preds, tr_e[24:])
        probe_ref = cv5.fit_and_eval_linear_probe(x[:24], tr_e[:24], x[24:], tr_e[24:], ridge_alpha=0.1)
        self.assertAlmostEqual(r_met["overall_argmax_accuracy"], probe_ref["overall_argmax_accuracy"], places=12)
        self.assertAlmostEqual(
            r_met["overall_mae"],
            sum(probe_ref["per_feature_mae"].values()) / len(cv5.FEATURES),
            places=12,
        )
        # No clamping: > 1.0 and < -1.0 preserved, half-even 6-decimal formatting.
        raw_vals = {f: {q: (1.2345675 if q == "top_left" else (-1.25 if q == "bottom_right" else 0.0)) for q in cv5.QUADRANTS} for f in cv5.FEATURES}
        txt, rnd = cv5.build_numeric_table_text_from_values(raw_vals)
        self.assertIn("+1.234568", txt)
        self.assertIn("-1.250000", txt)
        self.assertEqual(rnd["redness"]["top_left"], 1.234568)
        self.assertEqual(rnd["redness"]["bottom_right"], -1.25)

        script = cv5.build_colab_payload_script(
            stage="bottleneck-compare", model_key="gemma4_12b", model_dir="/m",
            manifest="/man.json", image_dir="/img", split="dev", derangement_seed=1234,
        )
        self.assertIn("bottleneck-compare", script)
        self.assertIn("--derangement-seed", script)
        self.assertIn('"1234"', script)
        ext_bn_script = cv5.build_colab_payload_script(
            stage="extract-and-generate", model_key="gemma4_12b", model_dir="/m",
            manifest="/man.json", image_dir="/img", splits=("v5_eval",),
            prereq_mode="bottleneck", derangement_seed=1234,
        )
        self.assertIn("--prereq-mode", ext_bn_script)
        self.assertIn('"bottleneck"', ext_bn_script)
        self.assertIn("--derangement-seed", ext_bn_script)
        self.assertIn('"1234"', ext_bn_script)

    def test_bottleneck_compare_end_to_end_cpu_and_verify(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        class _FakeTok:
            def decode(self, ids, skip_special_tokens=True):
                return "".join(chr(int(i)) for i in ids)

            def encode(self, text, add_special_tokens=False):
                return [ord(ch) for ch in text]

        class _FakeProc:
            def __init__(self):
                self.tokenizer = _FakeTok()

        def _mk_entries(split, count, base_idx):
            strata = ("indoor", "street", "nature")
            out = []
            for i in range(count):
                q_cycle = cv5.QUADRANTS[(base_idx + i) % 4]
                orac = _make_oracle({f: cv5.QUADRANTS[(base_idx + i + fi) % 4] for fi, f in enumerate(cv5.FEATURES)})
                out.append({
                    "child_id": f"{split[0].upper()}_{i:02d}_c0",
                    "parent_id": f"{split[0].upper()}_{i:02d}",
                    "split": split,
                    "stratum": strata[i % 3],
                    "tier": cv5.TIERS[i % 3],
                    "task": "controlled_768",
                    "resolution": 768,
                    "image_sha256": f"{base_idx + i + 1:064x}",
                    "oracles": orac,
                })
            return out

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_e = _mk_entries("train", 6, 0)
            dev_e = _mk_entries("dev", 6, 10)
            eval_e = _mk_entries("v5_eval", 6, 20)
            man_p = root / "man.json"
            m_sha = cv5._write_json_lf(man_p, {"splits": {"train": train_e, "dev": dev_e, "v5_eval": eval_e}})
            cat = cv5.load_models_catalog()["gemma4_12b"]
            tail_ids = [int(x) for x in cat["post_image_tail_token_ids"]]
            spec = dict(cat, capture_layers_1based=[12, 24, 36, 48], hidden_size=8, post_image_tail_token_ids=tail_ids)
            snap = {"limit_bytes": 40_000_000_000 * 85 // 100, "total_vram_bytes": 40_000_000_000, "sha256": cat["sha256"]}
            esig = cv5.env_signature()
            ph = cv5._prompt_hashes()

            exp_id = "v5c_bn_test"
            out_model = root / "out" / exp_id / "gemma4_12b"
            out_task = out_model / "controlled_768"
            cache_root = root / "cache" / exp_id / "gemma4_12b" / "controlled_768"
            sig_dir = cache_root / "signals"
            gen_dir = cache_root / "generations"
            sig_dir.mkdir(parents=True)
            gen_dir.mkdir(parents=True)

            sc_sha = cv5._write_json_lf(out_model / "dev_start_check.json", {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": exp_id, "model_key": "gemma4_12b", "manifest_sha256": m_sha,
                "tasks": {"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": True}},
            })

            rng = np.random.default_rng(11)
            for idx, e in enumerate(train_e + dev_e + eval_e):
                meta_m = {
                    "child_id": e["child_id"], "parent_id": e["parent_id"], "task": "controlled_768",
                    "image_sha256": e["image_sha256"], "model_key": "gemma4_12b", "revision": cat["revision"],
                    "layer_indices_1based": [12, 24, 36, 48], "tail_extraction_mode": "prompt_matched_v2",
                    "pre_norm_hook": True, "prompt_sha256": ph["post_image_tail"], "env_sig": esig,
                }
                sigs = {
                    "vision_input_4x4": torch.from_numpy(rng.normal(size=(16, 8)).astype(np.float32)).to(torch.bfloat16),
                    "decoder_layer12_4x4": torch.from_numpy(rng.normal(size=(16, 8)).astype(np.float32)).to(torch.bfloat16),
                }
                torch.save(
                    {"_meta_match": meta_m, "_extract_meta": {"tail_token_ids": tail_ids, "step_peak_reserved_bytes": 1_000}, **sigs},
                    sig_dir / f"{e['child_id']}.pt",
                )

            def _mk_gen_rec(txt):
                tids = [ord(c) for c in txt]
                return {"prompt_tokens": 2, "generated_tokens": len(tids), "token_ids": tids, "text": txt, "stop_reason": "eos", "sender_forward_calls": 1}

            gen_rows = [
                {
                    "gen_format_version": cv5.GEN_FORMAT_VERSION, "gen_batch_size": 1, "actual_gen_batch_size": 1,
                    "gen_batch_index": i, "gen_batch_child_ids": [e["child_id"]], "step_peak_reserved_bytes": 2_000,
                    "manifest_sha256": m_sha, "env_sig": esig, "prompt_hashes": ph,
                    "child_id": e["child_id"], "parent_id": e["parent_id"], "split": e["split"], "task": "controlled_768",
                    "image_sha256": e["image_sha256"], "model_key": "gemma4_12b", "revision": cat["revision"],
                    "free_ja": _mk_gen_rec("自由説明"),
                    "structured_ja": _mk_gen_rec("最も明るいのは左上です。"),
                }
                for i, e in enumerate(train_e + dev_e + eval_e)
            ]
            cv5._write_jsonl_lf_atomic(gen_dir / "messages.jsonl", gen_rows)

            def _fake_eval_recs(subset, *, include_shift_details=False):
                out = []
                for e in subset:
                    for f in cv5.FEATURES:
                        gold = e["oracles"][f]["argmax"]
                        vec = [1.0 if cv5.QUADRANTS[j] == gold else 0.0 for j in range(4)]
                        shift_logits = [vec[p:] + vec[:p] for p in range(4)]
                        deb = cv5.score_cyclic_shifts(
                            shift_logits, gold, shift_top1_valid=[True] * 4,
                            include_shift_details=include_shift_details,
                        )
                        out.append({
                            "child_id": e["child_id"], "parent_id": e["parent_id"], "stratum": e["stratum"],
                            "tier": e.get("tier"), "feature": f, "gold_quadrant": gold,
                            "full_vocab_top1_is_valid": True, "full_vocab_valid_mass": 0.99,
                            **deb,
                        })
                return out

            class _FakeBundle:
                def __init__(self, in_d):
                    self.in_d = in_d

            orig_sched_bn = cv5._receiver_input_schedule_signature
            common_patches = (
                patch.object(cv5, "_load_colab_model", return_value=(object(), _FakeProc(), snap, spec)),
                patch.object(cv5, "_check_answer_tokens", return_value=[1, 2, 3, 4]),
                patch.object(cv5, "_eos_token_ids", return_value=[99]),
                patch.object(cv5, "_select_slot_token_id", return_value=5),
                patch.object(cv5, "train_linear_adapter", side_effect=lambda *a, **k: (_FakeBundle(8), {"epochs_run": 1})),
                patch.object(cv5, "_serialize_bundle", side_effect=lambda b: {"in_d": b.in_d}),
                patch.object(cv5, "_deserialize_bundle", side_effect=lambda sb, device="cuda": _FakeBundle(sb["in_d"])),
                patch.object(cv5, "_apply_adapter_map", side_effect=lambda b, smap, **k: {cid: torch.zeros(16, 8, dtype=torch.bfloat16) for cid in smap}),
                patch.object(cv5, "_eval_receiver_embeds", side_effect=lambda m, p, s, sl, ns, sub, em, batch_size=4, include_shift_details=False: _fake_eval_recs(sub, include_shift_details=include_shift_details)),
                patch.object(cv5, "_eval_text_prompts_records", side_effect=lambda m, p, s, sub, pref, batch_size=1, include_shift_details=False: (_fake_eval_recs(sub, include_shift_details=include_shift_details), [20] * (len(sub) * 16))),
                patch.object(cv5, "_check_vram", return_value=20_000_000_000),
                patch("torch.cuda.empty_cache"),
                patch.object(cv5, "_receiver_input_schedule_signature", side_effect=lambda *a, **k: orig_sched_bn(*a, allow_stub_tokenizer=True, **k)),
            )

            # 1) dev run
            args_dev = SimpleNamespace(
                exp_id=exp_id, model_key="gemma4_12b", model_dir=str(root / "m"), models_json=cv5.DEFAULT_MODELS_JSON,
                manifest=man_p, out_dir=root / "out", cache_dir=root / "cache",
                task="controlled_768", split="dev", prereg_path=None, force_diagnostic=False,
                skip_shard_hash=True, eval_batch_size=4, gen_batch_size=1,
                derangement_seed=cv5.DERANGEMENT_SEED, ridge_alpha=1.0,
            )
            with common_patches[0], common_patches[1], common_patches[2], common_patches[3], \
                 common_patches[4], common_patches[5], common_patches[6], common_patches[7], \
                 common_patches[8], common_patches[9], common_patches[10], common_patches[11], \
                 common_patches[12]:
                dev_doc = cv5._run_bottleneck_compare(args_dev)
            self.assertFalse(dev_doc["gate_verdict_allowed"])
            dev_sel_p = out_task / "dev_bottleneck_selection.json"
            self.assertTrue(dev_sel_p.is_file())
            dev_sel_sha = cv5._sha256_file(dev_sel_p)

            # 2) print-derangement-sha pure CPU CLI
            der_info = cv5.main([
                "--stage", "print-derangement-sha", "--manifest", str(man_p),
                "--task", "controlled_768", "--split", "v5_eval",
            ], return_result=True)
            der_sha = der_info["derangement_map_sha256"]

            # 3) Write prereg markdown binding all frozen hashes/parameters
            pr_p = root / "prereg_bn.md"
            pr_lines = [
                f"manifest_sha256={m_sha}",
                f"dev_start_check_sha256={sc_sha}",
                f"dev_bottleneck_selection_sha256={dev_sel_sha}",
                f"adapters_sha256={dev_doc['adapters_sha256']}",
                f"ridge_probe_sha256={dev_doc['ridge_probe_sha256']}",
                f"derangement_seed={cv5.DERANGEMENT_SEED}",
                f"derangement_map_sha256={der_sha}",
                f"rounding_rule={cv5.BOTTLENECK_ROUNDING_RULE}",
                f"bonferroni_m={cv5.BOTTLENECK_BONFERRONI_M}",
                "ridge_alpha=1.0",
                "gen_batch_size=1",
                "eval_batch_size=4",
                *cv5.BOTTLENECK_PRIMARY_ARMS,
            ]
            pr_p.write_bytes(("\n".join(pr_lines) + "\n").encode("utf-8"))

            # 4a) Prereg parameter mismatch checks (ridge_alpha, gen_batch_size, eval_batch_size)
            for kw_bad, rx_err in (
                ({"ridge_alpha": 2.0}, "ridge_alpha"),
                ({"gen_batch_size": 4}, "gen_batch_size"),
                ({"eval_batch_size": 1}, "eval_batch_size"),
            ):
                with self.assertRaisesRegex(ValueError, rx_err):
                    cv5._check_bottleneck_eval_prereqs(
                        out_dir=out_task, exp_out_model_dir=out_model,
                        adapter_path=cache_root / "adapters_bottleneck_gemma4_12b_controlled_768.pt",
                        ridge_path=cache_root / "ridge_probe_gemma4_12b_controlled_768.pt",
                        manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768",
                        prereg_path_arg=pr_p, derangement_seed=cv5.DERANGEMENT_SEED,
                        derangement_map_sha256=der_sha, exp_id=exp_id, **kw_bad,
                    )

            # 4) Reject missing dev_start_check.json even with force_diagnostic=True
            sc_backup = (out_model / "dev_start_check.json").read_bytes()
            (out_model / "dev_start_check.json").unlink()
            with self.assertRaises(RuntimeError):
                cv5._check_bottleneck_eval_prereqs(
                    out_dir=out_task, exp_out_model_dir=out_model,
                    adapter_path=cache_root / "adapters_bottleneck_gemma4_12b_controlled_768.pt",
                    ridge_path=cache_root / "ridge_probe_gemma4_12b_controlled_768.pt",
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768",
                    prereg_path_arg=pr_p, derangement_seed=cv5.DERANGEMENT_SEED,
                    derangement_map_sha256=der_sha, exp_id=exp_id, force_diagnostic=True,
                )
            (out_model / "dev_start_check.json").write_bytes(sc_backup)

            # 4b) extract-and-generate --splits v5_eval --prereq-mode bottleneck rejects incomplete prereg before loading model
            bad_pr_p = root / "prereg_bn_incomplete.md"
            bad_pr_p.write_bytes(("\n".join(pr_lines[:-3]) + "\n").encode("utf-8"))
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                with self.assertRaisesRegex(ValueError, "missing from preregistration"):
                    cv5.main([
                        "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--splits", "v5_eval",
                        "--prereq-mode", "bottleneck", "--prereg-path", str(bad_pr_p),
                    ], return_result=True)

            # 4c) extract-and-generate --splits v5_eval --prereq-mode bottleneck passes with complete prereg
            def _fake_extract_bn(m, p, b, li, gs):
                return (
                    {
                        "vision_input_4x4": torch.from_numpy(rng.normal(size=(16, 8)).astype(np.float32)).to(torch.bfloat16),
                        "decoder_layer12_4x4": torch.from_numpy(rng.normal(size=(16, 8)).astype(np.float32)).to(torch.bfloat16),
                    },
                    {"tail_token_ids": tail_ids},
                )

            def _fake_gen_bn(m, p, rgb, prompt, max_new, eos_ids, *, sender_forward_calls=1):
                txt = "最も明るいのは左上です。"
                tids = [ord(c) for c in txt]
                return {"prompt_tokens": 2, "generated_tokens": len(tids), "token_ids": tids, "text": txt, "stop_reason": "eos", "sender_forward_calls": sender_forward_calls}

            with common_patches[0], common_patches[2], common_patches[10], common_patches[11], \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_sender_signals", side_effect=_fake_extract_bn), \
                 patch.object(cv5, "_generate_one_greedy_nocache", side_effect=_fake_gen_bn):
                ext_ev_res = cv5.main([
                    "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "v5_eval",
                    "--prereq-mode", "bottleneck", "--prereg-path", str(pr_p), "--skip-shard-hash",
                ], return_result=True)
            self.assertEqual(ext_ev_res["splits"], ["v5_eval"])
            self.assertEqual(ext_ev_res["prereg_sha256"], cv5._sha256_file(pr_p))

            # 5) v5_eval run + auto-dispatched verify_colab_summary
            args_ev = SimpleNamespace(**dict(vars(args_dev), split="v5_eval", prereg_path=pr_p))
            with common_patches[0], common_patches[1], common_patches[2], common_patches[3], \
                 common_patches[4], common_patches[5], common_patches[6], common_patches[7], \
                 common_patches[8], common_patches[9], common_patches[10], common_patches[11], \
                 common_patches[12]:
                ev_sum = cv5._run_bottleneck_compare(args_ev)
            self.assertEqual(ev_sum["schema_version"], cv5.BOTTLENECK_SCHEMA_VERSION)
            self.assertFalse(ev_sum["gate_verdict_allowed"])
            self.assertEqual(len(ev_sum["bootstrap"]["differences"]), 10)
            sum_p = out_task / "summary.json"
            v_res = cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            self.assertTrue(v_res["verified"])
            self.assertEqual(v_res["schema_version"], cv5.BOTTLENECK_SCHEMA_VERSION)
            self.assertEqual(v_res["m_bonferroni"], 10)

            # Astra R2 P1-1: mismatched or missing prereg_sha256 on v5_eval signal .pt rejected during bottleneck-compare
            bn_sig_p = cache_root / "signals" / f"{eval_e[0]['child_id']}.pt"
            orig_bn_sig = bn_sig_p.read_bytes()
            bn_obj_bad = torch.load(bn_sig_p, map_location="cpu", weights_only=True)
            bn_obj_bad["_meta_match"]["prereg_sha256"] = "0" * 64
            torch.save(bn_obj_bad, bn_sig_p)
            with common_patches[0], common_patches[1], common_patches[2], common_patches[3], \
                 common_patches[10], common_patches[11], common_patches[12]:
                with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                    cv5._run_bottleneck_compare(args_ev)
            bn_obj_miss = torch.load(bn_sig_p, map_location="cpu", weights_only=True)
            bn_obj_miss["_meta_match"].pop("prereg_sha256", None)
            torch.save(bn_obj_miss, bn_sig_p)
            with common_patches[0], common_patches[1], common_patches[2], common_patches[3], \
                 common_patches[10], common_patches[11], common_patches[12]:
                with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                    cv5._run_bottleneck_compare(args_ev)
            bn_sig_p.write_bytes(orig_bn_sig)

            # 6) Check pure LF on all outputs
            for fname in ("summary.json", "eval_parents.csv", "message_stats.json", "transmitted_messages_eval.json", "dev_bottleneck_selection.json"):
                self.assertNotIn(b"\r", (out_task / fname).read_bytes(), fname)

            # 7) Tamper checks: rounding flip count mismatch & wire_utf8_bytes mismatch & wrong derangement_map_sha256
            orig_sum_bytes = sum_p.read_bytes()
            bad_s1 = json.loads(orig_sum_bytes.decode("utf-8"))
            bad_s1["stage_drop_diagnostics"]["rounding_argmax_changed_questions"] += 1
            cv5._write_json_lf(sum_p, bad_s1)
            with self.assertRaisesRegex(ValueError, "rounding_argmax_changed_questions"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            sum_p.write_bytes(orig_sum_bytes)

            trans_p = out_task / "transmitted_messages_eval.json"
            orig_tr_bytes = trans_p.read_bytes()
            bad_tr = json.loads(orig_tr_bytes.decode("utf-8"))
            bad_tr["images"][0]["structured_ja_2048"]["wire_utf8_bytes"] += 1
            new_tr_sha = cv5._write_json_lf(trans_p, bad_tr)
            bad_s2 = json.loads(orig_sum_bytes.decode("utf-8"))
            bad_s2["transmitted_messages_sha256"] = new_tr_sha
            cv5._write_json_lf(sum_p, bad_s2)
            with self.assertRaisesRegex(ValueError, "wire_utf8_bytes"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            trans_p.write_bytes(orig_tr_bytes)
            sum_p.write_bytes(orig_sum_bytes)

            bad_s3 = json.loads(orig_sum_bytes.decode("utf-8"))
            bad_s3["derangement_map_sha256"] = "0" * 64
            cv5._write_json_lf(sum_p, bad_s3)
            with self.assertRaisesRegex(ValueError, "derangement_map_sha256"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            sum_p.write_bytes(orig_sum_bytes)

            # 7b) Round 1 Astra P1-2 + Fable #2 comprehensive tamper checks:
            for mut_fn, rx_err in (
                (lambda d: d["arms"]["none_text"].__setitem__("accuracy", 0.0), "accuracy mismatch"),
                (lambda d: d.__setitem__("dev_start_check_sha256", "bad"), "dev_start_check_sha256"),
                (lambda d: d.__setitem__("ridge_alpha", 99.0), "ridge_alpha"),
                (lambda d: d.__setitem__("eval_batch_size", 1), "eval_batch_size"),
                (lambda d: d.__setitem__("gen_batch_size", 2), "gen_batch_size"),
                (lambda d: d["loo_donor_expectation"]["layer12_predicted_table_to_b"].__setitem__("mean_loo_expectation_empirical", 0.5), "loo_donor_expectation"),
            ):
                bad_s = json.loads(orig_sum_bytes.decode("utf-8"))
                mut_fn(bad_s)
                cv5._write_json_lf(sum_p, bad_s)
                with self.assertRaisesRegex(ValueError, rx_err):
                    cv5.verify_colab_summary(sum_p, manifest_path=man_p)
                sum_p.write_bytes(orig_sum_bytes)

            # Tamper raw_predicted_values inside transmitted_messages_eval.json
            bad_tr_rv = json.loads(orig_tr_bytes.decode("utf-8"))
            bad_tr_rv["images"][0]["raw_predicted_values"]["redness"]["top_left"] += 0.5
            new_rv_sha = cv5._write_json_lf(trans_p, bad_tr_rv)
            bad_s_rv = json.loads(orig_sum_bytes.decode("utf-8"))
            bad_s_rv["transmitted_messages_sha256"] = new_rv_sha
            cv5._write_json_lf(sum_p, bad_s_rv)
            with self.assertRaisesRegex(ValueError, "rounded_predicted_values mismatch"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            trans_p.write_bytes(orig_tr_bytes)
            sum_p.write_bytes(orig_sum_bytes)

            # Tamper per_question score inside transmitted_messages_eval.json
            bad_tr_pq = json.loads(orig_tr_bytes.decode("utf-8"))
            bad_tr_pq["images"][0]["per_question"]["redness"]["none_text"]["score"] = 0.0
            bad_tr_pq["images"][0]["per_question"]["redness"]["none_text"]["shift_scores"][0] = 0.0
            new_pq_sha = cv5._write_json_lf(trans_p, bad_tr_pq)
            bad_s_pq = json.loads(orig_sum_bytes.decode("utf-8"))
            bad_s_pq["transmitted_messages_sha256"] = new_pq_sha
            cv5._write_json_lf(sum_p, bad_s_pq)
            with self.assertRaisesRegex(ValueError, "shift_scores"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            trans_p.write_bytes(orig_tr_bytes)
            sum_p.write_bytes(orig_sum_bytes)

            # Tamper message_stats.json
            msg_p = out_task / "message_stats.json"
            orig_ms_bytes = msg_p.read_bytes()
            bad_ms = json.loads(orig_ms_bytes.decode("utf-8"))
            bad_ms["message_stats"]["structured_ja_2048"]["mean_wire_utf8_bytes"] += 1.0
            new_ms_sha = cv5._write_json_lf(msg_p, bad_ms)
            bad_s_ms = json.loads(orig_sum_bytes.decode("utf-8"))
            bad_s_ms["message_stats_sha256"] = new_ms_sha
            cv5._write_json_lf(sum_p, bad_s_ms)
            with self.assertRaisesRegex(ValueError, "message_stats.structured_ja_2048"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            msg_p.write_bytes(orig_ms_bytes)
            sum_p.write_bytes(orig_sum_bytes)

            # 7c) Round 2 Delta closing tamper tests (Fable B2 + Astra #1 + ridge_alpha trailing boundary):
            ex_p = out_task / "extract_summary_v5_eval.json"
            orig_ex_bytes = ex_p.read_bytes()
            ex_p.unlink()
            bad_s_ex = json.loads(orig_sum_bytes.decode("utf-8"))
            bad_s_ex.pop("gen_batch_size", None)
            cv5._write_json_lf(sum_p, bad_s_ex)
            with self.assertRaisesRegex(ValueError, "extract_summary_v5_eval.json is missing"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            ex_p.write_bytes(orig_ex_bytes)
            sum_p.write_bytes(orig_sum_bytes)

            bad_s_loo = json.loads(orig_sum_bytes.decode("utf-8"))
            del bad_s_loo["loo_donor_expectation"]
            cv5._write_json_lf(sum_p, bad_s_loo)
            with self.assertRaisesRegex(ValueError, "loo_donor_expectation"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            sum_p.write_bytes(orig_sum_bytes)

            bad_s_aux = json.loads(orig_sum_bytes.decode("utf-8"))
            del bad_s_aux["arms"]["vision_input_4x4_linear"]
            cv5._write_json_lf(sum_p, bad_s_aux)
            with self.assertRaisesRegex(ValueError, "vision_input_4x4_linear"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            sum_p.write_bytes(orig_sum_bytes)

            orig_pr_bytes = pr_p.read_bytes()
            pr_bad_alpha = orig_pr_bytes.decode("utf-8").replace("ridge_alpha=1.0", "ridge_alpha=1.5で").encode("utf-8")
            pr_p.write_bytes(pr_bad_alpha)
            bad_s_al = json.loads(orig_sum_bytes.decode("utf-8"))
            bad_s_al["prereg_sha256"] = cv5._sha256_bytes(pr_bad_alpha)
            cv5._write_json_lf(sum_p, bad_s_al)
            with self.assertRaisesRegex(ValueError, "1.5"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            pr_p.write_bytes(orig_pr_bytes)
            sum_p.write_bytes(orig_sum_bytes)

            # 8) H2 on bottleneck-compare: missing step_peak_reserved_bytes in signal cache rejected
            sig0_p = sig_dir / f"{eval_e[0]['child_id']}.pt"
            sig0_obj = torch.load(sig0_p, map_location="cpu", weights_only=True)
            sig0_obj["_extract_meta"].pop("step_peak_reserved_bytes", None)
            torch.save(sig0_obj, sig0_p)
            with common_patches[0], common_patches[1], common_patches[2], common_patches[3], \
                 common_patches[10], common_patches[11]:
                with self.assertRaisesRegex(ValueError, "regenerate signals"):
                    cv5._run_bottleneck_compare(args_ev)

    def test_load_png_verified_cross_os_rgb_sha_fallback(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arr = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
            img = Image.fromarray(arr, mode="RGB")
            p_fast = root / "fast.png"
            p_max = root / "max.png"
            p_mod = root / "mod.png"
            img.save(p_fast, format="PNG", compress_level=1)
            img.save(p_max, format="PNG", compress_level=9)
            sha_fast = cv5._sha256_file(p_fast)
            sha_max = cv5._sha256_file(p_max)
            self.assertNotEqual(sha_fast, sha_max)
            rgb_sha = cv5._sha256_bytes(img.tobytes())

            entry_rgb = {
                "child_id": "C_001_c0", "task": "controlled_768", "resolution": 32,
                "image_filename": "max.png", "image_sha256": sha_fast, "rgb_sha256": rgb_sha,
            }
            loaded = cv5._load_png_verified(root, entry_rgb)
            self.assertEqual(cv5._sha256_bytes(loaded.tobytes()), rgb_sha)

            # Missing rgb_sha256 must reject file_sha != image_sha256.
            entry_no_rgb = dict(entry_rgb, rgb_sha256=None)
            with self.assertRaisesRegex(ValueError, "Image SHA-256 mismatch"):
                cv5._load_png_verified(root, entry_no_rgb)

            # Single-pixel modification must fail even when rgb_sha256 is set.
            arr_mod = arr.copy()
            arr_mod[0, 0, 0] ^= 1
            Image.fromarray(arr_mod, mode="RGB").save(p_mod, format="PNG", compress_level=9)
            entry_mod = dict(entry_rgb, image_filename="mod.png")
            with self.assertRaisesRegex(ValueError, "RGB SHA-256 mismatch"):
                cv5._load_png_verified(root, entry_mod)
            # Even if file_sha matches image_sha256, mismatched rgb_sha256 is rejected.
            entry_mod_filematch = dict(entry_mod, image_sha256=cv5._sha256_file(p_mod))
            with self.assertRaisesRegex(ValueError, "RGB SHA-256 mismatch"):
                cv5._load_png_verified(root, entry_mod_filematch)


class TestPR5ReviewFixesAndPR6ReceiverInput(unittest.TestCase):
    def _make_stub_chat_proc(self):
        class _ChatTok:
            pad_token_id = 0
            eos_token_id = 1
            bos_token_id = 2
            unk_token_id = -1
            all_special_ids = [0, 1, 2, 3, 4, 5]

            def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return f"<BOS>{chat[0]['content']}<EOS>"

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                import re as _re
                parts = _re.findall(r"\s+|[^\s]+", text)
                out: list[int] = []
                for p in parts:
                    h = sum((idx + 1) * ord(ch) for idx, ch in enumerate(p))
                    out.append(15 + (h % 45))
                return out

            def decode(self, ids, skip_special_tokens: bool = True) -> str:
                return "".join(f"t{int(i)}" for i in ids)

            def convert_tokens_to_ids(self, tok: str) -> int:
                return -1

        class _ChatProc:
            def __init__(self):
                self.tokenizer = _ChatTok()

            def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return self.tokenizer.apply_chat_template(
                    chat, tokenize=tokenize, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking
                )

        return _ChatProc()

    def _mk_split_entries(self, split: str, count: int, base_idx: int, task: str = "controlled_768"):
        strata = ("indoor", "street", "nature")
        out = []
        for i in range(count):
            orac = _make_oracle({f: cv5.QUADRANTS[(base_idx + i + fi) % 4] for fi, f in enumerate(cv5.FEATURES)})
            out.append({
                "child_id": f"{split[0].upper()}_{i:02d}_c0",
                "parent_id": f"{split[0].upper()}_{i:02d}",
                "split": split,
                "stratum": strata[i % 3],
                "tier": cv5.TIERS[i % 3],
                "task": task,
                "resolution": 768,
                "image_sha256": f"{base_idx + i + 1:064x}",
                "oracles": orac,
            })
        return out

    def test_qwen_layer16_end_to_end_and_invalid_layer_failfast(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_e = self._mk_split_entries("train", 2, 0)
            dev_e = self._mk_split_entries("dev", 2, 10)
            eval_e = self._mk_split_entries("v5_eval", 2, 20)
            man_p = root / "man_q.json"
            m_sha = cv5._write_json_lf(man_p, {"splits": {"train": train_e, "dev": dev_e, "v5_eval": eval_e}})
            cat_q = cv5.load_models_catalog()["qwen38_27b"]
            tail_ids = [int(x) for x in cat_q["post_image_tail_token_ids"]]
            spec_q = dict(cat_q, capture_layers_1based=[16, 32, 48, 64], hidden_size=8, post_image_tail_token_ids=tail_ids)
            snap_q = {"limit_bytes": 80_000_000_000 * 85 // 100, "total_vram_bytes": 80_000_000_000, "sha256": cat_q["sha256"]}

            bspec_q = cv5._bottleneck_arm_spec_for_spec(spec_q, "qwen38_27b")
            self.assertEqual(bspec_q["reference_layer_1based"], 16)
            self.assertEqual(bspec_q["reference_signal_key"], "decoder_layer16_4x4")
            self.assertIn("layer16_probe_direct_argmax", bspec_q["primary_arms"])
            self.assertIn("decoder_layer16_4x4_linear", bspec_q["primary_arms"])
            for bad_layers in ([], [True, 16], [0, 16], "16"):
                with self.assertRaises(ValueError):
                    cv5._bottleneck_arm_spec_for_spec({"capture_layers_1based": bad_layers}, "bad_m")

            # Fail fast before loading model when catalog capture_layers_1based is invalid.
            bad_cat_p = root / "bad_models.json"
            cv5._write_json_lf(bad_cat_p, {"qwen38_27b": dict(cat_q, capture_layers_1based=[])})
            for pm in ("bottleneck", "receiver-input"):
                with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                    with self.assertRaises(ValueError):
                        cv5.main([
                            "--stage", "extract-and-generate", "--model-key", "qwen38_27b",
                            "--model-dir", str(root / "m"), "--models-json", str(bad_cat_p),
                            "--manifest", str(man_p), "--image-dir", str(root / "img"),
                            "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                            "--splits", "train", "dev", "--prereq-mode", pm,
                        ], return_result=True)

            exp_id = "v5c_q16"
            out_model = root / "out" / exp_id / "qwen38_27b"
            out_task = out_model / "controlled_768"
            out_task.mkdir(parents=True)
            sc_sha = cv5._write_json_lf(out_model / "dev_start_check.json", {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": exp_id, "model_key": "qwen38_27b", "manifest_sha256": m_sha,
                "tasks": {"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": True}},
            })

            proc = self._make_stub_chat_proc()
            rng = np.random.default_rng(23)

            def _fake_extract(model, processor, batch, layer_indices, grid_spec):
                return (
                    {
                        k: torch.from_numpy(rng.normal(size=(16, 8)).astype(np.float32)).to(torch.bfloat16)
                        for k in ("vision_input_4x4", "decoder_layer16_4x4", "decoder_layer32_4x4",
                                  "decoder_layer48_4x4", "decoder_layer64_4x4", "decoder_4layer_2x2", "post_image_tail_4x4")
                    },
                    {"tail_token_ids": tail_ids},
                )

            def _fake_gen(model, processor, rgb, prompt, max_new, eos_ids, *, sender_forward_calls=1):
                txt = "最も明るいのは左上です。"
                tids = proc.tokenizer.encode(txt)
                return {"prompt_tokens": 2, "generated_tokens": len(tids), "token_ids": tids, "text": txt, "stop_reason": "eos", "sender_forward_calls": sender_forward_calls}

            def _fake_eval_recs(subset, *, include_shift_details=False):
                out = []
                for e in subset:
                    for f in cv5.FEATURES:
                        gold = e["oracles"][f]["argmax"]
                        vec = [1.0 if cv5.QUADRANTS[j] == gold else 0.0 for j in range(4)]
                        shift_logits = [vec[p:] + vec[:p] for p in range(4)]
                        deb = cv5.score_cyclic_shifts(
                            shift_logits, gold, shift_top1_valid=[True] * 4,
                            include_shift_details=include_shift_details,
                        )
                        out.append({
                            "child_id": e["child_id"], "parent_id": e["parent_id"], "stratum": e["stratum"],
                            "tier": e.get("tier"), "feature": f, "gold_quadrant": gold,
                            "full_vocab_top1_is_valid": True, "full_vocab_valid_mass": 0.99,
                            **deb,
                        })
                return out

            class _FakeBundle:
                def __init__(self, in_d):
                    self.in_d = in_d

            class _FakeModelCfg:
                config = SimpleNamespace(image_token_id=3, video_token_id=4)

            common = (
                patch.object(cv5, "_load_colab_model", return_value=(_FakeModelCfg(), proc, snap_q, spec_q)),
                patch.object(cv5, "_check_answer_tokens", return_value=[32, 33, 34, 35]),
                patch.object(cv5, "_eos_token_ids", return_value=[1]),
                patch.object(cv5, "_select_slot_token_id", return_value=10),
                patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"),
                patch.object(cv5, "_encode_image_batch", return_value={}),
                patch.object(cv5, "extract_sender_signals", side_effect=_fake_extract),
                patch.object(cv5, "_generate_one_greedy_nocache", side_effect=_fake_gen),
                patch.object(cv5, "train_linear_adapter", side_effect=lambda *a, **k: (_FakeBundle(8), {"epochs_run": 1})),
                patch.object(cv5, "_serialize_bundle", side_effect=lambda b: {"in_d": b.in_d}),
                patch.object(cv5, "_deserialize_bundle", side_effect=lambda sb, device="cuda": _FakeBundle(sb["in_d"])),
                patch.object(cv5, "_apply_adapter_map", side_effect=lambda b, smap, **k: {cid: torch.zeros(16, 8, dtype=torch.bfloat16) for cid in smap}),
                patch.object(cv5, "_eval_receiver_embeds", side_effect=lambda m, p, s, sl, ns, sub, em, batch_size=4, include_shift_details=False: _fake_eval_recs(sub, include_shift_details=include_shift_details)),
                patch.object(cv5, "_eval_text_prompts_records", side_effect=lambda m, p, s, sub, pref, batch_size=1, include_shift_details=False: (_fake_eval_recs(sub, include_shift_details=include_shift_details), [20] * (len(sub) * 16))),
                patch.object(cv5, "_check_vram", return_value=40_000_000_000),
                patch("torch.cuda.empty_cache"),
            )
            with common[0], common[2], common[4], common[5], common[6], common[7], common[14], common[15]:
                cv5.main([
                    "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "qwen38_27b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "train", "dev", "--prereq-mode", "bottleneck", "--skip-shard-hash",
                ], return_result=True)
            with common[0], common[1], common[2], common[3], common[8], common[9], common[10], common[11], common[12], common[13], common[14], common[15]:
                dev_doc = cv5.main([
                    "--stage", "bottleneck-compare", "--exp-id", exp_id, "--model-key", "qwen38_27b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--split", "dev", "--eval-batch-size", "2", "--skip-shard-hash",
                ], return_result=True)
            self.assertEqual(dev_doc["reference_layer_1based"], 16)
            self.assertEqual(dev_doc["reference_signal_key"], "decoder_layer16_4x4")
            self.assertIn("decoder_layer16_4x4_linear", dev_doc["arm_summaries_dev"])
            der_sha = cv5.main([
                "--stage", "print-derangement-sha", "--manifest", str(man_p), "--task", "controlled_768", "--split", "v5_eval",
            ], return_result=True)["derangement_map_sha256"]
            pr_p = root / "prereg_q16.md"
            pr_lines = [
                f"manifest_sha256={m_sha}",
                f"dev_start_check_sha256={sc_sha}",
                f"dev_bottleneck_selection_sha256={cv5._sha256_file(out_task / 'dev_bottleneck_selection.json')}",
                f"adapters_sha256={dev_doc['adapters_sha256']}",
                f"ridge_probe_sha256={dev_doc['ridge_probe_sha256']}",
                f"derangement_seed={cv5.DERANGEMENT_SEED}",
                f"derangement_map_sha256={der_sha}",
                f"rounding_rule={cv5.BOTTLENECK_ROUNDING_RULE}",
                f"bonferroni_m={cv5.BOTTLENECK_BONFERRONI_M}",
                "ridge_alpha=1.0",
                "gen_batch_size=1",
                "eval_batch_size=2",
                *bspec_q["primary_arms"],
            ]
            pr_p.write_bytes(("\n".join(pr_lines) + "\n").encode("utf-8"))

            # RC 5108257990 (1): missing eval_batch_size during extract-and-generate --splits v5_eval --prereq-mode bottleneck
            pr_no_ebs = root / "prereg_no_ebs.md"
            pr_no_ebs.write_bytes(("\n".join(ln for ln in pr_lines if not ln.startswith("eval_batch_size=")) + "\n").encode("utf-8"))
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                with self.assertRaisesRegex(ValueError, "eval_batch_size"):
                    cv5.main([
                        "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "qwen38_27b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--splits", "v5_eval",
                        "--prereq-mode", "bottleneck", "--prereg-path", str(pr_no_ebs),
                    ], return_result=True)

            with common[0], common[2], common[4], common[5], common[6], common[7], common[14], common[15]:
                cv5.main([
                    "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "qwen38_27b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "v5_eval",
                    "--prereq-mode", "bottleneck", "--prereg-path", str(pr_p), "--skip-shard-hash",
                ], return_result=True)

            # RC 5108257990 (2): modifying prereg after v5_eval extraction before bottleneck-compare --split v5_eval
            orig_pr_bytes = pr_p.read_bytes()
            pr_p.write_bytes(orig_pr_bytes + b"\n# post-extract tamper\n")
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                    cv5.main([
                        "--stage", "bottleneck-compare", "--exp-id", exp_id, "--model-key", "qwen38_27b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--split", "v5_eval", "--eval-batch-size", "2",
                        "--prereg-path", str(pr_p), "--skip-shard-hash",
                    ], return_result=True)
            pr_p.write_bytes(orig_pr_bytes)

            with common[0], common[1], common[2], common[3], common[8], common[9], common[10], common[11], common[12], common[13], common[14], common[15]:
                ev_sum = cv5.main([
                    "--stage", "bottleneck-compare", "--exp-id", exp_id, "--model-key", "qwen38_27b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--split", "v5_eval", "--eval-batch-size", "2",
                    "--prereg-path", str(pr_p), "--skip-shard-hash",
                ], return_result=True)
            self.assertEqual(ev_sum["reference_layer_1based"], 16)
            self.assertEqual(ev_sum["reference_signal_key"], "decoder_layer16_4x4")
            sum_p = out_task / "summary.json"
            v_res = cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            self.assertTrue(v_res["verified"])

            # RC 5108257990 (3): tampering extract_summary_v5_eval.json["prereg_sha256"] -> "0"*64 rejected
            ex_p = out_task / "extract_summary_v5_eval.json"
            orig_ex = ex_p.read_bytes()
            ex_bad = json.loads(orig_ex.decode("utf-8"))
            ex_bad["prereg_sha256"] = "0" * 64
            cv5._write_json_lf(ex_p, ex_bad)
            with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            ex_p.write_bytes(orig_ex)

            # RC 5108257993 (a): deleting zero-score arm entries from per_question[feat] rejected
            trans_p = out_task / "transmitted_messages_eval.json"
            orig_tx = trans_p.read_bytes()
            orig_sum = sum_p.read_bytes()
            bad_tx_del = json.loads(orig_tx.decode("utf-8"))
            del bad_tx_del["images"][0]["per_question"]["redness"]["none_text"]
            new_tx_sha = cv5._write_json_lf(trans_p, bad_tx_del)
            bad_sum_del = json.loads(orig_sum.decode("utf-8"))
            bad_sum_del["transmitted_messages_sha256"] = new_tx_sha
            cv5._write_json_lf(sum_p, bad_sum_del)
            with self.assertRaisesRegex(ValueError, "arm keys mismatch"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            trans_p.write_bytes(orig_tx)
            sum_p.write_bytes(orig_sum)

            # RC 5108257993 (b): setting pred_quadrant = gold while leaving score=0.0, tied=False rejected
            bad_tx_sc = json.loads(orig_tx.decode("utf-8"))
            gold_q = bad_tx_sc["images"][0]["per_question"]["redness"]["gold_quadrant"]
            ent = bad_tx_sc["images"][0]["per_question"]["redness"]["none_text"]
            ent["pred_quadrant"] = gold_q
            ent["score"] = 0.0
            ent["tied"] = False
            new_tx_sha2 = cv5._write_json_lf(trans_p, bad_tx_sc)
            bad_sum_sc = json.loads(orig_sum.decode("utf-8"))
            bad_sum_sc["transmitted_messages_sha256"] = new_tx_sha
            cv5._write_json_lf(sum_p, bad_sum_sc)
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            trans_p.write_bytes(orig_tx)
            sum_p.write_bytes(orig_sum)

            # Confirm avg_logit_winners is returned by score_cyclic_shifts
            sc_out = cv5.score_cyclic_shifts([[1.0, 0.0, 0.0, 0.0]] * 4, "top_left", include_shift_details=True)
            self.assertIn("avg_logit_winners", sc_out)
            self.assertEqual(sc_out["avg_logit_winners"], ["top_left", "top_right", "bottom_left", "bottom_right"])

    def test_receiver_schedule_signature_mutation_invalidates_warm_cache(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_e = self._mk_split_entries("train", 2, 0)
            dev_e = self._mk_split_entries("dev", 2, 10)
            man_p = root / "man.json"
            m_sha = cv5._write_json_lf(man_p, {"splits": {"train": train_e, "dev": dev_e}})
            cat = cv5.load_models_catalog()["gemma4_12b"]
            tail_ids = [int(x) for x in cat["post_image_tail_token_ids"]]
            spec = dict(cat, capture_layers_1based=[12, 24, 36, 48], hidden_size=8, post_image_tail_token_ids=tail_ids)
            snap = {"limit_bytes": 40_000_000_000 * 85 // 100, "total_vram_bytes": 40_000_000_000, "sha256": cat["sha256"]}
            esig = cv5.env_signature()
            ph = cv5._prompt_hashes()
            exp_id = "v5c_sched"
            out_model = root / "out" / exp_id / "gemma4_12b"
            cache_root = root / "cache" / exp_id / "gemma4_12b" / "controlled_768"
            sig_dir = cache_root / "signals"
            gen_dir = cache_root / "generations"
            sig_dir.mkdir(parents=True)
            gen_dir.mkdir(parents=True)
            out_model.mkdir(parents=True)
            cv5._write_json_lf(out_model / "dev_start_check.json", {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": exp_id, "model_key": "gemma4_12b", "manifest_sha256": m_sha,
                "tasks": {"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": True}},
            })
            proc = self._make_stub_chat_proc()
            for e in train_e + dev_e:
                torch.save({
                    "_meta_match": {
                        "child_id": e["child_id"], "parent_id": e["parent_id"], "task": "controlled_768",
                        "image_sha256": e["image_sha256"], "model_key": "gemma4_12b", "revision": cat["revision"],
                        "layer_indices_1based": [12, 24, 36, 48], "tail_extraction_mode": "prompt_matched_v2",
                        "pre_norm_hook": True, "prompt_sha256": ph["post_image_tail"], "env_sig": esig,
                    },
                    "_extract_meta": {"tail_token_ids": tail_ids, "step_peak_reserved_bytes": 1_000},
                    "vision_input_4x4": torch.zeros(16, 8, dtype=torch.bfloat16),
                    "decoder_layer12_4x4": torch.zeros(16, 8, dtype=torch.bfloat16),
                }, sig_dir / f"{e['child_id']}.pt")
            cv5._write_jsonl_lf_atomic(gen_dir / "messages.jsonl", [
                {
                    "gen_format_version": cv5.GEN_FORMAT_VERSION, "gen_batch_size": 1, "actual_gen_batch_size": 1,
                    "gen_batch_index": i, "gen_batch_child_ids": [e["child_id"]], "step_peak_reserved_bytes": 2_000,
                    "manifest_sha256": m_sha, "env_sig": esig, "prompt_hashes": ph,
                    "child_id": e["child_id"], "parent_id": e["parent_id"], "split": e["split"], "task": "controlled_768",
                    "image_sha256": e["image_sha256"], "model_key": "gemma4_12b", "revision": cat["revision"],
                    "free_ja": {"prompt_tokens": 2, "generated_tokens": 2, "token_ids": [20, 21], "text": "自由", "stop_reason": "eos", "sender_forward_calls": 1},
                    "structured_ja": {"prompt_tokens": 2, "generated_tokens": 2, "token_ids": [20, 21], "text": "構造", "stop_reason": "eos", "sender_forward_calls": 1},
                }
                for i, e in enumerate(train_e + dev_e)
            ])

            calls = {"train": 0, "recv": 0}

            class _FakeModelCfg:
                config = SimpleNamespace(image_token_id=3, video_token_id=4)

            class _FakeBundle:
                def __init__(self, in_d):
                    self.in_d = in_d

            def _recs(sub):
                out = []
                for e in sub:
                    for f in cv5.FEATURES:
                        gold = e["oracles"][f]["argmax"]
                        vec = [1.0 if cv5.QUADRANTS[j] == gold else 0.0 for j in range(4)]
                        deb = cv5.score_cyclic_shifts([vec[p:] + vec[:p] for p in range(4)], gold, [True] * 4, include_shift_details=True)
                        out.append({"child_id": e["child_id"], "parent_id": e["parent_id"], "stratum": e["stratum"], "tier": e.get("tier"), "feature": f, "gold_quadrant": gold, "full_vocab_top1_is_valid": True, "full_vocab_valid_mass": 1.0, **deb})
                return out

            def _run_dev():
                calls["train"] = 0
                calls["recv"] = 0
                with patch.object(cv5, "_load_colab_model", return_value=(_FakeModelCfg(), proc, snap, spec)), \
                     patch.object(cv5, "_check_answer_tokens", return_value=[1, 2, 3, 4]), \
                     patch.object(cv5, "_eos_token_ids", return_value=[1]), \
                     patch.object(cv5, "_select_slot_token_id", return_value=10), \
                     patch.object(cv5, "train_linear_adapter", side_effect=lambda *a, **k: (calls.__setitem__("train", calls["train"] + 1) or (_FakeBundle(8), {"epochs_run": 1}))), \
                     patch.object(cv5, "_serialize_bundle", side_effect=lambda b: {"in_d": b.in_d}), \
                     patch.object(cv5, "_deserialize_bundle", side_effect=lambda sb, device="cuda": _FakeBundle(sb["in_d"])), \
                     patch.object(cv5, "_apply_adapter_map", side_effect=lambda b, smap, **k: {cid: torch.zeros(16, 8, dtype=torch.bfloat16) for cid in smap}), \
                     patch.object(cv5, "_eval_receiver_embeds", side_effect=lambda *a, **k: (calls.__setitem__("recv", calls["recv"] + 1) or _recs(a[5]))), \
                     patch.object(cv5, "_eval_text_prompts_records", side_effect=lambda *a, **k: (_recs(a[3]), [15] * (len(a[3]) * 16))), \
                     patch.object(cv5, "_check_vram", return_value=10_000), \
                     patch("torch.cuda.empty_cache"):
                    return cv5.main([
                        "--stage", "bottleneck-compare", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--split", "dev", "--skip-shard-hash",
                    ], return_result=True)

            doc1 = _run_dev()
            self.assertEqual(calls["train"], 2)
            self.assertEqual(calls["recv"], 4)
            # Warm rerun: 0 retrains, 0 re-evals
            doc2 = _run_dev()
            self.assertEqual(calls, {"train": 0, "recv": 0})
            self.assertEqual(doc1["receiver_schedule_sha256"], doc2["receiver_schedule_sha256"])

            # Mutate RECEIVER_PREFIX -> must re-train & re-eval
            with patch.object(cv5, "RECEIVER_PREFIX", "変更後プレフィックス: "):
                doc3 = _run_dev()
            self.assertEqual(calls["train"], 2)
            self.assertEqual(calls["recv"], 4)
            self.assertNotEqual(doc3["receiver_schedule_sha256"], doc1["receiver_schedule_sha256"])

            # Mutate _build_slot_receiver_ids.__defaults__ -> must re-train & re-eval
            orig_defs = cv5._build_slot_receiver_ids.__defaults__
            try:
                cv5._build_slot_receiver_ids.__defaults__ = ("別接頭辞: ", orig_defs[1])
                doc4 = _run_dev()
            finally:
                cv5._build_slot_receiver_ids.__defaults__ = orig_defs
            self.assertEqual(calls["train"], 2)
            self.assertEqual(calls["recv"], 4)
            self.assertNotEqual(doc4["receiver_schedule_sha256"], doc1["receiver_schedule_sha256"])
            saved_ad = torch.load(cache_root / "adapters_bottleneck_gemma4_12b_controlled_768.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved_ad["receiver_schedule_sha256"], doc4["receiver_schedule_sha256"])
            self.assertEqual(saved_ad["linear_bundles"]["decoder_layer12_4x4"]["receiver_schedule_sha256"], doc4["receiver_schedule_sha256"])

    def test_pr6_receiver_input_end_to_end_cpu_and_verify(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_e = self._mk_split_entries("train", 4, 0)
            dev_e = self._mk_split_entries("dev", 2, 10)
            eval_e = self._mk_split_entries("v5_eval", 2, 20)
            man_p = root / "man_ri.json"
            m_sha = cv5._write_json_lf(man_p, {"splits": {"train": train_e, "dev": dev_e, "v5_eval": eval_e}})
            cat = cv5.load_models_catalog()["gemma4_12b"]
            tail_ids = [int(x) for x in cat["post_image_tail_token_ids"]]
            model, _, _, _, _ = _make_tiny_gemma4()
            spec = dict(cat, capture_layers_1based=[12, 24, 36, 48], hidden_size=32, post_image_tail_token_ids=tail_ids)
            snap = {"limit_bytes": 40_000_000_000 * 85 // 100, "total_vram_bytes": 40_000_000_000, "sha256": cat["sha256"]}
            proc = self._make_stub_chat_proc()

            exp_id = "v5c_pr6_test"
            out_model = root / "out" / exp_id / "gemma4_12b"
            out_task = out_model / "controlled_768"
            out_task.mkdir(parents=True)
            sc_sha = cv5._write_json_lf(out_model / "dev_start_check.json", {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": exp_id, "model_key": "gemma4_12b", "manifest_sha256": m_sha,
                "tasks": {"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": True}},
            })

            rng = np.random.default_rng(31)

            def _fake_extract(m, p, b, li, gs):
                return (
                    {
                        "vision_input_4x4": torch.from_numpy(rng.normal(size=(16, 32)).astype(np.float32)).to(torch.float32),
                        "decoder_layer12_4x4": torch.from_numpy(rng.normal(size=(16, 32)).astype(np.float32)).to(torch.float32),
                    },
                    {"tail_token_ids": tail_ids},
                )

            orig_train_mapper = cv5.train_pred16_continuous_slot_mapper

            def _fast_train_mapper(*a, **k):
                k = dict(k, max_epochs=2, patience=2, micro_batch=4, eff_batch=4)
                return orig_train_mapper(*a, **k)

            # 1) --signals-only extract-and-generate for train & dev (no messages.jsonl created)
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_sender_signals", side_effect=_fake_extract), \
                 patch.object(cv5, "_generate_one_greedy_nocache", side_effect=AssertionError("must not generate")), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                ext_td = cv5.main([
                    "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "train", "dev",
                    "--prereq-mode", "receiver-input", "--signals-only", "--skip-shard-hash",
                ], return_result=True)
            self.assertTrue(ext_td["signals_only"])
            self.assertIsNone(ext_td["gen_batch_size"])
            self.assertEqual(ext_td["actual_gen_batch_sizes"], {})
            self.assertEqual(ext_td["peak_generate_reserved_bytes"], 0)
            self.assertFalse((root / "cache" / exp_id / "gemma4_12b" / "controlled_768" / "generations" / "messages.jsonl").exists())

            # 2) Step 1 < 0.99 gate blocks Step 2 training on dev
            bad_s1 = {
                "shift_level_answer_agreement_rate": 0.95,
                "question_level_debiased_answer_agreement_rate": 0.95,
            }
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                 patch.object(cv5, "_select_slot_token_id", return_value=10), \
                 patch.object(cv5, "evaluate_self_embed_table_equivalence", return_value=([], [], [], bad_s1, [], [])), \
                 patch.object(cv5, "train_pred16_continuous_slot_mapper", side_effect=AssertionError("must not train")), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                with self.assertRaisesRegex(RuntimeError, "Step 1"):
                    cv5.main([
                        "--stage", "receiver-input-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--split", "dev", "--eval-batch-size", "2", "--skip-shard-hash",
                    ], return_result=True)

            # 3) Full dev run with real tiny Gemma4 + real Step 1 + real OOF ridge + real linear16 & mlp16_rms training
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                 patch.object(cv5, "_select_slot_token_id", return_value=10), \
                 patch.object(cv5, "train_pred16_continuous_slot_mapper", side_effect=_fast_train_mapper), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                dev_doc = cv5.main([
                    "--stage", "receiver-input-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--split", "dev", "--eval-batch-size", "2", "--skip-shard-hash",
                ], return_result=True)
            self.assertFalse(dev_doc["gate_verdict_allowed"])
            self.assertEqual(dev_doc["step1_self_embed_equivalence"]["shift_level_answer_agreement_rate"], 1.0)
            self.assertEqual(dev_doc["step1_self_embed_equivalence"]["bpe_token_identical_rate"], 1.0)
            self.assertTrue(dev_doc["train_oof_ridge"]["loo_fallback"])
            self.assertIsNotNone(dev_doc["mapper_train_metas"]["mlp16_rms"]["slot_scale_stats"])
            self.assertIsNone(dev_doc["mapper_train_metas"]["linear16"]["slot_scale_stats"])
            self.assertIn(dev_doc["best_continuous_arm"], ("pred16_linear_slots_to_b", "pred16_mlp_slots_to_b"))
            self.assertEqual(dev_doc["recv_batch_size"], 2)
            self.assertEqual(
                dev_doc["best_continuous_arm_role"],
                "diagnostic_selection_summary_only_both_arms_in_8_comparisons",
            )

            # 4) Build prereg and run --signals-only on v5_eval (missing eval_batch_size rejected first)
            rspec = cv5._receiver_input_arm_spec_for_spec(spec, "gemma4_12b")
            der_sha = cv5.main([
                "--stage", "print-derangement-sha", "--manifest", str(man_p), "--task", "controlled_768", "--split", "v5_eval",
            ], return_result=True)["derangement_map_sha256"]
            pr_lines = [
                f"manifest_sha256={m_sha}",
                f"dev_start_check_sha256={sc_sha}",
                f"dev_receiver_input_selection_sha256={cv5._sha256_file(out_task / 'dev_receiver_input_selection.json')}",
                f"continuous_mappers_sha256={dev_doc['continuous_mappers_sha256']}",
                f"ridge_probe_sha256={dev_doc['ridge_probe_sha256']}",
                f"derangement_seed={cv5.DERANGEMENT_SEED}",
                f"derangement_map_sha256={der_sha}",
                f"rounding_rule={cv5.BOTTLENECK_ROUNDING_RULE}",
                f"bonferroni_m={cv5.RECEIVER_INPUT_BONFERRONI_M}",
                "ridge_alpha=1.0",
                "eval_batch_size=2",
                f"best_continuous_arm={dev_doc['best_continuous_arm']}",
                f"best_continuous_swapped_arm={dev_doc['best_continuous_swapped_arm']}",
                *rspec["primary_arms"],
            ]
            pr_p = root / "prereg_ri.md"
            pr_p.write_bytes(("\n".join(pr_lines) + "\n").encode("utf-8"))
            pr_no_ebs = root / "prereg_ri_no_ebs.md"
            pr_no_ebs.write_bytes(("\n".join(ln for ln in pr_lines if not ln.startswith("eval_batch_size=")) + "\n").encode("utf-8"))
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                with self.assertRaisesRegex(ValueError, "eval_batch_size"):
                    cv5.main([
                        "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--splits", "v5_eval",
                        "--prereq-mode", "receiver-input", "--signals-only", "--prereg-path", str(pr_no_ebs),
                    ], return_result=True)

            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_sender_signals", side_effect=_fake_extract), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                cv5.main([
                    "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "v5_eval",
                    "--prereq-mode", "receiver-input", "--signals-only", "--prereg-path", str(pr_p), "--skip-shard-hash",
                ], return_result=True)

            # 5) v5_eval run + verify_colab_summary
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                 patch.object(cv5, "_select_slot_token_id", return_value=10), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                ev_sum = cv5.main([
                    "--stage", "receiver-input-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--split", "v5_eval", "--eval-batch-size", "2",
                    "--prereg-path", str(pr_p), "--skip-shard-hash",
                ], return_result=True)
            self.assertEqual(ev_sum["schema_version"], cv5.RECEIVER_INPUT_SCHEMA_VERSION)
            self.assertTrue(ev_sum["posthoc_24perm_assignment"]["posthoc_not_receiver_b_score"])
            self.assertEqual(len(ev_sum["bootstrap"]["differences"]), 8)
            self.assertEqual(ev_sum["step1_self_embed_equivalence_eval"], ev_sum["step1_self_embed_equivalence"])
            self.assertEqual(ev_sum["recv_batch_size"], 2)
            self.assertEqual(
                ev_sum["best_continuous_arm_role"],
                "diagnostic_selection_summary_only_both_arms_in_8_comparisons",
            )
            self.assertNotIn("pred16_split_ids_to_b", ev_sum["arms"])
            for fname in ("summary.json", "eval_parents.csv", "receiver_input_eval_details.json", "dev_receiver_input_selection.json", "extract_summary_v5_eval.json"):
                self.assertNotIn(b"\r", (out_task / fname).read_bytes(), fname)
            det_check = json.loads((out_task / "receiver_input_eval_details.json").read_text(encoding="utf-8"))
            self.assertIn("pred16_split_ids_to_b", det_check["images"][0]["per_question"]["redness"])
            self.assertIn("shift_logits", det_check["images"][0]["per_question"]["redness"]["pred16_split_ids_to_b"])
            self.assertIn("shift_logits", det_check["images"][0]["per_question"]["redness"]["pred16_text_to_b"])
            sum_p = out_task / "summary.json"
            v_res = cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            self.assertTrue(v_res["verified"])
            self.assertEqual(v_res["schema_version"], cv5.RECEIVER_INPUT_SCHEMA_VERSION)
            self.assertEqual(v_res["m_bonferroni"], 8)

            # Tamper checks on PR #6 verify
            det_p = out_task / "receiver_input_eval_details.json"
            orig_det = det_p.read_bytes()
            orig_sum = sum_p.read_bytes()
            bad_det = json.loads(orig_det.decode("utf-8"))
            del bad_det["images"][0]["per_question"]["redness"]["pred16_text_to_b"]["avg_logit_winners"]
            bad_sum = json.loads(orig_sum.decode("utf-8"))
            bad_sum["details_sha256"] = cv5._write_json_lf(det_p, bad_det)
            cv5._write_json_lf(sum_p, bad_sum)
            with self.assertRaisesRegex(ValueError, "avg_logit_winners"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            det_p.write_bytes(orig_det)
            sum_p.write_bytes(orig_sum)

            # Astra P1-2 (1): tampered Step 1 count = 2 * total_q, rate = 2.0 rejected
            bad_s1_sum = json.loads(orig_sum.decode("utf-8"))
            tq_ev = bad_s1_sum["step1_self_embed_equivalence_eval"]["total_questions"]
            for s1k in ("step1_self_embed_equivalence", "step1_self_embed_equivalence_eval"):
                bad_s1_sum[s1k]["question_level_debiased_answer_agreement_count"] = 2 * tq_ev
                bad_s1_sum[s1k]["question_level_debiased_answer_agreement_rate"] = 2.0
            cv5._write_json_lf(sum_p, bad_s1_sum)
            with self.assertRaisesRegex(ValueError, "question_level_debiased_answer_agreement"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            sum_p.write_bytes(orig_sum)

            # Astra P1-2 (2) + Fable P2-2: tampered pred16_split_ids_to_b winner vs shift_logits & self_embeds rejected
            bad_det_sp = json.loads(orig_det.decode("utf-8"))
            fq0 = bad_det_sp["images"][0]["per_question"]["redness"]
            gold0 = fq0["gold_quadrant"]
            sp0 = fq0["pred16_split_ids_to_b"]
            se_w = fq0["pred16_self_embeds_to_b"]["avg_logit_winners"][0]
            alt_w = next(q for q in cv5.QUADRANTS if q != se_w)
            sp0["avg_logit_winners"] = [alt_w]
            sp0["pred_quadrant"] = alt_w
            sp0["tied"] = False
            sp0["score"] = 1.0 if alt_w == gold0 else 0.0
            bad_sum_sp = json.loads(orig_sum.decode("utf-8"))
            bad_sum_sp["details_sha256"] = cv5._write_json_lf(det_p, bad_det_sp)
            cv5._write_json_lf(sum_p, bad_sum_sp)
            with self.assertRaisesRegex(ValueError, "mismatch against shift_logits"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            det_p.write_bytes(orig_det)
            sum_p.write_bytes(orig_sum)

            # Fable P2-2: tampering shift_logits directly (even while keeping winners/score untouched) rejected
            bad_det_sl = json.loads(orig_det.decode("utf-8"))
            sl0 = bad_det_sl["images"][0]["per_question"]["redness"]["pred16_text_to_b"]["shift_logits"]
            orig_w0 = bad_det_sl["images"][0]["per_question"]["redness"]["pred16_text_to_b"]["avg_logit_winners"][0]
            alt_qi = next(i for i, q in enumerate(cv5.QUADRANTS) if q != orig_w0)
            for p_i in range(4):
                sl0[p_i] = [100.0 if j == ((alt_qi - p_i) % 4) else -100.0 for j in range(4)]
            bad_sum_sl = json.loads(orig_sum.decode("utf-8"))
            bad_sum_sl["details_sha256"] = cv5._write_json_lf(det_p, bad_det_sl)
            cv5._write_json_lf(sum_p, bad_sum_sl)
            with self.assertRaisesRegex(ValueError, "mismatch against shift_logits"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            det_p.write_bytes(orig_det)
            sum_p.write_bytes(orig_sum)

            # Astra P1-2 (2) full self-consistent flip on pred16_split_ids_to_b -> recomputed agreement count mismatch
            bad_det_sc = json.loads(orig_det.decode("utf-8"))
            fq0_sc = bad_det_sc["images"][0]["per_question"]["redness"]
            gold0_sc = fq0_sc["gold_quadrant"]
            se_w_sc = fq0_sc["pred16_self_embeds_to_b"]["avg_logit_winners"][0]
            alt_qi_sc = next(i for i, q in enumerate(cv5.QUADRANTS) if q != se_w_sc)
            alt_sl_sc = [[100.0 if j == ((alt_qi_sc - p_i) % 4) else -100.0 for j in range(4)] for p_i in range(4)]
            re_sp = cv5.score_cyclic_shifts(alt_sl_sc, gold0_sc, shift_top1_valid=[True] * 4, include_shift_details=True)
            fq0_sc["pred16_split_ids_to_b"] = {
                "score": float(re_sp["score"]), "pred_quadrant": re_sp["pred_quadrant"], "tied": bool(re_sp["tied"]),
                "avg_logit_winners": list(re_sp["avg_logit_winners"]),
                **{sk: re_sp[sk] for sk in ("shift_preds", "shift_winners", "shift_letters", "shift_letter_winners", "shift_scores", "shift_logits", "shift_top1_valid")},
            }
            bad_sum_sc2 = json.loads(orig_sum.decode("utf-8"))
            bad_sum_sc2["details_sha256"] = cv5._write_json_lf(det_p, bad_det_sc)
            cv5._write_json_lf(sum_p, bad_sum_sc2)
            with self.assertRaisesRegex(ValueError, "shift_level_answer_agreement_count mismatch"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            det_p.write_bytes(orig_det)
            sum_p.write_bytes(orig_sum)

            # Astra R2 P2-5: tamper shift_letter_winners (re-hashing details_sha256) rejected
            bad_det_slw = json.loads(orig_det.decode("utf-8"))
            bad_det_slw["images"][0]["per_question"]["redness"]["pred16_text_to_b"]["shift_letter_winners"][0] = ["Z"]
            bad_sum_slw = json.loads(orig_sum.decode("utf-8"))
            bad_sum_slw["details_sha256"] = cv5._write_json_lf(det_p, bad_det_slw)
            cv5._write_json_lf(sum_p, bad_sum_slw)
            with self.assertRaisesRegex(ValueError, "shift_letter_winners"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            det_p.write_bytes(orig_det)
            sum_p.write_bytes(orig_sum)

            # Astra R2 P1-1: mismatched or missing prereg_sha256 on v5_eval signal .pt rejected during receiver-input-eval
            eval_sig_p = root / "cache" / exp_id / "gemma4_12b" / "controlled_768" / "signals" / f"{eval_e[0]['child_id']}.pt"
            orig_eval_sig = eval_sig_p.read_bytes()
            sig_obj_bad = torch.load(eval_sig_p, map_location="cpu", weights_only=True)
            sig_obj_bad["_meta_match"]["prereg_sha256"] = "0" * 64
            torch.save(sig_obj_bad, eval_sig_p)
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                 patch.object(cv5, "_select_slot_token_id", return_value=10), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                    cv5.main([
                        "--stage", "receiver-input-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--split", "v5_eval", "--eval-batch-size", "2",
                        "--prereg-path", str(pr_p), "--skip-shard-hash",
                    ], return_result=True)
            sig_obj_miss = torch.load(eval_sig_p, map_location="cpu", weights_only=True)
            sig_obj_miss["_meta_match"].pop("prereg_sha256", None)
            torch.save(sig_obj_miss, eval_sig_p)
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                 patch.object(cv5, "_select_slot_token_id", return_value=10), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                    cv5.main([
                        "--stage", "receiver-input-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--split", "v5_eval", "--eval-batch-size", "2",
                        "--prereg-path", str(pr_p), "--skip-shard-hash",
                    ], return_result=True)
            eval_sig_p.write_bytes(orig_eval_sig)

            ex_p = out_task / "extract_summary_v5_eval.json"
            orig_ex = ex_p.read_bytes()
            bad_ex = json.loads(orig_ex.decode("utf-8"))
            bad_ex["prereg_sha256"] = "0" * 64
            cv5._write_json_lf(ex_p, bad_ex)
            with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            ex_p.write_bytes(orig_ex)

            # Astra P1-1: re-running extract-and-generate --splits v5_eval under modified prereg B rejected
            pr_b = root / "prereg_ri_b.md"
            pr_b.write_bytes(pr_p.read_bytes() + b"\n# modified prereg B\n")
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                    cv5.main([
                        "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--splits", "v5_eval",
                        "--prereq-mode", "receiver-input", "--signals-only", "--prereg-path", str(pr_b), "--skip-shard-hash",
                    ], return_result=True)
            # Even if extract_summary_v5_eval.json is deleted, signal .pt prereg_sha256 blocks reuse
            ex_p.unlink()
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=AssertionError("must not re-extract")), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                    cv5.main([
                        "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--splits", "v5_eval",
                        "--prereq-mode", "receiver-input", "--signals-only", "--prereg-path", str(pr_b), "--skip-shard-hash",
                    ], return_result=True)
            ex_p.write_bytes(orig_ex)

            # Fable R2 P2-1: conflicting eval_batch_size=4 vs eval_batch_size: `8` rejected in _check_receiver_input_eval_prereqs
            pr_conflict = root / "prereg_ri_conflict.md"
            pr_conflict.write_bytes((pr_p.read_text(encoding="utf-8") + "eval_batch_size: `8`\n").encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "eval_batch_size"):
                cv5._check_receiver_input_eval_prereqs(
                    out_dir=out_task, exp_out_model_dir=out_model,
                    mapper_path=root / "cache" / exp_id / "gemma4_12b" / "controlled_768" / "continuous_mappers_gemma4_12b_controlled_768.pt",
                    ridge_path=root / "cache" / exp_id / "gemma4_12b" / "controlled_768" / "ridge_probe_gemma4_12b_controlled_768.pt",
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768",
                    prereg_path_arg=pr_conflict, derangement_seed=cv5.DERANGEMENT_SEED,
                    derangement_map_sha256=der_sha, exp_id=exp_id, expected_dev_n_images=len(dev_e),
                )

            # Fable R2 P2-3: changing TABLE_FORMAT_VERSION after start-check raises in receiver-input-eval when field present
            sc_p_ri = out_model / "dev_start_check.json"
            orig_sc_ri = sc_p_ri.read_bytes()
            sc_with_sig = json.loads(orig_sc_ri.decode("utf-8"))
            sc_with_sig["start_check_prompt_sha256"] = cv5._start_check_prompt_signature(proc)
            cv5._write_json_lf(sc_p_ri, sc_with_sig)
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "TABLE_FORMAT_VERSION", "ja_6dec_v99"):
                with self.assertRaisesRegex(ValueError, "start_check_prompt_sha256 mismatch"):
                    cv5.main([
                        "--stage", "receiver-input-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--split", "dev", "--eval-batch-size", "2", "--skip-shard-hash",
                    ], return_result=True)
            sc_p_ri.write_bytes(orig_sc_ri)

            # Astra P2-5: malformed eval_batch_size=4.5 and -2 rejected
            for bad_val in ("4.5", "-2"):
                pr_bad_ebs = root / f"prereg_bad_{bad_val}.md"
                bad_lines = [f"eval_batch_size={bad_val}" if ln.startswith("eval_batch_size=") else ln for ln in pr_lines]
                pr_bad_ebs.write_bytes(("\n".join(bad_lines) + "\n").encode("utf-8"))
                with self.assertRaisesRegex(ValueError, "Malformed positive integer declaration"):
                    cv5._check_receiver_input_eval_prereqs(
                        out_dir=out_task, exp_out_model_dir=out_model,
                        mapper_path=root / "cache" / exp_id / "gemma4_12b" / "controlled_768" / "continuous_mappers_gemma4_12b_controlled_768.pt",
                        ridge_path=root / "cache" / exp_id / "gemma4_12b" / "controlled_768" / "ridge_probe_gemma4_12b_controlled_768.pt",
                        manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768",
                        prereg_path_arg=pr_bad_ebs, derangement_seed=cv5.DERANGEMENT_SEED,
                        derangement_map_sha256=der_sha, exp_id=exp_id, expected_dev_n_images=len(dev_e),
                    )

            # Payload script checks
            s_sig = cv5.build_colab_payload_script(
                stage="extract-and-generate", model_key="gemma4_12b", model_dir="/m",
                manifest="/man.json", image_dir="/img", splits=("v5_eval",),
                prereq_mode="receiver-input", signals_only=True,
            )
            self.assertIn("--signals-only", s_sig)
            self.assertIn('"receiver-input"', s_sig)
            s_ri = cv5.build_colab_payload_script(
                stage="receiver-input-eval", model_key="gemma4_12b", model_dir="/m",
                manifest="/man.json", image_dir="/img", split="dev",
            )
            self.assertIn("receiver-input-eval", s_ri)

            # Post-hoc 24-perm bijection & PR #5 transmitted per-feature distribution helper
            raw_toy = {
                "c0": {
                    "redness": {"top_left": 0.9, "top_right": 0.1, "bottom_left": 0.1, "bottom_right": 0.1},
                    "brightness": {"top_left": 0.8, "top_right": 0.7, "bottom_left": 0.1, "bottom_right": 0.1},
                    "contrast": {"top_left": 0.1, "top_right": 0.1, "bottom_left": 0.6, "bottom_right": 0.1},
                    "detail": {"top_left": 0.1, "top_right": 0.1, "bottom_left": 0.1, "bottom_right": 0.5},
                }
            }
            e_toy = [{"child_id": "c0", "oracles": _make_oracle({
                "redness": "top_left", "brightness": "top_right", "contrast": "bottom_left", "detail": "bottom_right"
            })}]
            p24 = cv5.compute_posthoc_24perm_assignment(raw_toy, e_toy)
            self.assertTrue(p24["posthoc_not_receiver_b_score"])
            self.assertEqual(p24["overall_accuracy"], 1.0)
            self.assertEqual(p24["tied_images"], 0)

            repo_root = Path(__file__).resolve().parents[1]
            tx_pr5 = repo_root / "results" / "vision" / "v5_colab" / "v5c_pr5" / "gemma4_12b" / "controlled_768" / "transmitted_messages_eval.json"
            if tx_pr5.is_file():
                d_pr5 = cv5.summarize_bottleneck_transmitted_per_feature_distributions(tx_pr5)
                self.assertEqual(d_pr5["images"], 128)
                self.assertIn("decoder_layer12_4x4_linear", d_pr5["distributions"])
                self.assertIn("by_feature", d_pr5["distributions"]["decoder_layer12_4x4_linear"])
                self.assertIn("overall", d_pr5["distributions"]["decoder_layer12_4x4_linear"])

    def test_astra_r1_layer_ratio_prereg_parser_gen_cache_and_prompt_sigs(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cat_q = cv5.load_models_catalog()["qwen38_27b"]
            # Astra P2-4 + Fable P2-1: enforce 4 * layers[0] == num_hidden_layers and strict ascending order
            for bad_spec in (
                {"num_hidden_layers": 64, "capture_layers_1based": [12, 32, 48, 64]},
                {"capture_layers_1based": [16, 32, 48, 64]},
                {"num_hidden_layers": True, "capture_layers_1based": [16, 32, 48, 64]},
                {"num_hidden_layers": 64, "capture_layers_1based": [16, 16, 48, 64]},
                {"num_hidden_layers": 64, "capture_layers_1based": [16, 48, 32, 64]},
                {"num_hidden_layers": 64, "capture_layers_1based": [32, 16, 48, 64]},
            ):
                with self.assertRaises(ValueError):
                    cv5._bottleneck_arm_spec_for_spec(bad_spec, "bad_m")

            # Fable P2-4: allow_stub_tokenizer defaults to False across all 3 functions
            tiny_m, _, _, _, _ = _make_tiny_gemma4()
            with self.assertRaisesRegex(ValueError, "allow_stub_tokenizer"):
                cv5._receiver_input_schedule_signature(tiny_m, None, 10, 16)
            self.assertEqual(len(cv5._receiver_input_schedule_signature(tiny_m, None, 10, 16, allow_stub_tokenizer=True)), 64)
            with self.assertRaisesRegex(ValueError, "allow_stub_tokenizer"):
                cv5.evaluate_self_embed_table_equivalence(tiny_m, None, [20, 21, 22, 23], 10, [], {})
            with self.assertRaisesRegex(ValueError, "allow_stub_tokenizer"):
                cv5.train_pred16_continuous_slot_mapper(tiny_m, None, [20, 21, 22, 23], 10, "linear16", [], [], {}, {})

            train_e = self._mk_split_entries("train", 2, 0)
            dev_e = self._mk_split_entries("dev", 2, 10)
            eval_e = self._mk_split_entries("v5_eval", 2, 20)
            man_p = root / "man.json"
            m_sha = cv5._write_json_lf(man_p, {"splits": {"train": train_e, "dev": dev_e, "v5_eval": eval_e}})
            bad_cat_p = root / "bad_ratio_models.json"
            cv5._write_json_lf(bad_cat_p, {"qwen38_27b": dict(cat_q, num_hidden_layers=64, capture_layers_1based=[12, 32, 48, 64])})
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                with self.assertRaises(ValueError):
                    cv5.main([
                        "--stage", "extract-and-generate", "--model-key", "qwen38_27b",
                        "--model-dir", str(root / "m"), "--models-json", str(bad_cat_p),
                        "--manifest", str(man_p), "--image-dir", str(root / "img"),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--splits", "train", "dev", "--prereq-mode", "bottleneck",
                    ], return_result=True)

            # Astra P2-5 + Astra R2 P2-3 + Fable R2 P2-1: malformed positive int declarations & backticked conflicts rejected
            for bad_tok in ("4.5", "-2", "0", "abc", "8e1", "8_000", "8foo", "8/2", "+4", "<N>", "10%"):
                with self.assertRaisesRegex(ValueError, "Malformed positive integer declaration"):
                    cv5._parse_prereg_positive_int_decls(f"eval_batch_size={bad_tok}\n", "eval_batch_size")
            self.assertEqual(cv5._parse_prereg_positive_int_decls("`eval_batch_size=4`、\n", "eval_batch_size"), {4})
            self.assertEqual(cv5._parse_prereg_positive_int_decls("eval_batch_size: `4`\n", "eval_batch_size"), {4})
            self.assertEqual(
                cv5._parse_prereg_positive_int_decls("eval_batch_size=4\neval_batch_size: `8`\n", "eval_batch_size"),
                {4, 8},
            )
            with self.assertRaisesRegex(ValueError, "Malformed positive integer declaration"):
                cv5._parse_prereg_positive_int_decls("eval_batch_size: `4.5`\n", "eval_batch_size")

            # Astra P1-1 + Fable R2 P2-2: prereg_sha256 mismatch raises even when gen_batch_size / env_sig also differ
            esig = cv5.env_signature()
            ph = cv5._prompt_hashes()
            row_a = {
                "gen_format_version": cv5.GEN_FORMAT_VERSION, "manifest_sha256": m_sha,
                "model_key": "gemma4_12b", "revision": "rev", "task": "controlled_768",
                "prompt_hashes": ph, "env_sig": {"stale": "1"}, "gen_batch_size": 99,
                "child_id": eval_e[0]["child_id"], "image_sha256": eval_e[0]["image_sha256"],
                "prereg_sha256": "a" * 64,
            }
            with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                cv5._gen_row_matches_context(
                    row_a, manifest_sha=m_sha, model_key="gemma4_12b", revision="rev",
                    task="controlled_768", prompt_hashes=ph, esig=esig,
                    expected_entry=eval_e[0], gen_batch_size=1, expected_prereg_sha="b" * 64,
                )
            sig_bad_both = {
                "_meta_match": {"child_id": eval_e[0]["child_id"], "task": "wrong_task", "env_sig": {"stale": "1"}, "prereg_sha256": "a" * 64},
                "_extract_meta": {"tail_token_ids": [1]},
            }
            with self.assertRaisesRegex(ValueError, "prereg_sha256"):
                cv5._signal_obj_matches_context(
                    sig_bad_both, entry=eval_e[0], model_key="gemma4_12b", revision="rev",
                    task="controlled_768", layer_indices=[12], expected_tail_ids=[1],
                    post_image_tail_sha="x", esig=esig, expected_prereg_sha="b" * 64,
                )

            # Astra P2-6: start_check_tasks.json invalidated when question template changes; legacy doc accepted
            cat_g = cv5.load_models_catalog()["gemma4_12b"]
            spec_g = dict(cat_g, capture_layers_1based=[12, 24, 36, 48], hidden_size=32)
            snap_g = {"limit_bytes": 40_000_000_000 * 85 // 100, "total_vram_bytes": 40_000_000_000, "sha256": cat_g["sha256"]}
            proc = self._make_stub_chat_proc()

            class _FakeGenModel:
                def generate(self, **kw):
                    return torch.zeros((1, 5), dtype=torch.long)

            sc_calls = {"n": 0}

            def _fake_eval_sc(m, p, syms, entries, tdir, *, task_name, diagnostic_only):
                sc_calls["n"] += 1
                return {"task": task_name, "gate_verdict_allowed": False, "adopted": True, "accuracy": 1.0}

            def _run_sc():
                with patch.object(cv5, "_load_colab_model", return_value=(_FakeGenModel(), proc, snap_g, spec_g)), \
                     patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                     patch.object(cv5, "_eos_token_ids", return_value=[1]), \
                     patch.object(cv5, "_eval_start_check_task", side_effect=_fake_eval_sc), \
                     patch.object(cv5, "_load_png_verified", return_value="img"), \
                     patch.object(cv5, "_encode_image_batch", return_value={"input_ids": torch.zeros((1, 3), dtype=torch.long)}), \
                     patch.object(cv5, "reset_model_state"), \
                     patch.object(cv5, "_check_vram", return_value=10_000), \
                     patch("torch.cuda.reset_peak_memory_stats"), \
                     patch("torch.cuda.empty_cache"):
                    return cv5.main([
                        "--stage", "start-check", "--exp-id", "sc_exp", "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"), "--skip-shard-hash",
                    ], return_result=True)

            sc1 = _run_sc()
            self.assertEqual(sc_calls["n"], 1)
            self.assertIn("start_check_prompt_sha256", sc1)
            sc2 = _run_sc()
            self.assertEqual(sc_calls["n"], 1)
            self.assertEqual(sc1["start_check_prompt_sha256"], sc2["start_check_prompt_sha256"])
            with patch.dict(cv5.FEATURE_JA, {"redness": "赤さ（変更後）"}):
                sc3 = _run_sc()
            self.assertEqual(sc_calls["n"], 2)
            self.assertNotEqual(sc3["start_check_prompt_sha256"], sc1["start_check_prompt_sha256"])
            # Astra R2 P1-2: changing build_numeric_table_text invalidates start_check_tasks.json cache reuse
            orig_bntt = cv5.build_numeric_table_text
            with patch.object(cv5, "build_numeric_table_text", side_effect=lambda o: orig_bntt(o) + "\n変更行"):
                sc4 = _run_sc()
            self.assertEqual(sc_calls["n"], 3)
            self.assertNotEqual(sc4["start_check_prompt_sha256"], sc3["start_check_prompt_sha256"])
            with patch.object(cv5, "TABLE_FORMAT_VERSION", "ja_6dec_v99"):
                self.assertNotEqual(cv5._start_check_prompt_signature(proc), sc4["start_check_prompt_sha256"])
            ck_sc = json.loads((root / "cache" / "sc_exp" / "gemma4_12b" / "start_check_tasks.json").read_text(encoding="utf-8"))
            self.assertEqual(ck_sc["start_check_prompt_sha256"], sc4["start_check_prompt_sha256"])

            legacy_sc = {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": "sc_exp", "model_key": "gemma4_12b", "manifest_sha256": m_sha,
                "tasks": {"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": True}},
            }
            self.assertTrue(cv5._validate_start_check_doc(
                legacy_sc, sc_sha="0" * 64, exp_id="sc_exp", model_key="gemma4_12b",
                manifest_sha=m_sha, task="controlled_768", prereg_text=None, require_adopted_true=True,
            ))

    def test_astra_r1_continuous_mapper_ckpt_and_ridge_bindings(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_e = self._mk_split_entries("train", 4, 0)
            dev_e = self._mk_split_entries("dev", 2, 10)
            eval_e = self._mk_split_entries("v5_eval", 2, 20)
            man_p = root / "man_p13.json"
            m_sha = cv5._write_json_lf(man_p, {"splits": {"train": train_e, "dev": dev_e, "v5_eval": eval_e}})
            cat = cv5.load_models_catalog()["gemma4_12b"]
            tail_ids = [int(x) for x in cat["post_image_tail_token_ids"]]
            model, _, _, _, _ = _make_tiny_gemma4()
            spec = dict(cat, capture_layers_1based=[12, 24, 36, 48], hidden_size=32, post_image_tail_token_ids=tail_ids)
            snap = {"limit_bytes": 40_000_000_000 * 85 // 100, "total_vram_bytes": 40_000_000_000, "sha256": cat["sha256"]}
            proc = self._make_stub_chat_proc()
            exp_id = "v5c_p13"
            out_model = root / "out" / exp_id / "gemma4_12b"
            out_task = out_model / "controlled_768"
            out_task.mkdir(parents=True)
            sc_sha = cv5._write_json_lf(out_model / "dev_start_check.json", {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": exp_id, "model_key": "gemma4_12b", "manifest_sha256": m_sha,
                "tasks": {"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": True}},
            })
            esig = cv5.env_signature()
            ph = cv5._prompt_hashes()
            sig_dir = root / "cache" / exp_id / "gemma4_12b" / "controlled_768" / "signals"
            sig_dir.mkdir(parents=True)
            rng = np.random.default_rng(77)
            for e in train_e + dev_e + eval_e:
                torch.save({
                    "_meta_match": {
                        "child_id": e["child_id"], "parent_id": e["parent_id"], "task": "controlled_768",
                        "image_sha256": e["image_sha256"], "model_key": "gemma4_12b", "revision": cat["revision"],
                        "layer_indices_1based": [12, 24, 36, 48], "tail_extraction_mode": "prompt_matched_v2",
                        "pre_norm_hook": True, "prompt_sha256": ph["post_image_tail"], "env_sig": esig,
                    },
                    "_extract_meta": {"tail_token_ids": tail_ids, "step_peak_reserved_bytes": 1_000},
                    "vision_input_4x4": torch.from_numpy(rng.normal(size=(16, 32)).astype(np.float32)),
                    "decoder_layer12_4x4": torch.from_numpy(rng.normal(size=(16, 32)).astype(np.float32)),
                }, sig_dir / f"{e['child_id']}.pt")

            train_calls = {"n": 0}
            orig_train_mapper = cv5.train_pred16_continuous_slot_mapper
            orig_vec16 = cv5.rounded_values_to_vec16
            orig_oof = cv5.compute_train_oof_rounded_pred16

            def _counting_train(*a, **k):
                train_calls["n"] += 1
                return orig_train_mapper(*a, **dict(k, max_epochs=1, patience=1, micro_batch=4, eff_batch=4))

            def _run_dev(vec_fn=orig_vec16, oof_fn=orig_oof):
                train_calls["n"] = 0
                with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                     patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                     patch.object(cv5, "_select_slot_token_id", return_value=10), \
                     patch.object(cv5, "train_pred16_continuous_slot_mapper", side_effect=_counting_train), \
                     patch.object(cv5, "rounded_values_to_vec16", side_effect=vec_fn), \
                     patch.object(cv5, "compute_train_oof_rounded_pred16", side_effect=oof_fn), \
                     patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                     patch("torch.cuda.empty_cache"):
                    return cv5.main([
                        "--stage", "receiver-input-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--task", "controlled_768", "--split", "dev", "--eval-batch-size", "2", "--skip-shard-hash",
                    ], return_result=True)

            d1 = _run_dev()
            self.assertEqual(train_calls["n"], 2)
            # Warm rerun: same ridge/vec16/OOF -> 0 retrains (if torch.save bytes match)
            d2 = _run_dev()
            self.assertEqual(train_calls["n"], 0)
            self.assertEqual(d1["train_oof_pred16_sha256"], d2["train_oof_pred16_sha256"])

            # Mutate pred_vec16_map -> invalidates ri_cont_* checkpoint reuse
            _run_dev(vec_fn=lambda rv: [v + 0.001 for v in orig_vec16(rv)])
            self.assertEqual(train_calls["n"], 2)

            # Mutate OOF vec16 -> invalidates ri_cont_* checkpoint reuse
            def _shift_oof(*a, **k):
                vm, meta = orig_oof(*a, **k)
                return {cid: [v + 0.002 for v in vec] for cid, vec in vm.items()}, meta

            d4 = _run_dev(oof_fn=_shift_oof)
            self.assertEqual(train_calls["n"], 2)
            cache_root = root / "cache" / exp_id / "gemma4_12b" / "controlled_768"
            mapper_p = cache_root / "continuous_mappers_gemma4_12b_controlled_768.pt"
            ridge_p = cache_root / "ridge_probe_gemma4_12b_controlled_768.pt"
            mp_obj = torch.load(mapper_p, map_location="cpu", weights_only=True)
            self.assertEqual(mp_obj["ridge_probe_sha256"], d4["ridge_probe_sha256"])
            self.assertEqual(mp_obj["train_oof_pred16_sha256"], d4["train_oof_pred16_sha256"])

            # Tampered ridge_probe_sha256 inside continuous_mappers_*.pt rejected by _check_receiver_input_eval_prereqs
            mp_obj["ridge_probe_sha256"] = "0" * 64
            torch.save(mp_obj, mapper_p)
            new_mp_sha = cv5._sha256_file(mapper_p)
            d4["continuous_mappers_sha256"] = new_mp_sha
            dev_sel_sha = cv5._write_json_lf(out_task / "dev_receiver_input_selection.json", d4)
            rspec = cv5._receiver_input_arm_spec_for_spec(spec, "gemma4_12b")
            der_sha = cv5._canonical_json_sha(cv5.build_cross_parent_derangement_map(eval_e, seed=cv5.DERANGEMENT_SEED))
            pr_p = root / "prereg_p13.md"
            pr_p.write_bytes(("\n".join([
                f"manifest_sha256={m_sha}", f"dev_start_check_sha256={sc_sha}",
                f"dev_receiver_input_selection_sha256={dev_sel_sha}",
                f"continuous_mappers_sha256={new_mp_sha}", f"ridge_probe_sha256={d4['ridge_probe_sha256']}",
                f"derangement_seed={cv5.DERANGEMENT_SEED}", f"derangement_map_sha256={der_sha}",
                f"rounding_rule={cv5.BOTTLENECK_ROUNDING_RULE}", f"bonferroni_m={cv5.RECEIVER_INPUT_BONFERRONI_M}",
                "ridge_alpha=1.0", "eval_batch_size=2",
                f"best_continuous_arm={d4['best_continuous_arm']}",
                f"best_continuous_swapped_arm={d4['best_continuous_swapped_arm']}",
                *rspec["primary_arms"],
            ]) + "\n").encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "ridge_probe_sha256 mismatch"):
                cv5._check_receiver_input_eval_prereqs(
                    out_dir=out_task, exp_out_model_dir=out_model,
                    mapper_path=mapper_p, ridge_path=ridge_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768",
                    prereg_path_arg=pr_p, derangement_seed=cv5.DERANGEMENT_SEED,
                    derangement_map_sha256=der_sha, exp_id=exp_id, expected_dev_n_images=len(dev_e),
                )


if __name__ == "__main__":
    unittest.main()

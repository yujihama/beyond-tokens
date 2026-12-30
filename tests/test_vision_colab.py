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
        task = "controlled_768"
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
                        "stratum": s, "task": task, "resolution": 768, "oracles": orac,
                    }
                    for p, s in zip(pids, strata)
                ]
            }
        }
        manifest_path = root / "manifest.json"
        m_sha = cv5._write_json_lf(manifest_path, manifest_obj)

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
        csv_path = root / "eval_parents.csv"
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
        dev_sel_path = root / "dev_selection.json"
        dev_sel_sha = cv5._write_json_lf(dev_sel_path, dev_sel)

        prereg_path = root / "prereg.md"
        prereg_text = (
            f"# Prereg\n"
            f"- num_adopted_pairs=2\n"
            f"- bonferroni_m=6\n"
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

        msg_path = root / "message_stats.json"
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
            "exp_id": "v5c_r1", "model_key": mk, "model_sha256": catalog[mk]["sha256"],
            "task": task, "start_conditions_met": True,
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
        summary_path = root / "summary.json"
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
                "best_ja_arm": "structured_ja_2048", "best_ja_embed_arm": "structured_ja_256_embed_linear",
            }
            ds_sha = cv5._write_json_lf(out_dir / "dev_selection.json", dev_sel)
            stale_p = root / "stale.pt"
            torch.save(adapter_payload | {"note": "stale"}, stale_p)
            stale_sha = cv5._sha256_file(stale_p)
            pr_p = root / "prereg.md"
            pr_p.write_bytes(f"ds={ds_sha}\nadapters={good_sha}\nstale={stale_sha}\n".encode("utf-8"))

            # 1) Missing dev_start_check.json rejected
            with self.assertRaises(RuntimeError):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                )
            # 2) adopted=False / "false" / 1 rejected (strict `is True` check, Astra R2 #2)
            for bad_adopted in (False, "false", 1, None):
                cv5._write_json_lf(out_model / "dev_start_check.json", {"tasks": {"controlled_768": {"adopted": bad_adopted}}})
                with self.assertRaises(RuntimeError):
                    cv5._check_v5_eval_prereqs(
                        out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                        manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                    )
            # 3) adopted=True + valid adapter passes
            cv5._write_json_lf(out_model / "dev_start_check.json", {"tasks": {"controlled_768": {"adopted": True}}})
            ok = cv5._check_v5_eval_prereqs(
                out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=adapter_p,
                manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
            )
            self.assertEqual(ok["adapters_sha"], good_sha)
            # 4) Missing adapters.pt rejected
            with self.assertRaises(FileNotFoundError):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=root / "absent.pt",
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                )
            # 5) Stale adapter rejected even though stale_sha appears in prereg_text
            with self.assertRaisesRegex(ValueError, "mismatch against dev_selection.json"):
                cv5._check_v5_eval_prereqs(
                    out_dir=out_dir, exp_out_model_dir=out_model, adapter_path=stale_p,
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768", prereg_path_arg=pr_p,
                )
            # 6) Both CLI stage handlers gate before loading model
            with patch.object(cv5, "_load_colab_model", side_effect=AssertionError("must not load model")):
                (out_model / "dev_start_check.json").unlink()
                with self.assertRaises(RuntimeError):
                    cv5.main([
                        "--stage", "extract-and-generate", "--exp-id", "v5c_r2", "--model-key", "gemma4_12b",
                        "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                        "--splits", "v5_eval", "--prereg-path", str(pr_p),
                    ], return_result=True)
                cv5._write_json_lf(out_model / "dev_start_check.json", {"tasks": {"controlled_768": {"adopted": True}}})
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
            pr_p.write_bytes(f"ds={ds_sha3}\nadapters={dev_sel['adapters_sha256']}\n".encode("utf-8"))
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


if __name__ == "__main__":
    unittest.main()

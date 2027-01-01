"""Unit tests for PR #6 deferred review fixes (Part 2A) and PR #7 direct layer-12 harness (Part 2B)."""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration

from experiments.vision import colab_v5 as cv5
from tests.test_vision_colab import _make_oracle, _make_tiny_gemma4, _make_tiny_qwen35


def _lp(path: Path) -> str:
    s = str(path.resolve())
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def _copy_dir_long(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in os.scandir(_lp(src)):
        sp = Path(item.path)
        dp = dst / item.name
        if item.is_dir():
            _copy_dir_long(sp, dp)
        else:
            with open(item.path, "rb") as rf, open(_lp(dp), "wb") as wf:
                wf.write(rf.read())


def _make_stub_chat_proc():
    class _Tok:
        def __init__(self) -> None:
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.bos_token_id = 2
            self.all_special_ids = [0, 1, 2]

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "".join(f"<u:{m['content']}>" for m in messages) + ("<a>" if add_generation_prompt else "")

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [((ord(ch) % 40) + 12) for ch in text[:96]]

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{int(i)}" for i in ids)

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 1

    class _Proc:
        def __init__(self) -> None:
            self.tokenizer = _Tok()

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking,
            )

    return _Proc()


def _make_tiny_gemma4_d128():
    cfg = Gemma4UnifiedConfig(
        text_config=dict(
            vocab_size=64, hidden_size=128, intermediate_size=128, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32,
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
            patch_size=2, pooling_kernel_size=2, mm_embed_dim=128, mm_posemb_size=16,
            output_proj_dims=128,
        ),
        image_token_id=3, video_token_id=4, audio_token_id=5,
        boi_token_id=1, eoi_token_id=2, boa_token_id=1, eoa_token_index=2,
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(23)
        model = Gemma4UnifiedForConditionalGeneration(cfg).eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model


def _make_v4_oracle(winners: dict[str, str], bri2_quad: str) -> dict:
    ora = _make_oracle(winners)
    b_top = winners["brightness"]
    assert bri2_quad != b_top
    others = [q for q in cv5.QUADRANTS if q not in (b_top, bri2_quad)]
    vals = {b_top: 0.90, bri2_quad: 0.60, others[0]: 0.25, others[1]: 0.20}
    ora["brightness"] = {
        "values": vals,
        "argmax": b_top,
        "tie": False,
        "top1_minus_top2": float(vals[b_top] - vals[bri2_quad]),
    }
    return ora


def _mk_v4_split_entries(split: str, count: int, offset: int, *, task: str = "controlled_768") -> list[dict]:
    strata = ("indoor", "street", "nature")
    tiers = cv5.TIERS
    out = []
    for i in range(count):
        idx = offset + i
        pid = f"p{idx:04d}"
        cid = f"{pid}_c768"
        regime = "bijection" if (i % 2 == 0) else "shared_pair"
        if regime == "bijection":
            qs = [cv5.QUADRANTS[(idx + k) % 4] for k in range(4)]
        else:
            q0 = cv5.QUADRANTS[idx % 4]
            q1 = cv5.QUADRANTS[(idx + 1) % 4]
            q2 = cv5.QUADRANTS[(idx + 2) % 4]
            qs = [q0, q0, q1, q2]
        winners = dict(zip(cv5.FEATURES, qs))
        bri2 = next(q for q in cv5.QUADRANTS if q != winners["brightness"])
        ora = _make_v4_oracle(winners, bri2)
        b_vals = sorted(ora["brightness"]["values"].values(), reverse=True)
        out.append({
            "child_id": cid,
            "parent_id": pid,
            "split": split,
            "stratum": strata[i % len(strata)],
            "task": task,
            "resolution": 768,
            "tier": tiers[i % len(tiers)],
            "winner_regime": regime,
            "counts_as_independent_parent": True,
            "is_derived": False,
            "brightness_second_quadrant": bri2,
            "brightness_top2_minus_top3": float(b_vals[1] - b_vals[2]),
            "image_filename": f"{cid}.png",
            "image_sha256": f"{idx:064x}",
            "raw_file_sha256": f"{idx + 10000:064x}",
            "wikimedia_pageid": 90000 + idx,
            "oracles": ora,
        })
    return out


class TestPart2APR6DeferredItems(unittest.TestCase):
    def test_rc5111542228_duplicate_rows_rejected(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        man_v3 = Path(_lp(repo_root / "experiments" / "vision" / "v5_colab_v3_manifest.json"))

        # PR #6 receiver_input_eval_details.json: 128 -> 129 duplicate row
        pr6_src = repo_root / "results" / "vision" / "v5_colab" / "v5c_pr6" / "gemma4_12b" / "controlled_768"
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "v5c_pr6" / "gemma4_12b" / "controlled_768"
            _copy_dir_long(pr6_src.parent, dst.parent)
            sum_p = dst / "summary.json"
            det_p = dst / "receiver_input_eval_details.json"
            sum_doc = json.loads(sum_p.read_text(encoding="utf-8"))
            sum_doc["prereg_path"] = _lp(repo_root / sum_doc["prereg_path"])
            cv5._write_json_lf(sum_p, sum_doc)
            # Baseline passes with long-path prereg & manifest
            v_ok = cv5.verify_colab_summary(sum_p, manifest_path=man_v3)
            self.assertTrue(v_ok["verified"])

            det_doc = json.loads(det_p.read_text(encoding="utf-8"))
            self.assertEqual(len(det_doc["images"]), 128)
            det_doc["images"].append(dict(det_doc["images"][0]))
            self.assertEqual(len(det_doc["images"]), 129)
            sum_doc["details_sha256"] = cv5._write_json_lf(det_p, det_doc)
            cv5._write_json_lf(sum_p, sum_doc)
            with self.assertRaisesRegex(ValueError, "duplicate child_id"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_v3)

        # PR #5 transmitted_messages_eval.json: 128 -> 129 duplicate row
        pr5_src = repo_root / "results" / "vision" / "v5_colab" / "v5c_pr5" / "gemma4_12b" / "controlled_768"
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "v5c_pr5" / "gemma4_12b" / "controlled_768"
            _copy_dir_long(pr5_src.parent, dst.parent)
            sum_p = dst / "summary.json"
            tx_p = dst / "transmitted_messages_eval.json"
            sum_doc = json.loads(sum_p.read_text(encoding="utf-8"))
            sum_doc["prereg_path"] = _lp(repo_root / sum_doc["prereg_path"])
            cv5._write_json_lf(sum_p, sum_doc)
            v_ok5 = cv5.verify_colab_summary(sum_p, manifest_path=man_v3)
            self.assertTrue(v_ok5["verified"])

            tx_doc = json.loads(tx_p.read_text(encoding="utf-8"))
            self.assertEqual(len(tx_doc["images"]), 128)
            tx_doc["images"].append(dict(tx_doc["images"][0]))
            self.assertEqual(len(tx_doc["images"]), 129)
            sum_doc["transmitted_messages_sha256"] = cv5._write_json_lf(tx_p, tx_doc)
            cv5._write_json_lf(sum_p, sum_doc)
            with self.assertRaisesRegex(ValueError, "duplicate child_id"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_v3)

    def test_rc5111542232_step1_4sym_shift_logits_tamper_rejected(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        man_v3 = Path(_lp(repo_root / "experiments" / "vision" / "v5_colab_v3_manifest.json"))
        pr6_src = repo_root / "results" / "vision" / "v5_colab" / "v5c_pr6" / "gemma4_12b" / "controlled_768"
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "v5c_pr6" / "gemma4_12b" / "controlled_768"
            _copy_dir_long(pr6_src.parent, dst.parent)
            sum_p = dst / "summary.json"
            det_p = dst / "receiver_input_eval_details.json"
            sum_doc = json.loads(sum_p.read_text(encoding="utf-8"))
            sum_doc["prereg_path"] = _lp(repo_root / sum_doc["prereg_path"])
            det_doc = json.loads(det_p.read_text(encoding="utf-8"))
            sp = det_doc["images"][0]["per_question"]["redness"]["pred16_split_ids_to_b"]
            self.assertEqual(sp["shift_logits"][0][0], 0.546875)
            sp["shift_logits"][0][0] = -0.453125
            sum_doc["details_sha256"] = cv5._write_json_lf(det_p, det_doc)
            cv5._write_json_lf(sum_p, sum_doc)
            with self.assertRaisesRegex(ValueError, "4-symbol shift_logits max abs diff"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_v3)

    def test_rc5111542237_force_diagnostic_persisted_and_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_e = _mk_v4_split_entries("train", 4, 0)
            dev_e = _mk_v4_split_entries("dev", 2, 10)
            eval_e = _mk_v4_split_entries("v5_eval", 2, 20)
            man_p = root / "man.json"
            m_sha = cv5._write_json_lf(man_p, {"splits": {"train": train_e, "dev": dev_e, "v5_eval": eval_e}})
            cat = cv5.load_models_catalog()["gemma4_12b"]
            tail_ids = [int(x) for x in cat["post_image_tail_token_ids"]]
            model, _, _, _, _ = _make_tiny_gemma4()
            spec = dict(cat, capture_layers_1based=[12, 24, 36, 48], hidden_size=32, post_image_tail_token_ids=tail_ids)
            snap = {"limit_bytes": 40_000_000_000 * 85 // 100, "total_vram_bytes": 40_000_000_000, "sha256": cat["sha256"]}
            proc = _make_stub_chat_proc()

            exp_id = "v5c_fd_test"
            out_model = root / "out" / exp_id / "gemma4_12b"
            out_task = out_model / "controlled_768"
            out_task.mkdir(parents=True)
            cache_task = root / "cache" / exp_id / "gemma4_12b" / "controlled_768"
            cache_task.mkdir(parents=True)
            sc_sha = cv5._write_json_lf(out_model / "dev_start_check.json", {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": exp_id, "model_key": "gemma4_12b", "manifest_sha256": m_sha,
                "tasks": {"controlled_768": {"task": "controlled_768", "gate_verdict_allowed": False, "adopted": True}},
            })

            def _fake_extract(m, p, b, li, gs):
                return (
                    {
                        "vision_input_4x4": torch.zeros(16, 32, dtype=torch.float32),
                        "decoder_layer12_4x4": torch.zeros(16, 32, dtype=torch.float32),
                    },
                    {"tail_token_ids": tail_ids},
                )

            rng = np.random.default_rng(7)
            def _fake_ext_rand(m, p, b, li, gs):
                return (
                    {
                        "vision_input_4x4": torch.from_numpy(rng.normal(size=(16, 32)).astype(np.float32)),
                        "decoder_layer12_4x4": torch.from_numpy(rng.normal(size=(16, 32)).astype(np.float32)),
                    },
                    {"tail_token_ids": tail_ids},
                )

            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_sender_signals", side_effect=_fake_ext_rand), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                cv5.main([
                    "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "train", "dev",
                    "--prereq-mode", "receiver-input", "--signals-only", "--skip-shard-hash",
                ], return_result=True)

            orig_train_m = cv5.train_pred16_continuous_slot_mapper
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                 patch.object(cv5, "_select_slot_token_id", return_value=10), \
                 patch.object(cv5, "train_pred16_continuous_slot_mapper", side_effect=lambda *a, **k: orig_train_m(*a, **dict(k, max_epochs=1, patience=1, micro_batch=4, eff_batch=4))), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                dev_doc = cv5.main([
                    "--stage", "receiver-input-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--split", "dev", "--eval-batch-size", "2", "--skip-shard-hash",
                ], return_result=True)

            rspec = cv5._receiver_input_arm_spec_for_spec(spec, "gemma4_12b")
            der_sha = cv5._canonical_json_sha(cv5.build_cross_parent_derangement_map(eval_e, seed=cv5.DERANGEMENT_SEED))
            def _write_prereg(ebs: int, name: str) -> tuple[Path, str]:
                lines = [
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
                    f"eval_batch_size={ebs}",
                    f"best_continuous_arm={dev_doc['best_continuous_arm']}",
                    f"best_continuous_swapped_arm={dev_doc['best_continuous_swapped_arm']}",
                    *rspec["primary_arms"],
                ]
                pp = root / name
                raw = ("\n".join(lines) + "\n").encode("utf-8")
                pp.write_bytes(raw)
                return pp, cv5._sha256_bytes(raw)

            pr2, pr2_sha = _write_prereg(2, "prereg_ebs2.md")
            pr4, pr4_sha = _write_prereg(4, "prereg_ebs4.md")

            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_sender_signals", side_effect=_fake_extract), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                ex1 = cv5.main([
                    "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "v5_eval",
                    "--prereq-mode", "receiver-input", "--signals-only", "--prereg-path", str(pr2), "--skip-shard-hash",
                ], return_result=True)
            self.assertFalse(ex1["force_diagnostic_used"])
            self.assertEqual(ex1["force_diagnostic_history"], [])

            # Re-extract with prereg updated to eval_batch_size=4 using --force-diagnostic
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_sender_signals", side_effect=_fake_extract), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                ex2 = cv5.main([
                    "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "v5_eval",
                    "--prereq-mode", "receiver-input", "--signals-only", "--prereg-path", str(pr4),
                    "--force-diagnostic", "--skip-shard-hash",
                ], return_result=True)
            self.assertTrue(ex2["force_diagnostic_used"])
            self.assertEqual(len(ex2["force_diagnostic_history"]), 1)
            self.assertEqual(ex2["force_diagnostic_history"][0]["previous_prereg_sha256"], pr2_sha)
            self.assertEqual(ex2["force_diagnostic_history"][0]["new_prereg_sha256"], pr4_sha)
            self.assertEqual(ex2["force_diagnostic_history"][0]["splits"], ["v5_eval"])

            sig_obj = torch.load(cache_task / "signals" / f"{eval_e[0]['child_id']}.pt", map_location="cpu", weights_only=True)
            self.assertTrue(sig_obj["_meta_match"]["force_diagnostic_used"])
            self.assertEqual(sig_obj["_meta_match"]["force_diagnostic_history"], ex2["force_diagnostic_history"])

            # Non-diagnostic extract & non-diagnostic eval must reject the overridden cache
            with self.assertRaisesRegex(ValueError, "force-diagnostic"):
                cv5.main([
                    "--stage", "extract-and-generate", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "v5_eval",
                    "--prereq-mode", "receiver-input", "--signals-only", "--prereg-path", str(pr4), "--skip-shard-hash",
                ], return_result=True)
            with self.assertRaisesRegex(ValueError, "force-diagnostic"):
                cv5._check_receiver_input_eval_prereqs(
                    out_dir=out_task, exp_out_model_dir=out_model,
                    mapper_path=cache_task / "continuous_mappers_gemma4_12b_controlled_768.pt",
                    ridge_path=cache_task / "ridge_probe_gemma4_12b_controlled_768.pt",
                    manifest_sha=m_sha, model_key="gemma4_12b", task="controlled_768",
                    prereg_path_arg=pr4, derangement_seed=cv5.DERANGEMENT_SEED,
                    derangement_map_sha256=der_sha, eval_batch_size=4, exp_id=exp_id,
                    force_diagnostic=False, require_extract_summary=True, expected_dev_n_images=len(dev_e),
                )

            # --verify on adopted PR #6 summary copied with tainted extract_summary_v5_eval.json rejects
            repo_root = Path(__file__).resolve().parents[1]
            man_v3 = Path(_lp(repo_root / "experiments" / "vision" / "v5_colab_v3_manifest.json"))
            pr6_src = repo_root / "results" / "vision" / "v5_colab" / "v5c_pr6" / "gemma4_12b" / "controlled_768"
            dst = root / "v5c_pr6_fd" / "gemma4_12b" / "controlled_768"
            _copy_dir_long(pr6_src.parent, dst.parent)
            sum_p = dst / "summary.json"
            ex_p = dst / "extract_summary_v5_eval.json"
            s_doc = json.loads(sum_p.read_text(encoding="utf-8"))
            s_doc["prereg_path"] = _lp(repo_root / s_doc["prereg_path"])
            self.assertEqual(s_doc["adoption_status"], "adopted")
            cv5._write_json_lf(sum_p, s_doc)
            ex_doc = json.loads(ex_p.read_text(encoding="utf-8"))
            ex_doc["force_diagnostic_used"] = True
            ex_doc["force_diagnostic_history"] = [{"previous_prereg_sha256": pr2_sha, "new_prereg_sha256": pr4_sha, "splits": ["v5_eval"]}]
            cv5._write_json_lf(ex_p, ex_doc)
            with self.assertRaisesRegex(ValueError, "force-diagnostic"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_v3)


class TestPart2BDirectLayer12Harness(unittest.TestCase):
    def test_legacy_isolation_guard_blocks_all_8_helpers(self) -> None:
        self.assertFalse(cv5._is_direct_l12_isolation_active())
        calls = [
            ("fit_train_ridge_predictor", lambda: cv5.fit_train_ridge_predictor({}, [])),
            ("predict_ridge_values", lambda: cv5.predict_ridge_values({}, {})),
            ("compute_train_oof_rounded_pred16", lambda: cv5.compute_train_oof_rounded_pred16({}, [])),
            ("rounded_values_to_vec16", lambda: cv5.rounded_values_to_vec16({})),
            ("build_numeric_table_text", lambda: cv5.build_numeric_table_text({})),
            ("build_numeric_table_text_from_values", lambda: cv5.build_numeric_table_text_from_values({})),
            ("_build_pred16_slot_mapper", lambda: cv5._build_pred16_slot_mapper("linear16", 32, 1.0, "cpu")),
            ("train_pred16_continuous_slot_mapper", lambda: cv5.train_pred16_continuous_slot_mapper(None, None, [], 0, "linear16", [], [], {}, {})),
        ]
        with cv5._direct_l12_isolation():
            self.assertTrue(cv5._is_direct_l12_isolation_active())
            for name, fn in calls:
                with self.subTest(helper=name):
                    with self.assertRaisesRegex(RuntimeError, "Direct layer-12 isolation violation"):
                        fn()
        self.assertFalse(cv5._is_direct_l12_isolation_active())

    def test_sender_prompt_hygiene_and_dynamic_layer_specs_and_all24_perms(self) -> None:
        self.assertEqual(cv5.DIRECT_L12_SENDER_PROMPT, "この画像の内容を把握してください。")
        cv5._validate_direct_l12_sender_prompt(cv5.DIRECT_L12_SENDER_PROMPT)
        for bad in ("この画像の赤みを把握してください。", "左上を確認してください。", "check brightness"):
            with self.assertRaisesRegex(ValueError, "forbidden"):
                cv5._validate_direct_l12_sender_prompt(bad)

        cat = cv5.load_models_catalog()
        g_spec = cv5._direct_layer_arm_spec_for_spec(cat["gemma4_12b"], "gemma4_12b")
        q_spec = cv5._direct_layer_arm_spec_for_spec(cat["qwen38_27b"], "qwen38_27b")
        self.assertEqual(g_spec["reference_layer_1based"], 12)
        self.assertEqual(g_spec["pooled16_signal_key"], "decoder_layer12_4x4")
        self.assertEqual(g_spec["full256_signal_key"], "decoder_layer12_full256")
        self.assertEqual(g_spec["nonlinear_arm"], "decoder_layer12_4x4_nonlinear")
        self.assertEqual(q_spec["reference_layer_1based"], 16)
        self.assertEqual(q_spec["pooled16_signal_key"], "decoder_layer16_4x4")
        self.assertEqual(q_spec["nonlinear_arm"], "decoder_layer16_4x4_nonlinear")

        self.assertEqual(len(cv5.ALL_24_PERMS), 24)
        self.assertEqual(set(cv5.ALL_24_PERMS), set(itertools.permutations(range(4))))
        for feat in cv5.FEATURES:
            for s in range(4):
                self.assertEqual(cv5.build_feature_question_perm(feat, s), cv5.build_feature_question(feat, s))
        self.assertEqual(list(cv5.ALL_24_PERMS[4:]), sorted(cv5.ALL_24_PERMS[4:]))
        q_u, sm_u = cv5.build_feature_question_perm(cv5.DIRECT_L12_UNSEEN_QUESTION_FEATURE, 0)
        self.assertIn("2番目に明るい領域はどこですか", q_u)
        self.assertEqual(set(sm_u.values()), set(cv5.QUADRANTS))

    def test_extract_direct_layer_signals_both_architectures_excludes_padding(self) -> None:
        gm, gb, _, ggs, _ = _make_tiny_gemma4()
        g_sigs, g_meta = cv5.extract_direct_layer_signals(gm, None, gb, 1, ggs)
        self.assertEqual(tuple(g_sigs["decoder_layer1_full256"].shape), (4, 32))
        self.assertEqual(g_sigs["decoder_layer1_full256"].dtype, torch.bfloat16)
        self.assertEqual(tuple(g_sigs["decoder_layer1_4x4"].shape), (4, 32))
        self.assertEqual(g_sigs["decoder_layer1_4x4"].dtype, torch.bfloat16)
        self.assertEqual(g_meta["valid_image_tokens"], 4)
        self.assertEqual(g_meta["padding_image_tokens"], 2)
        self.assertEqual(g_meta["full256_bf16_sha256"], cv5._bf16_tensor_sha256(g_sigs["decoder_layer1_full256"]))
        self.assertEqual(g_meta["pooled16_bf16_sha256"], cv5._bf16_tensor_sha256(g_sigs["decoder_layer1_4x4"]))

        qm, qb, _, qgs, _ = _make_tiny_qwen35()
        q_sigs, q_meta = cv5.extract_direct_layer_signals(qm, None, qb, 1, qgs)
        self.assertEqual(tuple(q_sigs["decoder_layer1_full256"].shape), (4, 32))
        self.assertEqual(q_sigs["decoder_layer1_full256"].dtype, torch.bfloat16)
        self.assertEqual(q_meta["padding_image_tokens"], 0)

    def test_pre_question_slot_vector_invariance(self) -> None:
        model, _, _, _, _ = _make_tiny_gemma4()
        proc = _make_stub_chat_proc()
        raw_sig = torch.randn(16, 32, dtype=torch.float32).to(torch.bfloat16)
        entry_a = _mk_v4_split_entries("dev", 1, 50)[0]
        entry_b = dict(entry_a, oracles=_make_v4_oracle({f: "bottom_right" for f in cv5.FEATURES}, "top_left"), brightness_second_quadrant="top_left")
        emb_rms = cv5.get_scaled_emb_rms(model)
        mapper = cv5._build_direct_l12_mapper("nonlinear", 32, 16, emb_rms, "cpu").eval()
        bundle = (mapper, torch.zeros(32), torch.ones(32), "nonlinear")
        vec_map, sha_map = cv5._build_pre_question_direct_slot_map("nonlinear", {entry_a["child_id"]: raw_sig}, mapper_bundle=bundle)
        expected_sha = sha_map[entry_a["child_id"]]
        observed_shas: list[str] = []
        orig_inject = cv5.inject_slots

        def _spy_inject(base_emb, s0, s1, sig):
            observed_shas.append(cv5._bf16_tensor_sha256(sig))
            return orig_inject(base_emb, s0, s1, sig)

        with patch.object(cv5, "inject_slots", side_effect=_spy_inject):
            cv5._eval_direct_slot_receiver_perms(
                model, proc, [20, 21, 22, 23], 10, 16, [entry_a], vec_map,
                features=(*cv5.FEATURES, cv5.DIRECT_L12_UNSEEN_QUESTION_FEATURE),
                perm_indices=tuple(range(24)), batch_size=4, device="cpu",
            )
            cv5._eval_direct_slot_receiver_perms(
                model, proc, [20, 21, 22, 23], 10, 16, [entry_b], vec_map,
                features=(cv5.DIRECT_L12_UNSEEN_QUESTION_FEATURE, "redness"),
                perm_indices=tuple(range(24)), batch_size=4, device="cpu",
            )
        self.assertEqual(len(observed_shas), (5 + 2) * 24)
        self.assertTrue(all(s == expected_sha for s in observed_shas))

    def test_end_to_end_direct_layer12_cpu_and_verify_and_tampers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            smoke_e = _mk_v4_split_entries("smoke", 2, 0)
            train_e = _mk_v4_split_entries("train", 10, 10)
            dev_e = _mk_v4_split_entries("dev", 4, 30)
            eval_e = _mk_v4_split_entries("v5_eval", 4, 50)
            alt_e = []
            for idx_a, pe in enumerate(eval_e[:2]):
                pri_b2 = pe["brightness_second_quadrant"]
                alt_b2 = next(q for q in cv5.QUADRANTS if q not in (pe["oracles"]["brightness"]["argmax"], pri_b2))
                winners = {f: pe["oracles"][f]["argmax"] for f in cv5.FEATURES}
                alt_ora = _make_v4_oracle(winners, alt_b2)
                b_vals = sorted(alt_ora["brightness"]["values"].values(), reverse=True)
                alt_cid = f"{pe['parent_id']}_c768_bri2alt"
                alt_e.append({
                    "child_id": alt_cid,
                    "parent_id": pe["parent_id"],
                    "split": "v5_eval",
                    "stratum": pe["stratum"],
                    "task": cv5.DIRECT_L12_BRI2_ALT_TASK,
                    "resolution": 768,
                    "tier": pe["tier"],
                    "winner_regime": pe["winner_regime"],
                    "counts_as_independent_parent": False,
                    "is_derived": True,
                    "paired_primary_child_id": pe["child_id"],
                    "brightness_second_quadrant": alt_b2,
                    "brightness_top2_minus_top3": float(b_vals[1] - b_vals[2]),
                    "image_filename": f"{alt_cid}.png",
                    "image_sha256": f"{500 + idx_a:064x}",
                    "raw_file_sha256": pe["raw_file_sha256"],
                    "wikimedia_pageid": pe["wikimedia_pageid"],
                    "oracles": alt_ora,
                })
            man_p = root / "v5_colab_v4_manifest.json"
            m_sha = cv5._write_json_lf(man_p, {
                "schema_version": 2,
                "dataset_version": "v4",
                "stimulus_version": "v3",
                "entries": [*smoke_e, *train_e, *dev_e, *eval_e, *alt_e],
            })

            cat = cv5.load_models_catalog()["gemma4_12b"]
            model = _make_tiny_gemma4_d128()
            spec = dict(cat, capture_layers_1based=[12, 24, 36, 48], hidden_size=128)
            spec["grid_specs"] = dict(spec["grid_specs"], **{"768": dict(spec["grid_specs"]["768"], valid_image_tokens=16)})
            snap = {"limit_bytes": 40_000_000_000 * 85 // 100, "total_vram_bytes": 40_000_000_000, "sha256": cat["sha256"]}
            proc = _make_stub_chat_proc()

            exp_id = "v5c_pr7_test"
            out_model = root / "out" / exp_id / "gemma4_12b"
            out_task = out_model / "controlled_768"
            out_task.mkdir(parents=True)
            sc_sha = cv5._write_json_lf(out_model / "dev_start_check.json", {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": exp_id, "model_key": "gemma4_12b", "manifest_sha256": m_sha,
                "tasks": {
                    "controlled_768": {
                        "task": "controlled_768", "gate_verdict_allowed": False,
                        "direct_ge_075": True, "numeric_ge_090": True, "none_ci_lower_le_025": True,
                        "adopted": True,
                    }
                },
            })

            rng = np.random.default_rng(101)
            def _fake_dir_extract(m, p, b, ref_l, gs, prompt_text=cv5.DIRECT_L12_SENDER_PROMPT):
                cv5._validate_direct_l12_sender_prompt(prompt_text)
                full = torch.from_numpy(rng.normal(size=(16, 128)).astype(np.float32)).to(torch.bfloat16)
                pool = torch.from_numpy(rng.normal(size=(16, 128)).astype(np.float32)).to(torch.bfloat16)
                return (
                    {f"decoder_layer{ref_l}_full256": full, f"decoder_layer{ref_l}_4x4": pool},
                    {
                        "grid_hw": [4, 4], "valid_image_tokens": 16, "padding_image_tokens": 0,
                        "reference_layer_1based": ref_l, "layer_indices_1based": [ref_l],
                        "tail_extraction_mode": "direct_l12_image_only_v1", "pre_norm_hook": True,
                        "prompt_sha256": cv5._sha256_bytes(prompt_text.encode("utf-8")),
                        "full256_bf16_sha256": cv5._bf16_tensor_sha256(full),
                        "pooled16_bf16_sha256": cv5._bf16_tensor_sha256(pool),
                    },
                )

            def _fake_gen(m, p, rgbs, prompt, max_new, eos_ids, sender_forward_calls=1):
                return [{
                    "text": "左上は赤みが強い。",
                    "token_ids": [12, 13, 14, 1],
                    "generated_tokens": 4,
                    "stop_reason": "eos",
                    "sender_forward_calls": sender_forward_calls,
                } for _ in rgbs]

            def _fake_gen1(m, p, rgb, prompt, max_new, eos_ids, sender_forward_calls=1):
                return _fake_gen(m, p, [rgb], prompt, max_new, eos_ids, sender_forward_calls=sender_forward_calls)[0]

            dp_sha = cv5._sha256_bytes(cv5.DIRECT_L12_SENDER_PROMPT.encode("utf-8"))
            cache_task = root / "cache" / exp_id / "gemma4_12b" / "controlled_768"

            # 1) smoke + train: 0 generation calls, separate signals_direct_* namespace
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_direct_layer_signals", side_effect=_fake_dir_extract), \
                 patch.object(cv5, "_generate_one_greedy_nocache", side_effect=AssertionError("smoke/train must skip JA gen")), \
                 patch.object(cv5, "_generate_batch_greedy_nocache", side_effect=AssertionError("smoke/train must skip JA gen")), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                ex_st = cv5.main([
                    "--stage", "extract-and-generate", "--prereq-mode", "direct-layer12",
                    "--exp-id", exp_id, "--model-key", "gemma4_12b", "--model-dir", str(root / "m"),
                    "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "smoke", "train", "--skip-shard-hash",
                ], return_result=True)
            self.assertEqual(ex_st["signals_namespace"], f"signals_direct_{dp_sha[:12]}")
            self.assertIsNone(ex_st["gen_batch_size"])
            self.assertFalse((cache_task / "signals").exists())
            self.assertFalse((cache_task / f"generations_direct_{dp_sha[:12]}").exists())

            # 2) dev extract + JA generations
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_direct_layer_signals", side_effect=_fake_dir_extract), \
                 patch.object(cv5, "_generate_batch_greedy_nocache", side_effect=_fake_gen), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                cv5.main([
                    "--stage", "extract-and-generate", "--prereq-mode", "direct-layer12",
                    "--exp-id", exp_id, "--model-key", "gemma4_12b", "--model-dir", str(root / "m"),
                    "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "dev", "--gen-batch-size", "2", "--skip-shard-hash",
                ], return_result=True)

            # 3) dev eval (real training of linear + nonlinear + real PCA+uint8 32 & 128 codecs + power analysis)
            with patch.object(cv5, "DIRECT_L12_MAPPER_MAX_EPOCHS", 2), \
                 patch.object(cv5, "DIRECT_L12_MAPPER_PATIENCE", 2), \
                 patch.object(cv5, "DIRECT_L12_POWER_DRAWS", 500), \
                 patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", side_effect=lambda p, rgb, qt, dev: {"input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.ones(1, 4, dtype=torch.long), "position_ids": torch.arange(4).unsqueeze(0)}), \
                 patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                 patch.object(cv5, "_eos_token_ids", return_value=[1]), \
                 patch.object(cv5, "_select_slot_token_id", return_value=10), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                dev_doc = cv5.main([
                    "--stage", "direct-layer12-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--split", "dev",
                    "--gen-batch-size", "2", "--eval-batch-size", "4", "--mapper-micro-batch", "4", "--full256-batch-size", "2",
                    "--skip-shard-hash",
                ], return_result=True)
            self.assertFalse(dev_doc["gate_verdict_allowed"])
            self.assertIn(dev_doc["primary_ja"], cv5.DIRECT_L12_JA_ARMS)
            self.assertEqual(dev_doc["quant_stats"]["quant_32_linear"]["packet_bytes"], 520)
            self.assertEqual(dev_doc["quant_stats"]["quant_128_nonlinear"]["packet_bytes"], 2056)
            self.assertIsNotNone(dev_doc["mapper_train_metas"]["nonlinear"]["pos_mix_stats"])
            self.assertEqual(set(dev_doc["power_analysis"]["by_sample_size"].keys()), {"128", "256", "384", "512"})

            # 4) Freeze preregistration markdown
            der_sha = cv5._canonical_json_sha(cv5.build_cross_parent_derangement_map(eval_e, seed=cv5.DERANGEMENT_SEED))
            pr_p = root / "prereg_pr7.md"
            pr_lines = [
                f"manifest_sha256={m_sha}",
                f"dev_start_check_sha256={sc_sha}",
                f"dev_direct_layer12_selection_sha256={cv5._sha256_file(out_task / 'dev_direct_layer12_selection.json')}",
                f"mappers_sha256={dev_doc['mappers_sha256']}",
                f"direct_prompt_sha256={dp_sha}",
                f"derangement_seed={cv5.DERANGEMENT_SEED}",
                f"derangement_map_sha256={der_sha}",
                "bonferroni_m=3",
                "eval_batch_size=4",
                "gen_batch_size=2",
                "mapper_micro_batch=4",
                "full256_batch_size=2",
                f"primary_fixed_arm=decoder_layer12_4x4_nonlinear",
                f"primary_ja={dev_doc['primary_ja']}",
            ]
            pr_p.write_bytes(("\n".join(pr_lines) + "\n").encode("utf-8"))

            # 5) v5_eval extract (includes 2 bri2_alt companion entries in separate subdir)
            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_direct_layer_signals", side_effect=_fake_dir_extract), \
                 patch.object(cv5, "_generate_batch_greedy_nocache", side_effect=_fake_gen), \
                 patch.object(cv5, "_generate_one_greedy_nocache", side_effect=_fake_gen1), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                ex_ev = cv5.main([
                    "--stage", "extract-and-generate", "--prereq-mode", "direct-layer12",
                    "--exp-id", exp_id, "--model-key", "gemma4_12b", "--model-dir", str(root / "m"),
                    "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--splits", "v5_eval",
                    "--gen-batch-size", "2", "--prereg-path", str(pr_p), "--skip-shard-hash",
                ], return_result=True)
            self.assertEqual(ex_ev["count"], 4)
            self.assertEqual(ex_ev["companion_bri2_alt"]["count"], 2)
            self.assertFalse(ex_ev["companion_bri2_alt"]["counts_as_independent_parent"])

            # 6) v5_eval direct-layer12-eval + emit-payload check
            script = cv5.build_colab_payload_script(
                stage="direct-layer12-eval", model_key="gemma4_12b", model_dir="/m",
                manifest="m.json", image_dir="/img", gen_batch_size=2, eval_batch_size=4,
                mapper_micro_batch=4, full256_batch_size=2, prereq_mode="direct-layer12",
            )
            self.assertIn("direct-layer12-eval", script)
            self.assertIn("--mapper-micro-batch", script)

            with patch.object(cv5, "_load_colab_model", return_value=(model, proc, snap, spec)), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", side_effect=lambda p, rgb, qt, dev: {"input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.ones(1, 4, dtype=torch.long), "position_ids": torch.arange(4).unsqueeze(0)}), \
                 patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]), \
                 patch.object(cv5, "_eos_token_ids", return_value=[1]), \
                 patch.object(cv5, "_select_slot_token_id", return_value=10), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                ev_sum = cv5.main([
                    "--stage", "direct-layer12-eval", "--exp-id", exp_id, "--model-key", "gemma4_12b",
                    "--model-dir", str(root / "m"), "--manifest", str(man_p), "--image-dir", str(root / "img"),
                    "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"),
                    "--task", "controlled_768", "--split", "v5_eval", "--prereg-path", str(pr_p),
                    "--gen-batch-size", "2", "--eval-batch-size", "4", "--mapper-micro-batch", "4", "--full256-batch-size", "2",
                    "--skip-shard-hash",
                ], return_result=True)
            self.assertEqual(ev_sum["schema_version"], cv5.DIRECT_L12_SCHEMA_VERSION)
            self.assertFalse(ev_sum["gate_verdict_allowed"])
            self.assertEqual(ev_sum["independent_parents"], 4)
            self.assertEqual(ev_sum["bri2_alt_pair_count"], 2)
            self.assertEqual(ev_sum["m_bonferroni"], 3)
            self.assertEqual(ev_sum["bootstrap"]["bonf_lower_key"], "lower98_33")
            self.assertEqual(ev_sum["bootstrap"]["bonf_upper_key"], "upper98_33")
            self.assertFalse(ev_sum["support_flags"]["gate_verdict_allowed"])
            self.assertFalse(ev_sum["unseen_bri2"]["counts_as_independent_parent"])
            nl_sum = ev_sum["arms"]["decoder_layer12_4x4_nonlinear"]
            self.assertEqual(set(nl_sum["per_regime"].keys()), {"bijection", "shared_pair"})
            self.assertIn("unused20_strict_all20_accuracy", nl_sum)
            self.assertIn("cyclic4_strict_all4_accuracy", nl_sum)
            self.assertIn("within_pair_swapped", ev_sum["unseen_bri2"]["pair_summaries"]["decoder_layer12_4x4_nonlinear"])
            det_pairs_check = json.loads((out_task / "direct_layer12_eval_details.json").read_text(encoding="utf-8"))["unseen_bri2_pairs"]
            for ctrl_arm in ("none_text", "zero_slots", "const_slots"):
                ps_c = ev_sum["unseen_bri2"]["pair_summaries"][ctrl_arm]
                self.assertEqual(ps_c["pair_count"], 2)
                self.assertIn("pair_both_correct_strict", ps_c["normal"])
                self.assertIn("pair_both_correct_score_product", ps_c["normal"])
                self.assertIsNone(ps_c["within_pair_swapped"])
                self.assertIn(ctrl_arm, det_pairs_check[0]["arms"])
                self.assertNotIn("p_s", det_pairs_check[0]["arms"][ctrl_arm])

            for fn in (
                "summary.json", "eval_parents.csv", "message_stats.json",
                "direct_layer12_eval_details.json", "direct_layer12_ja_eval_details.json",
                "dev_direct_layer12_selection.json", "extract_summary_v5_eval.json",
            ):
                self.assertNotIn(b"\r", (out_task / fn).read_bytes(), fn)

            sum_p = out_task / "summary.json"
            v_res = cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            self.assertTrue(v_res["verified"])
            self.assertEqual(v_res["m_bonferroni"], 3)
            self.assertEqual(v_res["parents"], 4)
            self.assertEqual(v_res["bri2_alt_pair_count"], 2)

            # Negative tamper checks
            orig_sum = sum_p.read_bytes()
            det_p = out_task / "direct_layer12_eval_details.json"
            orig_det = det_p.read_bytes()
            ja_det_p = out_task / "direct_layer12_ja_eval_details.json"
            orig_ja_det = ja_det_p.read_bytes()
            ex_p = out_task / "extract_summary_v5_eval.json"
            orig_ex = ex_p.read_bytes()

            # a) duplicate image row in direct_layer12_eval_details.json
            bd = json.loads(orig_det.decode("utf-8"))
            bd["images"].append(dict(bd["images"][0]))
            bs = json.loads(orig_sum.decode("utf-8"))
            bs["details_sha256"] = cv5._write_json_lf(det_p, bd)
            cv5._write_json_lf(sum_p, bs)
            with self.assertRaisesRegex(ValueError, "duplicate child_id"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            det_p.write_bytes(orig_det)
            sum_p.write_bytes(orig_sum)

            # b) duplicate pair row in unseen_bri2_pairs
            bd_p = json.loads(orig_det.decode("utf-8"))
            bd_p["unseen_bri2_pairs"].append(dict(bd_p["unseen_bri2_pairs"][0]))
            bs_p = json.loads(orig_sum.decode("utf-8"))
            bs_p["details_sha256"] = cv5._write_json_lf(det_p, bd_p)
            cv5._write_json_lf(sum_p, bs_p)
            with self.assertRaisesRegex(ValueError, "duplicate child_id"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            det_p.write_bytes(orig_det)
            sum_p.write_bytes(orig_sum)

            # c) mutated perm_logits in direct_layer12_eval_details.json
            bd_l = json.loads(orig_det.decode("utf-8"))
            nl_cell = bd_l["images"][0]["arms"]["decoder_layer12_4x4_nonlinear"]["redness"]
            orig_g = eval_e[0]["oracles"]["redness"]["argmax"]
            cur_res = cv5.score_perm_logits(
                nl_cell["l"], orig_g, perm_indices=(0, 1, 2, 3),
                top1_valid=cv5._decode_valid_bits(nl_cell["v"], 24, "test"),
            )
            alt_q = next(q for q in cv5.QUADRANTS if q != cur_res["pred_quadrant"] and (cur_res["score"] == 0.0 or q != orig_g))
            alt_qi = cv5.QUADRANTS.index(alt_q)
            nl_cell["l"] = [
                [100.0 if sym_i == perm.index(alt_qi) else -100.0 for sym_i in range(4)]
                for perm in cv5.ALL_24_PERMS
            ]
            bs_l = json.loads(orig_sum.decode("utf-8"))
            bs_l["details_sha256"] = cv5._write_json_lf(det_p, bd_l)
            cv5._write_json_lf(sum_p, bs_l)
            with self.assertRaises(ValueError):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            det_p.write_bytes(orig_det)
            sum_p.write_bytes(orig_sum)

            # d) duplicate image row in direct_layer12_ja_eval_details.json
            bj = json.loads(orig_ja_det.decode("utf-8"))
            bj["images"].append(dict(bj["images"][0]))
            bs_j = json.loads(orig_sum.decode("utf-8"))
            bs_j["ja_details_sha256"] = cv5._write_json_lf(ja_det_p, bj)
            cv5._write_json_lf(sum_p, bs_j)
            with self.assertRaisesRegex(ValueError, "duplicate child_id"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            ja_det_p.write_bytes(orig_ja_det)
            sum_p.write_bytes(orig_sum)

            # e) mutated force_diagnostic_used=true on summary.json and extract_summary_v5_eval.json
            bs_fd = json.loads(orig_sum.decode("utf-8"))
            bs_fd["force_diagnostic_used"] = True
            cv5._write_json_lf(sum_p, bs_fd)
            with self.assertRaisesRegex(ValueError, "force-diagnostic"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            sum_p.write_bytes(orig_sum)

            be_fd = json.loads(orig_ex.decode("utf-8"))
            be_fd["force_diagnostic_used"] = True
            cv5._write_json_lf(ex_p, be_fd)
            with self.assertRaisesRegex(ValueError, "force-diagnostic"):
                cv5.verify_colab_summary(sum_p, manifest_path=man_p)
            ex_p.write_bytes(orig_ex)


if __name__ == "__main__":
    unittest.main()

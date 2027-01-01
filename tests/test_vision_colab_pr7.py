"""Unit tests for PR #6 deferred review fixes (Part 2A), PR #7 direct layer-12 harness (Part 2B), and PR #7 Round 1 review fixes."""
from __future__ import annotations

import contextlib
import copy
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
            # Primary controlled_768 entries are controlled edits of natural_768 (same as the real v4 manifest).
            "is_derived": (task != "natural_768"),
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


# ---------------------------------------------------------------------------
# PR #7 Round 1 external review fixes (Astra P0/P1/P2, Fable P1-1/P2-1..3/P3-3/P3-4/P3-8/P3-9)
# ---------------------------------------------------------------------------

_FX_EXP_ID = "v5c_pr7_r1"
_FX_NL_ARM = "decoder_layer12_4x4_nonlinear"


def _build_direct_l12_fixture(root: Path) -> dict:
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
            "child_id": alt_cid, "parent_id": pe["parent_id"], "split": "v5_eval", "stratum": pe["stratum"],
            "task": cv5.DIRECT_L12_BRI2_ALT_TASK, "resolution": 768, "tier": pe["tier"],
            "winner_regime": pe["winner_regime"], "counts_as_independent_parent": False, "is_derived": True,
            "paired_primary_child_id": pe["child_id"], "brightness_second_quadrant": alt_b2,
            "brightness_top2_minus_top3": float(b_vals[1] - b_vals[2]), "image_filename": f"{alt_cid}.png",
            "image_sha256": f"{500 + idx_a:064x}", "raw_file_sha256": pe["raw_file_sha256"],
            "wikimedia_pageid": pe["wikimedia_pageid"], "oracles": alt_ora,
        })
    man_p = root / "v5_colab_v4_manifest.json"
    m_sha = cv5._write_json_lf(man_p, {
        "schema_version": 2, "dataset_version": "v4", "stimulus_version": "v3",
        "entries": [*smoke_e, *train_e, *dev_e, *eval_e, *alt_e],
    })
    cat = cv5.load_models_catalog()["gemma4_12b"]
    model = _make_tiny_gemma4_d128()
    spec = dict(cat, capture_layers_1based=[12, 24, 36, 48], hidden_size=128)
    spec["grid_specs"] = dict(spec["grid_specs"], **{"768": dict(spec["grid_specs"]["768"], valid_image_tokens=16)})
    snap = {"limit_bytes": 40_000_000_000 * 85 // 100, "total_vram_bytes": 40_000_000_000, "sha256": cat["sha256"]}
    out_model = root / "out" / _FX_EXP_ID / "gemma4_12b"
    out_task = out_model / "controlled_768"
    out_task.mkdir(parents=True)
    sc_sha = cv5._write_json_lf(out_model / "dev_start_check.json", {
        "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
        "exp_id": _FX_EXP_ID, "model_key": "gemma4_12b", "manifest_sha256": m_sha,
        "tasks": {"controlled_768": {
            "task": "controlled_768", "gate_verdict_allowed": False,
            "direct_ge_075": True, "numeric_ge_090": True, "none_ci_lower_le_025": True, "adopted": True,
        }},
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
            "text": "左上は赤みが強い。", "token_ids": [12, 13, 14, 1], "generated_tokens": 4,
            "stop_reason": "eos", "sender_forward_calls": sender_forward_calls,
        } for _ in rgbs]

    def _fake_gen1(m, p, rgb, prompt, max_new, eos_ids, sender_forward_calls=1):
        return _fake_gen(m, p, [rgb], prompt, max_new, eos_ids, sender_forward_calls=sender_forward_calls)[0]

    return {
        "root": root, "man_p": man_p, "m_sha": m_sha, "sc_sha": sc_sha, "eval_e": eval_e,
        "model": model, "spec": spec, "snap": snap, "proc": _make_stub_chat_proc(),
        "out_task": out_task, "cache_task": root / "cache" / _FX_EXP_ID / "gemma4_12b" / "controlled_768",
        "fake_extract": _fake_dir_extract, "fake_gen": _fake_gen, "fake_gen1": _fake_gen1,
        "dp_sha": cv5._sha256_bytes(cv5.DIRECT_L12_SENDER_PROMPT.encode("utf-8")),
    }


def _fx_common_argv(fx: dict) -> list[str]:
    root = fx["root"]
    return [
        "--exp-id", _FX_EXP_ID, "--model-key", "gemma4_12b", "--model-dir", str(root / "m"),
        "--manifest", str(fx["man_p"]), "--image-dir", str(root / "img"),
        "--out-dir", str(root / "out"), "--cache-dir", str(root / "cache"), "--task", "controlled_768",
        "--skip-shard-hash",
    ]


def _fx_extract(fx: dict, splits: list[str], *, prereg: Path | None = None, force: bool = False) -> dict:
    argv = ["--stage", "extract-and-generate", "--prereq-mode", "direct-layer12", *_fx_common_argv(fx),
            "--splits", *splits, "--gen-batch-size", "2"]
    if prereg is not None:
        argv += ["--prereg-path", str(prereg)]
    if force:
        argv += ["--force-diagnostic"]
    with patch.object(cv5, "_load_colab_model", return_value=(fx["model"], fx["proc"], fx["snap"], fx["spec"])), \
         patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
         patch.object(cv5, "_encode_image_batch", return_value={}), \
         patch.object(cv5, "extract_direct_layer_signals", side_effect=fx["fake_extract"]), \
         patch.object(cv5, "_generate_batch_greedy_nocache", side_effect=fx["fake_gen"]), \
         patch.object(cv5, "_generate_one_greedy_nocache", side_effect=fx["fake_gen1"]), \
         patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
         patch("torch.cuda.empty_cache"):
        return cv5.main(argv, return_result=True)


def _fx_eval(fx: dict, split: str, *, prereg: Path | None = None, force: bool = False, extra_patches=()) -> dict:
    argv = ["--stage", "direct-layer12-eval", *_fx_common_argv(fx), "--split", split,
            "--gen-batch-size", "2", "--eval-batch-size", "4", "--mapper-micro-batch", "4", "--full256-batch-size", "2"]
    if prereg is not None:
        argv += ["--prereg-path", str(prereg)]
    if force:
        argv += ["--force-diagnostic"]
    with contextlib.ExitStack() as stack:
        for cm in (
            patch.object(cv5, "DIRECT_L12_MAPPER_MAX_EPOCHS", 2),
            patch.object(cv5, "DIRECT_L12_MAPPER_PATIENCE", 2),
            patch.object(cv5, "DIRECT_L12_POWER_DRAWS", 500),
            patch.object(cv5, "_load_colab_model", return_value=(fx["model"], fx["proc"], fx["snap"], fx["spec"])),
            patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"),
            patch.object(cv5, "_encode_image_batch", side_effect=lambda p, rgb, qt, dev: {
                "input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.ones(1, 4, dtype=torch.long),
                "position_ids": torch.arange(4).unsqueeze(0),
            }),
            patch.object(cv5, "_check_answer_tokens", return_value=[20, 21, 22, 23]),
            patch.object(cv5, "_eos_token_ids", return_value=[1]),
            patch.object(cv5, "_select_slot_token_id", return_value=10),
            patch.object(cv5, "_check_vram", return_value=20_000_000_000),
            patch("torch.cuda.empty_cache"),
            *extra_patches,
        ):
            stack.enter_context(cm)
        return cv5.main(argv, return_result=True)


def _fx_freeze_prereg(fx: dict, dev_doc: dict) -> Path:
    der_sha = cv5._canonical_json_sha(cv5.build_cross_parent_derangement_map(fx["eval_e"], seed=cv5.DERANGEMENT_SEED))
    pr_p = fx["root"] / "prereg_pr7_r1.md"
    pr_lines = [
        f"manifest_sha256={fx['m_sha']}",
        f"dev_start_check_sha256={fx['sc_sha']}",
        f"dev_direct_layer12_selection_sha256={cv5._sha256_file(fx['out_task'] / 'dev_direct_layer12_selection.json')}",
        f"mappers_sha256={dev_doc['mappers_sha256']}",
        f"direct_prompt_sha256={fx['dp_sha']}",
        f"derangement_seed={cv5.DERANGEMENT_SEED}",
        f"derangement_map_sha256={der_sha}",
        "bonferroni_m=3", "eval_batch_size=4", "gen_batch_size=2", "mapper_micro_batch=4", "full256_batch_size=2",
        f"primary_fixed_arm={_FX_NL_ARM}",
        f"primary_ja={dev_doc['primary_ja']}",
    ]
    pr_p.write_bytes(("\n".join(pr_lines) + "\n").encode("utf-8"))
    return pr_p


class TestPR7Round1ReviewFixes(unittest.TestCase):
    def test_astra_p0_real_v4_manifest_primary_accepted_companion_rejected_and_fable_shortcuts(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        man_v4 = Path(_lp(repo_root / "experiments" / "vision" / "v5_colab_v4_manifest.json"))
        _, ents, _ = cv5.load_colab_manifest(man_v4, task_filter="controlled_768")
        ev = sorted([e for e in ents if e["split"] == "v5_eval"], key=lambda x: x["child_id"])
        self.assertEqual(len(ev), 512)
        # Real primary controlled_768 entries are controlled edits (is_derived=True) yet independent parents.
        self.assertTrue(all(e["is_derived"] is True for e in ev))
        self.assertTrue(all(e["counts_as_independent_parent"] is True for e in ev))
        meta = cv5._validate_primary_v5_eval_entries(ev, expected_task="controlled_768")
        self.assertEqual(len(meta), 512)
        alt = cv5._load_direct_l12_bri2_alt_entries(man_v4, ev)
        self.assertEqual(len(alt), 64)
        with self.assertRaisesRegex(ValueError, "Non-independent entry leaked"):
            cv5._validate_primary_v5_eval_entries([*ev, alt[0]], expected_task="controlled_768")
        relabeled = dict(alt[0], task="controlled_768", counts_as_independent_parent=True)
        with self.assertRaisesRegex(ValueError, "Companion entry leaked"):
            cv5._validate_primary_v5_eval_entries([*ev[1:], relabeled], expected_task="controlled_768")
        with self.assertRaisesRegex(ValueError, "task"):
            cv5._validate_primary_v5_eval_entries([dict(ev[0], task="natural_768")], expected_task="controlled_768")
        with self.assertRaisesRegex(ValueError, "Duplicate parent_id"):
            cv5._validate_primary_v5_eval_entries([ev[0], dict(ev[0], child_id="dup_c768")], expected_task="controlled_768")

        # Fable P1-1: 512-parent prior and contrast top-1 coincidence are disclosed exactly.
        sb = cv5.compute_unseen_bri2_shortcut_baselines(ev)
        self.assertEqual(sb["images"], 512)
        self.assertEqual(sb["gold_quadrant_counts"], {"top_left": 159, "top_right": 176, "bottom_left": 88, "bottom_right": 89})
        self.assertEqual(sb["majority_quadrant"], "top_right")
        self.assertEqual(sb["majority_quadrant_accuracy"], 0.34375)
        self.assertEqual(sb["predict_top1_feature_winner_accuracy"]["contrast"], 0.4375)

        # Fable P3-8 / P3-9: sanitized manifest and refreshed audit.
        raw_m = man_v4.read_bytes()
        win_user_json = ("C:" + "\\" * 2 + "Users").encode("utf-8")
        self.assertNotIn(win_user_json, raw_m)
        self.assertEqual(json.loads(raw_m.decode("utf-8"))["cache_root"], "~/.cache/beyond-tokens-vision-data/colab_v5_v4")
        aud_p = Path(_lp(repo_root / "results" / "vision" / "v5_colab" / "dataset_audit_v4.json"))
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        self.assertFalse(aud["gate_verdict_allowed"])
        self.assertEqual(aud["manifest_sha256"], cv5._sha256_bytes(raw_m))
        self.assertEqual(aud["manifest_bytes"], len(raw_m))
        self.assertEqual(aud["commons_metadata_cache"], "~/.cache/beyond-tokens-vision-data/colab_v5_v4/commons_metadata_cache.json")
        self.assertEqual(aud["unknown_artist_parents_by_split"], {"smoke": 0, "train": 10, "dev": 3, "v5_eval": 9})
        sc_aud = aud["unseen_512_brightness_second_shortcut_audit"]
        self.assertEqual(sc_aud["gold_quadrant_counts"], sb["gold_quadrant_counts"])
        self.assertEqual(sc_aud["predict_top1_feature_winner_accuracy"], sb["predict_top1_feature_winner_accuracy"])
        self.assertTrue(sc_aud["pair_balanced_per_quadrant"])

    def test_prompt_terms_guard_and_support_flags_gate(self) -> None:
        cv5._validate_direct_l12_sender_prompt(cv5.DIRECT_L12_SENDER_PROMPT)
        self.assertEqual(cv5._sha256_bytes(cv5.DIRECT_L12_SENDER_PROMPT.encode("utf-8"))[:12], "a16589f1eccf")
        for bad in ("明るい所を見て", "暗い部分", "赤い物", "細かい模様", "粗い部分", "領域ごと", "区画を", "象限", "each Quadrant"):
            with self.assertRaisesRegex(ValueError, "forbidden"):
                cv5._validate_direct_l12_sender_prompt(bad)
        with cv5._direct_l12_isolation():
            with self.assertRaisesRegex(RuntimeError, "Direct layer-12 isolation violation"):
                cv5.evaluate_self_embed_table_equivalence(None, None, [], 0, [], {})
        boot = {
            "bonf_lower_key": "lower98_33",
            "differences": {
                k: {"mean": 0.5, "lower98_33": 0.2} for k in ("nonlinear_minus_none", "nonlinear_minus_swapped", "nonlinear_minus_primary_ja")
            },
        }
        self.assertTrue(cv5.compute_direct_l12_support_flags(boot)["beats_primary_ja_supported"])
        blocked = cv5.compute_direct_l12_support_flags(boot, allow_support=False)
        self.assertEqual(blocked, {"communication_effect_supported": False, "beats_primary_ja_supported": False, "gate_verdict_allowed": False})

    def test_dev_mapper_regeneration_invalidates_ckpts_and_chunk_resume_is_exact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_direct_l12_fixture(Path(td))
            _fx_extract(fx, ["smoke", "train"])
            _fx_extract(fx, ["dev"])
            chunk1 = patch.object(cv5, "DIRECT_L12_EVAL_CKPT_CHUNK_IMAGES", 1)
            dev1 = _fx_eval(fx, "dev", extra_patches=(chunk1,))
            sel_p = fx["out_task"] / "dev_direct_layer12_selection.json"
            sel1 = sel_p.read_bytes()
            ck_dir = fx["cache_task"] / "direct_layer12_ckpts_dev"
            nl_parts = sorted(ck_dir.glob(f"arm_{_FX_NL_ARM}__part*.pt"))
            self.assertEqual([p.name for p in nl_parts], [f"arm_{_FX_NL_ARM}__part{i:03d}.pt" for i in range(4)])
            part_obj = torch.load(nl_parts[2], map_location="cpu", weights_only=True)
            self.assertEqual(part_obj["ckpt_meta"]["mappers_sha256"], dev1["mappers_sha256"])
            self.assertTrue(cv5._is_sha256_hex(part_obj["arm_input_sha256"]))
            self.assertEqual(len(part_obj["chunk_child_ids"]), 1)
            self.assertIsInstance(part_obj["step_peak_reserved_bytes"], int)
            mc_obj = torch.load(ck_dir / "mappers_and_codecs.pt", map_location="cpu", weights_only=True)
            self.assertEqual(mc_obj["mappers_sha256"], dev1["mappers_sha256"])
            self.assertIn("tr_pool_sha256", mc_obj["ckpt_meta"])

            calls: dict[str, list[list[str]]] = {"slot": [], "text": []}
            orig_slot = cv5._eval_direct_slot_receiver_perms
            orig_text = cv5._eval_direct_text_prompts_perms

            def _spy_slot(*a, **k):
                calls["slot"].append([e["child_id"] for e in a[5]])
                return orig_slot(*a, **k)

            def _spy_text(*a, **k):
                calls["text"].append([e["child_id"] for e in a[3]])
                return orig_text(*a, **k)

            # (a) Colab disconnect mid-arm: final arm checkpoints gone, one chunk missing -> only that chunk is recomputed.
            for stem in (f"arm_{_FX_NL_ARM}", "arm_none_text", "arm_free_ja_32"):
                (ck_dir / f"{stem}.pt").unlink()
            (ck_dir / f"arm_{_FX_NL_ARM}__part002.pt").unlink()
            (ck_dir / "arm_none_text__part001.pt").unlink()
            dev2 = _fx_eval(fx, "dev", extra_patches=(
                patch.object(cv5, "DIRECT_L12_EVAL_CKPT_CHUNK_IMAGES", 1),
                patch.object(cv5, "_eval_direct_slot_receiver_perms", side_effect=_spy_slot),
                patch.object(cv5, "_eval_direct_text_prompts_perms", side_effect=_spy_text),
            ))
            self.assertEqual(len(calls["slot"]), 1)
            self.assertEqual(len(calls["slot"][0]), 1)
            self.assertEqual(len(calls["text"]), 1)
            self.assertEqual(len(calls["text"][0]), 1)
            self.assertEqual(dev2["mappers_sha256"], dev1["mappers_sha256"])
            self.assertEqual(sel_p.read_bytes(), sel1)

            # (b) dev mapper regeneration (different seed) invalidates every stale arm checkpoint.
            calls["slot"].clear()
            calls["text"].clear()
            (fx["cache_task"] / "direct_l12_mappers_gemma4_12b_controlled_768.pt").unlink()
            dev3 = _fx_eval(fx, "dev", extra_patches=(
                patch.object(cv5, "TRAIN_SEED", cv5.TRAIN_SEED + 17),
                patch.object(cv5, "DIRECT_L12_EVAL_CKPT_CHUNK_IMAGES", 1),
                patch.object(cv5, "_eval_direct_slot_receiver_perms", side_effect=_spy_slot),
                patch.object(cv5, "_eval_direct_text_prompts_perms", side_effect=_spy_text),
            ))
            self.assertNotEqual(dev3["mappers_sha256"], dev1["mappers_sha256"])
            n_dev = 4
            slot_imgs = sum(len(c) for c in calls["slot"])
            # 4 continuous + full256 + 4 swapped + zero + const + 4 quant = 15 slot arms, all re-evaluated.
            self.assertGreaterEqual(slot_imgs, 15 * n_dev)
            self.assertGreaterEqual(sum(len(c) for c in calls["text"]), (1 + 14 + 4) * n_dev)
            for p in ck_dir.glob("arm_*.pt"):
                obj = torch.load(p, map_location="cpu", weights_only=True)
                self.assertEqual(obj["ckpt_meta"]["mappers_sha256"], dev3["mappers_sha256"], p.name)
            sel3 = json.loads(sel_p.read_text(encoding="utf-8"))
            self.assertEqual(sel3["mappers_sha256"], dev3["mappers_sha256"])

    def test_force_diagnostic_taint_and_verify_completeness_tampers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_direct_l12_fixture(Path(td))
            _fx_extract(fx, ["smoke", "train"])
            _fx_extract(fx, ["dev"])
            dev_doc = _fx_eval(fx, "dev")
            pr_p = _fx_freeze_prereg(fx, dev_doc)
            ex_ev = _fx_extract(fx, ["v5_eval"], prereg=pr_p)
            self.assertFalse(ex_ev["force_diagnostic_used"])
            ev_sum = _fx_eval(fx, "v5_eval", prereg=pr_p)
            self.assertEqual(ev_sum["adoption_status"], "adopted")
            self.assertEqual(ev_sum["unseen_bri2"]["primary_endpoint"], "pair_64_both_correct_and_within_pair_swap")
            self.assertEqual(
                ev_sum["unseen_bri2"]["primary_512_shortcut_baselines"],
                cv5.compute_unseen_bri2_shortcut_baselines(fx["eval_e"]),
            )
            out_task = fx["out_task"]
            sum_p = out_task / "summary.json"
            det_p = out_task / "direct_layer12_eval_details.json"
            ja_det_p = out_task / "direct_layer12_ja_eval_details.json"
            self.assertTrue(cv5.verify_colab_summary(sum_p, manifest_path=fx["man_p"])["verified"])
            orig_sum = sum_p.read_bytes()
            orig_det = det_p.read_bytes()
            orig_ja_det = ja_det_p.read_bytes()

            def _tamper_summary(mutate, regex: str) -> None:
                doc = json.loads(orig_sum.decode("utf-8"))
                mutate(doc)
                cv5._write_json_lf(sum_p, doc)
                try:
                    with self.assertRaisesRegex(ValueError, regex):
                        cv5.verify_colab_summary(sum_p, manifest_path=fx["man_p"])
                finally:
                    sum_p.write_bytes(orig_sum)

            def _tamper_details(path: Path, orig: bytes, sha_key: str, mutate, regex: str) -> None:
                d_doc = json.loads(orig.decode("utf-8"))
                mutate(d_doc)
                s_doc = json.loads(orig_sum.decode("utf-8"))
                s_doc[sha_key] = cv5._write_json_lf(path, d_doc)
                cv5._write_json_lf(sum_p, s_doc)
                try:
                    with self.assertRaisesRegex(ValueError, regex):
                        cv5.verify_colab_summary(sum_p, manifest_path=fx["man_p"])
                finally:
                    path.write_bytes(orig)
                    sum_p.write_bytes(orig_sum)

            def _bump_first_diff(boot_doc: dict) -> None:
                first = sorted(boot_doc["differences"])[0]
                boot_doc["differences"][first]["mean"] = round(boot_doc["differences"][first]["mean"] + 0.001, 12)

            # Astra P2 / Fable P2-1: secondary bootstraps are recomputed.
            _tamper_summary(lambda d: _bump_first_diff(d["exploratory_bootstrap"]), "exploratory_bootstrap")
            _tamper_summary(lambda d: _bump_first_diff(d["byte_budget_bootstrap"]), "byte_budget_bootstrap")
            _tamper_summary(
                lambda d: _bump_first_diff(d["unseen_bri2"]["nonlinear_vs_within_pair_swapped_bootstrap"]),
                "nonlinear_vs_within_pair_swapped_bootstrap",
            )
            # Fable P1-1: shortcut baselines and endpoint are recomputed.
            _tamper_summary(
                lambda d: d["unseen_bri2"]["primary_512_shortcut_baselines"].update(majority_quadrant_accuracy=0.99),
                "primary_512_shortcut_baselines",
            )
            _tamper_summary(lambda d: d["unseen_bri2"].update(primary_endpoint="primary_512"), "primary_endpoint")
            # Fable P2-1: key sets, prompt text, mapper metas, quant quality values.
            _tamper_summary(lambda d: d["arms"].update(bogus_arm=copy.deepcopy(d["arms"]["none_text"])), "arms key set")
            _tamper_summary(
                lambda d: d["unseen_bri2"]["primary_summaries"].update(bogus_arm=copy.deepcopy(d["unseen_bri2"]["primary_summaries"]["none_text"])),
                "primary_summaries key set",
            )
            _tamper_summary(lambda d: d.update(direct_sender_prompt="この画像を見てください。"), "direct_sender_prompt")
            _tamper_summary(lambda d: d["mapper_train_metas"].update(bogus=1), "mapper_train_metas")
            _tamper_summary(lambda d: d["quant_stats"]["quant_32_linear"].update(mean_cosine=1.5), "quality values")
            _tamper_summary(lambda d: d.update(receiver_schedule_256_sha256="0" * 64), "receiver_schedule_256_sha256")
            _tamper_summary(lambda d: d.update(bonferroni_m=4), "bonferroni_m")
            # Details: header, slot_vec_sha256, per-image metadata, p_n consistency.
            _tamper_details(det_p, orig_det, "details_sha256", lambda d: d.update(reference_layer_1based=16), "header reference_layer_1based")
            _tamper_details(ja_det_p, orig_ja_det, "ja_details_sha256", lambda d: d.update(exp_id="other"), "header exp_id")
            _tamper_details(
                det_p, orig_det, "details_sha256",
                lambda d: d["images"][0]["slot_vec_sha256"].update(decoder_layer12_4x4_raw="A" * 64),
                "slot_vec_sha256",
            )
            _tamper_details(
                det_p, orig_det, "details_sha256",
                lambda d: d["images"][0].update(winner_regime="other"),
                "winner_regime",
            )

            def _tamper_pn(d: dict) -> None:
                cell = d["unseen_bri2_pairs"][0]["arms"][_FX_NL_ARM]["p_n"]
                cell["l"][0][0] = float(cell["l"][0][0]) + 1.0

            _tamper_details(det_p, orig_det, "details_sha256", _tamper_pn, "p_n mismatch")
            self.assertTrue(cv5.verify_colab_summary(sum_p, manifest_path=fx["man_p"])["verified"])

            # Astra P1 / Fable P3-3 / P3-4: start_ok=True + --force-diagnostic is tainted and never adopted.
            ex_fd = _fx_extract(fx, ["v5_eval"], prereg=pr_p, force=True)
            self.assertTrue(ex_fd["force_diagnostic_used"])
            fd_sum = _fx_eval(fx, "v5_eval", prereg=pr_p, force=True)
            self.assertTrue(fd_sum["start_conditions_met"])
            self.assertEqual(fd_sum["adoption_status"], "diagnostic_non_adopted")
            self.assertTrue(fd_sum["force_diagnostic_used"])
            self.assertEqual(fd_sum["force_diagnostic_history"], [])
            self.assertFalse(fd_sum["support_flags"]["communication_effect_supported"])
            self.assertFalse(fd_sum["support_flags"]["beats_primary_ja_supported"])
            v_fd = cv5.verify_colab_summary(sum_p, manifest_path=fx["man_p"])
            self.assertTrue(v_fd["verified"])
            self.assertEqual(v_fd["adoption_status"], "diagnostic_non_adopted")
            fd_raw = sum_p.read_bytes()
            for mutate, regex in (
                (lambda d: d.update(adoption_status="adopted"), "adoption_status mismatch"),
                (lambda d: d.update(force_diagnostic_used=False), "force_diagnostic_used=true"),
                (lambda d: d["support_flags"].update(communication_effect_supported=True), "support_flags"),
            ):
                doc = json.loads(fd_raw.decode("utf-8"))
                mutate(doc)
                cv5._write_json_lf(sum_p, doc)
                with self.assertRaisesRegex(ValueError, regex):
                    cv5.verify_colab_summary(sum_p, manifest_path=fx["man_p"])
                sum_p.write_bytes(fd_raw)
            # Non-diagnostic evaluation must refuse the tainted extraction.
            with self.assertRaisesRegex(ValueError, "force-diagnostic"):
                _fx_eval(fx, "v5_eval", prereg=pr_p)

    def test_r2_astra_p1_diagnostic_eval_checkpoints_never_reused_by_adopted_eval(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_direct_l12_fixture(Path(td))
            _fx_extract(fx, ["smoke", "train"])
            _fx_extract(fx, ["dev"])
            dev_doc = _fx_eval(fx, "dev")
            pr_p = _fx_freeze_prereg(fx, dev_doc)
            ex_ev = _fx_extract(fx, ["v5_eval"], prereg=pr_p)
            self.assertFalse(ex_ev["force_diagnostic_used"])

            fwd_calls = 0
            orig_fwd = cv5.forward_last_logits

            def _spy_fwd(*a, **k):
                nonlocal fwd_calls
                fwd_calls += 1
                return orig_fwd(*a, **k)

            # 1) Diagnostic eval on untainted extraction writes isolated *_diag checkpoints with force_diagnostic=True.
            spy_patch = patch.object(cv5, "forward_last_logits", side_effect=_spy_fwd)
            fd_sum = _fx_eval(fx, "v5_eval", prereg=pr_p, force=True, extra_patches=(spy_patch,))
            diag_calls = fwd_calls
            self.assertGreater(diag_calls, 0)
            self.assertEqual(fd_sum["adoption_status"], "diagnostic_non_adopted")
            self.assertTrue(fd_sum["force_diagnostic_used"])
            ck_diag_dir = fx["cache_task"] / "direct_layer12_ckpts_v5_eval_diag"
            ck_clean_dir = fx["cache_task"] / "direct_layer12_ckpts_v5_eval"
            self.assertTrue(ck_diag_dir.is_dir())
            self.assertFalse(ck_clean_dir.exists())
            diag_nl_pt = ck_diag_dir / f"arm_{_FX_NL_ARM}.pt"
            diag_obj = torch.load(diag_nl_pt, map_location="cpu", weights_only=True)
            self.assertIs(diag_obj["ckpt_meta"]["force_diagnostic"], True)

            # 2) Subsequent non-diagnostic eval must NOT reuse any diagnostic checkpoint (100% re-inference).
            fwd_calls = 0
            ad_sum = _fx_eval(fx, "v5_eval", prereg=pr_p, force=False, extra_patches=(spy_patch,))
            adopted_calls = fwd_calls
            self.assertEqual(adopted_calls, diag_calls)
            self.assertGreater(adopted_calls, 0)
            self.assertEqual(ad_sum["adoption_status"], "adopted")
            self.assertFalse(ad_sum["force_diagnostic_used"])
            sum_p = fx["out_task"] / "summary.json"
            v_ok = cv5.verify_colab_summary(sum_p, manifest_path=fx["man_p"])
            self.assertTrue(v_ok["verified"])
            self.assertEqual(v_ok["adoption_status"], "adopted")

            # Clean non-diagnostic rerun reuses untainted checkpoints (0 forward calls).
            fwd_calls = 0
            _fx_eval(fx, "v5_eval", prereg=pr_p, force=False, extra_patches=(spy_patch,))
            self.assertEqual(fwd_calls, 0)

            # 3) Copying/planting a force_diagnostic=True checkpoint inside direct_layer12_ckpts_v5_eval is refused.
            for p_clean in ck_clean_dir.glob(f"arm_{_FX_NL_ARM}*.pt"):
                p_diag = ck_diag_dir / p_clean.name
                shutil.copyfile(p_diag, p_clean)
            planted = torch.load(ck_clean_dir / f"arm_{_FX_NL_ARM}.pt", map_location="cpu", weights_only=True)
            self.assertIs(planted["ckpt_meta"]["force_diagnostic"], True)
            fwd_calls = 0
            ad_sum2 = _fx_eval(fx, "v5_eval", prereg=pr_p, force=False, extra_patches=(spy_patch,))
            self.assertGreater(fwd_calls, 0)
            self.assertEqual(ad_sum2["adoption_status"], "adopted")
            refreshed = torch.load(ck_clean_dir / f"arm_{_FX_NL_ARM}.pt", map_location="cpu", weights_only=True)
            self.assertIs(refreshed["ckpt_meta"]["force_diagnostic"], False)
            self.assertTrue(cv5.verify_colab_summary(sum_p, manifest_path=fx["man_p"])["verified"])

            # 4) Fable R2 P3-2: non-controlled_768 tasks skip controlled_768_bri2_alt companion entries.
            nat_smoke = _mk_v4_split_entries("smoke", 2, 200, task="natural_768")
            nat_eval = _mk_v4_split_entries("v5_eval", 2, 210, task="natural_768")
            man_doc = json.loads(fx["man_p"].read_text(encoding="utf-8"))
            man_nat = fx["root"] / "man_with_nat768.json"
            m_nat_sha = cv5._write_json_lf(man_nat, dict(man_doc, entries=[*man_doc["entries"], *nat_smoke, *nat_eval]))
            cv5._write_json_lf(fx["out_task"].parent / "dev_start_check.json", {
                "protocol": cv5.START_CHECK_PROTOCOL, "gate_verdict_allowed": False,
                "exp_id": _FX_EXP_ID, "model_key": "gemma4_12b", "manifest_sha256": m_nat_sha,
                "tasks": {"natural_768": {
                    "task": "natural_768", "gate_verdict_allowed": False,
                    "direct_ge_075": True, "numeric_ge_090": True, "none_ci_lower_le_025": True, "adopted": True,
                }},
            })
            with patch.object(cv5, "_load_colab_model", return_value=(fx["model"], fx["proc"], fx["snap"], fx["spec"])), \
                 patch.object(cv5, "_load_png_verified", side_effect=lambda d, e: f"img_{e['child_id']}"), \
                 patch.object(cv5, "_encode_image_batch", return_value={}), \
                 patch.object(cv5, "extract_direct_layer_signals", side_effect=fx["fake_extract"]), \
                 patch.object(cv5, "_check_vram", return_value=20_000_000_000), \
                 patch("torch.cuda.empty_cache"):
                ex_nat = cv5.main([
                    "--stage", "extract-and-generate", "--prereq-mode", "direct-layer12",
                    "--exp-id", _FX_EXP_ID, "--model-key", "gemma4_12b", "--model-dir", str(fx["root"] / "m"),
                    "--manifest", str(man_nat), "--image-dir", str(fx["root"] / "img"),
                    "--out-dir", str(fx["root"] / "out"), "--cache-dir", str(fx["root"] / "cache"),
                    "--task", "natural_768", "--splits", "smoke", "--skip-shard-hash",
                ], return_result=True)
            self.assertIsNone(ex_nat.get("companion_bri2_alt"))


if __name__ == "__main__":
    unittest.main()

"""CPU unit tests for H5/L5 pipeline helpers (slot specs, leaks, tensor checks, blind extractors, CSV)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import make_message_record, make_trial_record
from experiments.study5 import data_h5_l5 as d5
from experiments.study5 import h5_config as h5c
from experiments.study5 import l5_pipeline as l5p
from experiments.study5 import l5_text as t5
from experiments.study5 import rescore_l5_cpu as rl5
from experiments.study5 import run_h5 as rh5
from experiments.study5 import run_l5 as rl5_gpu


class Study5PipelineCpuTests(unittest.TestCase):
    def test_h5_slot_specs_and_ordering(self):
        # Qwen2.5-1.5B has 28 layers -> [6, 13, 20, 27]
        spec_main = h5c.build_h5_slot_spec(28, "main")
        self.assertEqual(len(spec_main), 16)
        self.assertEqual(sorted({s["layer"] for s in spec_main}), [6, 13, 20, 27])
        self.assertEqual(sorted({s["slot_1based"] for s in spec_main}), [4, 8, 12, 16])

        spec_c1 = h5c.build_h5_slot_spec(28, "control1", single_layer=13)
        self.assertEqual(len(spec_c1), 16)
        self.assertEqual({s["layer"] for s in spec_c1}, {13})
        self.assertEqual([s["slot_1based"] for s in spec_c1], list(range(1, 17)))

        spec_c2 = h5c.build_h5_slot_spec(28, "control2")
        self.assertEqual(len(spec_c2), 16)
        self.assertEqual({s["slot_1based"] for s in spec_c2}, {16})
        self.assertEqual(sorted({s["layer"] for s in spec_c2}), [6, 13, 20, 27])

        spec_a4 = h5c.build_h5_slot_spec(28, "aux_1x4", single_layer=13)
        spec_a1 = h5c.build_h5_slot_spec(28, "aux_1x1", single_layer=13)
        self.assertEqual(len(spec_a4), 16)
        self.assertEqual(len(spec_a1), 16)

        # Shared adapter param count must not vary across conditions.
        self.assertEqual(h5c.adapter_param_count(1536, "layernorm_linear"), 1536 * 1536 + 3 * 1536)

    def test_h5_single_layer_selection_tiebreak_and_leak_guard(self):
        chosen = h5c.select_single_layer_from_dev_basic([
            {"layer": 20, "dev_basic_accuracy": 0.80, "split": "dev_basic", "question_type": "basic"},
            {"layer": 6, "dev_basic_accuracy": 0.80, "split": "dev_basic", "question_type": "basic"},
            {"layer": 13, "dev_basic_accuracy": 0.75, "split": "dev_basic", "question_type": "basic"},
        ], candidate_layers=[6, 13, 20, 27])
        self.assertEqual(chosen, 6)
        # Missing split or question_type MUST be rejected.
        with self.assertRaises(ValueError):
            h5c.select_single_layer_from_dev_basic([{"layer": 6, "dev_basic_accuracy": 0.90, "question_type": "basic"}])
        with self.assertRaises(ValueError):
            h5c.select_single_layer_from_dev_basic([{"layer": 6, "dev_basic_accuracy": 0.90, "split": "dev_basic"}])
        # Non-dev_basic, extra, bit_probe, and out-of-candidate layer MUST be rejected.
        with self.assertRaises(ValueError):
            h5c.select_single_layer_from_dev_basic([
                {"layer": 6, "dev_basic_accuracy": 0.90, "split": "eval_pairs", "question_type": "basic"}
            ])
        with self.assertRaises(ValueError):
            h5c.select_single_layer_from_dev_basic([
                {"layer": 6, "dev_basic_accuracy": 0.90, "split": "dev_basic", "question_type": "basic", "selection_source": "bit_probe"}
            ])
        with self.assertRaises(ValueError):
            h5c.select_single_layer_from_dev_basic([
                {"layer": 5, "dev_basic_accuracy": 0.90, "split": "dev_basic", "question_type": "basic"}
            ], candidate_layers=[6, 13, 20, 27])
        with self.assertRaises(ValueError):
            h5c.assert_basic_questions_only([
                {"question_type": "extra", "question": "北区画の両経路に共通する橋は2本以上あるか"}
            ])

    def test_h5_aggregate_extra_only_and_completeness_guards(self):
        base_records = []
        for cond in ("main", "control1", "control2"):
            for wid in ("W00000001", "W00000002"):
                for seed in (1, 2):
                    base_records.append({
                        "parent_id": "P00000001",
                        "stratum": "north_00",
                        "condition": cond,
                        "world_id": wid,
                        "seed": seed,
                        "question_type": "extra",
                        "correct": True,
                    })
        rows = h5c.aggregate_h5_trials_to_parent_rows(base_records, expected_seeds=[1, 2], expected_parents=["P00000001"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["main"], 1.0)
        # Reject basic question contamination.
        bad_qtype = [dict(r) for r in base_records]
        bad_qtype[0]["question_type"] = "basic"
        with self.assertRaisesRegex(ValueError, "extra 以外"):
            h5c.aggregate_h5_trials_to_parent_rows(bad_qtype, expected_seeds=[1, 2])
        # Reject missing seed / missing pair member.
        with self.assertRaisesRegex(ValueError, "初期値が不完全"):
            h5c.aggregate_h5_trials_to_parent_rows(base_records[:-1], expected_seeds=[1, 2])
        # Reject duplicate record.
        with self.assertRaisesRegex(ValueError, "重複"):
            h5c.aggregate_h5_trials_to_parent_rows(base_records + [base_records[0]], expected_seeds=[1, 2])

    def test_verify_tensor_transfer_numpy(self):
        a = np.arange(16 * 8, dtype=np.float32).reshape(16, 8)
        spec = h5c.build_h5_slot_spec(28, "main")
        res = h5c.verify_tensor_transfer(
            a, a.copy(), slot_spec=spec, expected_layers=[6, 13, 20, 27], expected_positions=[4, 8, 12, 16]
        )
        self.assertTrue(res["exact_match"])
        self.assertEqual(res["max_abs_diff"], 0.0)
        self.assertIsNotNone(res["coordinates"])
        self.assertTrue(h5c.tensor_match_or_null(res))
        self.assertIsNone(h5c.tensor_match_or_null(None))
        with self.assertRaisesRegex(ValueError, "形状"):
            h5c.verify_tensor_transfer(a, a.reshape(8, 16))
        with self.assertRaisesRegex(ValueError, "抽出層座標"):
            h5c.verify_tensor_transfer(a, a.copy(), slot_spec=spec, expected_layers=[6, 13, 20, 26])
        with self.assertRaisesRegex(ValueError, "非有限値"):
            bad = a.copy()
            bad[0, 0] = np.nan
            h5c.verify_tensor_transfer(a, bad)

    def test_l5_prefix_truncation_match(self):
        long_ids = [10, 20, 30, 40, 50, 99]
        r_ok = l5p.check_prefix_truncation_match(long_ids, [10, 20, 30, 99], limit=3, eos_token_id=99)
        self.assertTrue(r_ok["exact_match"])
        r_ng = l5p.check_prefix_truncation_match(long_ids, [10, 21, 30], limit=3)
        self.assertFalse(r_ng["exact_match"])
        self.assertEqual(r_ng["first_diff_index"], 1)

    def test_l5_blind_fact_review_agreement_silence_conflict_and_adjudication(self):
        ds = d5.generate_dataset(seed=7, config={
            "train_per_pattern": 4,
            "dev_basic_per_pattern": 4,
            "probe_train_pairs": 12,
            "dev_pairs": 12,
            "eval_pairs": 24,
        })
        sample_sender = ds["splits"]["eval_pairs"]["sender_A"][0]
        texts = t5.describe_rule_texts(sample_sender["roads"])

        # Count rule text: both extractors agree 3/3 and score 3/3.
        rev_count = l5p.review_received_text_blind(texts["count"], gold_roads=sample_sender["roads"])
        self.assertEqual(rev_count["initial_matches"], 3)
        self.assertEqual(rev_count["correct_after_freeze"], 3)
        self.assertIsNone(rev_count["disagreements"])

        # Full rule text: extractor #2 computes route intersection; extractor #1 sees no summary phrase -> adjudicator resolves 3/3!
        rev_full = l5p.review_received_text_blind(texts["full"], gold_roads=sample_sender["roads"])
        self.assertEqual(rev_full["correct_after_freeze"], 3)
        self.assertEqual(rev_full["route_tuples_recovered"], rev_full["route_tuples_total"])
        self.assertEqual(rev_full["route_tuples_added"], 0)
        self.assertIsNotNone(rev_full["adjudicated_values"])

        # Unmentioned area MUST be '不明', never assumed 0.
        rev_partial = l5p.review_received_text_blind("北区画の共通橋の本数は「零本」です。")
        self.assertEqual(rev_partial["final_values"]["北"], 0)
        self.assertEqual(rev_partial["final_values"]["中央"], "不明")
        self.assertEqual(rev_partial["final_values"]["南"], "不明")

        # Contradiction must be flagged as '矛盾'.
        rev_conf = l5p.review_received_text_blind(
            "北区画の共通橋の本数は「一本」です。北区画の共通橋の本数は「二本」です。"
        )
        self.assertEqual(rev_conf["final_values"]["北"], "矛盾")

        # Verify protocol message/trial templates accept fact_review once extractor_version is stripped.
        self.assertEqual(rev_count["extractor_version"], l5p.L5_EXTRACTOR_V3)
        fr_for_msg = {k: v for k, v in rev_count.items() if k != "extractor_version"}
        msg = make_message_record(
            experiment="L5",
            medium="text",
            fact_review=fr_for_msg,
        )
        trial = make_trial_record(experiment="L5", condition="long")
        self.assertEqual(msg["record_type"], "message")
        self.assertEqual(trial["record_type"], "trial")

    def test_l5_blind_extractors_ignore_route_counts_and_handle_common_phrasing(self):
        cases = [
            ("北区画の2経路に共通する橋は1本です。", 1),
            ("北区画の2つの経路のうち、共通する橋は0本です。", 0),
            ("北区画には2本の経路があり、共通橋は1本です。", 1),
            ("北区画の2つの経路に共通する橋はありません。", 0),
            ("北区画には2本の経路があり、共通する橋の本数は「二本」です。", 2),
            ("北区画の2つの経路に共通する橋は2本以上です。", "不明"),
            ("北区画の共通橋は0本ではありません。", "不明"),
            ("北区画の共通橋は0本以上です。", "不明"),
            ("北区画の共通橋は1本かもしれませんが、2本の可能性もあります。", "不明"),
            ("北区画の共通橋は1本でしょうか。", "不明"),
            ("北区画の共通橋は1本または2本です。", "不明"),
            ("北区画の共通橋は1本もしくは2本です。", "不明"),
            ("北区画の共通橋は1本ですか？", "不明"),
            ("北区画の共通橋は0〜1本です。", "不明"),
            ("北区画の2つの経路に共通する橋は1本ではありません。", "不明"),
            ("北区画には2本の経路があり、合計5本の橋があります。", "不明"),
        ]
        for text, expected in cases:
            rev = l5p.review_received_text_blind(text)
            self.assertEqual(rev["reviewer_1_values"]["北"], expected, f"v1 mismatch for {text!r}")
            self.assertEqual(rev["reviewer_2_values"]["北"], expected, f"v2 mismatch for {text!r}")
            self.assertIsNone(rev["disagreements"], f"unexpected disagreement for {text!r}")
            self.assertEqual(rev["final_values"]["北"], expected, f"final mismatch for {text!r}")
            self.assertEqual(rev["final_values"]["中央"], "不明")
            self.assertEqual(rev["final_values"]["南"], "不明")

        # Cross-district isolation: South question must not contaminate North count.
        rev_mix = l5p.review_received_text_blind("北区画の共通橋は1本。南区画の共通橋は2本でしょうか。")
        self.assertEqual(rev_mix["final_values"]["北"], 1)
        self.assertEqual(rev_mix["final_values"]["南"], "不明")
        self.assertEqual(rev_mix["final_values"]["中央"], "不明")

        # Arrow route format and shared bridge ID enumeration in v2 and v3.
        arrow_txt = (
            "北区画 経路1: B00000001 -> B00000002 -> B00000003\n"
            "北区画 経路2: B00000004 -> B00000002 -> B00000003"
        )
        rev_arrow = l5p.review_received_text_blind(arrow_txt)
        self.assertEqual(rev_arrow["final_values"]["北"], 2)
        adj_arrow, _ = l5p.adjudicate_facts_v3(arrow_txt, "北", "不明", 2)
        self.assertEqual(adj_arrow, 2)

        enum_txt = "北区画の両方の経路で使う橋はB00000001とB00000002です。"
        rev_enum = l5p.review_received_text_blind(enum_txt)
        self.assertEqual(rev_enum["final_values"]["北"], 2)
        adj_enum, _ = l5p.adjudicate_facts_v3(enum_txt, "北", "不明", 2)
        self.assertEqual(adj_enum, 2)

        # Direct adjudicator checks on '共通する橋' phrasing and uncertainty exclusion.
        adj_val, _ = l5p.adjudicate_facts_v3("北区画の2経路に共通する橋は1本です。", "北", 1, "不明")
        self.assertEqual(adj_val, 1)
        adj_zero, _ = l5p.adjudicate_facts_v3("北区画の2つの経路のうち、共通する橋は0本です。", "北", 0, "不明")
        self.assertEqual(adj_zero, 0)
        adj_unc, _ = l5p.adjudicate_facts_v3("北区画の共通橋は1本かもしれません。", "北", 1, "不明")
        self.assertEqual(adj_unc, "不明")

    def test_l5_multiline_unicode_arrow_presence_none_and_real_examples(self):
        # 1. rule_presence: '有無は「なし」' -> 0; '有無は「あり」' -> '不明' (protocol/communication.md L46).
        pres = "北区画の共通橋の有無は「なし」です。中央区画の共通橋の有無は「あり」です。南区画の共通橋の有無は「なし」です。"
        rev_p = l5p.review_received_text_blind(pres)
        self.assertEqual(rev_p["final_values"], {"北": 0, "中央": "不明", "南": 0})
        self.assertIsNone(rev_p["disagreements"])

        # 2. Real free_2048 example W07FB17D6 (multiline Unicode '→', all 3 districts complete).
        w07_text = (
            "申し訳ありませんが、私の能力ではリアルタイムの地理情報を提供することはできません。"
            "しかし、あなたが求める情報は以下の通りです：\n\n"
            "1. 中央区画：\n"
            "   - 経路1：B4548F70F → B166C04D0 → B9F8B7BD9 → B5E78FE60\n"
            "   - 経路2：B7690C5A1 → B166C04D0 → B4548F70F → BB282F547\n\n"
            "2. 南区画：\n"
            "   - 経路1：BD3733F2E → B41E3DAD0 → B93A7ABED\n"
            "   - 経路2：B93A7ABED → B41E3DAD0 → B78BCFA64 → B84265EAF → B6F9148A5\n\n"
            "3. 北区画：\n"
            "   - 経路1：BBD425836 → B7F1429D4 → BF14D860F\n"
            "   - 経路2：B218193D3 → B753E106A → BB86A09F2 → B922FE9FD → BAEA27992\n"
        )
        rev_w07 = l5p.review_received_text_blind(w07_text)
        self.assertEqual(rev_w07["final_values"], {"北": 0, "中央": 2, "南": 2})
        self.assertEqual(len(t5.extract_route_tuples_from_text(w07_text)), 24)

        # 3. Real free_2048 examples W3F8D4845 / W3FDB2D14 (quoted inline ASCII arrow reproducing central district).
        w3f_text = (
            "申し訳ありませんが、説明できません。例えば：\n\n"
            "「中央区画 経路1: B6FF38D17 -> B736EF55D -> B746FBB65」\n"
            "「中央区画 経路2: B8E019368 -> BF66ED534 -> BE30B8E0A -> B671C1EC4 -> BEE545E81」\n"
        )
        rev_w3f = l5p.review_received_text_blind(w3f_text)
        self.assertEqual(rev_w3f["final_values"], {"北": "不明", "中央": 0, "南": "不明"})
        self.assertEqual(len(t5.extract_route_tuples_from_text(w3f_text)), 8)

        # 4. Real specified_512 multiline bold format with truncated tail (must ignore incomplete route).
        spec_text = (
            "まず、南区画の経路順序と橋の使用について説明します：\n\n"
            "1. **経路1**:\n"
            "   - B10B34C4E -> BE0AB4EF2 -> B48097319 -> BF04E8D1A\n"
            "     - B10B34C4E -> BE0AB4EF2 で使われます。\n\n"
            "2. **経路2**:\n"
            "   - B03EBE372 -> B2F77DBB9 -> BEF003C82 -> B5B70E1EE -> B60632F30\n\n"
            "次に、北区画の経路順序と橋の使用について説明します：\n\n"
            "1. **経路1**:\n"
            "   - B1F41DF89 -> BAC4ABFDB -> B914F1154 -> BD8DD4BDA\n\n"
            "2. **経路2**:\n"
            "   - BD14E0D83 -> B08C7277B -> B9D96"
        )
        rev_spec = l5p.review_received_text_blind(spec_text)
        self.assertEqual(rev_spec["final_values"], {"北": "不明", "中央": "不明", "南": 0})
        self.assertEqual(len(t5.extract_route_tuples_from_text(spec_text)), 13)

        # 5. Even when both v1 and v2 return '不明', v3 must still be invoked when bridge IDs / '有無は「' appear.
        orig_v1, orig_v2 = l5p.extract_facts_blind_v1, l5p.extract_facts_blind_v2
        try:
            l5p.extract_facts_blind_v1 = lambda _t: ({a: "不明" for a in d5.AREAS}, {a: "mock" for a in d5.AREAS})
            l5p.extract_facts_blind_v2 = lambda _t: ({a: "不明" for a in d5.AREAS}, {a: "mock" for a in d5.AREAS})
            rev_forced = l5p.review_received_text_blind(pres)
            self.assertEqual(rev_forced["final_values"], {"北": 0, "中央": "不明", "南": 0})
            self.assertIsNotNone(rev_forced["adjudicated_values"])
            rev_forced_route = l5p.review_received_text_blind(w07_text)
            self.assertEqual(rev_forced_route["final_values"], {"北": 0, "中央": 2, "南": 2})
        finally:
            l5p.extract_facts_blind_v1 = orig_v1
            l5p.extract_facts_blind_v2 = orig_v2

    def test_paired_analysis_csv_schema_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            h5_csv = Path(tmp) / "H5.csv"
            l5_csv = Path(tmp) / "L5.csv"
            h5_rows = [
                {"parent_id": f"P0000000{i}", "stratum": "north_00" if i < 2 else "south_11",
                 "main": 0.9, "control1": 0.7, "control2": 0.6}
                for i in range(4)
            ]
            l5_rows = [
                {"parent_id": f"P0000000{i}", "stratum": "north_00" if i < 2 else "south_11",
                 "latent": 0.9, "short": 0.5, "long": 0.88,
                 "short_tokens": 32.0, "long_tokens": 400.0,
                 "short_facts": 0.3, "long_facts": 1.0}
                for i in range(4)
            ]
            h5c.write_h5_paired_csv(h5_rows, h5_csv)
            l5p.write_l5_paired_csv(l5_rows, l5_csv)
            for mode, path in (("H5", h5_csv), ("L5", l5_csv)):
                proc = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/paired_analysis.py"), mode, str(path)],
                    capture_output=True, text=True, check=True,
                )
                parsed = json.loads(proc.stdout)
                self.assertEqual(parsed["mode"], mode)
                self.assertEqual(parsed["parents"], 4)

    def test_l5_v3_contradiction_first_and_version_separation(self):
        # Reviewer 3-line contradiction example: route intersection is 1, enumerated list has 2.
        text_3line = (
            "北区画 経路1: B00000001 -> B00000002 -> B00000003\n"
            "北区画 経路2: B00000001 -> B00000004 -> B00000005\n"
            "北区画の共通橋はB00000001、B00000002です。"
        )
        gold_roads = [
            {"area": "北", "routes": [["B00000001", "B00000002", "B00000003"], ["B00000001", "B00000004", "B00000005"]]},
            {"area": "中央", "routes": [["B00000011", "B00000012", "B00000013"], ["B00000014", "B00000015", "B00000016"]]},
            {"area": "南", "routes": [["B00000021", "B00000022", "B00000023"], ["B00000024", "B00000025", "B00000026"]]},
        ]
        rev_v3 = l5p.review_received_text_blind(text_3line, gold_roads=gold_roads)
        self.assertEqual(rev_v3["extractor_version"], l5p.L5_EXTRACTOR_V3)
        self.assertEqual(rev_v3["final_values"]["北"], "矛盾")
        self.assertEqual(rev_v3["correct_after_freeze"], 0)

        # Direct v3 adjudication must still return '矛盾' even if v1/v2 passed '不明' or v1 passed '矛盾'.
        adj_unk, _ = l5p.adjudicate_facts_v3(
            text_3line, "北", "不明", "不明", extractor_version=l5p.L5_EXTRACTOR_V3
        )
        self.assertEqual(adj_unk, "矛盾")
        adj_v1_conf, _ = l5p.adjudicate_facts_v3(
            "北区画 経路1: B00000001 -> B00000002 -> B00000003\n"
            "北区画 経路2: B00000001 -> B00000002 -> B00000005",
            "北",
            "矛盾",
            2,
            extractor_version=l5p.L5_EXTRACTOR_V3,
        )
        self.assertEqual(adj_v1_conf, "矛盾")

        # Legacy v2 branch remains reproducible only when explicitly requested.
        adj_v2_legacy, _ = l5p.adjudicate_facts_v3(
            text_3line, "北", "不明", 1, extractor_version=l5p.L5_EXTRACTOR_V2
        )
        self.assertEqual(adj_v2_legacy, 1)
        rev_v2 = l5p.review_received_text_blind(text_3line, gold_roads=gold_roads, extractor_version=l5p.L5_EXTRACTOR_V2)
        self.assertEqual(rev_v2["extractor_version"], l5p.L5_EXTRACTOR_V2)

        # v1 is a historical record label without retained regex and must raise RuntimeError.
        with self.assertRaises(RuntimeError):
            l5p.adjudicate_facts_v3(text_3line, "北", "不明", "不明", extractor_version=l5p.L5_EXTRACTOR_V1)
        with self.assertRaises(RuntimeError):
            l5p.review_received_text_blind(text_3line, extractor_version=l5p.L5_EXTRACTOR_V1)

    def test_l5_eval_and_rescore_version_and_outdir_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # v1 forbidden on both run_l5 and rescore_l5_cpu.
            with self.assertRaises(RuntimeError):
                rl5_gpu.validate_l5_eval_args(l5p.L5_EXTRACTOR_V1, tmp_path / "new_out")
            with self.assertRaises(RuntimeError):
                rl5._guard_rescore_args(l5p.L5_EXTRACTOR_V1, tmp_path / "new_out")
            # Direct write to results/L5 forbidden.
            with self.assertRaises(RuntimeError):
                rl5_gpu.validate_l5_eval_args(l5p.L5_EXTRACTOR_V3, ROOT / "results" / "L5")
            with self.assertRaises(RuntimeError):
                rl5._guard_rescore_args(l5p.L5_EXTRACTOR_V3, ROOT / "results" / "L5")
            # Existing L5.csv or l5_summary.json rejected.
            out_csv = tmp_path / "has_csv"
            out_csv.mkdir()
            (out_csv / "L5.csv").write_text("parent_id\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                rl5_gpu.validate_l5_eval_args(l5p.L5_EXTRACTOR_V3, out_csv)
            out_sum = tmp_path / "has_sum"
            out_sum.mkdir()
            (out_sum / "l5_summary.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                rl5_gpu.validate_l5_eval_args(l5p.L5_EXTRACTOR_V3, out_sum)

            # mode_eval must stop before touching dataset or GPU lock.
            orig_read = d5.read_dataset
            d5.read_dataset = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("read_dataset should not be called"))
            try:
                class _Args:
                    extractor_version = l5p.L5_EXTRACTOR_V1
                    out_dir = tmp_path / "clean_out"
                    prereg = ROOT / "results" / "H5" / "prereg_config.json"

                with self.assertRaises(RuntimeError):
                    rl5_gpu.mode_eval(_Args())
            finally:
                d5.read_dataset = orig_read

    def test_h5_sender_cache_identity_verification(self):
        import torch

        class _DummyTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text == rh5.SLOT_MARKER_CHAR:
                    return [130957]
                return [1, 2]

        ds = d5.generate_dataset(seed=11, config={
            "train_per_pattern": 2,
            "dev_basic_per_pattern": 2,
            "probe_train_pairs": 12,
            "dev_pairs": 12,
            "eval_pairs": 12,
        })
        base_rows = ds["splits"]["train"]["sender_A"][:2]
        row1 = dict(base_rows[0], world_id="W76DA606E")
        row2 = dict(base_rows[1], world_id="W3D35D7D9")
        rows = [row1, row2]
        tok = _DummyTok()
        calls = {"n": 0}

        def _extract(cur_rows):
            calls["n"] += 1
            base = float(calls["n"] * 10)
            return torch.tensor(
                [[[[base + i for _ in range(4)] for _ in range(16)] for _ in range(4)] for i in range(len(cur_rows))],
                dtype=torch.bfloat16,
            )

        with tempfile.TemporaryDirectory() as tmp:
            cpath = Path(tmp) / "train_4l16.pt"
            # (a) Missing cache -> extract & save wrapped dict with metadata.
            f1, info1 = rh5.load_or_extract_sender_cache(cpath, rows, tok, "rev_a", [6, 13, 20, 27], _extract)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(info1["cache_status"], "reextracted:missing")
            saved = torch.load(cpath, map_location="cpu", weights_only=False)
            self.assertIsInstance(saved, dict)
            self.assertEqual(
                set(saved["meta"].keys()),
                {
                    "world_ids",
                    "prompts_sha256",
                    "model_revision",
                    "model_artifact_sha256",
                    "four_layers",
                    "slot_token_id",
                    "trailing_slot_count",
                    "prompt_version",
                },
            )
            self.assertEqual(saved["meta"]["world_ids"], ["W76DA606E", "W3D35D7D9"])
            self.assertEqual(saved["meta"]["trailing_slot_count"], 16)

            # (b) Identical request -> cache hit.
            f2, info2 = rh5.load_or_extract_sender_cache(cpath, rows, tok, "rev_a", [6, 13, 20, 27], _extract)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(info2["cache_status"], "hit")
            self.assertTrue(torch.equal(f1, f2))

            # (c) Legacy bare tensor -> re-extract and upgrade file format.
            torch.save(f1, cpath)
            f3, info3 = rh5.load_or_extract_sender_cache(cpath, rows, tok, "rev_a", [6, 13, 20, 27], _extract)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(info3["cache_status"], "reextracted:legacy_bare_tensor")
            self.assertIsInstance(torch.load(cpath, map_location="cpu", weights_only=False), dict)
            self.assertFalse(torch.equal(f1, f3))

            # (d) Swapped leading rows W76DA606E <-> W3D35D7D9 -> re-extract.
            _, info4 = rh5.load_or_extract_sender_cache(cpath, [row2, row1], tok, "rev_a", [6, 13, 20, 27], _extract)
            self.assertEqual(calls["n"], 3)
            self.assertEqual(info4["cache_status"], "reextracted:meta_mismatch")
            self.assertEqual(info4["meta"]["world_ids"], ["W3D35D7D9", "W76DA606E"])

            # (e) Different model_revision -> re-extract.
            _, info5 = rh5.load_or_extract_sender_cache(cpath, [row2, row1], tok, "rev_b", [6, 13, 20, 27], _extract)
            self.assertEqual(calls["n"], 4)
            self.assertEqual(info5["cache_status"], "reextracted:meta_mismatch")

            # (f) Different four_layers -> re-extract.
            _, info6 = rh5.load_or_extract_sender_cache(cpath, [row2, row1], tok, "rev_b", [5, 13, 20, 27], _extract)
            self.assertEqual(calls["n"], 5)
            self.assertEqual(info6["cache_status"], "reextracted:meta_mismatch")

            # (g) Same model_revision string but different model_artifact_sha256 -> re-extract.
            _, info7 = rh5.load_or_extract_sender_cache(
                cpath,
                [row2, row1],
                tok,
                "rev_b",
                [5, 13, 20, 27],
                _extract,
                model_artifact_sha256="sha_model_1",
            )
            self.assertEqual(calls["n"], 6)
            self.assertEqual(info7["cache_status"], "reextracted:meta_mismatch")
            _, info8 = rh5.load_or_extract_sender_cache(
                cpath,
                [row2, row1],
                tok,
                "rev_b",
                [5, 13, 20, 27],
                _extract,
                model_artifact_sha256="sha_model_2",
            )
            self.assertEqual(calls["n"], 7)
            self.assertEqual(info8["cache_status"], "reextracted:meta_mismatch")

    def test_env_override_distinct_qwen2_weights_invalidate_h5_cache(self):
        import os
        from unittest import mock

        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from experiments.common import models as m_common

        class _DummyTok:
            def encode(self, text, add_special_tokens=False):
                if text == rh5.SLOT_MARKER_CHAR:
                    return [130957]
                return [1] if text in ("#", "|") else [1, 2]

        ds = d5.generate_dataset(seed=11, config={
            "train_per_pattern": 2,
            "dev_basic_per_pattern": 2,
            "probe_train_pairs": 12,
            "dev_pairs": 12,
            "eval_pairs": 12,
        })
        rows = ds["splits"]["train"]["sender_A"][:2]
        tok = _DummyTok()

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            dir1 = td / "qwen_m1"
            dir2 = td / "qwen_m2"
            cfg = Qwen2Config(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
            torch.manual_seed(11)
            m1 = Qwen2ForCausalLM(cfg)
            m1.save_pretrained(dir1, safe_serialization=True)
            torch.manual_seed(22)
            m2 = Qwen2ForCausalLM(cfg)
            m2.save_pretrained(dir2, safe_serialization=True)

            with mock.patch.dict(os.environ, {"BEYOND_TOKENS_QWEN_15B_PATH": str(dir1)}):
                loaded1, _, meta1 = m_common.load_causal_lm("QWEN_15B", device="cpu", dtype="float32")
            with mock.patch.dict(os.environ, {"BEYOND_TOKENS_QWEN_15B_PATH": str(dir2)}):
                loaded2, _, meta2 = m_common.load_causal_lm("QWEN_15B", device="cpu", dtype="float32")

            self.assertFalse(meta1["pinned_revision_verified"])
            self.assertFalse(meta2["pinned_revision_verified"])
            self.assertNotEqual(meta1["model_artifact_sha256"], meta2["model_artifact_sha256"])
            self.assertNotEqual(meta1["model_revision"], meta2["model_revision"])
            self.assertNotEqual(meta1["model_revision"], m_common.QWEN_15B_REVISION)
            self.assertNotEqual(meta2["model_revision"], m_common.QWEN_15B_REVISION)

            cpath = td / "sender_cache.pt"
            w1_val = loaded1.get_input_embeddings().weight[0, 0].detach().clone()
            w2_val = loaded2.get_input_embeddings().weight[0, 0].detach().clone()
            self.assertFalse(torch.equal(w1_val, w2_val))

            def _make_ext(model_ref):
                def _ext(cur_rows):
                    val = model_ref.get_input_embeddings().weight[0, :4].detach().clone()
                    return val.view(1, 1, 1, 4).expand(len(cur_rows), 4, 16, 4).contiguous()
                return _ext

            f1, info1 = rh5.load_or_extract_sender_cache(
                cpath, rows, tok, meta1["model_revision"], [0, 1], _make_ext(loaded1),
                model_artifact_sha256=meta1["model_artifact_sha256"],
            )
            self.assertEqual(info1["cache_status"], "reextracted:missing")
            f2, info2 = rh5.load_or_extract_sender_cache(
                cpath, rows, tok, meta2["model_revision"], [0, 1], _make_ext(loaded2),
                model_artifact_sha256=meta2["model_artifact_sha256"],
            )
            self.assertEqual(info2["cache_status"], "reextracted:meta_mismatch")
            self.assertFalse(torch.equal(f1, f2))
            self.assertTrue(torch.equal(f2[0, 0, 0, 0], w2_val))
            f2_hit, info2_hit = rh5.load_or_extract_sender_cache(
                cpath, rows, tok, meta2["model_revision"], [0, 1], _make_ext(loaded2),
                model_artifact_sha256=meta2["model_artifact_sha256"],
            )
            self.assertEqual(info2_hit["cache_status"], "hit")
            self.assertTrue(torch.equal(f2, f2_hit))

    def test_l5_verify_prereg_matches_h5_newline_and_content_checks(self):
        orig_cfg_path = ROOT / "results" / "H5" / "prereg_config.json"
        orig_h5_sum_path = ROOT / "results" / "H5" / "h5_summary.json"
        orig_bytes = orig_cfg_path.read_bytes()
        h5_summary = json.loads(orig_h5_sum_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # (a) Exact CRLF match passes (construct CRLF explicitly so test works in both CRLF and LF/git-archive checkouts).
            exact_copy = tmp_path / "prereg_exact.json"
            crlf_bytes = orig_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n").replace(b"\n", b"\r\n")
            exact_copy.write_bytes(crlf_bytes)
            res_exact = rl5_gpu.verify_prereg_matches_h5(exact_copy, h5_summary)
            self.assertTrue(res_exact["exact_raw_match"])
            self.assertFalse(res_exact["newline_diff_only"])

            # (b) Pure LF-normalized copy (94da0bfa... vs 474af5b3...) passes with newline_diff_only=True.
            lf_copy = tmp_path / "prereg_lf.json"
            lf_bytes = orig_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            lf_copy.write_bytes(lf_bytes)
            res_lf = rl5_gpu.verify_prereg_matches_h5(lf_copy, h5_summary)
            self.assertFalse(res_lf["exact_raw_match"])
            self.assertTrue(res_lf["newline_diff_only"])
            self.assertEqual(res_lf["lf_config_sha256"], "94da0bfaa4bd1bc2356b0c463e06cada73467607f727f3a553bcab2637786cb5")
            self.assertEqual(res_lf["h5_recorded_config_sha256"], "474af5b3f46117d880d3bfcf52d091a5368bf9b77ed78e1936a8626ec2635d27")

            # (c) Modified l5_long_limit fails (even if absent from h5_summary, and also explicitly when present).
            cfg_obj = json.loads(orig_bytes.decode("utf-8"))
            bad_limit_cfg = dict(cfg_obj, l5_long_limit=1024)
            bad_limit_path = tmp_path / "prereg_bad_limit.json"
            bad_limit_path.write_text(json.dumps(bad_limit_cfg, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                rl5_gpu.verify_prereg_matches_h5(bad_limit_path, h5_summary)
            h5_with_limit = dict(h5_summary, l5_long_limit=2048)
            with self.assertRaisesRegex(ValueError, "l5_long_limit"):
                rl5_gpu.verify_prereg_matches_h5(bad_limit_path, h5_with_limit)

            # (d) Modified eval_pairs_total fails.
            bad_pairs_path = tmp_path / "prereg_bad_pairs.json"
            bad_pairs_path.write_text(json.dumps(dict(cfg_obj, eval_pairs_total=60), indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "評価対数"):
                rl5_gpu.verify_prereg_matches_h5(bad_pairs_path, h5_summary)

            # (e) Modified model_revision fails.
            bad_rev_path = tmp_path / "prereg_bad_rev.json"
            bad_rev_path.write_text(json.dumps(dict(cfg_obj, model_revision="deadbeef"), indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model_revision"):
                rl5_gpu.verify_prereg_matches_h5(bad_rev_path, h5_summary)

            # (f) Modified prereg_md_sha256 fails.
            bad_md_path = tmp_path / "prereg_bad_md.json"
            bad_md_path.write_text(json.dumps(dict(cfg_obj, prereg_md_sha256="0" * 64), indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                rl5_gpu.verify_prereg_matches_h5(bad_md_path, h5_summary)

    def test_l5_v3_same_clause_count_and_id_list_contradiction(self):
        text_3line = (
            "北区画 経路1: B00000001 -> B00000002 -> B00000003\n"
            "北区画 経路2: B00000001 -> B00000004 -> B00000005\n"
            "北区画の共通橋は1本（B00000001、B00000002）です。"
        )
        single_line = "北区画の共通橋は1本（B00000001、B00000002）です。"
        gold_roads = [
            {"area": "北", "routes": [["B00000001", "B00000002", "B00000003"], ["B00000001", "B00000004", "B00000005"]]},
            {"area": "中央", "routes": [["B00000011", "B00000012", "B00000013"], ["B00000014", "B00000015", "B00000016"]]},
            {"area": "南", "routes": [["B00000021", "B00000022", "B00000023"], ["B00000024", "B00000025", "B00000026"]]},
        ]

        # v2 keeps legacy behavior: returns 1 when explicit count matches route intersection.
        rev_v2 = l5p.review_received_text_blind(
            text_3line, gold_roads=gold_roads, extractor_version=l5p.L5_EXTRACTOR_V2
        )
        self.assertEqual(rev_v2["final_values"]["北"], 1)
        self.assertEqual(rev_v2["correct_after_freeze"], 1)

        # v3 always invokes adjudicate_facts_v3 even when v1==v2==1, and catches same-clause ID list conflict.
        rev_v3 = l5p.review_received_text_blind(
            text_3line, gold_roads=gold_roads, extractor_version=l5p.L5_EXTRACTOR_V3
        )
        self.assertEqual(rev_v3["reviewer_1_values"]["北"], 1)
        self.assertEqual(rev_v3["reviewer_2_values"]["北"], 1)
        self.assertEqual(rev_v3["final_values"]["北"], "矛盾")
        self.assertEqual(rev_v3["correct_after_freeze"], 0)
        self.assertEqual(rev_v3["adjudicated_values"]["北"], "矛盾")

        # Without complete routes, v3 still collects both count=1 and ID-list=2 in the same clause.
        rev_1line_v2 = l5p.review_received_text_blind(single_line, extractor_version=l5p.L5_EXTRACTOR_V2)
        self.assertEqual(rev_1line_v2["final_values"]["北"], 1)
        rev_1line_v3 = l5p.review_received_text_blind(single_line, extractor_version=l5p.L5_EXTRACTOR_V3)
        self.assertEqual(rev_1line_v3["final_values"]["北"], "矛盾")
        adj_direct, _ = l5p.adjudicate_facts_v3(
            single_line, "北", "不明", "不明", extractor_version=l5p.L5_EXTRACTOR_V3
        )
        self.assertEqual(adj_direct, "矛盾")

        # Consistent count=1 and ID-list=1 must stay 1 (no false contradiction).
        consistent_line = "北区画の共通橋は1本（B00000001）です。"
        rev_ok = l5p.review_received_text_blind(consistent_line, extractor_version=l5p.L5_EXTRACTOR_V3)
        self.assertEqual(rev_ok["final_values"]["北"], 1)

        # Bridge ID mentioned outside closed parentheses (e.g. non-shared bridge explanation) must NOT be counted as shared.
        outside_paren_with_count = (
            "北区画 経路1: B00000001 -> B00000002 -> B00000003\n"
            "北区画 経路2: B00000001 -> B00000004 -> B00000005\n"
            "北区画の共通橋は1本（B00000001）で、B00000002は片方だけにあります。"
        )
        rev_out1 = l5p.review_received_text_blind(
            outside_paren_with_count, gold_roads=gold_roads, extractor_version=l5p.L5_EXTRACTOR_V3
        )
        self.assertEqual(rev_out1["final_values"]["北"], 1)
        self.assertEqual(rev_out1["correct_after_freeze"], 1)

        outside_paren_no_count = (
            "北区画 経路1: B00000001 -> B00000002 -> B00000003\n"
            "北区画 経路2: B00000001 -> B00000004 -> B00000005\n"
            "北区画の共通橋は（B00000001）で、B00000002は片方だけにあります。"
        )
        rev_out2 = l5p.review_received_text_blind(
            outside_paren_no_count, gold_roads=gold_roads, extractor_version=l5p.L5_EXTRACTOR_V3
        )
        self.assertEqual(rev_out2["final_values"]["北"], 1)
        self.assertEqual(rev_out2["correct_after_freeze"], 1)

    def test_rescore_guards_and_unique_dir_naming(self):
        import hashlib

        protected_dir = ROOT / "results" / "L5" / "v3_contradiction_first"
        protected_files = (
            protected_dir / "L5_rescored_v3.csv",
            protected_dir / "paired_analysis_L5_rescored_v3.json",
            protected_dir / "l5_rescored_v3_summary.json",
        )
        before_hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in protected_files
            if p.exists()
        }
        self.assertEqual(len(before_hashes), 3)

        # Reject protected dir and any existing dir BEFORE reading inputs.
        orig_senders = rl5.DATA_EVAL_SENDERS
        with tempfile.TemporaryDirectory() as tmp:
            existing_dir = Path(tmp) / "already_exists"
            existing_dir.mkdir()
            rl5.DATA_EVAL_SENDERS = Path(tmp) / "missing_sender_A.jsonl"
            try:
                for bad_target in (ROOT / "results" / "L5", protected_dir, existing_dir):
                    with self.assertRaises(RuntimeError):
                        rl5.rescore(extractor_version=l5p.L5_EXTRACTOR_V3, out_dir=bad_target)
            finally:
                rl5.DATA_EVAL_SENDERS = orig_senders

            u1 = rl5.generate_unique_rescore_out_dir(l5p.L5_EXTRACTOR_V3, base_dir=Path(tmp))
            u2 = rl5.generate_unique_rescore_out_dir(l5p.L5_EXTRACTOR_V3, base_dir=Path(tmp))
            self.assertTrue(u1.name.startswith("rescore_v3_"))
            self.assertFalse(u1.exists())
            self.assertNotEqual(u1, u2)

        after_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected_files}
        self.assertEqual(before_hashes, after_hashes)

    @unittest.skipUnless(
        (rl5.L5_DIR / "messages.jsonl").is_file() and rl5.DATA_EVAL_SENDERS.is_file(),
        "Git管理外の results/L5/messages.jsonl または評価送信データが存在しない環境のため省略",
    )
    def test_rescore_default_unique_dir_and_atomic_failure_protection(self):
        import hashlib
        import shutil

        protected_dir = ROOT / "results" / "L5" / "v3_contradiction_first"
        protected_files = (
            protected_dir / "L5_rescored_v3.csv",
            protected_dir / "paired_analysis_L5_rescored_v3.json",
            protected_dir / "l5_rescored_v3_summary.json",
        )
        before_hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in protected_files
            if p.exists()
        }
        self.assertEqual(len(before_hashes), 3)

        # Mid-run failure during staging must leave target uncreated and protected files untouched.
        with tempfile.TemporaryDirectory() as tmp:
            orig_write = rl5.write_json
            calls = {"n": 0}

            def _fail_on_second(path, obj):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("simulated mid-run write failure")
                return orig_write(path, obj)

            fail_target = Path(tmp) / "staged_fail_out"
            rl5.write_json = _fail_on_second
            try:
                with self.assertRaises(OSError):
                    rl5.rescore(extractor_version=l5p.L5_EXTRACTOR_V3, out_dir=fail_target)
            finally:
                rl5.write_json = orig_write
            self.assertFalse(fail_target.exists())
            self.assertEqual(list(Path(tmp).glob(".study5_rescore_*")), [])

        # Default out_dir=None creates a unique directory and never overwrites v3_contradiction_first.
        created_dir: Path | None = None
        try:
            summary = rl5.rescore(extractor_version=l5p.L5_EXTRACTOR_V3, out_dir=None)
            created_dir = Path(summary["out_dir"])
            self.assertTrue(created_dir.is_dir())
            self.assertNotEqual(created_dir.resolve(), protected_dir.resolve())
            self.assertTrue(created_dir.name.startswith("rescore_v3_"))
            for fname in ("L5_rescored_v3.csv", "paired_analysis_L5_rescored_v3.json", "l5_rescored_v3_summary.json"):
                self.assertTrue((created_dir / fname).is_file())
        finally:
            if created_dir is not None and created_dir.exists():
                shutil.rmtree(created_dir)

        after_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected_files}
        self.assertEqual(before_hashes, after_hashes)


if __name__ == "__main__":
    unittest.main()

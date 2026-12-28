"""CPU unit tests for H5/L5 paired map generator, audits, and L5 text controls."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.study5 import data_h5_l5 as d5
from experiments.study5 import l5_text as t5


class Study5DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = d5.generate_dataset(seed=d5.STUDY5_SEED)
        cls.report = d5.audit_dataset(cls.dataset)

    def test_default_sizes_and_invariants(self):
        sp = self.report["splits"]
        self.assertEqual(sp["train"]["maps"], 2048)
        self.assertEqual(sp["train"]["extra_questions"], 0)
        self.assertEqual(sp["dev_basic"]["maps"], 256)
        self.assertEqual(sp["dev_basic"]["extra_questions"], 0)
        self.assertEqual(sp["probe_train"]["pairs"], 192)
        self.assertEqual(sp["dev_pairs"]["pairs"], 128)
        self.assertEqual(sp["eval_pairs"]["pairs"], 512)
        self.assertTrue(all(self.report["checks"].values()))

    def test_common_data_checks_compatibility(self):
        from experiments.common import (
            canonical_map_signature,
            check_bridge_id_disjointness,
            check_button_order_balance,
            check_disjoint_splits,
            check_structural_overlap,
            oracle_area_overlap_count,
            oracle_world_bits,
        )

        splits = self.dataset["splits"]
        check_disjoint_splits(
            {
                name: (
                    [p["parent_id"] for p in sp["pairs"]]
                    if "pairs" in sp
                    else [k["parent_id"] for k in sp["answer_key"]]
                )
                for name, sp in splits.items()
            },
            label="parent_id",
        )
        check_bridge_id_disjointness({name: sp["sender_A"] for name, sp in splits.items()})
        check_structural_overlap(
            {
                name: [canonical_map_signature(s["roads"], include_area_names=True) for s in sp["sender_A"]]
                for name, sp in splits.items()
            },
            label="canonical_map_signature_labeled",
        )
        # Verify common oracle agrees with study5 brute-force closures on all maps in eval_pairs.
        ep = splits["eval_pairs"]
        key_by_w = {k["world_id"]: k for k in ep["answer_key"]}
        for s in ep["sender_A"]:
            self.assertEqual(oracle_world_bits(s["roads"]), key_by_w[s["world_id"]]["bits"])
            target = key_by_w[s["world_id"]]["target_area"]
            routes = next(r["routes"] for r in s["roads"] if r["area"] == target)
            self.assertEqual(oracle_area_overlap_count(routes), key_by_w[s["world_id"]]["shared_count_target"])
        bal_train = check_button_order_balance(splits["train"]["receiver_B"])
        self.assertTrue(bal_train["balanced_overall"])
        bal_eval = check_button_order_balance(splits["eval_pairs"]["receiver_B"])
        self.assertTrue(bal_eval["balanced_overall"])

    def test_write_read_roundtrip_and_jsonl_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "h5_l5_data"
            d5.write_dataset(self.dataset, out)
            loaded = d5.read_dataset(out)
            rep = d5.audit_dataset(loaded)
            self.assertEqual(rep["total_parents"], self.report["total_parents"])
            for jf in out.rglob("*.jsonl"):
                lines = jf.read_text(encoding="utf-8").splitlines()
                self.assertTrue(len(lines) > 0)
                for line in lines:
                    self.assertTrue(line.strip() != "")
                    self.assertIsInstance(json.loads(line), dict)

    def test_alternate_seed_small_config(self):
        small_cfg = {
            "train_per_pattern": 8,
            "dev_basic_per_pattern": 4,
            "probe_train_pairs": 24,
            "dev_pairs": 24,
            "eval_pairs": 48,
        }
        ds = d5.generate_dataset(seed=1234567, config=small_cfg)
        rep = d5.audit_dataset(ds)
        self.assertEqual(rep["splits"]["eval_pairs"]["pairs"], 48)
        self.assertTrue(all(rep["checks"].values()))

    def test_mutation_catches_wrong_button(self):
        ds = copy.deepcopy(self.dataset)
        ds["splits"]["train"]["answer_key"][0]["answers"][0]["button"] ^= 1
        with self.assertRaisesRegex(ValueError, "再採点"):
            d5.audit_dataset(ds)

    def test_mutation_catches_sender_key_leak(self):
        for leaked_key, leaked_val in (("bits", "000"), ("target_area", "北"), ("parent_id", "P00000001")):
            ds = copy.deepcopy(self.dataset)
            ds["splits"]["eval_pairs"]["sender_A"][0][leaked_key] = leaked_val
            with self.assertRaisesRegex(ValueError, "送信側レコード"):
                d5.audit_dataset(ds)

    def test_mutation_catches_extra_question_in_train(self):
        ds = copy.deepcopy(self.dataset)
        target_wid = ds["splits"]["train"]["sender_A"][0]["world_id"]
        extra_q = {
            "world_id": target_wid,
            "question_id": "QDEADBEEF",
            "area": "北",
            "question": d5.EXTRA_QUESTION_TEMPLATE.format(area="北"),
            "buttons": ["いいえ", "はい"],
            "question_type": "extra",
        }
        ds["splits"]["train"]["receiver_B"].append(extra_q)
        ds["splits"]["train"]["answer_key"][0]["answers"].append(
            {"question_id": "QDEADBEEF", "area": "北", "question_type": "extra", "yes": False, "button": 0}
        )
        with self.assertRaisesRegex(ValueError, "質問数が不正|追加質問"):
            d5.audit_dataset(ds)

    def test_mutation_catches_two_swapped_bridges_in_pair(self):
        ds = copy.deepcopy(self.dataset)
        ep = ds["splits"]["eval_pairs"]
        pair = ep["pairs"][0]
        target = pair["target_area"]
        w1 = pair["member_1_world_id"]
        s1 = next(x for x in ep["sender_A"] if x["world_id"] == w1)
        tr = next(r for r in s1["roads"] if r["area"] == target)["routes"]
        ri = pair["swap_meta"]["swap_route_idx"]
        keep_set = set(tr[1 - ri])
        # Pick a non-shared slot in the edited route so basic closure bits stay identical.
        non_shared = [
            i for i, b in enumerate(tr[ri])
            if i != pair["swap_meta"]["swap_slot_idx"] and b not in keep_set
        ]
        tr[ri][non_shared[0]] = "B11112222"
        with self.assertRaisesRegex(ValueError, "入れ替わった橋の本数が1ではありません"):
            d5.audit_dataset(ds)

    def test_mutation_catches_nontarget_area_mismatch(self):
        ds = copy.deepcopy(self.dataset)
        ep = ds["splits"]["eval_pairs"]
        pair = ep["pairs"][0]
        target = pair["target_area"]
        w1 = pair["member_1_world_id"]
        s1 = next(x for x in ep["sender_A"] if x["world_id"] == w1)
        other_road = next(r for r in s1["roads"] if r["area"] != target)
        other_road["routes"][0][0] = "B22223333"
        with self.assertRaisesRegex(ValueError, "他区画の経路"):
            d5.audit_dataset(ds)

    def test_mutation_catches_route_length_mismatch(self):
        ds = copy.deepcopy(self.dataset)
        ep = ds["splits"]["eval_pairs"]
        pair = ep["pairs"][0]
        target = pair["target_area"]
        w2 = pair["member_2_world_id"]
        s2 = next(x for x in ep["sender_A"] if x["world_id"] == w2)
        tr = next(r for r in s2["roads"] if r["area"] == target)["routes"]
        if len(tr[0]) < 5:
            tr[0].append("B33334444")
        else:
            tr[0].pop()
        with self.assertRaisesRegex(ValueError, "経路長"):
            d5.audit_dataset(ds)

    def test_mutation_catches_cross_area_bridge_sharing(self):
        ds = copy.deepcopy(self.dataset)
        roads = ds["splits"]["train"]["sender_A"][0]["roads"]
        roads[0]["routes"][0][0] = roads[1]["routes"][0][0]
        with self.assertRaisesRegex(ValueError, "別区画で橋IDが共有"):
            d5.audit_dataset(ds)

    def test_mutation_catches_parent_id_overlap_across_splits(self):
        ds = copy.deepcopy(self.dataset)
        pid = ds["splits"]["dev_pairs"]["pairs"][0]["parent_id"]
        ds["splits"]["eval_pairs"]["pairs"][0]["parent_id"] = pid
        for k in ds["splits"]["eval_pairs"]["answer_key"]:
            if k["world_id"] in (
                ds["splits"]["eval_pairs"]["pairs"][0]["member_1_world_id"],
                ds["splits"]["eval_pairs"]["pairs"][0]["member_2_world_id"],
            ):
                k["parent_id"] = pid
        with self.assertRaisesRegex(ValueError, "parent_id が重複"):
            d5.audit_dataset(ds)

    def test_canonical_incidence_invariance_to_rename_swap_reverse(self):
        r1 = [["B00000001", "B00000002", "B00000003"], ["B00000004", "B00000002", "B00000005"]]
        r2 = [["BAAAAAAA1", "BBBBBBBB2", "BCCCCCCC3"], ["BDDDDDDD4", "BBBBBBBB2", "BEEEEEEE5"]]
        r2_swap_rev = [list(reversed(r2[1])), list(reversed(r2[0]))]
        self.assertEqual(d5.district_canonical_incidence(r1), d5.district_canonical_incidence(r2_swap_rev))

    def test_sender_prompt_zero_leak_and_catches_leaks(self):
        for sr in self.dataset["splits"]["eval_pairs"]["sender_A"][:50]:
            for mode in ("free", "specified", "latent"):
                prompt = t5.build_sender_prompt(sr["roads"], mode)
                d5.audit_no_leak_in_sender_prompt(prompt, forbidden_values=[sr["world_id"]])
        base_roads = self.dataset["splits"]["eval_pairs"]["sender_A"][0]["roads"]
        good = t5.build_sender_prompt(base_roads, "free")
        with self.assertRaisesRegex(ValueError, "基本質問"):
            d5.audit_no_leak_in_sender_prompt(good + "\n" + d5.BASIC_QUESTIONS[0])
        with self.assertRaisesRegex(ValueError, "追加質問|禁止語"):
            d5.audit_no_leak_in_sender_prompt(good + "\n共通橋は2本以上あるか")
        with self.assertRaisesRegex(ValueError, "管理用ID"):
            d5.audit_no_leak_in_sender_prompt(good + "\nW1234ABCD")

    def test_l5_rule_texts_pair_collision_and_full_recovery(self):
        ep = self.dataset["splits"]["eval_pairs"]
        s_by_w = {s["world_id"]: s for s in ep["sender_A"]}
        # Check every pair in eval_pairs.
        for pair in ep["pairs"]:
            m1 = s_by_w[pair["member_1_world_id"]]["roads"]
            m2 = s_by_w[pair["member_2_world_id"]]["roads"]
            txt1 = t5.describe_rule_texts(m1)
            txt2 = t5.describe_rule_texts(m2)
            # Presence text is identical length (165 bytes) and IDENTICAL string across pair!
            self.assertEqual(len(txt1["presence"].encode("utf-8")), 165)
            self.assertEqual(len(txt1["count"].encode("utf-8")), 165)
            self.assertEqual(txt1["presence"], txt2["presence"])
            self.assertNotEqual(txt1["count"], txt2["count"])
            # Full text recovers exact map & 100% route tuples & extra answers!
            rec1 = t5.recover_map_from_full_text(txt1["full"])
            rec2 = t5.recover_map_from_full_text(txt2["full"])
            self.assertEqual(rec1, d5.canonical_roads_by_area(m1))
            self.assertEqual(rec2, d5.canonical_roads_by_area(m2))
            sc1 = t5.score_route_tuples(rec1, t5.extract_route_tuples_from_text(txt1["full"]))
            self.assertEqual(sc1["route_tuples_recovered"], sc1["route_tuples_total"])
            self.assertEqual(sc1["route_tuples_added"], 0)
            target = pair["target_area"]
            self.assertFalse(t5.independent_answer_from_full_text(txt1["full"], target, "extra"))
            self.assertTrue(t5.independent_answer_from_full_text(txt2["full"], target, "extra"))
            self.assertEqual(
                t5.independent_answer_from_full_text(txt1["full"], target, "basic_0"),
                t5.independent_answer_from_full_text(txt2["full"], target, "basic_0"),
            )
            self.assertEqual(t5.decode_summary_text(txt1["count"], "本数")[target], 1)
            self.assertEqual(t5.decode_summary_text(txt2["count"], "本数")[target], 2)

        # Truncated rule text must be rejected by strict full decoder.
        sample_full = t5.describe_rule_texts(ep["sender_A"][0]["roads"])["full"]
        with self.assertRaises(ValueError):
            t5.recover_map_from_full_text(sample_full[:40])

    def test_l5_fact_vs_irrelevant_append_equal_utf8_bytes(self):
        base = "テスト説明文。"
        for area in d5.AREAS:
            for n in (0, 1, 2):
                f_txt, i_txt = t5.append_fact_and_irrelevant(base, area, n)
                self.assertEqual(len(f_txt.encode("utf-8")), len(i_txt.encode("utf-8")))
                self.assertNotEqual(f_txt, i_txt)


if __name__ == "__main__":
    unittest.main()

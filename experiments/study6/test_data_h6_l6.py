"""CPU unit tests for H6/L6 bidirectional data generator and isolation checks."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

from experiments.study6 import data_h6_l6 as d6


class DataH6L6Tests(unittest.TestCase):
    def test_token_limit_allocations(self) -> None:
        self.assertEqual(d6.TOTAL_TOKEN_LIMITS, (32, 128, 512, 2048))
        for total, expected in d6.THREE_TURN_ALLOCATIONS.items():
            self.assertEqual(d6.allocate_turn_limits(total), expected)
            self.assertEqual(sum(expected), total)
        with self.assertRaises(ValueError):
            d6.allocate_turn_limits(2)

    def test_roundtrip_and_isolation_positive_and_negative(self) -> None:
        small_sizes = {"train": 64, "dev": 32, "eval_h6": 32, "eval_l6": 32}
        bundles = d6.generate_all_splits(split_sizes=small_sizes)
        report = d6.verify_all_bundles(bundles, check_pilot_exclusion=True)
        self.assertEqual(report["total_parents"], 160)
        self.assertEqual(report["total_inverse_checks"], 320)
        self.assertEqual(report["total_roundtrip_checks"], 320)
        self.assertEqual(report["total_isolation_checks"], 160 * 9)

        p = bundles["dev"].parents[0]
        qs = [q for q in bundles["dev"].questions if q.parent_id == p.parent_id]
        q_sub = next(q for q in qs if q.kind == "subset")
        a_in = p.agent_a_input()
        b_in = p.agent_b_input()

        # Exact instruction checks against protocol/communication.md.
        t1 = d6.build_turn1_prompt_a(a_in, "text")
        t2 = d6.build_turn2_prompt_b(b_in, "text", "出発区画は0です。", precommitted=False)
        t2_pre = d6.build_turn2_prompt_b(b_in, "text", None, precommitted=True)
        t3 = d6.build_turn3_prompt_a(a_in, "text", "対象の橋は1です。")
        self.assertIn(d6.L6_INSTRUCTION_TURN1, t1)
        self.assertIn(d6.L6_INSTRUCTION_TURN2, t2)
        self.assertIn(d6.L6_INSTRUCTION_TURN2_PRECOMMITTED, t2_pre)
        self.assertNotIn("届いた説明と", t2_pre)
        self.assertIn(d6.L6_INSTRUCTION_TURN3, t3)
        self.assertEqual(d6.build_one_way_text_prompt_a(a_in), t1)

        # Negative leak tests must trigger violations.
        bad_g_in_a = t1 + "\n" + d6.format_b_private(b_in)
        self.assertTrue(d6.audit_comm_prompt_isolation(bad_g_in_a, "A", 1, p, qs))

        bad_f_in_b = t2_pre + "\n" + d6.format_a_private(a_in)
        self.assertTrue(d6.audit_comm_prompt_isolation(bad_f_in_b, "B", 2, p, qs, precommitted=True))

        assert q_sub.subset is not None
        bad_q_in_a = t1 + f"\n{{{', '.join(str(x) for x in q_sub.subset)}}}"
        self.assertTrue(d6.audit_comm_prompt_isolation(bad_q_in_a, "A", 1, p, qs))

        bad_id_in_t3 = t3 + f"\n{p.parent_id}"
        self.assertTrue(d6.audit_comm_prompt_isolation(bad_id_in_t3, "A", 3, p, qs, "対象の橋は1です。"))

        bad_pre_with_m1 = t2_pre + "\n届いた説明: テスト"
        self.assertTrue(
            d6.audit_comm_prompt_isolation(bad_pre_with_m1, "B", 2, p, qs, precommitted=True)
        )
        # Regression: received text matching a template word must NOT mask a leaked table in own_text.
        received_word = "対応表"
        t2_leak_with_common_word = (
            d6.build_turn2_prompt_b(b_in, "text", received_word, precommitted=False)
            .replace("あなたの対応表", "あなたの対応表 橋0→部品0")
        )
        self.assertTrue(
            d6.audit_comm_prompt_isolation(
                t2_leak_with_common_word, "B", 2, p, qs, received_text=received_word
            )
        )
        t2_clean_with_common_word = d6.build_turn2_prompt_b(
            b_in, "text", received_word, precommitted=False
        )
        self.assertEqual(
            d6.audit_comm_prompt_isolation(
                t2_clean_with_common_word, "B", 2, p, qs, received_text=received_word
            ),
            [],
        )
        with self.assertRaises(ValueError):
            d6.build_turn2_prompt_b(b_in, "text", "漏れた初回", precommitted=True)

        # Pre-communication query separation check.
        flipped = d6.flip_question_buttons(q_sub)
        self.assertEqual(flipped.yes_button, q_sub.no_button)
        self.assertEqual(flipped.no_button, q_sub.yes_button)
        q_prompt = d6.build_b_query_prompt(b_in, q_sub, received_m1_text="m1", received_m3_text="m3")
        self.assertIn("集合 {", q_prompt)
        self.assertIn(f"はいなら {q_sub.yes_button}", q_prompt)

    def test_determinism_and_save_reload_jsonl(self) -> None:
        small_sizes = {"train": 64, "dev": 32}
        b1 = d6.generate_all_splits(split_sizes=small_sizes)
        b2 = d6.generate_all_splits(split_sizes=small_sizes)
        self.assertEqual(b1["train"].parents, b2["train"].parents)
        self.assertEqual(b1["dev"].questions, b2["dev"].questions)
        self.assertEqual(b1["dev"].answer_keys, b2["dev"].answer_keys)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            report = d6.verify_all_bundles(b1, check_pilot_exclusion=True)
            d6.save_bundles(b1, out_dir, report=report)
            for jsonl in out_dir.glob("*.jsonl"):
                lines = jsonl.read_text(encoding="utf-8").splitlines()
                self.assertGreater(len(lines), 0)
                for line in lines:
                    self.assertIsInstance(json.loads(line), dict)
            reloaded = d6.load_bundle_from_dir(out_dir, "dev", b1["dev"].seed)
            self.assertEqual(reloaded, b1["dev"])

    def test_detects_cross_split_leak(self) -> None:
        small_sizes = {"train": 32, "dev": 32}
        bundles = d6.generate_all_splits(split_sizes=small_sizes)
        # Swap a table from train into dev to verify detector catches it.
        p_train = bundles["train"].parents[0]
        p_dev = bundles["dev"].parents[0]
        tampered_dev_p = d6.ParentCase(
            parent_id=p_dev.parent_id,
            split="dev",
            stratum=p_dev.stratum,
            s=p_dev.s,
            f=p_train.f,
            g=p_dev.g,
            t=p_dev.t,
            donor_parent_id=p_dev.donor_parent_id,
            donor_bridge=p_dev.donor_bridge,
            donor_differs_bridge=p_dev.donor_differs_bridge,
            donor_differs_part=p_dev.donor_differs_part,
        )
        tampered_dev = d6.SplitBundle(
            split="dev",
            seed=bundles["dev"].seed,
            parents=(tampered_dev_p,) + bundles["dev"].parents[1:],
            questions=bundles["dev"].questions,
            answer_keys=bundles["dev"].answer_keys,
        )
        with self.assertRaises(AssertionError):
            d6.verify_all_bundles({"train": bundles["train"], "dev": tampered_dev})

    def test_full_scale_balance_and_pilot_exclusion(self) -> None:
        bundles = d6.generate_all_splits()
        report = d6.verify_all_bundles(bundles, check_pilot_exclusion=True)
        self.assertEqual(report["total_parents"], 3328)
        self.assertEqual(report["unique_parent_ids"], 3328)
        self.assertEqual(report["unique_compositions"], 3328)
        for split_name, expected_n in d6.DEFAULT_SPLIT_SIZES.items():
            sr = report["splits"][split_name]
            self.assertEqual(sr["parents"], expected_n)
            self.assertEqual(sr["strata_min"], expected_n // 16)
            self.assertEqual(sr["strata_max"], expected_n // 16)
            self.assertEqual(sr["q0_yes_count"], expected_n // 2)
            self.assertEqual(sr["q0_button_a_count"], expected_n // 2)
            self.assertEqual(sr["cell_counts_min"], expected_n // 64)
            self.assertEqual(sr["cell_counts_max"], expected_n // 64)

    def test_build_b_query_token_affixes_role_alignment_mock_and_real_tokenizer(self) -> None:
        from experiments.common import load_tokenizer, set_offline_env

        class _RoleBoundaryMockTokenizer:
            chat_template = "mock"

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                tokenize: bool = False,
                add_generation_prompt: bool = True,
            ) -> str:
                assert tokenize is False and add_generation_prompt is True
                assert len(messages) == 1 and messages[0]["role"] == "user"
                return f"<|user|>\n{messages[0]['content']}<|end|>\n<|assistant|>\n"

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                assert add_special_tokens is False
                # Byte-level deterministic IDs preserve exact boundary checks.
                return [b + 1 for b in text.encode("utf-8")]

        bundles = d6.generate_all_splits(split_sizes={"dev": 32})
        p = bundles["dev"].parents[0]
        b_in = p.agent_b_input()
        q = next(x for x in bundles["dev"].questions if x.parent_id == p.parent_id and x.kind == "subset")
        m1_txt = "出発区画は0です。"
        m3_txt = "対象の部品は1です。"

        def _check_tokenizer(tok: Any, use_chat: bool, expected_tail: str, assistant_tag: str) -> None:
            # H6 aligned & mixed_reply_text share build_b_query_token_affixes directly.
            pre_ids, post_ids = d6.build_b_query_token_affixes(tok, b_in, q, use_chat=use_chat)
            # L6 natural text query rendered via build_b_query_prompt + apply_chat_template.
            l6_prompt = d6.build_b_query_prompt(b_in, q, received_m1_text=m1_txt, received_m3_text=m3_txt)
            l6_rendered = (
                tok.apply_chat_template(
                    [{"role": "user", "content": l6_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if use_chat
                else l6_prompt
            )
            l6_ids = [int(x) for x in tok.encode(l6_rendered, add_special_tokens=False)]
            q_marker = f"\n\n{d6.format_b_question_block(q)}"
            expected_post_str = q_marker + (expected_tail if use_chat else "")
            expected_post_ids = [int(x) for x in tok.encode(expected_post_str, add_special_tokens=False)]
            q_tail_str = d6.format_b_question_block(q) + (expected_tail if use_chat else "")
            q_tail_ids = [int(x) for x in tok.encode(q_tail_str, add_special_tokens=False)]

            # Exact post-received-span token IDs:
            # - full post_ids matches "\n\n" + question + assistant tail
            self.assertEqual(post_ids, expected_post_ids)
            # - question block through scoring tail ("回答:<|im_end|>\n<|im_start|>assistant\n") matches
            #   exactly across H6 aligned, L6 text, and mixed_reply_text even when m3 ends with "。"
            #   (Qwen BPE merges "。\n\n" -> single token 3407 in L6 text).
            self.assertEqual(post_ids[-len(q_tail_ids) :], q_tail_ids)
            self.assertEqual(l6_ids[-len(q_tail_ids) :], q_tail_ids)
            # - when m3 does not merge across "\n\n", even the leading separator matches verbatim.
            l6_prompt_nomerge = d6.build_b_query_prompt(b_in, q, received_m1_text=m1_txt, received_m3_text="1")
            l6_rendered_nomerge = (
                tok.apply_chat_template(
                    [{"role": "user", "content": l6_prompt_nomerge}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if use_chat
                else l6_prompt_nomerge
            )
            l6_ids_nomerge = [int(x) for x in tok.encode(l6_rendered_nomerge, add_special_tokens=False)]
            self.assertEqual(l6_ids_nomerge[-len(post_ids) :], post_ids)
            # Table g and received span must live inside the single user turn (not after assistant tag).
            decoded_pre = tok.decode(pre_ids, skip_special_tokens=False) if hasattr(tok, "decode") else bytes(x - 1 for x in pre_ids).decode("utf-8")
            self.assertNotIn(assistant_tag, decoded_pre)
            self.assertIn("区画0→橋", decoded_pre)
            # Verify legacy v1 prompt would prematurely close the user turn before the latent span.
            if use_chat:
                legacy_pre_str = tok.apply_chat_template(
                    [{"role": "user", "content": d6.format_b_private(b_in) + "\n\n"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                legacy_pre_ids = [int(x) for x in tok.encode(legacy_pre_str, add_special_tokens=False)]
                self.assertNotEqual(pre_ids, legacy_pre_ids)
                self.assertIn(assistant_tag, legacy_pre_str)

        mock_tok = _RoleBoundaryMockTokenizer()
        _check_tokenizer(mock_tok, use_chat=True, expected_tail="<|end|>\n<|assistant|>\n", assistant_tag="<|assistant|>")

        set_offline_env()
        real_tok = load_tokenizer("QWEN_15B")
        _check_tokenizer(
            real_tok,
            use_chat=True,
            expected_tail="<|im_end|>\n<|im_start|>assistant\n",
            assistant_tag="<|im_start|>assistant",
        )


if __name__ == "__main__":
    unittest.main()

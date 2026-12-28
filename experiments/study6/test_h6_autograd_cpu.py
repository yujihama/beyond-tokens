"""Pure-CPU autograd & leakage unit test for run_h6.py using a tiny mock decoder."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn

from experiments.study6 import data_h6_l6 as d6
from experiments.study6 import run_h6


class _TinyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Causal-like prefix mixing so earlier injected embeddings affect tail slots.
        csum = torch.cumsum(x * mask.unsqueeze(-1), dim=1)
        denom = torch.cumsum(mask, dim=1).clamp(min=1).unsqueeze(-1)
        mixed = 0.5 * x + 0.5 * (csum / denom)
        return self.norm(x + torch.tanh(self.proj(mixed)))


class _TinyBase(nn.Module):
    def __init__(self, num_layers: int, d: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(num_layers)])

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = True,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        del use_cache, return_dict
        hs = [inputs_embeds]
        x = inputs_embeds
        for blk in self.layers:
            x = blk(x, attention_mask)
            hs.append(x)
        return SimpleNamespace(hidden_states=tuple(hs) if output_hidden_states else None)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, num_layers: int = 4, d: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.model = _TinyBase(num_layers, d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        for p in self.parameters():
            p.requires_grad = False

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head


class H6AutogradCpuTests(unittest.TestCase):
    def _make_fixture(self) -> dict:
        torch.manual_seed(123)
        bundles = d6.generate_all_splits(split_sizes={"dev": 32})
        parents = list(bundles["dev"].parents[:4])
        # Remap donors inside the 4-parent slice.
        remapped = []
        for i, p in enumerate(parents):
            dn = parents[(i + 1) % 4]
            remapped.append(
                d6.ParentCase(
                    p.parent_id, p.split, p.stratum, p.s, p.f, p.g, p.t,
                    dn.parent_id, dn.g[dn.s], dn.g[dn.s] != p.g[p.s],
                    p.f[dn.g[dn.s]] != p.f[p.g[p.s]],
                )
            )
        parents = remapped
        d = 16
        model = _TinyCausalLM(vocab=64, num_layers=4, d=d)
        layers = [0, 1, 2, 3]
        pos = [3, 7, 11, 15]
        cache = {}
        for i, p in enumerate(parents):
            cache[p.parent_id] = {
                "b2_ids": torch.tensor([1 + i, 2, 3, 4], dtype=torch.long),
                "b2_pre_ids": torch.tensor([5 + i, 6, 7], dtype=torch.long),
                "a3_ids": torch.tensor([8 + i, 9, 10, 11], dtype=torch.long),
                "tail16_ids": torch.full((16,), 12, dtype=torch.long),
                "b_q_prefix_ids": torch.tensor([13 + i, 14, 15], dtype=torch.long),
                "questions": [
                    {
                        "question_id": f"{p.parent_id}_q0",
                        "yes_button": "A",
                        "no_button": "B",
                        "correct_button": "A",
                        "suffix_ids": torch.tensor([16, 17, 18], dtype=torch.long),
                    },
                    {
                        "question_id": f"{p.parent_id}_q1",
                        "yes_button": "A",
                        "no_button": "B",
                        "correct_button": "B",
                        "suffix_ids": torch.tensor([19, 20, 21], dtype=torch.long),
                    },
                ],
            }
        m1 = torch.randn(4, 16, d)
        adapters = (
            run_h6.StandardizedBottleneckAdapter(16, d, 4, 0.1),
            run_h6.StandardizedBottleneckAdapter(16, d, 4, 0.1),
            run_h6.StandardizedBottleneckAdapter(16, d, 4, 0.1),
        )
        lm_head_ab = model.lm_head.weight[:2].clone()
        return {
            "model": model,
            "parents": parents,
            "cache": cache,
            "m1": m1,
            "adapters": adapters,
            "layers": layers,
            "pos": pos,
            "lm_head_ab": lm_head_ab,
        }

    def test_end_to_end_gradients_flow_through_all_three_adapters_and_llm_stays_frozen(self) -> None:
        fx = self._make_fixture()
        res = run_h6.forward_duplex_batch(
            model=fx["model"],
            adapters=fx["adapters"],
            batch_parents=fx["parents"],
            m1_batch=fx["m1"],
            cache=fx["cache"],
            layers_0based=fx["layers"],
            main_pos_0based=fx["pos"],
            lm_head_ab=fx["lm_head_ab"],
            pad_token_id=0,
            use_grad=True,
        )
        res["loss"].backward()
        gn1 = run_h6._grad_norm(fx["adapters"][0])
        gn2 = run_h6._grad_norm(fx["adapters"][1])
        gn3 = run_h6._grad_norm(fx["adapters"][2])
        self.assertGreater(gn1, 0.0)
        self.assertGreater(gn2, 0.0)
        self.assertGreater(gn3, 0.0)
        llm_grads = sum(1 for p in fx["model"].parameters() if p.grad is not None)
        self.assertEqual(llm_grads, 0)

    def test_m3_fixed_has_zero_leakage_and_recompute_changes_output(self) -> None:
        fx = self._make_fixture()
        with torch.no_grad():
            orig = run_h6.forward_duplex_batch(
                fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
                fx["layers"], fx["pos"], fx["lm_head_ab"], 0, use_grad=False, record_tensors=True,
            )
            donor_m2 = torch.roll(orig["m2_copy"], shifts=-1, dims=0)
            recomp = run_h6.forward_duplex_batch(
                fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
                fx["layers"], fx["pos"], fx["lm_head_ab"], 0,
                donor_m2_override=donor_m2, use_grad=False,
            )
            fixed = run_h6.forward_duplex_batch(
                fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
                fx["layers"], fx["pos"], fx["lm_head_ab"], 0,
                donor_m2_override=donor_m2, fixed_m3_override=orig["m3_copy"], use_grad=False,
            )
            zero_rep = run_h6.forward_duplex_batch(
                fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
                fx["layers"], fx["pos"], fx["lm_head_ab"], 0,
                reply_zero=True, use_grad=False,
            )
        self.assertEqual(float((orig["logits"] - fixed["logits"]).abs().max().item()), 0.0)
        self.assertGreater(float((orig["logits"] - recomp["logits"]).abs().max().item()), 0.0)
        self.assertGreater(float((orig["logits"] - zero_rep["logits"]).abs().max().item()), 0.0)

    def test_precommitted_blocks_m1_from_m2(self) -> None:
        fx = self._make_fixture()
        m1_alt = fx["m1"] + 5.0
        with torch.no_grad():
            r_a = run_h6.forward_duplex_batch(
                fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
                fx["layers"], fx["pos"], fx["lm_head_ab"], 0,
                precommitted=True, use_grad=False, record_tensors=True,
            )
            r_b = run_h6.forward_duplex_batch(
                fx["model"], fx["adapters"], fx["parents"], m1_alt, fx["cache"],
                fx["layers"], fx["pos"], fx["lm_head_ab"], 0,
                precommitted=True, use_grad=False, record_tensors=True,
            )
            r_main_a = run_h6.forward_duplex_batch(
                fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
                fx["layers"], fx["pos"], fx["lm_head_ab"], 0,
                precommitted=False, use_grad=False, record_tensors=True,
            )
            r_main_b = run_h6.forward_duplex_batch(
                fx["model"], fx["adapters"], fx["parents"], m1_alt, fx["cache"],
                fx["layers"], fx["pos"], fx["lm_head_ab"], 0,
                precommitted=False, use_grad=False, record_tensors=True,
            )
        # Precommitted m2 MUST be bit-identical even when m1 changes massively.
        self.assertEqual(float((r_a["m2_copy"] - r_b["m2_copy"]).abs().max().item()), 0.0)
        # Main duplex m2 MUST change when m1 changes.
        self.assertGreater(float((r_main_a["m2_copy"] - r_main_b["m2_copy"]).abs().max().item()), 0.0)

    def test_param_count_matching_main_vs_control1(self) -> None:
        d = 896
        r = 64
        main_mods = [
            run_h6.StandardizedBottleneckAdapter(16, d, r, 0.03),
            run_h6.StandardizedBottleneckAdapter(16, d, r, 0.03),
            run_h6.StandardizedBottleneckAdapter(16, d, r, 0.03),
        ]
        c1_mod = [run_h6.StandardizedBottleneckAdapter(48, d, r * 3, 0.03)]
        # Only the scalar `gain` differs by 2 parameters (3 gains vs 1 gain).
        p_main = run_h6._count_params(main_mods)
        p_c1 = run_h6._count_params(c1_mod)
        self.assertEqual(p_main - p_c1, 2)

    def test_independent_tensor_transfer_and_mismatch_detection(self) -> None:
        from experiments.study6 import protocol_harness as ph

        fx = self._make_fixture()
        with torch.no_grad():
            res = run_h6.forward_duplex_batch(
                fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
                fx["layers"], fx["pos"], fx["lm_head_ab"], 0,
                use_grad=False, record_tensors=True,
            )
        # Actual slices read from padded decoder inputs must match fixed [16, 16] float32.
        for i in range(len(fx["parents"])):
            logged = run_h6.verify_duplex_tensor_transfers(
                m1_src=fx["m1"][i],
                res=res,
                idx=i,
                parent_id=fx["parents"][i].parent_id,
                expected_d=16,
                precommitted=False,
                fixed_m3=False,
            )
            self.assertEqual(len(logged), 3)

        # Fault-injection regression (Astra P0-3 / Fable P1-3): zeroing q0/q1 e1 or e3
        # MUST raise AssertionError!
        for bad_key in ("e1_recv_in_q0", "e1_recv_in_q1", "e3_recv_in_q0", "e3_recv_in_q1"):
            tampered = dict(res)
            bad_list = [t.clone() for t in res[bad_key]]
            bad_list[0] = torch.zeros_like(bad_list[0])
            tampered[bad_key] = bad_list
            with self.assertRaises(AssertionError, msg=bad_key):
                run_h6.verify_duplex_tensor_transfers(
                    m1_src=fx["m1"][0],
                    res=tampered,
                    idx=0,
                    parent_id=fx["parents"][0].parent_id,
                    expected_d=16,
                    precommitted=False,
                    fixed_m3=False,
                )

        # Negative checks: shape mismatch, dtype mismatch, and value mismatch must all fail.
        src = res["e3_sent"][0]
        recv_ok = res["e3_recv_in_q0"][0]
        self.assertFalse(
            ph.check_latent_tensor_transfer(src, recv_ok, [48, 16], "torch.float32", "layer_asc,position_asc")["tensor_match"]
        )
        self.assertFalse(
            ph.check_latent_tensor_transfer(src, recv_ok, [16, 16], "torch.bfloat16", "layer_asc,position_asc")["tensor_match"]
        )
        recv_bad = recv_ok.clone()
        recv_bad[0, 0] += 1.0
        self.assertFalse(
            ph.check_latent_tensor_transfer(src, recv_bad, [16, 16], "torch.float32", "layer_asc,position_asc")["tensor_match"]
        )

    def test_evaluate_split_record_tensors_all_paths(self) -> None:
        fx = self._make_fixture()
        device = torch.device("cpu")
        n = len(fx["parents"])

        # Path 1: duplex precommitted=False (3 checks/parent: m1, m2, m3).
        ev_main = run_h6._evaluate_duplex_split(
            fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
            fx["layers"], fx["pos"], fx["lm_head_ab"], 0, device,
            precommitted=False, batch_size=2, record_tensors=True,
        )
        self.assertEqual(len(ev_main["tensor_checks"]), 3 * n)
        self.assertTrue(all(c["tensor_match"] for c in ev_main["tensor_checks"]))

        # Path 2: duplex precommitted=True (3 checks/parent: m1, m2, m3; skips m1_e1_in_b2).
        ev_pre = run_h6._evaluate_duplex_split(
            fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
            fx["layers"], fx["pos"], fx["lm_head_ab"], 0, device,
            precommitted=True, batch_size=2, record_tensors=True,
        )
        self.assertEqual(len(ev_pre["tensor_checks"]), 3 * n)
        self.assertTrue(all(c["tensor_match"] for c in ev_pre["tensor_checks"]))

        # Path 3: duplex with fixed_m3_map non-None (2 checks/parent: m1, m3; skips m2).
        ev_fix = run_h6._evaluate_duplex_split(
            fx["model"], fx["adapters"], fx["parents"], fx["m1"], fx["cache"],
            fx["layers"], fx["pos"], fx["lm_head_ab"], 0, device,
            fixed_m3_map=ev_main["m3_map"], batch_size=2, record_tensors=True,
        )
        self.assertEqual(len(ev_fix["tensor_checks"]), 2 * n)
        self.assertTrue(all(c["tensor_match"] for c in ev_fix["tensor_checks"]))

        # Path 4: one-way evaluate (1 check/parent logged after verifying both m and e).
        ow_adapter = run_h6.StandardizedBottleneckAdapter(16, 16, 4, 0.1)
        ev_ow = run_h6._evaluate_oneway_split(
            fx["model"], ow_adapter, fx["parents"], fx["m1"], fx["cache"],
            fx["lm_head_ab"], 0, device, batch_size=2, record_tensors=True,
        )
        self.assertEqual(len(ev_ow["tensor_checks"]), n)
        self.assertTrue(all(c["tensor_match"] for c in ev_ow["tensor_checks"]))


if __name__ == "__main__":
    unittest.main()

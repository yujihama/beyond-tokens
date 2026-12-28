"""Archived reproducible dev-only diagnostic script for G1 (oracle 3-bit, LR, PCA64, norm-bounded BN16)."""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import AREAS, gpu_lock, load_causal_lm, load_tokenizer, set_offline_env
from experiments.g0_g1.data_g1 import load_split
from experiments.g0_g1.g1_pipeline import (
    _check_choice_tokens,
    _eval_latent_items,
    _extract_or_load_sender_hidden,
    _get_choice_head_rows,
    _index_split,
    _measure_embed_rms,
    _prepare_receiver_q_tokens,
)


def main() -> None:
    """Re-run G1 dev-only mechanistic diagnostics (never accesses eval)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    set_offline_env()
    tr_a, tr_b, tr_k = load_split("train")
    dv_a, dv_b, dv_k = load_split("dev")
    tr_w, tr_abw, tr_kbw, tr_qbw, tr_ans = _index_split(tr_a, tr_b, tr_k)
    dv_w, dv_abw, dv_kbw, dv_qbw, dv_ans = _index_split(dv_a, dv_b, dv_k)
    tok = load_tokenizer("QWEN_15B")
    cid0, cid1 = _check_choice_tokens(tok, dv_b[0])
    tr_items = _prepare_receiver_q_tokens(tok, tr_w, tr_qbw, tr_ans, tr_kbw)
    dv_items = _prepare_receiver_q_tokens(tok, dv_w, dv_qbw, dv_ans, dv_kbw)

    with gpu_lock(label="G1_dev_diag_archive"):
        model, cfg, _ = load_causal_lm("QWEN_15B", device="cuda", dtype="bfloat16", freeze_params=True)
        emb = model.get_input_embeddings()
        erms = _measure_embed_rms(model)
        d = int(cfg.hidden_size)
        w01 = _get_choice_head_rows(model, cid0, cid1)

        tr_ext = _extract_or_load_sender_hidden(
            model, tok, "QWEN_15B", "train", tr_w, tr_abw, "neutral_slot", verify_first_n=4
        )
        dv_ext = _extract_or_load_sender_hidden(
            model, tok, "QWEN_15B", "dev", dv_w, dv_abw, "neutral_slot", verify_first_n=4
        )
        tr_o = {w: torch.tensor([1.0 if c == "1" else -1.0 for c in tr_kbw[w]["bits"]], device="cuda") for w in tr_w}
        dv_o = {w: torch.tensor([1.0 if c == "1" else -1.0 for c in dv_kbw[w]["bits"]], device="cuda") for w in dv_w}

        class OracleEmb(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, d))
                nn.init.normal_(self.net[-1].weight, 0.0, erms / math.sqrt(128))
                nn.init.zeros_(self.net[-1].bias)

            def forward(self, x):
                return self.net(x)

        rng = random.Random(1)
        torch.manual_seed(1)
        adapter = OracleEmb().to("cuda", torch.float32)
        opt = torch.optim.AdamW(adapter.parameters(), lr=5e-3)
        for ep in range(1, 3):
            adapter.train()
            order = list(range(len(tr_items)))
            rng.shuffle(order)
            for s in range(0, len(order), 32):
                idxs = order[s : s + 32]
                opt.zero_grad(set_to_none=True)
                for ms in range(0, len(idxs), 16):
                    bi = [tr_items[k] for k in idxs[ms : ms + 16]]
                    B = len(bi)
                    mq = max(len(it["q_ids"]) for it in bi)
                    qi = torch.zeros((B, mq), dtype=torch.long, device="cuda")
                    mk = torch.zeros((B, 1 + mq), dtype=torch.long, device="cuda")
                    mk[:, 0] = 1
                    ql, tg, hl = [], [], []
                    for i, it in enumerate(bi):
                        L = len(it["q_ids"])
                        qi[i, :L] = torch.tensor(it["q_ids"], device="cuda")
                        mk[i, 1 : 1 + L] = 1
                        ql.append(L)
                        tg.append(float(it["correct_button"]))
                        hl.append(tr_o[it["world_id"]])
                    me = adapter(torch.stack(hl, 0).float()).to(torch.bfloat16).unsqueeze(1)
                    with torch.no_grad():
                        qe = emb(qi).to(torch.bfloat16)
                    hid = model.model(
                        inputs_embeds=torch.cat([me, qe], 1), attention_mask=mk, use_cache=False
                    ).last_hidden_state
                    lh = hid[torch.arange(B, device="cuda"), torch.tensor(ql, device="cuda")].float()
                    lo = F.linear(lh, w01)
                    ls = F.binary_cross_entropy_with_logits(
                        lo[:, 1] - lo[:, 0], torch.tensor(tg, device="cuda"), reduction="sum"
                    )
                    (ls / len(idxs)).backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
            dl, da, _ = _eval_latent_items(model, adapter, emb, dv_o, dv_items, cid0, cid1, "RAW", batch_size=64)
            print(f"oracle_3bit ep={ep} dev_loss={dl:.4f} dev_acc={da:.4f}", flush=True)


if __name__ == "__main__":
    main()

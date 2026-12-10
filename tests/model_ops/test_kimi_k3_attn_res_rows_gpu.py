# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""On the GPU: the attention-residual kernel run on each TP rank's rows of a
step, with the step's launch config (`apply_attn_res_rows`), gives every row
bit for bit what the whole-step launch gives it; the folded prefix lands in
the caller's buffer."""

import pytest
import torch

pytest.importorskip("aiter")
pytest.importorskip("triton")

from aiter import dtypes

from atom.model_ops.kimi_k3.attention_residual import (
    _apply_attn_res_impl,
    apply_attn_res_rows,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="ROCm GPU required"
)

HIDDEN = 7168
BANK = 8
WORLD = 8


def _inputs(tokens, seed=7):
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=generator) * scale).bfloat16().cuda()

    return {
        "bank": randn(tokens, BANK, HIDDEN),
        "prefix": randn(tokens, HIDDEN),
        "adds": [randn(tokens, HIDDEN), torch.zeros(tokens, HIDDEN).bfloat16().cuda()],
        "score_weight": randn(HIDDEN, scale=0.01).float(),
        "out_norm": randn(HIDDEN),
    }


def _bits(t):
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("quant", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("tokens", [4101, 8192, 8197])
@pytest.mark.parametrize("num_blocks", [1, 5])
def test_rank_rows_match_the_whole_step(tokens, quant, num_blocks):
    x = _inputs(tokens)
    quant_dtype = dtypes.fp8 if quant else None
    args = (x["score_weight"], 1e-6)
    full = _apply_attn_res_impl(
        x["prefix"],
        x["bank"],
        *args,
        add_hidden=x["adds"][0],
        out_norm_weight=x["out_norm"],
        add_hidden2=x["adds"][1],
        quant_dtype=quant_dtype,
        num_blocks=num_blocks,
    )
    y_full, prefix_full = full[0], full[-1]
    scale_full = full[1] if quant else None
    chunk = -(-tokens // WORLD)
    prefix_buffer = torch.full_like(x["prefix"], float("nan"))
    for rank in range(WORLD):
        rows = slice(rank * chunk, min((rank + 1) * chunk, tokens))
        mixed, prefix = apply_attn_res_rows(
            x["prefix"][rows],
            x["bank"][rows],
            *args,
            x["adds"][0][rows],
            x["out_norm"],
            1e-6,
            x["adds"][1][rows],
            quant_dtype,
            num_blocks,
            config_tokens=tokens,
            prefix_buffer=prefix_buffer[rows],
        )
        assert prefix.data_ptr() == prefix_buffer[rows].data_ptr()
        y = mixed[0] if quant else mixed
        assert torch.equal(_bits(y), _bits(y_full[rows])), f"rank {rank} mix"
        if quant:
            assert torch.equal(mixed[1], scale_full[rows]), f"rank {rank} scale"
    assert torch.equal(_bits(prefix_buffer), _bits(prefix_full))

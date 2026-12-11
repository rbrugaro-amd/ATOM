# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_K3_DSPARK_SWA_GLUON``: off by default; on a gfx950 GPU the Gluon read of
the window ring (FP8 query) returns what the Triton default (bf16 query) returns
to FP8-query accuracy, at the released K3.1 draft's shapes (12 q / 2 KV heads a
rank, head_dim 64, 2048-key window, fp8 ring)."""

import pytest
import torch

from atom.utils import envs


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_DSPARK_SWA_GLUON", raising=False)
    assert not envs.ATOM_K3_DSPARK_SWA_GLUON


def _gfx950():
    return (
        torch.cuda.is_available()
        and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
    )


@pytest.mark.skipif(not _gfx950(), reason="needs gfx950")
@pytest.mark.parametrize("bs", [1, 16, 24])
def test_gluon_read_matches_triton(bs):
    from atom.model_ops.attentions.dspark_block_attn import (
        DSparkGQAWindowBlockAttention,
    )

    torch.manual_seed(0)
    dev, hq, hkv, d, page, window, rows_per = "cuda", 12, 2, 64, 64, 2048, 4
    cols = window // page + 1
    attn = DSparkGQAWindowBlockAttention(
        dev,
        max_bs=bs,
        num_kv_heads=hkv,
        block_rows=rows_per,
        head_size=d,
        page_tokens=page,
        kv_dtype=torch.float8_e4m3fn,
        softmax_scale=d**-0.5,
        window=window,
    )
    rows = bs * rows_per
    pages = rows * cols + 8
    k = (torch.randn(pages, page, hkv, d, device=dev)).to(torch.float8_e4m3fn)
    v = (torch.randn(pages, page, hkv, d, device=dev)).to(torch.float8_e4m3fn)
    tables = torch.randperm(pages, device=dev)[: rows * cols].view(rows, cols)
    attn._row_tables[:rows] = tables.to(torch.int32)
    lens = torch.randint(1, cols * page + 1, (rows,), device=dev, dtype=torch.int32)
    attn._row_lens[:rows] = lens
    q = torch.randn(rows, hq, d, device=dev, dtype=torch.bfloat16)
    one = torch.ones(1, device=dev)
    attn._backend = None
    ref = attn(q, k, v, one, one)
    attn._backend = "gluon"
    out = attn(q, k, v, one, one)
    torch.cuda.synchronize()
    # the Gluon read takes an FP8 query (the ring's dtype): close, not equal
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(1), ref.float().flatten(1), dim=1
    )
    assert cos.min().item() > 0.995, cos.min().item()
    torch.testing.assert_close(out.float(), ref.float(), atol=6e-2, rtol=6e-2)

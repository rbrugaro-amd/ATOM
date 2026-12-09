# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_MLA_CHUNK_META_ONE_UPLOAD: `_build_mla_chunk_meta` from one pinned upload
gives the per-chunk path's tensors and host numbers exactly."""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("aiter")

from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder


def _builder(chunk_size, block_size, device):
    b = SimpleNamespace(
        attn_prefill_chunk_size=chunk_size,
        model_runner=SimpleNamespace(block_size=block_size),
        device=device,
        k_chunk_workspace="k",
        v_chunk_workspace="v",
    )
    b._chunk_meta_one_upload = MethodType(
        AiterMLAMetadataBuilder._chunk_meta_one_upload, b
    )
    return b


def _batch(cached, block_size, seed):
    g = np.random.default_rng(seed)
    tables = [g.integers(0, 1 << 20, size=-(-c // block_size) + 1).tolist() for c in cached]
    return SimpleNamespace(
        scheduled_bs=len(cached),
        cached_lens=np.asarray(cached, dtype=np.int64),
        block_tables=tables,
    )


def _build(monkeypatch, flag, builder, batch):
    monkeypatch.setenv("ATOM_MLA_CHUNK_META_ONE_UPLOAD", "1" if flag else "0")
    return AiterMLAMetadataBuilder._build_mla_chunk_meta(builder, batch)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "cached,chunk,block",
    [
        ([500_000], 16384, 1),  # one long request, K3.1 PP prefill
        ([300_000], 20000, 128),
        ([7, 40_000, 0, 123_457], 16384, 16),  # empty seq + ragged chunk edges
        ([16384, 16384], 16384, 64),  # chunk boundary on a seq boundary
    ],
)
def test_one_upload_matches_the_per_chunk_path(monkeypatch, device, cached, chunk, block):
    b = _builder(chunk, block, device)
    batch = _batch(cached, block, sum(cached))
    want = _build(monkeypatch, False, b, batch)
    got = _build(monkeypatch, True, b, batch)
    assert got.num_chunks == want.num_chunks
    assert got.total_tokens == want.total_tokens
    assert got.max_seqlen_k == want.max_seqlen_k
    for name in ("kv_indptr", "kv_indices", "cu_seqlens_k"):
        for g, w in zip(getattr(got, name), getattr(want, name), strict=True):
            assert g.dtype == w.dtype and g.device.type == w.device.type
            assert torch.equal(g.cpu(), w.cpu()), name
    # cu_seqlens_k is kv_indptr, as on the per-chunk path
    assert all(a is c for a, c in zip(got.kv_indptr, got.cu_seqlens_k))
    # on the device the slot views start 64-byte aligned (from_numpy's CPU
    # storage carries numpy's alignment, so only the device copy is checked)
    if device == "cuda":
        assert got.kv_indices[0].data_ptr() % 64 == 0

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The Mooncake Store state tier on the Kimi-K3.1 endpoints prefill (PP8 x TP1,
DSpark window ring, DSA indexer, Mooncake P/D producer beside the Store).

CPU only, over the fake Store of `test_mooncake_store_offload`.
"""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F401, F811

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import test_mooncake_store_state_tier as base
from test_mooncake_store_offload import aiter_arch, cluster, save_mode
from test_mooncake_store_state_tier import (
    UNIT,
    _k3_config,
    _multi_kvc,
    _store_kvc,
    k3_worker,
)

from atom.config import KVCacheTensor
from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3
from atom.kv_transfer.offload.mooncake_store.config import (
    check_engine_compatibility,
    parse_mooncake_store_config,
)
from atom.kv_transfer.offload.mooncake_store.layouts import (
    KIMI_K3_CODEC_ID,
    build_mooncake_codec,
    mooncake_codec_id,
)
from atom.model_engine import state_offload

BLOCKS = 4
BLOCK_TOKENS = 16


def _kv_caches(*, draft_pool: bool):
    """One K3.1 stage's `kv_caches`: an MLA row with its FP8 DSA index plane,
    a KDA slot and the DSpark window ring (both per-request state), and,
    optionally, a drafter's own paged pool."""
    mla = torch.arange(BLOCKS * BLOCK_TOKENS * 576, dtype=torch.int64).to(
        torch.uint8
    ).view(BLOCKS * BLOCK_TOKENS, 1, 576)
    index = torch.full((BLOCKS, BLOCK_TOKENS, 132), 7, dtype=torch.uint8)
    caches = {
        "layers.3": KVCacheTensor(
            layer_num=3, k_cache=mla, v_cache=None, index_cache=index
        ),
        "layers.0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.zeros(5, 3, 8),  # slot-indexed: 5 slots
            v_cache=torch.zeros(5, 4, 4),
            per_request_state=True,
        ),
        "draft.ring.0": KVCacheTensor(
            layer_num=93,
            k_cache=torch.zeros(5 * 2, 64, 1, 8, dtype=torch.bfloat16),
            v_cache=torch.zeros(5 * 2, 64, 1, 8, dtype=torch.bfloat16),
            per_request_state=True,
        ),
    }
    if draft_pool:
        own = KVCacheTensor(
            layer_num=94,
            k_cache=torch.ones(BLOCKS, 2, 16, 8, dtype=torch.bfloat16),
            v_cache=torch.ones(BLOCKS, 2, 16, 8, dtype=torch.bfloat16),
        )
        own.own_pool_role = "draft"
        caches["draft.pool.0"] = own
    return caches


MLA_BLOCK_BYTES = BLOCK_TOKENS * 576
INDEX_BLOCK_BYTES = BLOCK_TOKENS * 132
DRAFT_BLOCK_BYTES = 2 * (2 * 16 * 8 * 2)


# --- the KV chunks: MLA + DSA index, never the KDA slots or the ring -----------


def test_the_k3_chunk_holds_the_mla_row_and_its_dsa_index_plane(monkeypatch):
    monkeypatch.setenv("OFFLOAD_SKIP_DRAFT_PAGES", "1")
    codec = build_mooncake_codec(
        _k3_config(),
        _kv_caches(draft_pool=False),
        None,
        BLOCKS,
        permit_per_request_state=True,
    )
    assert codec.bytes_per_block == MLA_BLOCK_BYTES + INDEX_BLOCK_BYTES
    assert codec.skipped_segments == 0


def test_skip_draft_pages_leaves_a_drafters_own_pool_out_of_the_store(monkeypatch):
    monkeypatch.setenv("OFFLOAD_SKIP_DRAFT_PAGES", "1")
    codec = build_mooncake_codec(
        _k3_config(), _kv_caches(draft_pool=True), None, BLOCKS,
        permit_per_request_state=True,
    )
    assert codec.bytes_per_block == MLA_BLOCK_BYTES + INDEX_BLOCK_BYTES
    assert codec.skipped_segments == 2
    assert codec.skipped_bytes_per_block == DRAFT_BLOCK_BYTES


def test_without_skip_draft_pages_the_store_moves_a_drafters_own_pool(monkeypatch):
    monkeypatch.setenv("OFFLOAD_SKIP_DRAFT_PAGES", "0")
    codec = build_mooncake_codec(
        _k3_config(), _kv_caches(draft_pool=True), None, BLOCKS,
        permit_per_request_state=True,
    )
    assert codec.bytes_per_block == (
        MLA_BLOCK_BYTES + INDEX_BLOCK_BYTES + DRAFT_BLOCK_BYTES
    )


def test_the_two_draft_page_layouts_never_share_a_namespace(monkeypatch):
    monkeypatch.setenv("OFFLOAD_SKIP_DRAFT_PAGES", "1")
    skipped = mooncake_codec_id(_k3_config())
    monkeypatch.setenv("OFFLOAD_SKIP_DRAFT_PAGES", "0")
    kept = mooncake_codec_id(_k3_config())
    assert kept == KIMI_K3_CODEC_ID
    assert skipped != kept and skipped.startswith(KIMI_K3_CODEC_ID)


def test_a_k3_chunk_without_the_state_tier_permit_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="per-request recurrent state"):
        build_mooncake_codec(
            _k3_config(), _kv_caches(draft_pool=False), None, BLOCKS,
            permit_per_request_state=False,
        )


# --- the deployment: PP8 x TP1 prefill, P/D producer + Store --------------------


def test_a_pp8_prefill_with_the_pd_producer_hosts_the_store_state_tier():
    config = _k3_config(pp=8, tp=1, kv_transfer_config=_multi_kvc())
    capability = state_offload.state_tier_capability(config)
    assert capability.hosts_state_tier, capability.reason
    assert capability.can_store_state and capability.can_load_state
    assert state_offload.state_tier_spans_pipeline("kimi_k3")


def test_the_store_refuses_dcp():
    cfg = parse_mooncake_store_config(base._extra())
    with pytest.raises(ValueError, match="decode context parallelism"):
        check_engine_compatibility(
            cfg, _k3_config(decode_context_parallel_size=8)
        )


def test_each_pp8_stage_keys_its_own_images(cluster):
    """`pp_aware_rank_and_world`: worker id = stage * TP + TP rank, so the 8
    stages at TP1 write 8 distinct keys for one checkpoint, and the probe
    asks all 8."""
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config(pp=8, tp=1))
    try:
        base._bind_state(scheduler)
        probe = scheduler._lookup_client.backend.image_probe
        assert len(set(probe._prefixes)) == 8
        assert probe._prefixes == [
            store_k3.state_key_prefixes(scheduler._namespace, r, 8, base.LAYOUT_ID)[0]
            for r in range(8)
        ]
    finally:
        scheduler.close()


# --- the DSpark window ring rides the checkpoint image -------------------------


class RingBackend(base.Backend):
    """The last PP stage's slot: two KDA planes, then the ring's K/V (bf16) and
    its tag plane (int32), as `KimiMLAGDNBuilder.state_entry_views` orders
    them. The image is three PAGE units."""

    def __init__(self) -> None:
        super().__init__()
        self.model_runner.state_runtime.checkpoint_spec.image_bytes = 3 * UNIT
        self.ring_kv = torch.zeros((4, UNIT // 4), dtype=torch.bfloat16)
        self.ring_tag = torch.full((4, UNIT // 8), -1, dtype=torch.int32)

    def state_entry_views(self, slot):
        return super().state_entry_views(slot) + [
            self.ring_kv[slot],
            self.ring_tag[slot],
        ]


def test_the_window_ring_round_trips_with_the_kda_state(k3_worker, monkeypatch):
    monkeypatch.setattr(base, "Backend", RingBackend)
    worker, backend, store = k3_worker()
    codec = worker._state_tier.codec
    assert codec.entry_bytes == 3 * UNIT
    assert codec.put(0x5EED, [1, 6, 3])
    assert len(store.objects[codec.key(0x5EED)]) == 3 * UNIT

    assert codec.get(0x5EED, 2)
    assert torch.equal(backend.slots[2, 0], backend.units[1])
    assert torch.equal(backend.slots[2, 1], backend.units[6])
    ring = torch.cat(
        [
            backend.ring_kv[2].view(torch.uint8),
            backend.ring_tag[2].view(torch.uint8),
        ]
    )
    assert torch.equal(ring, backend.units[3])
    # Other slots' rings are untouched.
    assert bool((backend.ring_tag[1] == -1).all())


def test_a_stage_whose_image_and_slot_disagree_keeps_no_tier(k3_worker, monkeypatch):
    """A ring planned into the slot but not into the image (or the reverse)
    would truncate a store or over-read a load: the tier stays off."""

    class Mismatch(RingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.model_runner.state_runtime.checkpoint_spec.image_bytes = 2 * UNIT

    monkeypatch.setattr(base, "Backend", Mismatch)
    worker, _backend, _store = k3_worker()
    assert worker._state_tier is None

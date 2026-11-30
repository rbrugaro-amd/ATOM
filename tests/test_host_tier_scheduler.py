# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The scheduler over a pool with a host-memory tier: a request whose prefix
the pool evicted waits for the copy and then hits it, the copies leave in the
connector's metadata, and the requests behind the one waiting are admitted
meanwhile."""

from typing import Any

from conftest import MockConfig

import atom.utils.forward_context as fc
from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.types import ConnectorMetadata
from atom.kv_transfer.pool.host_tier.pool import HostTierBlockPool
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus

PROMPT = list(range(100, 120))  # five blocks of four


class _TierConnector(KVConnectorSchedulerBase):
    """A connector that provides the tiered pool and carries its copies, with
    nothing of its own to transfer."""

    is_producer = False

    def __init__(self) -> None:
        self.pool: HostTierBlockPool | None = None

    def make_block_pool(self, config: Any, num_blocks: int, **pool_args):
        self.pool = HostTierBlockPool(num_blocks, host_blocks=64, **pool_args)
        return self.pool

    @property
    def dispatches_idle_work(self) -> bool:
        return self.pool.has_pending_ops()

    def get_num_new_matched_tokens(self, seq: Any) -> tuple[int, bool]:
        return 0, False

    def build_connector_meta(self) -> ConnectorMetadata:
        meta = ConnectorMetadata()
        meta.host_tier_ops = self.pool.take_ops()
        return meta

    def update_state_after_alloc(self, seq: Any) -> None:
        pass

    def request_finished(self, seq: Any) -> None:
        pass

    def should_defer_free(self, seq: Any) -> bool:
        return False

    def send_finished(self, req_id: Any) -> None:
        pass

    def source_blocks_released(self, seq: Any) -> None:
        pass


def _scheduler(monkeypatch, **overrides):
    connector = _TierConnector()
    monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: connector)
    settings = {
        "num_kvcache_blocks": 16,
        "kv_cache_block_size": 4,
        "enable_prefix_caching": True,
        **overrides,
    }
    return Scheduler(MockConfig(**settings)), connector


def _workers_report(connector, meta=None, ok=True):
    """What the rank workers and the TP aggregator do with a snapshot."""
    meta = meta or connector.build_connector_meta()
    for ops in meta.host_tier_ops:
        connector.pool.complete_ops(ops.batch_id, ok)
    return meta


def _evicted_prefix(sched, connector, seq_factory):
    """PROMPT computed, released and copied out, then pushed out of the pool."""
    bm = sched.block_manager
    first = seq_factory(PROMPT)
    bm.allocate(first, 0)
    bm.hash_blocks(first, len(PROMPT))
    bm.deallocate(first)
    _workers_report(connector)
    other = seq_factory(list(range(1000, 1064)))
    bm.allocate(other, bm.can_allocate(other))
    bm.deallocate(other)
    assert connector.pool.num_indexed == 0 and connector.pool.tier_blocks == 5


def test_the_block_manager_takes_the_tiered_pool(monkeypatch):
    sched, connector = _scheduler(monkeypatch)
    assert sched.block_manager.kv is connector.pool


def test_an_evicted_prefix_is_waited_for_then_hit(monkeypatch, seq_factory):
    sched, connector = _scheduler(monkeypatch)
    pool = connector.pool
    _evicted_prefix(sched, connector, seq_factory)

    seq = seq_factory(PROMPT + [1, 2])
    sched.add(seq)
    assert not sched._can_admit_head_prefill()
    assert pool.fetch_pending(seq.id) and connector.dispatches_idle_work

    # Phase 2 parks it while the copy is in flight, and the pass that has
    # nothing to run still carries the copy to the workers.
    batch, scheduled = sched.schedule()
    assert not scheduled
    assert seq.status == SequenceStatus.WAITING and seq in sched.waiting
    meta = batch.connector_meta_output
    assert meta.has_work() and len(meta.host_tier_ops[0].loads) == 5
    _workers_report(connector, meta)
    # Reported, but indexed only by the next pass's poll.
    assert pool.fetch_pending(seq.id)

    sched.schedule()
    assert seq.status == SequenceStatus.RUNNING
    assert seq.num_cached_tokens == 20
    assert list(seq.block_table[:5]) == [b for b, _ in meta.host_tier_ops[0].loads]


def test_a_failed_copy_lets_the_request_run_without_its_prefix(
    monkeypatch, seq_factory
):
    sched, connector = _scheduler(monkeypatch)
    _evicted_prefix(sched, connector, seq_factory)
    seq = seq_factory(PROMPT + [1, 2])
    sched.add(seq)
    batch, _ = sched.schedule()
    _workers_report(connector, batch.connector_meta_output, ok=False)

    sched.schedule()
    assert seq.status == SequenceStatus.RUNNING and seq.num_cached_tokens == 0


def test_requests_behind_a_waiting_one_are_admitted_past_the_bypass_limit(
    monkeypatch, seq_factory
):
    sched, connector = _scheduler(
        monkeypatch,
        num_kvcache_blocks=96,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        max_model_len=256,
    )
    bm = sched.block_manager
    first = seq_factory(PROMPT)
    bm.allocate(first, 0)
    bm.hash_blocks(first, len(PROMPT))
    bm.deallocate(first)
    _workers_report(connector)
    other = seq_factory(list(range(1000, 1000 + 4 * 96)))
    bm.allocate(other, bm.can_allocate(other))
    bm.deallocate(other)

    waiter = seq_factory(PROMPT + [1, 2])
    sched.add(waiter)
    behind = [seq_factory([2000 + 10 * i, 2001 + 10 * i]) for i in range(24)]
    for seq in behind:
        sched.add(seq)
    assert sched._prefix_bypass_limit() < len(behind)

    sched.schedule()
    assert waiter.status == SequenceStatus.WAITING and sched.waiting[0] is waiter
    # More than the bypass limit of them, in one pass.
    assert all(seq.status == SequenceStatus.RUNNING for seq in behind)

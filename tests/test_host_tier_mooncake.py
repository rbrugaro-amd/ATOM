# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Mooncake consumer carrying host-tier copies to its rank workers and
their reports back to the pool."""

import array
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

_ps = sys.modules.get("aiter.dist.parallel_state")
_stubbed: list[str] = []
if _ps is None:
    _aiter_pkg = types.ModuleType("aiter")
    _aiter_pkg.__path__ = []
    _dist = types.ModuleType("aiter.dist")
    _dist.__path__ = []
    _ps_stub = types.ModuleType("aiter.dist.parallel_state")
    for _fn in ("get_dp_group", "get_tp_group"):
        setattr(_ps_stub, _fn, MagicMock())
    for _name, _mod in (
        ("aiter", _aiter_pkg),
        ("aiter.dist", _dist),
        ("aiter.dist.parallel_state", _ps_stub),
    ):
        if _name not in sys.modules:
            sys.modules[_name] = _mod
            _stubbed.append(_name)

from atom.kv_transfer.disaggregation.types import (  # noqa: E402
    ConnectorCompletion,
    ConnectorMetadata,
    KVConnectorOutput,
    connector_metadata_has_work,
)
from atom.kv_transfer.pool.host_tier.pool import (  # noqa: E402
    HOST_TIER_CHANNEL,
    HostTierBlockPool,
    HostTierOps,
)

if "aiter" in _stubbed:
    del sys.modules["aiter"]


def _mc():
    return pytest.importorskip(
        "atom.kv_transfer.disaggregation.mooncake.mooncake_connector"
    )


def _consumer_scheduler(mc, monkeypatch, host_blocks):
    monkeypatch.setenv("ATOM_KV_HOST_TIER_BLOCKS", str(host_blocks))
    sched = object.__new__(mc.MooncakeConnectorScheduler)
    sched.is_producer = False
    sched._chunked_waiting = {}
    sched._chunked_receiving = {}
    sched._pending_chunked_admissions = {}
    sched._reqs_need_recv = {}
    sched._reqs_need_save = {}
    sched._producer_admission_undo = {}
    sched.request_id_to_transfer_id = {}
    return sched


def _release_one(pool: HostTierBlockPool, h: int = 7) -> int:
    block_id = pool.pop()
    pool.allocate(block_id)
    pool.publish(block_id, h, array.array("i", [h]))
    pool.free(block_id)
    return block_id


def test_host_tier_ops_count_as_work_for_the_workers():
    meta = ConnectorMetadata()
    assert not connector_metadata_has_work(meta)
    meta.host_tier_ops = [HostTierOps("0:1", saves=((0, 0),))]
    assert connector_metadata_has_work(meta)


def test_the_tier_is_off_by_default_and_on_a_producer(monkeypatch):
    mc = _mc()
    config = SimpleNamespace(enable_prefix_caching=True)
    sched = _consumer_scheduler(mc, monkeypatch, host_blocks=0)
    assert sched.make_block_pool(config, 8) is None
    sched = _consumer_scheduler(mc, monkeypatch, host_blocks=16)
    sched.is_producer = True
    assert sched.make_block_pool(config, 8) is None
    assert not sched.dispatches_idle_work


def test_a_consumer_pool_sends_its_copies_and_hears_back(monkeypatch):
    mc = _mc()
    sched = _consumer_scheduler(mc, monkeypatch, host_blocks=16)
    evicted = []
    pool = sched.make_block_pool(
        SimpleNamespace(enable_prefix_caching=True),
        8,
        on_evict=evicted.append,
        cache_policy="lru",
        protected_ratio=0.5,
        on_remap=None,
        reserve_null_block=False,
    )
    assert isinstance(pool, HostTierBlockPool) and pool.host_blocks == 16

    block_id = _release_one(pool)
    assert sched.dispatches_idle_work
    meta = sched.build_connector_meta()
    (ops,) = meta.host_tier_ops
    assert ops.saves[0][0] == block_id and meta.has_work()
    # Taken once: the next snapshot does not repeat it.
    assert not sched.build_connector_meta().host_tier_ops

    out = KVConnectorOutput(
        connector_completions={
            ConnectorCompletion(HOST_TIER_CHANNEL, ops.batch_id, True)
        }
    )
    out = sched.process_pd_completions(out)
    assert not out.connector_completions
    assert pool.tier_blocks == 1 and not pool.is_used(block_id)
    assert not sched.dispatches_idle_work

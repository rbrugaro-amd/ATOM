# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Background-thread LMCache lookups (ATOM_OFFLOAD_ASYNC_LOOKUP).

The fake client models the two properties the wrapper must respect: a lookup
takes time (latency injection through a gate), and every answered lookup pins
chunks on the workers under its ID until that ID reaches a metadata's unpin
list. A second lookup under an ID whose pin was not released would orphan the
first pin (LMCache keeps one pin record per ID), which the fake reports.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.async_lookup import ThreadedLookupClient
from atom.kv_transfer.offload.dense.connector import DenseOffloadScheduler
from atom.model_engine.sequence import SequenceStatus


class _FakeLookupClient:
    """LMCacheLookupClient's surface, with latency and worker-side pins."""

    def __init__(self, hit=16, *, gated=False, error=None):
        self.hit = hit
        self.error = error
        self.calls: list[str] = []
        self.configs: list[dict | None] = []
        self.threads: list[str] = []
        self.pins: set[str] = set()
        self.double_pins: list[str] = []
        self.cleared: list[str] = []
        self.gate = threading.Event()
        if not gated:
            self.gate.set()
        self.started = threading.Event()
        self.closed = False

    def lookup(self, token_ids, lookup_id, request_configs=None):
        self.started.set()
        assert self.gate.wait(5.0), "test gate never opened"
        self.calls.append(lookup_id)
        self.configs.append(request_configs)
        self.threads.append(threading.current_thread().name)
        if lookup_id in self.pins:
            self.double_pins.append(lookup_id)
        self.pins.add(lookup_id)
        if self.error is not None:
            raise self.error
        return self.hit

    def clear_lookup_status(self, lookup_id):
        self.cleared.append(lookup_id)

    def unpin(self, ids):
        for sid in ids:
            self.pins.discard(sid)

    def close(self):
        self.closed = True


def _config():
    return SimpleNamespace(
        kv_transfer_config={"kv_role": "offload"},
        kv_cache_block_size=4,
        decode_context_parallel_size=2,
        tensor_parallel_size=1,
        # Resolved by `Config` on 83d073f0b and read by `ChunkedOffloadScheduler.__init__`
        # (`_min_load_tokens`); 0 = no request is below the floor, as the series' tree assumed.
        offload_min_load_tokens=0,
    )


def _scheduler(monkeypatch, fake, *, flag=True):
    """A dense offload scheduler built the way the engine builds it."""
    from lmcache.v1.lookup_client import factory

    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _config=None: SimpleNamespace(chunk_size=8),
    )
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_metadata",
        lambda *_a: SimpleNamespace(engine_id="test"),
    )
    monkeypatch.setattr(
        factory.LookupClientFactory,
        "create_lookup_client",
        staticmethod(lambda *_a, **_k: fake),
    )
    if flag:
        monkeypatch.setenv("ATOM_OFFLOAD_ASYNC_LOOKUP", "1")
    else:
        monkeypatch.delenv("ATOM_OFFLOAD_ASYNC_LOOKUP", raising=False)
    sched = DenseOffloadScheduler(_config())
    sched._min_load_tokens = 0
    return sched


def _seq(req_id, n=24, *, cached=0, cache_seed=-1):
    return SimpleNamespace(
        id=req_id,
        cache_seed=cache_seed,
        num_cached_tokens=cached,
        num_prompt_tokens=n,
        num_tokens=n,
        token_ids=list(range(n)),
        block_table=[],
        status=SequenceStatus.WAITING,
        # Read by ChunkedOffloadScheduler._is_offload_prefill_resume on 83d073f0b.
        offload_loaded=False,
        offload_load_failed=False,
    )


def _inner(client):
    """The client the scheduler was handed: 83d073f0b's `as_lookup_client` wraps
    anything that is not a `LookupClient` in a `LookupClientAdapter` (every call
    forwards), so the identity/isinstance checks look through it."""
    return getattr(client, "client", client)


def _wait_done(client, sid, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not client._jobs[sid].future.done():
        assert time.monotonic() < deadline
        time.sleep(0.001)


def _dispatch(sched, fake):
    meta = sched.build_connector_meta()
    fake.unpin(meta.lookup_requests_in_step)
    return meta


@pytest.fixture
def closing():
    clients = []
    yield clients.append
    for client in clients:
        client.close()


def test_flag_off_keeps_the_synchronous_client(monkeypatch):
    fake = _FakeLookupClient()
    sched = _scheduler(monkeypatch, fake, flag=False)
    assert _inner(sched._lookup_client) is fake
    seq = _seq(1)

    sched.prefetch_lookups([seq])  # the plain client has no `submit`
    assert fake.calls == []
    assert sched.get_num_new_matched_tokens(seq) == (16, True)
    assert fake.calls == ["1"]
    assert fake.threads == [threading.current_thread().name]
    assert not sched._has_released_lookups()


def test_prefetched_answer_is_consumed_without_a_second_round_trip(
    monkeypatch, closing
):
    fake = _FakeLookupClient()
    sched = _scheduler(monkeypatch, fake)
    client = _inner(sched._lookup_client)
    closing(client)
    assert isinstance(client, ThreadedLookupClient)
    seq = _seq(2)

    sched.prefetch_lookups([seq])
    _wait_done(client, "2")
    sched.prefetch_lookups([seq])  # already in flight: not sent again
    assert sched.get_num_new_matched_tokens(seq) == (16, True)
    # Asked again on the next step (allocation failed): the memo answers.
    assert sched.get_num_new_matched_tokens(seq) == (16, True)

    assert fake.calls == ["2"]
    assert fake.threads == ["atom-lmcache-lookup"]
    assert "2" not in client.pending_ids()
    # The consumed lookup's pin is the scheduler's, exactly as a sync one's.
    assert sched._lookup_results["2"] == (seq, 16)
    assert "2" in sched._lookup_in_step
    counters = client.pop_counters()
    assert counters["prefetch_ready"] == 1
    assert counters.get("sync_lookup", 0) == 0


def test_unready_prefetch_is_waited_for_not_sent_again(monkeypatch, closing):
    fake = _FakeLookupClient(gated=True)
    sched = _scheduler(monkeypatch, fake)
    client = _inner(sched._lookup_client)
    closing(client)
    seq = _seq(3)

    sched.prefetch_lookups([seq])
    assert fake.started.wait(5.0)
    # No pending state: admission waits for the in-flight answer.
    assert not sched.lookup_pending(seq)
    threading.Timer(0.05, fake.gate.set).start()
    t0 = time.perf_counter()
    assert sched.get_num_new_matched_tokens(seq) == (16, True)
    assert time.perf_counter() - t0 >= 0.04
    assert fake.calls == ["3"]
    assert client.pop_counters()["prefetch_waited"] == 1


def test_no_prefetch_falls_back_to_a_lookup_ahead_of_queued_prefetches(
    monkeypatch, closing
):
    fake = _FakeLookupClient(gated=True)
    sched = _scheduler(monkeypatch, fake)
    client = _inner(sched._lookup_client)
    closing(client)
    queued = [_seq(10), _seq(11), _seq(12)]
    sched.prefetch_lookups(queued)
    assert fake.started.wait(5.0)  # "10" is running, "11"/"12" queued
    admitted = _seq(13)
    threading.Timer(0.02, fake.gate.set).start()

    assert sched.get_num_new_matched_tokens(admitted) == (16, True)
    assert fake.calls[:2] == ["10", "13"]
    assert client.pop_counters()["sync_lookup"] == 1
    for sid in ("11", "12"):
        _wait_done(client, sid)
    assert fake.calls == ["10", "13", "11", "12"]


def test_request_aborted_while_its_lookup_runs_releases_the_pin_after_it_answers(
    monkeypatch, closing
):
    fake = _FakeLookupClient(gated=True)
    sched = _scheduler(monkeypatch, fake)
    client = _inner(sched._lookup_client)
    closing(client)
    seq = _seq(4)
    sched.prefetch_lookups([seq])
    assert fake.started.wait(5.0)

    sched.request_finished(seq)
    # Not answered yet: the servers may not have pinned, so no unpin is sent,
    # but the engine keeps stepping until it can be.
    assert sched.has_pending_work()
    assert _dispatch(sched, fake).lookup_requests_in_step == []

    fake.gate.set()
    _wait_done(client, "4")
    assert fake.pins == {"4"}
    assert _dispatch(sched, fake).lookup_requests_in_step == ["4"]
    assert fake.pins == set()
    assert not sched.has_pending_work()
    assert _dispatch(sched, fake).lookup_requests_in_step == []
    assert "4" not in client.pending_ids()


def test_request_aborted_while_its_lookup_is_queued_is_released_too(
    monkeypatch, closing
):
    fake = _FakeLookupClient(gated=True)
    sched = _scheduler(monkeypatch, fake)
    client = _inner(sched._lookup_client)
    closing(client)
    running, queued = _seq(5), _seq(6)
    sched.prefetch_lookups([running, queued])
    assert fake.started.wait(5.0)

    sched.request_finished(queued)
    fake.gate.set()
    for sid in ("5", "6"):
        _wait_done(client, sid)
    # "6" still ran (the client cannot tell an abort from a detach) and its
    # pin goes back; "5" is still waiting for admission and keeps its own.
    assert fake.calls == ["5", "6"]
    assert _dispatch(sched, fake).lookup_requests_in_step == ["6"]
    assert fake.pins == {"5"}
    assert "6" not in client.pending_ids()
    assert "5" in client.pending_ids()


def test_aborted_waiting_request_releases_a_prefetched_pin(
    monkeypatch, closing, scheduler, seq_factory
):
    """Through the engine scheduler: prefetch at arrival, then abort."""

    fake = _FakeLookupClient()
    connector = _scheduler(monkeypatch, fake)
    closing(connector._lookup_client)
    scheduler.kv_connector = connector
    seq = seq_factory(list(range(24)))
    scheduler.add(seq)
    monkeypatch.setattr(scheduler.block_manager, "can_allocate", lambda *_a, **_k: -1)
    sid = str(seq.id)

    scheduler.schedule()
    # The prefetch was consumed by admission (blocked by allocation).
    assert fake.calls == [sid]
    assert fake.threads == ["atom-lmcache-lookup"]
    assert sid in connector._load_specs

    seq.status = SequenceStatus.ABORTED
    batch, _ = scheduler.schedule()
    meta = batch.connector_meta_output
    assert meta.lookup_requests_in_step == [sid]
    fake.unpin(meta.lookup_requests_in_step)
    assert fake.pins == set()
    assert fake.double_pins == []


def test_hbm_frontier_moved_after_the_prefetch_is_read_at_admission(
    monkeypatch, closing
):
    fake = _FakeLookupClient(hit=16)
    sched = _scheduler(monkeypatch, fake)
    closing(sched._lookup_client)
    seq = _seq(7)
    sched.prefetch_lookups([seq])
    _wait_done(sched._lookup_client, "7")
    # The HBM prefix cache now covers what the tier answered.
    seq.num_cached_tokens = 16
    assert sched.get_num_new_matched_tokens(seq) == (0, False)
    assert "7" not in sched._load_specs
    assert _dispatch(sched, fake).lookup_requests_in_step == ["7"]
    assert fake.pins == set()


def test_tier_growth_after_the_prefetch_only_shortens_the_load(monkeypatch, closing):
    fake = _FakeLookupClient(hit=8)
    sched = _scheduler(monkeypatch, fake)
    closing(sched._lookup_client)
    seq = _seq(8)
    sched.prefetch_lookups([seq])
    _wait_done(sched._lookup_client, "8")
    fake.hit = 16  # stored after the prefetch answered (and pinned) 8 tokens
    assert sched.get_num_new_matched_tokens(seq) == (8, True)
    assert sched._load_specs["8"].lmcache_cached_tokens == 8
    assert fake.calls == ["8"]


def test_changed_prompt_never_takes_a_second_pin(closing):
    fake = _FakeLookupClient()
    client = ThreadedLookupClient(fake)
    closing(client)
    client.submit(list(range(24)), "9")
    _wait_done(client, "9")

    assert client.lookup(list(range(32)), "9") is None
    assert client.pop_unpin_ids() == ["9"]
    fake.unpin(["9"])
    assert client.lookup(list(range(32)), "9") == 16
    assert fake.calls == ["9", "9"]
    assert fake.double_pins == []


def test_salted_prefetch_reaches_the_inner_client_with_its_salt(monkeypatch, closing):
    from atom.kv_transfer.offload._offload_common import CACHE_SALT_TAG

    fake = _FakeLookupClient(hit=8)
    sched = _scheduler(monkeypatch, fake)
    closing(sched._lookup_client)
    salted, plain = _seq(20, cache_seed=7), _seq(21)
    sched.prefetch_lookups([salted, plain])
    _wait_done(sched._lookup_client, "20")
    _wait_done(sched._lookup_client, "21")

    assert sched.get_num_new_matched_tokens(salted) == (8, True)
    assert sched.get_num_new_matched_tokens(plain) == (8, True)
    # One round trip each; the salt rode along, the text prompt sent none.
    assert fake.calls == ["20", "21"]
    assert fake.configs == [{CACHE_SALT_TAG: "7"}, None]


def test_synchronous_fallback_forwards_the_salt(closing):
    fake = _FakeLookupClient()
    client = ThreadedLookupClient(fake)
    closing(client)
    salt = {"lmcache.tag.cache_salt": "3"}

    assert client.lookup(list(range(24)), "22", request_configs=salt) == 16
    assert fake.configs == [salt]


def test_changed_salt_is_a_changed_prompt(closing):
    fake = _FakeLookupClient()
    client = ThreadedLookupClient(fake)
    closing(client)
    old, new = {"lmcache.tag.cache_salt": "1"}, {"lmcache.tag.cache_salt": "2"}
    client.submit(list(range(24)), "23", request_configs=old)
    _wait_done(client, "23")

    # Active job: same ids, other salt -> "unknown", the old pin goes back.
    assert client.lookup(list(range(24)), "23", request_configs=new) is None
    assert client.pop_unpin_ids() == ["23"]
    fake.unpin(["23"])
    assert client.lookup(list(range(24)), "23", request_configs=new) == 16
    assert fake.configs == [old, new]

    # Released-adopt branch: a discarded, answered job is adopted only by
    # the same salt.
    client.submit(list(range(24)), "24", request_configs=old)
    _wait_done(client, "24")
    client.discard("24")
    assert client.lookup(list(range(24)), "24", request_configs=new) is None
    assert client.lookup(list(range(24)), "24", request_configs=old) == 16
    assert client.pop_unpin_ids() == []
    assert fake.calls == ["23", "23", "24"]
    assert fake.double_pins == []


def test_failed_background_lookup_is_unpinned_and_retried_later(monkeypatch, closing):
    fake = _FakeLookupClient(error=RuntimeError("rank 3 timed out"))
    sched = _scheduler(monkeypatch, fake)
    closing(sched._lookup_client)
    seq = _seq(14)
    sched.prefetch_lookups([seq])
    _wait_done(sched._lookup_client, "14")

    assert sched.get_num_new_matched_tokens(seq) == (0, False)
    # As on the synchronous path: a half-run lookup is unpinned.
    assert _dispatch(sched, fake).lookup_requests_in_step == ["14"]
    assert fake.pins == set()


def test_detached_lookup_reports_its_hit_as_a_save_floor(monkeypatch, closing):
    fake = _FakeLookupClient(hit=8, gated=True)
    sched = _scheduler(monkeypatch, fake)
    client = _inner(sched._lookup_client)
    closing(client)
    sched._min_load_tokens = 16
    seq = _seq(15, cached=16)
    sched.update_state_after_alloc(seq)

    assert sched.can_detach_lookup(seq, 16)
    assert sched.detach_lookup(seq, 16)
    assert sched._hit_save_floors["15"] == 16
    fake.gate.set()
    _wait_done(client, "15")
    meta = _dispatch(sched, fake)
    assert meta.lookup_requests_in_step == ["15"]
    # The tier held less than HBM: the floor drops to what it holds.
    assert sched._hit_save_floors["15"] == 8
    assert fake.pins == set()


def test_close_stops_the_thread_and_closes_the_inner_client():
    fake = _FakeLookupClient()
    client = ThreadedLookupClient(fake)
    client.close()
    assert fake.closed
    assert not client._thread.is_alive()
    assert not client.submit([1, 2, 3], "x")

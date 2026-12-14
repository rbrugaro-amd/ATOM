# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Early T0 handoff on a deferred P/D producer (`ATOM_PD_EARLY_T0_HANDOFF`).

A handoff request whose last prompt chunk ran in forward k is held for its T0
(`Scheduler._inflight_token_block`). With the flag, TP rank 0 sends forward
k's final-chunk ids once they are on the host (`EarlyT0Notifier`), the engine
takes them while it waits for forward k+1 (`AsyncIOProcManager.call_func`)
and finishes the held handoff requests among them (`EarlyT0Handoff`,
`Scheduler.postprocess(early_t0=True)`). Covers: which requests an early id
may finish, that the early pass touches nothing else, that the normal path's
later copy of the same ids changes nothing (output identical to the flag-off
drive), ids that arrive before their hold or after the normal finish, the
reply wait, the notifier thread, the runner hook and its eligibility, and the
flag. CPU only.
"""

import logging
import queue
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import MockConfig

from atom.model_engine.early_handoff import (
    EarlyT0Handoff,
    EarlyT0Notifier,
    EarlyT0Output,
    final_chunk_rows,
    rows_to_tokens,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.sampling_params import SamplingParams

HANDOFF = {"do_remote_decode": True}


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setenv("ATOM_PD_PRODUCER_DEFER_OUTPUT", "1")
    monkeypatch.setenv("ATOM_PD_EARLY_T0_HANDOFF", "1")


def _sched(**overrides):
    sched = Scheduler(
        MockConfig(
            **{
                "num_kvcache_blocks": 64,
                "kv_cache_block_size": 4,
                "max_num_batched_tokens": 64,
                "max_model_len": 64,
                **overrides,
            }
        )
    )
    assert sched.is_deferred_out
    return sched


def _out(ids_tokens, deferred=True):
    req_ids = [rid for rid, _ in ids_tokens]
    n = len(req_ids)
    return ScheduledBatchOutput(
        req_ids=req_ids,
        token_ids=[tuple(tok) for _, tok in ids_tokens],
        num_rejected=np.zeros(n, np.int32),
        num_bonus=np.zeros(n, np.int32),
        draft_token_ids=None,
        is_deferred_out=deferred,
    )


def _admit(sched, seq_factory, max_tokens=1, prompt=6, params=HANDOFF, logprobs=0):
    seq = seq_factory(
        list(range(10, 10 + prompt)),
        sampling_params=SamplingParams(max_tokens=max_tokens, logprobs=logprobs),
    )
    if params is not None:
        seq.kv_transfer_params = dict(params)
    sched.add(seq)
    return seq


def _prefill(sched, seq_factory, **kwargs):
    """One request through its (only) prefill step and that step's
    postprocess: held for its T0 when that is its whole budget."""
    seq = _admit(sched, seq_factory, **kwargs)
    batch, seqs = sched.schedule()
    assert seq.id in seqs
    assert sched.postprocess(list(seqs.values()), _out([]), batch=batch) == []
    return seq


def _early(ids_tokens, t_ready=None):
    return EarlyT0Output(
        req_ids=[rid for rid, _ in ids_tokens],
        token_ids=[tuple(tok) for _, tok in ids_tokens],
        t_ready=time.time() if t_ready is None else t_ready,
    )


# ── Scheduler: which held requests an early T0 may finish ─────────────────


def test_a_held_handoff_request_is_eligible(seq_factory):
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    assert seq.id in sched._inflight_token_block
    assert sched.early_t0_ids({seq.id: None}) == [seq.id]
    assert sched.awaits_early_t0(seq.id)


@pytest.mark.parametrize(
    "case",
    ["no_handoff", "logprobs", "budget_left", "not_candidate", "aborted"],
)
def test_what_an_early_t0_may_not_finish(seq_factory, case):
    sched = _sched()
    kwargs = {}
    if case == "no_handoff":
        kwargs["params"] = None
    elif case == "logprobs":
        kwargs["logprobs"] = 1
    elif case == "budget_left":
        kwargs["max_tokens"] = 3
    seq = _prefill(sched, seq_factory, **kwargs)
    candidates = {seq.id: None} if case != "not_candidate" else {seq.id + 1: None}
    if case == "aborted":
        seq.status = SequenceStatus.ABORTED
    assert sched.early_t0_ids(candidates) == []


def test_only_the_first_token_is_ever_taken_early(seq_factory):
    """A request held for a later token (its budget reached by a decode) is
    not eligible: an early copy carries only T0, and applying it as a later
    token would be wrong."""
    sched = _sched()
    seq = _prefill(sched, seq_factory, max_tokens=2)
    assert seq.id not in sched._inflight_token_block
    batch, seqs = sched.schedule()
    assert list(batch.req_ids) == [seq.id]
    sched.postprocess(list(seqs.values()), _out([(seq.id, (40,))]), batch=batch)
    assert seq.id in sched._inflight_token_block  # its 2nd token in flight
    assert sched.early_t0_ids({seq.id: None}) == []
    assert not sched.awaits_early_t0(seq.id)


def test_an_early_pass_finishes_the_request_and_the_late_copy_is_a_no_op(
    seq_factory,
):
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    q = queue.Queue()
    finished = sched.postprocess(
        (), _out([(seq.id, (42,))]), stream_output_queue=q, batch=None, early_t0=True
    )
    assert finished == [seq]
    assert list(seq.output_tokens) == [42] and seq.leave_reason == "max_tokens"
    assert seq not in sched.running and not sched.owes_output()
    (stream,) = q.get_nowait()
    assert stream[0] == seq.id and stream[1].finished
    assert stream[1].output_tokens == [42]
    # The next forward's reply carries the same ids: nothing changes.
    other = _admit(sched, seq_factory, max_tokens=4, params=None)
    batch, seqs = sched.schedule()
    assert (
        sched.postprocess(list(seqs.values()), _out([(seq.id, (42,))]), batch=batch)
        == []
    )
    assert list(seq.output_tokens) == [42]
    assert other in sched.running


def test_an_early_pass_touches_only_its_ids_and_does_not_settle(seq_factory):
    """Mid-forward: an aborted request beside it is left to the normal
    postprocess, and the pool is neither settled nor flushed (the forward in
    flight may carry copies it moved)."""
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    other = _prefill(sched, seq_factory, max_tokens=4, params=None)
    other.status = SequenceStatus.ABORTED
    kv = sched.block_manager.kv
    with (
        mock.patch.object(kv, "settle") as settle,
        mock.patch.object(kv, "flush") as flush,
    ):
        finished = sched.postprocess(
            (), _out([(seq.id, (42,))]), batch=None, early_t0=True
        )
        assert finished == [seq]
        settle.assert_not_called()
        flush.assert_not_called()
        assert other in sched.running
        assert sched.postprocess((), _out([]), batch=None) == [other]
        settle.assert_called_once()
        flush.assert_called_once()


# ── The whole loop: output identical, handoffs earlier ─────────────────────


class _Runner:
    """The runner's deferred output on the host (each forward hands back the
    previous sampling forward's ids) plus what rank 0 would send early: the
    final-chunk rows of the last forward."""

    def __init__(self):
        self.prev = None
        self.prev_final = []
        self.next_index = {}

    @staticmethod
    def token(req_id, k):
        return 1_000_000 + 100 * req_id + k

    def forward(self, batch):
        if not batch.produces_output():
            if batch.flush_prev:
                return self.flush()
            return _out([], deferred=False)
        out = _out(self.prev or [])
        sampled, final_rows = [], []
        final = batch.is_final_chunk
        n_prefill = batch.total_seqs_num_prefill
        for i, rid in enumerate(batch.req_ids):
            if i < n_prefill and final is not None and not final[i]:
                sampled.append((rid, (-1,)))
                continue
            k = self.next_index.get(rid, 0)
            self.next_index[rid] = k + 1
            sampled.append((rid, (self.token(rid, k),)))
            if i < n_prefill:
                final_rows.append(sampled[-1])
        self.prev, self.prev_final = sampled, final_rows
        return out

    def flush(self):
        prev, self.prev = self.prev, None
        self.prev_final = []
        return _out(prev or [])


_REQUESTS = [  # (prompt, max_tokens, handoff)
    (6, 1, True),
    (5, 2, False),
    (20, 1, True),
    (7, 3, False),
    (3, 1, True),
    (30, 1, True),
    (9, 1, False),
]


def _drive(sched, seq_factory, early):
    """The engine loop. With `early`, the last forward's final-chunk ids
    arrive while the next forward runs (before its postprocess), as rank 0's
    message would. Returns {id: (tokens, reason, step finished)}."""
    runner = _Runner()
    handoff = EarlyT0Handoff() if early else None
    seqs = []
    for prompt, max_tokens, is_handoff in _REQUESTS:
        seqs.append(
            _admit(
                sched,
                seq_factory,
                max_tokens=max_tokens,
                prompt=prompt,
                params=HANDOFF if is_handoff else None,
            )
        )
    done = {}

    def land(finished, step):
        for seq in finished:
            assert seq.id not in done, "finished twice"
            done[seq.id] = (list(seq.output_tokens), seq.leave_reason, step)

    for step in range(500):
        result = sched.schedule()
        if result is None or result[0] is None or not result[0].req_ids:
            if not sched.owes_output():
                if not sched.running and not sched.waiting:
                    break
                continue
            land(sched.postprocess((), runner.flush(), batch=None), step)
            continue
        batch, ran = result
        owed_final = list(runner.prev_final)
        fwd_out = runner.forward(batch)
        if handoff is not None and owed_final:
            handoff.add(_early(owed_final))
            out = handoff.take(sched)
            if out is not None:
                # Before this forward's reply: half a step earlier.
                finished = sched.postprocess((), out, batch=None, early_t0=True)
                handoff.note_finished(out, finished)
                land(finished, step - 0.5)
        land(sched.postprocess(list(ran.values()), fwd_out, batch=batch), step)
        if handoff is not None:
            handoff.end_step(sched)
    assert len(done) == len(seqs)
    # Each request's tokens as (output index k) after checking they are its own.
    rows = []
    for seq in seqs:
        toks, reason, step = done[seq.id]
        assert all(t - _Runner.token(seq.id, 0) < 100 for t in toks), toks
        rows.append(([t - _Runner.token(seq.id, 0) for t in toks], reason, step))
    return rows, handoff


def test_the_early_drive_matches_the_plain_one_with_handoffs_earlier(seq_factory):
    plain, _ = _drive(_sched(max_num_batched_tokens=16), seq_factory, early=False)
    early, handoff = _drive(_sched(max_num_batched_tokens=16), seq_factory, early=True)
    assert [r[:2] for r in plain] == [r[:2] for r in early]
    for (_, max_tokens, is_handoff), p, e in zip(_REQUESTS, plain, early):
        assert p[0] == list(range(max_tokens))
        if is_handoff:
            # Within the forward after its last chunk, not with its reply.
            assert e[2] < p[2]
        else:
            assert e[2] == p[2]
    assert handoff.total_early == sum(1 for *_, h in _REQUESTS if h)
    assert not handoff.pending


# ── Engine: ids before their hold, after the normal finish, the counters ──


_MODS = {}


@pytest.fixture(scope="module")
def _stand_ins():
    """The real runner and engine modules, AITER stood in for (one context)."""
    with atom_without_aiter() as load:
        _MODS["runner"] = load("atom.model_engine.model_runner")
        _MODS["engine"] = load("atom.model_engine.engine_core")
        yield _MODS


@pytest.fixture
def engine_mod(_stand_ins):
    return _stand_ins["engine"]


def _core(engine_mod, sched):
    core = object.__new__(engine_mod.EngineCore)
    core.scheduler = sched
    core.label = "Engine Core"
    core.stream_output_queue = queue.Queue()
    core.output_queue = queue.Queue()
    core._release_request_resources = mock.Mock()
    core._early_t0 = EarlyT0Handoff()
    return core


def _queued(core):
    out = []
    while not core.output_queue.empty():
        out.append(core.output_queue.get_nowait())
    return out


def test_an_id_that_arrives_mid_forward_finishes_its_request_at_once(
    engine_mod, seq_factory
):
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    core = _core(engine_mod, sched)
    core._on_early_t0(_early([(seq.id, (42,))], t_ready=time.time() - 0.01))
    assert _queued(core)[-1] == [seq]
    assert list(seq.output_tokens) == [42]
    core._release_request_resources.assert_called_once_with([seq])
    assert core._early_t0.total_early == 1
    assert core._early_t0.stats.lat_ms and core._early_t0.stats.lat_ms[0] >= 9.0


def test_an_id_that_arrives_before_its_hold_waits_for_the_step_postprocess(
    engine_mod, seq_factory
):
    """Forward k's ids can land before forward k's own reply (a short GPU
    step under a long launch). The request is not held yet; the step's
    postprocess holds it and then finishes it, before the next schedule."""
    sched = _sched()
    seq = _admit(sched, seq_factory)
    batch, seqs = sched.schedule()
    core = _core(engine_mod, sched)
    core._on_early_t0(_early([(seq.id, (42,))]))
    assert _queued(core) == [] and seq.id in core._early_t0.pending
    core._postprocess(list(seqs.values()), _out([]), batch)
    assert _queued(core)[-1] == [seq]
    assert list(seq.output_tokens) == [42] and not core._early_t0.pending
    assert not sched.owes_output()


def test_an_id_that_arrives_after_the_normal_finish_is_dropped(engine_mod, seq_factory):
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    core = _core(engine_mod, sched)
    core._postprocess((), _out([(seq.id, (42,))]), None)
    assert _queued(core)[-1] == [seq]
    core._on_early_t0(_early([(seq.id, (42,))]))
    assert _queued(core) == []
    core._postprocess((), _out([]), None)
    assert not core._early_t0.pending and core._early_t0.stats.dropped == 1
    assert list(seq.output_tokens) == [42]


def test_a_pending_id_is_dropped_after_a_few_steps(seq_factory):
    sched = _sched()
    seq = _prefill(sched, seq_factory, max_tokens=4, params=None)
    handoff = EarlyT0Handoff()
    handoff.add(_early([(seq.id, (42,))]))
    for _ in range(4):
        handoff.end_step(sched)
        assert seq.id in handoff.pending  # running, no token landed yet
    handoff.end_step(sched)
    assert not handoff.pending and handoff.stats.dropped == 1


def test_the_counters_log_once_a_window(caplog):
    handoff = EarlyT0Handoff()
    assert handoff.maybe_log(now=0.0) is None
    handoff.stats.early, handoff.total_early = 2, 2
    handoff.stats.lat_ms = [3.0, 5.0]
    handoff.stats.messages = 2
    with caplog.at_level(logging.INFO, logger="atom"):
        line = handoff.maybe_log(now=handoff._log_at)
    assert line.startswith("[PD-EARLY-T0] last 60s: early=2 (total 2)")
    assert "mean=4.0" in line and "max=5.0" in line
    assert handoff.stats.early == 0
    assert handoff.maybe_log(now=handoff._log_at - 1.0) is None


def test_the_engine_arms_only_on_a_deferred_producer(engine_mod, caplog):
    core = object.__new__(engine_mod.EngineCore)
    core.label = "Engine Core"
    core.runner_mgr = SimpleNamespace(on_early_output=None)
    core.scheduler = SimpleNamespace(_producer_watch=None)
    with caplog.at_level(logging.WARNING, logger="atom"):
        core._init_early_t0()
    assert core._early_t0 is None and core.runner_mgr.on_early_output is None
    assert any("stays off" in r.getMessage() for r in caplog.records)
    core.scheduler = SimpleNamespace(_producer_watch=object())
    core.runner_mgr = SimpleNamespace(on_early_output=None, while_forward=print)
    core._init_early_t0()  # mid-forward load passes: kept apart
    assert core._early_t0 is None and core.runner_mgr.on_early_output is None
    core.runner_mgr = SimpleNamespace(on_early_output=None, while_forward=None)
    core._init_early_t0()
    assert core._early_t0 is not None
    assert core.runner_mgr.on_early_output == core._on_early_t0


def test_the_flag_defaults_off(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_PD_EARLY_T0_HANDOFF")
    assert envs.ATOM_PD_EARLY_T0_HANDOFF is False
    monkeypatch.setenv("ATOM_PD_EARLY_T0_HANDOFF", "1")
    assert envs.ATOM_PD_EARLY_T0_HANDOFF is True


# ── The reply wait (AsyncIOProcManager.call_func) ──────────────────────────


def _mgr(engine_mod, items):
    mgr = object.__new__(engine_mod.AsyncIOProcManager)
    mgr.label = "AsyncIOProcManager(ModelRunner)"
    mgr._block_table_encoder = SimpleNamespace(encode_rpc=lambda name, args: args)
    mgr.rpc_broadcast_mq = SimpleNamespace(enqueue=mock.Mock())
    mgr.outputs_queue = queue.Queue()
    for item in items:
        mgr.outputs_queue.put_nowait(item)
    return mgr


def test_the_reply_wait_hands_early_ids_over_and_returns_the_reply(engine_mod):
    msg = _early([(1, (5,))])
    mgr = _mgr(engine_mod, [msg, "reply"])
    seen = []
    mgr.on_early_output = seen.append
    assert mgr.reply_arrived()
    assert mgr.call_func("forward", "batch", wait_out=True) == "reply"
    assert seen == [msg]
    # Without a handler they are dropped; a queued early id is no reply.
    mgr = _mgr(engine_mod, [msg])
    assert not mgr.reply_arrived()
    mgr.outputs_queue.put_nowait("reply")
    assert mgr.call_func("flush_deferred_output", wait_out=True) == "reply"


def test_a_failing_handler_raises_after_its_reply_is_taken(engine_mod):
    mgr = _mgr(engine_mod, [_early([(1, (5,))]), _early([(2, (6,))]), "reply"])
    calls = []

    def boom(msg):
        calls.append(msg)
        raise RuntimeError("postprocess failed")

    mgr.on_early_output = boom
    with pytest.raises(RuntimeError, match="postprocess failed"):
        mgr.call_func("forward", "batch", wait_out=True)
    assert len(calls) == 1 and mgr.outputs_queue.empty()


# ── Runner side: the notifier and the hook in prepare_sampled_ids ─────────


class _Event:
    def __init__(self):
        self.waited = 0

    def synchronize(self):
        self.waited += 1


def test_final_chunk_rows_are_prefill_rows_only():
    batch = SimpleNamespace(
        is_final_chunk=[True, False, True, False],
        total_seqs_num_prefill=3,
    )
    assert final_chunk_rows(batch) == [0, 2]
    assert final_chunk_rows(SimpleNamespace(is_final_chunk=None)) == []
    assert (
        final_chunk_rows(
            SimpleNamespace(is_final_chunk=[True], total_seqs_num_prefill=0)
        )
        == []
    )


def test_rows_to_tokens_reads_flat_and_padded_rows():
    assert rows_to_tokens([5, 6, 7], [0, 2]) == [(5,), (7,)]
    assert rows_to_tokens([[5, -1], [6, 8]], [0, 1]) == [(5,), (6, 8)]


def test_the_notifier_sends_the_rows_once_the_copy_landed():
    sent = []
    notifier = EarlyT0Notifier("ipc://unused", sender_factory=None)
    event = _Event()
    item = ([10, 12], [0, 2], torch.tensor([5, 6, 7], dtype=torch.int32), event)
    notifier.handle(item, SimpleNamespace(send=sent.append))
    assert event.waited == 1 and notifier.sent == 1
    (msg,) = sent
    assert msg.req_ids == [10, 12] and msg.token_ids == [(5,), (7,)]
    assert msg.t_ready > 0


def test_a_notifier_failure_is_counted_not_raised(caplog):
    notifier = EarlyT0Notifier("ipc://unused")

    def fail(msg):
        raise OSError("socket gone")

    with caplog.at_level(logging.ERROR, logger="atom"):
        notifier.handle(
            ([1], [0], torch.tensor([5]), _Event()), SimpleNamespace(send=fail)
        )
    assert notifier.failed == 1 and notifier.sent == 0


def test_the_notifier_thread_sends_on_its_own_socket():
    sent, done = [], threading.Event()
    threads = []

    class _Sender:
        def __init__(self, addr):
            threads.append(threading.current_thread())

        def send(self, msg):
            sent.append(msg)
            done.set()

    notifier = EarlyT0Notifier("ipc://x", sender_factory=_Sender)
    notifier.submit([], [], None, None)  # nothing final: no thread
    assert notifier._thread is None
    notifier.submit([3], [0], torch.tensor([9]), _Event())
    assert done.wait(5.0)
    notifier.close()
    notifier._thread.join(5.0)
    assert sent[0].req_ids == [3] and sent[0].token_ids == [(9,)]
    assert threads == [notifier._thread]


@pytest.fixture
def runner_mod(_stand_ins):
    return _stand_ins["runner"]


class _FakeGpuTensor:
    def __init__(self, values):
        self.values = values

    def to(self, device, non_blocking=False):
        return self.values.clone()


@pytest.fixture
def processor(runner_mod, monkeypatch):
    original_empty = torch.empty

    def empty(*args, pin_memory=False, **kwargs):
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Event", mock.Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: mock.MagicMock())
    proc = object.__new__(runner_mod.tokenIDProcessor)
    proc.async_copy_stream = mock.Mock()
    proc._output_request_capacity = 4
    proc.num_spec_tokens = 0
    proc.is_deferred_out = True
    proc.clean()
    return proc


def _batch(req_ids, final=None, n_prefill=None):
    n = len(req_ids)
    return SimpleNamespace(
        req_ids=list(req_ids),
        total_seqs_num=n,
        total_seqs_num_prefill=n if n_prefill is None else n_prefill,
        is_final_chunk=final,
        return_logprobs=[False] * n,
    )


def test_prepare_sampled_ids_submits_final_rows_and_keeps_its_queue(processor):
    notifier = SimpleNamespace(submit=mock.Mock())
    processor.early_t0 = notifier
    a = _batch([10, 11, 12], final=[True, False, True])
    ids = _FakeGpuTensor(torch.tensor([5, 6, 7], dtype=torch.int32))
    assert processor.prepare_sampled_ids(a, ids, mock.Mock()) == ({}, None)
    notifier.submit.assert_called_once()
    req_ids, rows, cpu, done = notifier.submit.call_args.args
    assert req_ids == [10, 12] and rows == [0, 2]
    cpu_entry, done_entry, _ = processor.token_ids_cpu[-1]
    assert cpu is cpu_entry and done is done_entry
    # A step without final rows sends nothing; the deferred ids are unchanged.
    b = _batch([13], final=[False])
    got, _ = processor.prepare_sampled_ids(
        b, _FakeGpuTensor(torch.tensor([8], dtype=torch.int32)), mock.Mock()
    )
    assert got == {10: (5,), 11: (6,), 12: (7,)}
    assert notifier.submit.call_count == 1


def test_prepare_sampled_ids_without_the_notifier_is_unchanged(processor):
    assert processor.early_t0 is None
    a = _batch([10], final=[True])
    processor.prepare_sampled_ids(
        a, _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    got, _ = processor.prepare_sampled_ids(
        _batch([11], final=[True]),
        _FakeGpuTensor(torch.tensor([6], dtype=torch.int32)),
        mock.Mock(),
    )
    assert got == {10: (5,)}


def _runner(runner_mod, *, producer=True, deferred=True, pp=False, drafter=None):
    runner = object.__new__(runner_mod.ModelRunner)
    runner.tokenID_processor = SimpleNamespace(
        is_pd_producer=producer,
        is_deferred_out=deferred,
        is_pipeline_parallel=pp,
        early_t0=None,
    )
    runner._settle_outputs = None
    if drafter is not None:
        runner.drafter = drafter
    return runner


@pytest.mark.parametrize(
    "kwargs, armed",
    [
        ({}, True),
        ({"drafter": SimpleNamespace(context_kv_only=True)}, True),
        ({"drafter": SimpleNamespace(context_kv_only=False)}, False),
        ({"producer": False}, False),
        ({"deferred": False}, False),
        ({"pp": True}, False),
    ],
)
def test_the_runner_arms_only_where_it_can(runner_mod, kwargs, armed):
    runner = _runner(runner_mod, **kwargs)
    assert runner.bind_early_t0("ipc://x") is armed
    assert (runner.tokenID_processor.early_t0 is not None) is armed


def test_a_step_override_model_keeps_the_normal_path(runner_mod):
    runner = _runner(runner_mod)
    runner._settle_outputs = lambda deferred: None
    assert runner.bind_early_t0("ipc://x") is False

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Early source registration on a P/D producer (`ATOM_PD_EARLY_T0_REGISTER`).

With `ATOM_PD_EARLY_T0_HANDOFF` a handoff request finishes while the next
forward runs. With this flag its source (blocks, state slot) also reaches the
workers at once: the scheduler's connector hands the queued registration over
(`take_early_saves`, removed from the next metadata), the engine sends it to
every worker's side channel (`AsyncIOProcManager.send_early_saves`), and each
worker's side thread registers it (`ModelRunner.register_early_saves` ->
`cache_saved_prefills`) once the final chunk's forward has ended on the GPU.
CPU only.
"""

import logging
import pickle
import queue
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import zmq
from aiter_stub import atom_without_aiter, stubbed_aiter

from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnector,
    MultiConnectorScheduler,
)
from atom.model_engine.early_handoff import EarlySaves, EarlyT0Handoff

with stubbed_aiter():
    mooncake_mod = pytest.importorskip(
        "atom.kv_transfer.disaggregation.mooncake.mooncake_connector",
        reason="P/D backend deps (triton, mooncake) are absent on a CPU-only runner",
    )


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setenv("ATOM_PD_PRODUCER_DEFER_OUTPUT", "1")
    monkeypatch.setenv("ATOM_PD_EARLY_T0_HANDOFF", "1")
    monkeypatch.setenv("ATOM_PD_EARLY_T0_REGISTER", "1")
    monkeypatch.delenv("ATOM_PD_SEND_PROCESS", raising=False)


# ── Scheduler side: Mooncake hands its queued registration over ────────────


def _mooncake(is_producer=True, pp_size=1):
    cls = mooncake_mod.MooncakeConnectorScheduler
    sched = cls.__new__(cls)
    sched.is_producer = is_producer
    sched._awaiting_send = set()
    sched._pending_chunked_admissions = {}
    sched._chunked_waiting = {}
    sched._chunked_ready = set()
    sched._producer_admission_undo = {}
    for name in ("_reqs_need_save", "_reqs_need_recv", "request_id_to_transfer_id"):
        setattr(sched, name, {})
    sched.transfer_id_to_request_id = {}
    for name, value in {
        "engine_id": "e0",
        "host_ip": "10.0.0.1",
        "handshake_port": 6300,
        "base_handshake_port": 6301,
        "tp_size": 1,
        "dp_rank": 0,
        "block_size": 16,
        "dcp_size": 1,
        "hash_block_size": 16,
        "pp_size": pp_size,
        "_speculative": False,
    }.items():
        setattr(sched, name, value)
    return sched


def _seq(seq_id=7, state_slot=3, **params):
    return SimpleNamespace(
        id=seq_id,
        num_prompt_tokens=40,
        block_table=[1, 2, 3],
        kv_transfer_params={"do_remote_decode": True, **params},
        output_tokens=[42],
        spec_token_ids=None,
        prefix_cache_hit_tokens=0,
        state_slot=state_slot,
        leave_reason="max_tokens",
        prefill_completed=True,
    )


def test_a_finished_source_is_taken_once_and_left_out_of_the_next_meta():
    sched = _mooncake()
    seq = _seq()
    sched.request_finished(seq)
    assert seq.id in sched._reqs_need_save
    blocks = list(sched._reqs_need_save[seq.id][1])
    taken = sched.take_early_saves([seq.id, 99])
    assert taken == {
        seq.id: {"block_ids": blocks, "swa_block_ids": [3], "slot_index": 3}
    }
    # The claim stays: D still has to pull before the blocks free.
    assert str(seq.id) in sched._awaiting_send
    assert sched.take_early_saves([seq.id]) == {}
    assert seq.id not in sched.build_connector_meta().reqs_to_save


@pytest.mark.parametrize(
    "case", ["consumer", "pp", "chunked", "send_process", "not_finished"]
)
def test_what_stays_for_the_next_meta(monkeypatch, case):
    sched = _mooncake(is_producer=case != "consumer", pp_size=2 if case == "pp" else 1)
    seq = _seq()
    if case == "chunked":
        sched._reqs_need_save[seq.id] = (seq, [1, 2], 3)
        seq.kv_transfer_params["chunked_transfer"] = True
    elif case != "not_finished":
        sched._reqs_need_save[seq.id] = (seq, [1, 2], 3)
    if case == "send_process":
        monkeypatch.setenv("ATOM_PD_SEND_PROCESS", "1")
    assert sched.take_early_saves([seq.id]) == {}
    if case != "not_finished":
        assert seq.id in sched._reqs_need_save


def test_the_composite_connectors_fan_out():
    subs = [
        SimpleNamespace(
            take_early_saves=lambda ids: {i: {"slot_index": 1} for i in ids}
        ),
        SimpleNamespace(),  # an offload sub: neither method
    ]
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = subs
    assert multi.take_early_saves([5]) == {5: {"slot_index": 1}}
    cached = []
    worker = MultiConnector.__new__(MultiConnector)
    worker._connectors = [SimpleNamespace(cache_saved_prefills=cached.append), object()]
    worker.cache_saved_prefills({5: {}})
    assert cached == [{5: {}}]


# ── Engine and runner (stand-ins for AITER) ────────────────────────────────

_MODS = {}


@pytest.fixture(scope="module")
def _stand_ins():
    with atom_without_aiter() as load:
        _MODS["runner"] = load("atom.model_engine.model_runner")
        _MODS["engine"] = load("atom.model_engine.engine_core")
        _MODS["async_proc"] = load("atom.model_engine.async_proc")
        yield _MODS


def _finished(seq_id):
    return SimpleNamespace(id=seq_id)


def _core(engine_mod, take=None, register=True):
    core = object.__new__(engine_mod.EngineCore)
    core.label = "Engine Core"
    core._early_t0 = EarlyT0Handoff()
    core._early_register = register
    connector = SimpleNamespace()
    if take is not None:
        connector.take_early_saves = take
    core.scheduler = SimpleNamespace(kv_connector=connector)
    core.runner_mgr = SimpleNamespace(send_early_saves=mock.Mock())
    return core


def test_the_engine_sends_what_the_connector_hands_over(_stand_ins):
    entries = {7: {"block_ids": [1], "swa_block_ids": [], "slot_index": -1}}
    take = mock.Mock(return_value=entries)
    core = _core(_stand_ins["engine"], take=take)
    core._register_early_saves([_finished(7)])
    take.assert_called_once_with([7])
    core.runner_mgr.send_early_saves.assert_called_once_with(entries)
    assert core._early_t0.registered == 1


@pytest.mark.parametrize("take", [None, mock.Mock(return_value={})])
def test_nothing_to_hand_over_sends_nothing(_stand_ins, take):
    core = _core(_stand_ins["engine"], take=take)
    core._register_early_saves([_finished(7)])
    core.runner_mgr.send_early_saves.assert_not_called()


def test_the_early_finish_registers_only_with_the_flag(_stand_ins, monkeypatch):
    engine_mod = _stand_ins["engine"]
    for register in (True, False):
        core = _core(engine_mod, register=register)
        core._report_backlog = False
        core.stream_output_queue = queue.Queue()
        core.output_queue = queue.Queue()
        core._release_request_resources = mock.Mock()
        seq = _finished(7)
        core.scheduler.postprocess = mock.Mock(return_value=[seq])
        core._register_early_saves = mock.Mock()
        core._postprocess((), SimpleNamespace(), None, early_t0=True)
        assert core._register_early_saves.call_count == int(register)


def test_the_engine_arms_registration_only_with_every_side_channel(_stand_ins, caplog):
    engine_mod = _stand_ins["engine"]
    for reach, armed in ((False, False), (True, True)):
        core = object.__new__(engine_mod.EngineCore)
        core.label = "Engine Core"
        core.scheduler = SimpleNamespace(_producer_watch=object())
        core.runner_mgr = SimpleNamespace(
            on_early_output=None,
            while_forward=None,
            early_saves_reach_every_worker=lambda reach=reach: reach,
        )
        with caplog.at_level(logging.WARNING, logger="atom"):
            core._init_early_t0()
        assert core._early_t0 is not None
        assert core._early_register is armed
    assert any(
        "EARLY_T0_REGISTER is set but stays off" in r.getMessage()
        for r in caplog.records
    )


def test_the_manager_sends_to_every_worker(_stand_ins):
    mgr_cls = _stand_ins["async_proc"].AsyncIOProcManager
    mgr = object.__new__(mgr_cls)
    sent = [[], []]
    mgr.side_kv_sockets = tuple(SimpleNamespace(send=s.append) for s in sent)
    mgr.proc_num = 2
    assert mgr.early_saves_reach_every_worker()
    mgr.send_early_saves({7: {"slot_index": 1}})
    for payloads in sent:
        (payload,) = payloads
        msg = pickle.loads(payload)
        assert isinstance(msg, EarlySaves) and msg.entries == {7: {"slot_index": 1}}
    mgr.proc_num = 3
    assert not mgr.early_saves_reach_every_worker()
    mgr.side_kv_sockets = ()
    assert not mgr.early_saves_reach_every_worker()


def test_the_worker_side_thread_registers_and_still_runs_metadata(_stand_ins, tmp_path):
    proc_cls = _stand_ins["async_proc"].AsyncIOProc
    from atom.utils import make_zmq_socket

    addr = f"ipc://{tmp_path}/side"
    ctx = zmq.Context()
    push = make_zmq_socket(ctx, addr, zmq.PUSH, bind=True, linger=0)
    proc = object.__new__(proc_cls)
    proc.still_running = True
    proc._kv_meta_lock = threading.Lock()
    calls = []
    done = threading.Event()

    class _Runner:
        def register_early_saves(self, entries):
            calls.append(("saves", entries))

        def process_kvconnector_output(self, meta):
            calls.append(("meta", meta))
            done.set()

    proc.runners = [_Runner()]
    thread = threading.Thread(target=proc.recv_side_kv, args=(addr,), daemon=True)
    thread.start()
    try:
        push.send(pickle.dumps(EarlySaves({7: {"slot_index": 1}})))
        push.send(pickle.dumps({"meta": 1}))
        assert done.wait(10.0)
    finally:
        proc.still_running = False
        thread.join(5.0)
        push.close()
        ctx.term()
    assert calls == [("saves", {7: {"slot_index": 1}}), ("meta", {"meta": 1})]
    assert proc._side_kv_error is None


class _Event:
    def __init__(self, order):
        self.order = order

    def synchronize(self):
        self.order.append("event")


@pytest.mark.parametrize("has_event", [True, False])
def test_the_runner_registers_after_the_final_chunk_forward(
    _stand_ins, monkeypatch, has_event
):
    runner_mod = _stand_ins["runner"]
    order = []
    runner = object.__new__(runner_mod.ModelRunner)
    runner.device = "cpu"
    runner._final_chunk_ready = {7: _Event(order)} if has_event else {}
    monkeypatch.setattr(
        runner_mod.torch.cuda, "synchronize", lambda *a: order.append("device")
    )
    connector = SimpleNamespace(
        cache_saved_prefills=lambda entries: order.append(("cache", entries))
    )
    monkeypatch.setattr(runner_mod, "get_kvconnector", lambda: connector)
    entries = {7: {"block_ids": [1], "swa_block_ids": [], "slot_index": 2}}
    runner.register_early_saves(entries)
    first = "event" if has_event else "device"
    assert order == [first, ("cache", entries)]


def test_the_flag_defaults_off(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_PD_EARLY_T0_REGISTER")
    assert envs.ATOM_PD_EARLY_T0_REGISTER is False

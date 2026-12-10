# SPDX-License-Identifier: MIT
# Tests for atom/model_engine/step_profile.py (ATOM_STEP_PROFILE timers).

import logging
from types import SimpleNamespace

from atom.model_engine.step_profile import EngineStepProfile, RunnerStepProfile


class _FakeEvent:
    """A CUDA event double: `time` is the GPU timestamp (ms) it records,
    `done` whether the GPU reached it."""

    clock = 0.0

    def __init__(self):
        self.t = None
        self.done = False

    def record(self):
        self.t = _FakeEvent.clock

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return other.t - self.t


def _batch(reqs, toks, finals):
    return SimpleNamespace(
        total_seqs_num=reqs, total_tokens_num=toks, is_final_chunk=finals
    )


def test_flag_defaults_off(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_STEP_PROFILE", raising=False)
    assert envs.ATOM_STEP_PROFILE is False
    monkeypatch.setenv("ATOM_STEP_PROFILE", "1")
    assert envs.ATOM_STEP_PROFILE is True
    monkeypatch.setenv("ATOM_STEP_PROFILE", "")
    assert envs.ATOM_STEP_PROFILE is False


def test_engine_step_line_counts_finals_and_phases(caplog):
    prof = EngineStepProfile()
    caplog.set_level(logging.INFO, logger="atom")
    prof.begin()
    for phase in ("sched", "meta", "fwd", "poll", "post"):
        prof.mark(phase)
    prof.finished = 1
    line = prof.end(_batch(3, 8192, [False, True, True]))
    assert line.startswith("[STEP-PROF] ")
    assert " step=0 reqs=3 toks=8192 final=2 fin=1 " in line
    for phase in ("sched", "meta", "fwd", "poll", "post"):
        assert f" {phase}_ms=" in line
    assert "gap_ms=0.0" in line
    assert any("[STEP-PROF]" in r.getMessage() for r in caplog.records)
    # The next step reports the idle time since this one ended and resets.
    prof.begin()
    line = prof.end(_batch(1, 10, None))
    assert " step=1 reqs=1 toks=10 final=1 fin=0 " in line
    assert " fwd_ms=0.0 " in line


def test_runner_lines_wait_for_events_and_report_gpu_idle():
    prof = RunnerStepProfile(event_factory=_FakeEvent)
    _FakeEvent.clock = 0.0
    prof.begin(_batch(1, 8192, [False]))
    for stage in ("gate", "prep", "run", "draft"):
        prof.mark(stage)
    _FakeEvent.clock = 400.0
    prof.end()
    first = prof._pending[0]
    # Not logged until the GPU reached its end event.
    assert prof.flush() == []

    _FakeEvent.clock = 450.0  # 50 ms of GPU idle before the next forward
    prof.begin(_batch(2, 4096, [True, True]))
    prof.mark("post")
    _FakeEvent.clock = 700.0
    prof.end()
    assert len(prof._pending) == 2

    first[3].done = True
    lines = prof.flush()
    assert len(lines) == 1
    assert " fwd=0 reqs=1 toks=8192 final=0 " in lines[0]
    assert "gpu_ms=400.0 gpu_idle_before_ms=0.0" in lines[0]

    prof._pending[0][3].done = True
    lines = prof.flush()
    assert " fwd=1 reqs=2 toks=4096 final=2 " in lines[0]
    assert "gpu_ms=250.0 gpu_idle_before_ms=50.0" in lines[0]
    assert " post_ms=" in lines[0]
    assert not prof._pending

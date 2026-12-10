# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Per-step host and GPU timing for the engine loop and the runner forward.

``ATOM_STEP_PROFILE=1`` turns it on (default off; nothing is timed or logged
when off). It answers "where does a step's wall time go" without the torch
profiler, so it can stay on for a whole serving run:

- ``EngineStepProfile`` (engine core): one ``[STEP-PROF]`` line per step with the
  scheduler, connector-metadata, forward-RPC, KV-progress-poll and postprocess
  times, the idle time since the previous step ended, the batch size and how
  many of its requests ran their final chunk (``final``) or finished
  (``fin``).
- ``RunnerStepProfile`` (model runner, TP rank 0 only): one ``[FWD-PROF]`` line
  per forward with the host time of each forward stage, the forward's GPU time
  and the GPU idle time before it, both from events read back without a host
  wait (a forward's line is written once its events completed, at a later
  forward at the latest).

``t`` on every line is ``time.time()``, so engine and runner lines join.
"""

from __future__ import annotations

import logging
import time
from collections import deque

logger = logging.getLogger("atom")


def _ms(a: float, b: float) -> float:
    return (b - a) * 1000.0


class EngineStepProfile:
    """Host phases of one engine step; ``mark`` in order, then ``end``."""

    PHASES = ("sched", "meta", "fwd", "poll", "post")

    def __init__(self) -> None:
        self.step = 0
        self._prev_end: float | None = None
        self._t0 = 0.0
        self._marks: dict[str, float] = {}
        self.finished = 0

    def begin(self) -> None:
        self._t0 = time.monotonic()
        self._marks = {}
        self.finished = 0

    def mark(self, phase: str) -> None:
        self._marks[phase] = time.monotonic()

    def end(self, batch) -> str:
        now = time.monotonic()
        prev = self._t0
        parts = []
        for phase in self.PHASES:
            t = self._marks.get(phase)
            if t is None:
                parts.append(f"{phase}_ms=0.0")
                continue
            parts.append(f"{phase}_ms={_ms(prev, t):.1f}")
            prev = t
        gap = 0.0 if self._prev_end is None else _ms(self._prev_end, self._t0)
        finals = getattr(batch, "is_final_chunk", None)
        n_final = (
            sum(1 for f in finals if f)
            if finals is not None
            else getattr(batch, "total_seqs_num", 0)
        )
        line = (
            f"[STEP-PROF] t={time.time():.3f} step={self.step} "
            f"reqs={getattr(batch, 'total_seqs_num', 0)} "
            f"toks={getattr(batch, 'total_tokens_num', 0)} "
            f"final={n_final} fin={self.finished} "
            + " ".join(parts)
            + f" step_ms={_ms(self._t0, now):.1f} gap_ms={gap:.1f}"
        )
        self._prev_end = now
        self.step += 1
        logger.info(line)
        return line


class RunnerStepProfile:
    """Host stage times and event-based GPU times of each runner forward."""

    STAGES = ("gate", "prep", "run", "draft", "post")

    def __init__(self, event_factory=None) -> None:
        if event_factory is None:
            import torch

            def event_factory():
                return torch.cuda.Event(enable_timing=True)

        self._event = event_factory
        self.fwd = 0
        self._t0 = 0.0
        self._marks: dict[str, float] = {}
        self._start_ev = None
        self._info: dict = {}
        # (fwd, host line, start event, end event), oldest first.
        self._pending: deque = deque()
        self._prev_end_ev = None

    def begin(self, batch) -> None:
        self._t0 = time.monotonic()
        self._marks = {}
        self._start_ev = self._event()
        self._start_ev.record()
        finals = getattr(batch, "is_final_chunk", None)
        self._info = {
            "reqs": getattr(batch, "total_seqs_num", 0),
            "toks": getattr(batch, "total_tokens_num", 0),
            "final": (
                sum(1 for f in finals if f)
                if finals is not None
                else getattr(batch, "total_seqs_num", 0)
            ),
        }

    def mark(self, stage: str) -> None:
        self._marks[stage] = time.monotonic()

    def end(self) -> None:
        if self._start_ev is None:
            return
        end_ev = self._event()
        end_ev.record()
        now = time.monotonic()
        prev = self._t0
        parts = []
        for stage in self.STAGES:
            t = self._marks.get(stage)
            if t is None:
                continue
            parts.append(f"{stage}_ms={_ms(prev, t):.1f}")
            prev = t
        host = (
            f"t={time.time():.3f} fwd={self.fwd} reqs={self._info['reqs']} "
            f"toks={self._info['toks']} final={self._info['final']} "
            + " ".join(parts)
            + f" host_ms={_ms(self._t0, now):.1f}"
        )
        self._pending.append(
            (self.fwd, host, self._start_ev, end_ev, self._prev_end_ev)
        )
        self._prev_end_ev = end_ev
        self._start_ev = None
        self.fwd += 1
        self.flush()

    def flush(self) -> list[str]:
        """Log every forward whose end event completed; never waits."""
        lines = []
        while self._pending:
            _, host, start_ev, end_ev, prev_end_ev = self._pending[0]
            if not end_ev.query():
                break
            self._pending.popleft()
            gpu = start_ev.elapsed_time(end_ev)
            idle = (
                prev_end_ev.elapsed_time(start_ev) if prev_end_ev is not None else 0.0
            )
            line = f"[FWD-PROF] {host} gpu_ms={gpu:.1f} gpu_idle_before_ms={idle:.1f}"
            logger.info(line)
            lines.append(line)
        return lines

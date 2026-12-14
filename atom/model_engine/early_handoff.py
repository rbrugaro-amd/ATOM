# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Early T0 handoff on a deferred P/D producer (`ATOM_PD_EARLY_T0_HANDOFF`).

Under deferred output (`defers_output`) the sampled ids of forward k reach the
engine with the reply of forward k+1. A P/D producer's handoff request whose
last prompt chunk ran in forward k is held for its T0
(`Scheduler._inflight_token_block`) and finishes, so its answer leaves for the
router, only when that reply arrives. On a prefill whose host waits for the
GPU while preparing forward k+1 (the usual case), that is forward k+1's whole
launch after forward k ended on the GPU: 0.2-0.6 s on Kimi-K3.1 TP8 prefill
steps of 8-16K tokens.

With the flag, TP rank 0 sends forward k's final-chunk ids as soon as their
device-to-host copy has landed (`EarlyT0Notifier`, a thread that waits on the
copy's own event), on the same channel as the forward replies. The engine
takes the message while it waits for forward k+1 (`AsyncIOProcManager.
call_func`) and finishes the held handoff requests among them right away
(`EarlyT0Handoff`, `Scheduler.postprocess(early_t0=True)`), so their answers
are queued while forward k+1 still runs. Nothing else changes:

- the runner's deferred id queue is untouched on every rank; forward k+1's
  reply still carries forward k's ids, and the scheduler skips the requests
  that already finished;
- the request's KV and state handoff is unchanged: its source registration
  and state copy reach the workers with the next scheduling pass's connector
  metadata (`process_kvconnector_output`), behind the final chunk's forward
  (`ModelRunner._final_chunk_ready`), and the Mooncake send still waits for
  that registration (`_wait_for_prefill_data`);
- only a request that the landing ends is taken: held for its T0, a P/D
  handoff, no logprobs; every other id keeps the normal path. A message that
  arrives before its request is held (the step's own reply came later) waits
  until that reply's postprocess holds it; one that arrives after the normal
  path finished it is dropped.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger("atom")

# How often the engine logs its `[PD-EARLY-T0]` counters (when it took any).
EARLY_T0_LOG_INTERVAL_S = 60.0
# A pending id is dropped once this many engine steps passed without its
# request becoming eligible: its output has landed through the normal path.
_PENDING_MAX_STEPS = 4


@dataclass
class EarlyT0Output:
    """One forward's final-chunk sampled ids, sent by TP rank 0 once they are
    on the host, ahead of the forward reply that carries them."""

    req_ids: list[int]
    token_ids: list[tuple[int, ...]]
    # `time.time()` when the ids were on the host (the forward's sampling done).
    t_ready: float = 0.0


@dataclass
class EarlySaves:
    """Source registrations of early-finished handoff requests
    (`ATOM_PD_EARLY_T0_REGISTER`), sent to every worker's side channel:
    `{req_id: {"block_ids", "swa_block_ids", "slot_index"}}`."""

    entries: dict


def final_chunk_rows(batch) -> list[int]:
    """The rows of `batch` whose prompt prefill ends in it (prefill rows only:
    a mixed batch pads `is_final_chunk` for its decode rows)."""
    final = getattr(batch, "is_final_chunk", None)
    n_prefill = int(getattr(batch, "total_seqs_num_prefill", 0) or 0)
    if final is None or n_prefill <= 0:
        return []
    return [i for i in range(min(n_prefill, len(final))) if final[i]]


def rows_to_tokens(values, rows: list[int]) -> list[tuple[int, ...]]:
    """`values` (the host ids of a forward, one row per request, flat or
    `[n, k]` with -1 padding) at `rows`, as `prepare_sampled_ids` reads them."""
    out = []
    for i in rows:
        row = values[i]
        if isinstance(row, list):
            cut = row.index(-1) if -1 in row else len(row)
            out.append(tuple(int(t) for t in row[:cut]))
        else:
            out.append((int(row),))
    return out


class EarlyT0Notifier:
    """TP rank 0 of a deferred P/D producer: sends each forward's final-chunk
    ids to the engine as soon as their device-to-host copy completed.

    `submit` is called on the runner's thread right after the copy is queued
    (`tokenIDProcessor.prepare_sampled_ids`); a daemon thread waits on the
    copy's event (a blocking-sync event, so the wait sleeps without the GIL),
    reads the rows and sends one `EarlyT0Output` on its own PUSH socket to the
    forward replies' channel. The runner's own queue entry is not touched.
    """

    def __init__(self, addr: str, sender_factory=None) -> None:
        self._addr = addr
        self._sender_factory = sender_factory
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self.sent = 0
        self.failed = 0

    def submit(self, req_ids, rows, cpu_tensor, copy_done) -> None:
        if not rows:
            return
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="EarlyT0Notifier", daemon=True
            )
            self._thread.start()
        # Holding `cpu_tensor` keeps its pinned host memory from being reused
        # until the rows are read.
        self._queue.put((list(req_ids), list(rows), cpu_tensor, copy_done))

    def _make_sender(self):
        if self._sender_factory is not None:
            return self._sender_factory(self._addr)
        from atom.utils.zmq_push import PushSender

        return PushSender(self._addr)

    def _run(self) -> None:
        # Created on this thread: a ZMQ socket is used by one thread only.
        sender = self._make_sender()
        while True:
            item = self._queue.get()
            if item is None:
                return
            self.handle(item, sender)

    def handle(self, item, sender) -> None:
        req_ids, rows, cpu_tensor, copy_done = item
        try:
            copy_done.synchronize()
            t_ready = time.time()
            values = cpu_tensor.tolist()
            msg = EarlyT0Output(
                req_ids=req_ids,
                token_ids=rows_to_tokens(values, rows),
                t_ready=t_ready,
            )
            sender.send(msg)
            self.sent += 1
        except Exception:  # the normal path still delivers
            self.failed += 1
            if self.failed == 1 or self.failed % 1000 == 0:
                logger.exception(
                    "[PD-EARLY-T0] sending early ids failed (%d so far); the "
                    "requests hand off with the next forward's reply",
                    self.failed,
                )

    def close(self) -> None:
        if self._thread is not None:
            self._queue.put(None)


@dataclass
class _Pending:
    token_ids: tuple[int, ...]
    t_ready: float
    step: int


@dataclass
class EarlyT0Stats:
    """Counters of one `[PD-EARLY-T0]` window."""

    # Requests finished from an early message, and their ready->queued times.
    early: int = 0
    lat_ms: list[float] = field(default_factory=list)
    # Ids dropped: their request finished through the normal path first, or
    # never became eligible (not a held handoff, logprobs, aborted).
    dropped: int = 0
    messages: int = 0


class EarlyT0Handoff:
    """Engine side: the ids early messages carried, until their request is
    eligible (`Scheduler.early_t0_output`) or known to be done without them."""

    def __init__(self, label: str = "Engine Core") -> None:
        self.label = label
        self.pending: dict[int, _Pending] = {}
        self.step = 0
        self.stats = EarlyT0Stats()
        self.total_early = 0
        # Sources handed to the workers beside a forward
        # (`ATOM_PD_EARLY_T0_REGISTER`), in all.
        self.registered = 0
        self._log_at = time.monotonic() + EARLY_T0_LOG_INTERVAL_S

    def add(self, msg: EarlyT0Output) -> None:
        self.stats.messages += 1
        for req_id, tokens in zip(msg.req_ids, msg.token_ids):
            self.pending[req_id] = _Pending(tuple(tokens), msg.t_ready, self.step)

    def take(self, scheduler):
        """The `ScheduledBatchOutput` of every pending id whose request its
        landing ends now, removed from pending; None when there is none."""
        if not self.pending:
            return None
        ids = scheduler.early_t0_ids(self.pending)
        if not ids:
            return None
        from atom.model_engine.scheduler import ScheduledBatchOutput

        taken = [(rid, self.pending.pop(rid)) for rid in ids]
        n = len(taken)
        out = ScheduledBatchOutput(
            req_ids=[rid for rid, _ in taken],
            token_ids=[p.token_ids for _, p in taken],
            num_rejected=np.zeros(n, dtype=np.int32),
            num_bonus=np.zeros(n, dtype=np.int32),
            draft_token_ids=None,
            is_deferred_out=True,
        )
        out.early_t0_ready = {rid: p.t_ready for rid, p in taken}
        return out

    def note_finished(self, out, finished, now: float | None = None) -> None:
        """`finished` (the requests `out` ended) were just queued for output."""
        ready = getattr(out, "early_t0_ready", None) or {}
        if now is None:
            now = time.time()
        for seq in finished:
            t = ready.get(seq.id)
            if t is None:
                continue
            self.stats.early += 1
            self.total_early += 1
            lat = max(0.0, (now - t) * 1000.0)
            self.stats.lat_ms.append(lat)
            logger.debug(
                "[PD-EARLY-T0] req %s handed off %.1f ms after its T0 was on the host",
                seq.id,
                lat,
            )

    def end_step(self, scheduler, now: float | None = None) -> None:
        """Once per engine step, after its postprocess: drop pending ids whose
        request is no longer waiting for them; log the window's counters."""
        self.step += 1
        if self.pending:
            stale = [
                rid
                for rid, p in self.pending.items()
                if self.step - p.step > _PENDING_MAX_STEPS
                or not scheduler.awaits_early_t0(rid)
            ]
            for rid in stale:
                del self.pending[rid]
            self.stats.dropped += len(stale)
        self.maybe_log(now)

    def maybe_log(self, now: float | None = None) -> str | None:
        if now is None:
            now = time.monotonic()
        if now < self._log_at:
            return None
        self._log_at = now + EARLY_T0_LOG_INTERVAL_S
        s = self.stats
        self.stats = EarlyT0Stats()
        if not (s.early or s.dropped or s.messages):
            return None
        lat = sorted(s.lat_ms)
        if lat:
            mean = sum(lat) / len(lat)
            p50 = lat[len(lat) // 2]
            p99 = lat[min(len(lat) - 1, int(0.99 * len(lat)))]
            mx = lat[-1]
        else:
            mean = p50 = p99 = mx = 0.0
        line = (
            f"[PD-EARLY-T0] last {EARLY_T0_LOG_INTERVAL_S:.0f}s: early={s.early} "
            f"(total {self.total_early}) t0_ready->queued_ms mean={mean:.1f} "
            f"p50={p50:.1f} p99={p99:.1f} max={mx:.1f} dropped={s.dropped} "
            f"msgs={s.messages} registered_total={self.registered}"
        )
        logger.info("%s: %s", self.label, line)
        return line

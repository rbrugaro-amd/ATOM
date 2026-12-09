# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Staging-buffer helpers for the ATOM LMCache GPU connector."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from atom.utils import envs

logger = logging.getLogger("atom")


def offload_stream_priority() -> int | None:
    """The priority to create the offload side streams at; None keeps the
    runtime default (``ATOM_OFFLOAD_STREAM_PRIORITY``).

    "high" is the device's greatest priority. ``priority_range()`` returns
    (least, greatest), and a numerically lower value is a higher priority.
    """
    if envs.ATOM_OFFLOAD_STREAM_PRIORITY != "high":
        return None
    return int(torch.cuda.Stream.priority_range()[1])


def new_offload_side_stream(priority: int | None) -> torch.cuda.Stream:
    """A staging side stream on the current device. ``priority=None`` creates
    it exactly as before the knob existed, so the default is unchanged."""
    if priority is None:
        return torch.cuda.Stream()
    return torch.cuda.Stream(priority=priority)


def memory_object_as_uint8(memory_obj: Any, nbytes: int) -> torch.Tensor:
    """The leading `nbytes` of a LMCache MemoryObj as a flat uint8 view.

    Shared by every ATOM offload connector (dense block, K3 staging, state
    tier): each transfers raw bytes, so all validate the MemoryObj the same
    way. Kept here -- the connectors' common aiter-free dependency -- so the
    check lives once instead of byte-identically in each.
    """
    tensor = getattr(memory_obj, "tensor", None)
    if tensor is None and hasattr(memory_obj, "get_tensor"):
        tensor = memory_obj.get_tensor(0)
    if tensor is None:
        raise RuntimeError("ATOM LMCache connector: invalid MemoryObj tensor")
    if tensor.dtype != torch.uint8:
        raise TypeError(
            "ATOM LMCache connector: MemoryObj tensor must be uint8, "
            f"got {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise RuntimeError("ATOM LMCache connector: MemoryObj tensor not contiguous")
    flat = tensor.reshape(-1)
    if int(flat.numel()) < int(nbytes):
        raise ValueError(
            "ATOM LMCache connector: MemoryObj tensor is too small "
            f"for {nbytes} bytes; got {int(flat.numel())}"
        )
    return flat[: int(nbytes)]


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


class _StagingBuffer:
    def __init__(self, use_cuda: bool) -> None:
        self.tensor: torch.Tensor | None = None
        self.ready_event = None
        self.free_event = None
        self.free_event_valid = False
        if use_cuda:
            self.ready_event = torch.cuda.Event(blocking=False)
            self.free_event = torch.cuda.Event(blocking=False)


class _ThreadTransferState:
    def __init__(
        self,
        device: torch.device,
        use_cuda: bool,
        compute_stream_provider: Callable[[], Any] | None = None,
    ) -> None:
        self.device = device
        self._pack_stream = None
        self._copy_stream = None
        # A connector that stages on the forward's stream (`compute_stream_provider`:
        # the Mooncake Store) runs both legs on it, so offload kernels never run
        # concurrently with forward kernels; `run_staged_pipeline` then skips the
        # cross-stream handshake entirely. Anyone else gets side streams.
        self._provider = compute_stream_provider
        self._pinned_stream = (
            compute_stream_provider() if use_cuda and compute_stream_provider else None
        )
        if use_cuda and self._pinned_stream is None:
            # Side streams at the default priority can share a hardware queue
            # with the forward and then wait behind every step already queued
            # on it; ATOM_OFFLOAD_STREAM_PRIORITY=high creates them at the
            # device's greatest priority instead.
            with torch.cuda.device(device):
                priority = offload_stream_priority()
                self._pack_stream = new_offload_side_stream(priority)
                self._copy_stream = new_offload_side_stream(priority)
            if priority is not None:
                logger.info(
                    "ATOM offload: staging side streams on %s at priority %d "
                    "(ATOM_OFFLOAD_STREAM_PRIORITY=high)",
                    device,
                    priority,
                )
        self.staging_buffer = _StagingBuffer(use_cuda)

    def begin_transfer(self) -> None:
        """Pin the stream this transfer stages on. A runner that picks a stream
        per forward (the disaggregated prefill pool) may move on while a transfer
        runs; the block-ID upload, both stages, the callbacks and the final fence
        must all use one stream, so the switch happens only here, between
        completed transfers."""
        if self._pinned_stream is not None:
            self._pinned_stream = self._provider() or self._pinned_stream

    @property
    def pack_stream(self):
        return self._pack_stream if self._pinned_stream is None else self._pinned_stream

    @property
    def copy_stream(self):
        return self._copy_stream if self._pinned_stream is None else self._pinned_stream

    def stream_ctx(self, stream):
        if stream is None:
            return _NullCtx()
        return torch.cuda.stream(stream)


@dataclass(frozen=True)
class _PipelineStage:
    """One leg of the event-synchronized staging pipeline."""

    stream: Any
    run: Callable[[Any, torch.Tensor], None]


class StagingTimer:
    """GPU-event timing of one staged transfer, for ``OFFLOAD_PROFILE``.

    Only records events while the transfer is enqueued and reads them in
    `summary`, which the caller invokes after the transfer's final host fence:
    every event was recorded before that fence's completion event on a stream
    the fence orders after, so reading them never waits. A transfer without a
    timer records nothing.

    ``begin`` marks the first work of the transfer on its first stream (after
    any producer wait is enqueued, before the block-ID upload); ``end`` the last
    work, right before the final fence. Per staging group, ``stage`` brackets
    each leg's GPU work. The host side times the final fence wait and the span
    from ``begin`` to the fence's return, so the time the first work sat queued
    before the GPU started it is that span minus the GPU span.
    """

    def __init__(self) -> None:
        self._begin = None
        self._end = None
        self._legs: dict[str, list[tuple[Any, Any]]] = {"a": [], "b": []}
        self._t_begin = 0.0
        self._t_fence0 = 0.0
        self._t_fence1 = 0.0

    @staticmethod
    def _event(stream):
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def begin(self, stream) -> None:
        self._t_begin = time.perf_counter()
        self._begin = self._event(stream)

    def stage_start(self, stream):
        return self._event(stream)

    def stage_end(self, leg: str, stream, start) -> None:
        self._legs[leg].append((start, self._event(stream)))

    def end(self, stream) -> None:
        if self._begin is None:
            self.begin(stream)
        self._end = self._event(stream)
        self._t_fence0 = time.perf_counter()

    def fenced(self) -> None:
        self._t_fence1 = time.perf_counter()

    def summary(self, total_bytes: int, *, leg_names: dict[str, str]) -> dict:
        """Milliseconds per leg (summed over groups, keyed by ``leg_names``),
        the GPU span, the final fence wait and the queue wait. Call only after
        the final fence returned."""
        if self._begin is None or self._end is None or not self._t_fence1:
            return {}
        out = {
            leg_names[leg]: sum(start.elapsed_time(stop) for start, stop in pairs)
            for leg, pairs in self._legs.items()
        }
        transfer_ms = self._begin.elapsed_time(self._end)
        wall_ms = (self._t_fence1 - self._t_begin) * 1000
        out.update(
            transfer_ms=transfer_ms,
            sync_ms=(self._t_fence1 - self._t_fence0) * 1000,
            queue_ms=max(0.0, wall_ms - transfer_ms),
            effective_gbps=(
                total_bytes / (transfer_ms * 1e6) if transfer_ms > 0 else 0.0
            ),
        )
        return out


def fence_submitted_work(stream) -> None:
    """Wait for this submission point without draining later forward work.

    Keep the host wait: a device wait on a side stream can deadlock with
    persistent compute kernels. Recovery still fences whole affected streams.
    """
    completion = torch.cuda.Event(blocking=False)
    completion.record(stream)
    completion.synchronize()


def run_staged_pipeline(
    state: _ThreadTransferState,
    groups: Sequence[Any],
    *,
    stage_a: _PipelineStage,
    stage_b: _PipelineStage,
    ensure_buffer: Callable[[_StagingBuffer, int], torch.Tensor],
    group_nbytes: Callable[[Any], int],
    release_buffer: Callable[[_StagingBuffer], None] | None = None,
    recover_buffer: (
        Callable[[_StagingBuffer, _PipelineStage, _PipelineStage], bool] | None
    ) = None,
    stage_b_enqueued: Callable[[Any, Any], None] | None = None,
    timer: StagingTimer | None = None,
) -> None:
    """Drive a two-stream staging pipeline with explicit recovery ownership.

    ``recover_buffer`` runs after any stage error and returns whether both
    streams were fenced successfully. An unfenced buffer is never released;
    the caller can quarantine it from the recovery callback. ``timer``, if
    given, gets each leg's GPU events and the final fence's host time.
    """

    staging_buffer = state.staging_buffer
    # One stream orders the two stages by itself, so the handshake around them
    # is a no-op -- but only semantically. Each of the four calls still enters
    # the GPU runtime, and each of those releases the GIL and has to take it
    # back; with a model co-resident that is about an interpreter switch
    # interval apiece, charged per staging group. Skipping them is what makes
    # the single-stream mode cheaper than the two-stream one, rather than
    # merely differently ordered.
    fenced = stage_a.stream is not stage_b.stream
    used_buffer = False
    buffer_safe_to_release = True
    try:
        for group in groups:
            if fenced and staging_buffer.free_event_valid:
                stage_a.stream.wait_event(staging_buffer.free_event)
            with state.stream_ctx(stage_a.stream):
                # ``ensure_buffer`` may allocate device storage. Allocate it on
                # the first consumer stream so a caching allocator cannot
                # reuse storage whose previous default-stream user is still
                # running and then let this side stream overwrite it early.
                device_buf = ensure_buffer(staging_buffer, group_nbytes(group))
                used_buffer = True
                start = None if timer is None else timer.stage_start(stage_a.stream)
                stage_a.run(group, device_buf)
                if timer is not None:
                    timer.stage_end("a", stage_a.stream, start)
            if fenced:
                staging_buffer.ready_event.record(stage_a.stream)
                stage_b.stream.wait_event(staging_buffer.ready_event)
            with state.stream_ctx(stage_b.stream):
                start = None if timer is None else timer.stage_start(stage_b.stream)
                stage_b.run(group, device_buf)
                if timer is not None:
                    timer.stage_end("b", stage_b.stream, start)
            if fenced:
                staging_buffer.free_event.record(stage_b.stream)
                # Only ever true when an event was actually recorded: a stale
                # event must never gate a later transfer.
                staging_buffer.free_event_valid = True
            if stage_b_enqueued is not None:
                stage_b_enqueued(group, stage_b.stream)
        if timer is not None:
            timer.end(stage_b.stream)
        fence_submitted_work(stage_b.stream)
        if timer is not None:
            timer.fenced()
    except Exception:
        buffer_safe_to_release = bool(
            recover_buffer is not None
            and recover_buffer(staging_buffer, stage_a, stage_b)
        )
        if buffer_safe_to_release:
            staging_buffer.free_event_valid = False
        raise
    finally:
        if used_buffer and buffer_safe_to_release and release_buffer is not None:
            release_buffer(staging_buffer)

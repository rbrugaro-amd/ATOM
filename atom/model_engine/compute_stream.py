# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Whether and how the runner thread computes on a High-priority stream
(`ATOM_HIGH_PRIORITY_COMPUTE_STREAM`, ported from ROCm/ATOM#2604).

HIP gives every instantiated graph its own parallel streams, always at Normal
priority, and binds each to the least-used of the `GPU_MAX_HW_QUEUES` Normal
hardware queues, so the binding rotates from graph to graph. When it lands on
the launch stream's queue, the graph's side branches (the shared experts beside
the routed experts, the DSA indexer exchange beside the attention prologue)
run in order behind the main branch: one captured graph in four at the default
of four queues. Hardware queues are pooled per priority, so a launch stream at
High priority can never share a queue with them.

Kept out of the runner so it can be exercised on a machine with no GPU build:
importing the runner pulls in aiter, which resolves the chip architecture at
import time. `torch` imports fine without one; keep anything heavier out.
"""

import logging

import torch

from atom.utils import envs

logger = logging.getLogger("atom")


def high_priority_compute_stream_enabled(config) -> bool:
    """Whether `ATOM_HIGH_PRIORITY_COMPUTE_STREAM` applies to this config.

    TBO overrides the flag. UBatchWrapper computes on the runner's stream, and
    a builder's tbo_comm_stream_priority (High on V4 and V4.1) puts comm ahead
    of the other ubatch's compute. ROCm has a single level above Normal, so a
    High compute stream would erase that ordering and share comm's queue pool.
    """
    if not envs.ATOM_HIGH_PRIORITY_COMPUTE_STREAM:
        return False
    if getattr(config, "enable_tbo", False) or getattr(
        config, "enable_tbo_decode", False
    ):
        logger.warning(
            "ATOM_HIGH_PRIORITY_COMPUTE_STREAM is ignored with TBO enabled: "
            "the compute stream would match the TBO comm stream's priority."
        )
        return False
    return True


def enter_compute_stream(config, device) -> torch.cuda.Stream | None:
    """Make a High-priority stream the calling thread's current stream.

    Only the stream a graph is launched from matters, not the one it was
    captured on, so making this the runner thread's current stream covers the
    target's decode graphs, the draft graphs and token-graph segments alike,
    and every side stream their branches were recorded on. Eager side streams
    (`alt_stream` and the like) are created at Normal priority, so they cannot
    share this stream's queue either.

    Call it only once every weight is loaded: the loader's threads copy on the
    default stream, which a torch stream is not ordered against. It drains the
    device first for the same reason.

    `torch.cuda.set_stream` binds per thread, so this moves the runner thread
    only. Another thread that enqueues work through
    `torch.cuda.current_stream()` still sees the default stream and no longer
    shares one with the forward: anything that relied on that implicit
    ordering has to wait on an event instead.
    """
    if not high_priority_compute_stream_enabled(config):
        return None
    _, high = torch.cuda.Stream.priority_range()
    stream = torch.cuda.Stream(device, priority=high)
    # Torch streams do not sync with the default stream; drain it first.
    torch.cuda.synchronize(device)
    torch.cuda.set_stream(stream)
    logger.info(
        "ATOM_HIGH_PRIORITY_COMPUTE_STREAM: the runner thread computes on a "
        "stream at priority %d (range %s)",
        stream.priority,
        torch.cuda.Stream.priority_range(),
    )
    return stream


def pool_fallback_stream(device) -> torch.cuda.Stream:
    """A full-CU stream for a RapidServe prefill or decode pool, at the
    priority the calling (runner) thread computes on.

    Both pools follow the runner thread's current stream, so neither side of a
    disaggregated rank outranks the other, and the flag reaches the pools'
    forwards. The CU-masked pool streams stay at Normal priority: HIP pools
    masked queues separately, so they cannot share a queue with a graph's
    parallel streams either.
    """
    priority = torch.cuda.current_stream(device).priority
    return torch.cuda.Stream(device, priority=priority)

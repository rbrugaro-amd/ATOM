# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A rank's side of the host-memory tier: the arena and the copies.

One arena row per host slot, per PAGE region: block `b` of every region is
copied to row `s` on a save and back on a load, so a host slot holds exactly
the bytes of one scheduler block on this rank. The scheduler's pool
(`pool.HostTierBlockPool`) decides which block and which slot; nothing here
knows about hashes or requests.

Copies run on one thread and one device stream of their own. A save reads
blocks the pool keeps held until this rank reports, and a load writes blocks
the pool holds for it, so neither can meet a forward or a transfer touching
the same block.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor

import torch

logger = logging.getLogger("atom")


class HostTierWorker:
    """Host arena for `host_blocks` blocks of the pool `views` alias.

    `views` are the pool's PAGE views (`KVTransferTensors.block_tensor_views`):
    ``uint8 [num_blocks, 1, unit_bytes]`` each, on the device.

    The arena is ordinary (pageable) memory, committed as slots are first
    written, because pinning hundreds of GiB per rank is neither needed nor
    cheap. Copies go through a small pinned staging buffer instead.
    """

    def __init__(
        self,
        views: Sequence[torch.Tensor],
        host_blocks: int,
        *,
        staging_blocks: int = 64,
        pin_staging: bool = True,
        rank: int = 0,
    ) -> None:
        if not views:
            raise ValueError("the host tier needs the pool's PAGE views")
        self._views = [v.view(v.shape[0], -1) for v in views]
        self._units = [int(v.shape[1]) for v in self._views]
        self._device = self._views[0].device
        self.host_blocks = int(host_blocks)
        self.block_bytes = sum(self._units)
        self.rank = rank
        self._staging_blocks = max(1, int(staging_blocks))
        self._arenas = [
            torch.empty((self.host_blocks, unit), dtype=torch.uint8)
            for unit in self._units
        ]
        self._staging = [self._staging_buffer(unit, pin_staging) for unit in self._units]
        self._stream: torch.cuda.Stream | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kv-host-tier"
        )
        self._lock = threading.Lock()
        self._done: list[tuple[str, bool]] = []
        self._closed = False
        self._stats = {"save_blocks": 0, "save_s": 0.0, "load_blocks": 0, "load_s": 0.0}
        self._next_log = 0.0
        logger.info(
            "KV host tier: rank %d holds up to %d blocks of %.2f MiB in host "
            "memory (%.1f GiB), %d PAGE regions, staging %d blocks%s",
            rank,
            self.host_blocks,
            self.block_bytes / (1 << 20),
            self.host_blocks * self.block_bytes / (1 << 30),
            len(self._views),
            self._staging_blocks,
            "" if self._staging[0].is_pinned() else " (not pinned)",
        )

    def _staging_buffer(self, unit: int, pin: bool) -> torch.Tensor:
        buf = torch.empty((self._staging_blocks, unit), dtype=torch.uint8)
        if pin and self._device.type == "cuda":
            try:
                return buf.pin_memory()
            except RuntimeError:
                logger.warning(
                    "KV host tier: could not pin its staging buffer; copies "
                    "go through pageable memory"
                )
        return buf

    # ------------------------------ dispatch ------------------------------- #
    def submit(self, batches: Iterable) -> None:
        """Queue `HostTierOps` batches; each is reported by `take_completions`."""
        for ops in batches:
            if self._closed:
                self._report(ops.batch_id, False)
                continue
            self._executor.submit(self._run, ops)

    def take_completions(self) -> list[tuple[str, bool]]:
        with self._lock:
            done, self._done = self._done, []
        return done

    def close(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _report(self, batch_id: str, ok: bool) -> None:
        with self._lock:
            self._done.append((batch_id, ok))

    # ------------------------------- copies -------------------------------- #
    def _run(self, ops) -> None:
        ok = True
        try:
            with torch.inference_mode():
                if ops.saves:
                    t0 = time.perf_counter()
                    self._copy(ops.saves, save=True)
                    self._stats["save_blocks"] += len(ops.saves)
                    self._stats["save_s"] += time.perf_counter() - t0
                if ops.loads:
                    t0 = time.perf_counter()
                    self._copy(ops.loads, save=False)
                    self._stats["load_blocks"] += len(ops.loads)
                    self._stats["load_s"] += time.perf_counter() - t0
        except Exception:
            ok = False
            logger.exception(
                "KV host tier: rank %d failed batch %s", self.rank, ops.batch_id
            )
        self._report(ops.batch_id, ok)
        self._log_rates()

    def _copy(self, pairs: Sequence[tuple[int, int]], *, save: bool) -> None:
        for start in range(0, len(pairs), self._staging_blocks):
            part = pairs[start : start + self._staging_blocks]
            n = len(part)
            blocks = torch.tensor([b for b, _ in part], dtype=torch.long)
            slots = torch.tensor([s for _, s in part], dtype=torch.long)
            if int(slots.max()) >= self.host_blocks or int(slots.min()) < 0:
                raise IndexError(f"host slot outside 0..{self.host_blocks - 1}")
            if self._device.type != "cuda":
                self._copy_on_host(blocks, slots, save)
                continue
            stream = self._stream
            if stream is None:
                stream = self._stream = torch.cuda.Stream(device=self._device)
            dev_blocks = blocks.to(self._device)
            if save:
                with torch.cuda.stream(stream):
                    for view, stage in zip(self._views, self._staging):
                        stage[:n].copy_(view.index_select(0, dev_blocks), non_blocking=True)
                stream.synchronize()
                for arena, stage in zip(self._arenas, self._staging):
                    arena.index_copy_(0, slots, stage[:n])
            else:
                for arena, stage in zip(self._arenas, self._staging):
                    torch.index_select(arena, 0, slots, out=stage[:n])
                with torch.cuda.stream(stream):
                    for view, stage in zip(self._views, self._staging):
                        view.index_copy_(
                            0, dev_blocks, stage[:n].to(self._device, non_blocking=True)
                        )
                stream.synchronize()

    def _copy_on_host(self, blocks: torch.Tensor, slots: torch.Tensor, save: bool) -> None:
        """The same copies for a pool that is itself in host memory (tests)."""
        for view, arena in zip(self._views, self._arenas):
            if save:
                arena.index_copy_(0, slots, view.index_select(0, blocks))
            else:
                view.index_copy_(0, blocks, arena.index_select(0, slots))

    def _log_rates(self) -> None:
        now = time.monotonic()
        if now < self._next_log:
            return
        self._next_log = now + 60.0
        s = self._stats
        gib = self.block_bytes / (1 << 30)
        logger.info(
            "KV host tier: rank %d saved %d blocks (%.2f GiB/s), loaded %d "
            "blocks (%.2f GiB/s)",
            self.rank,
            s["save_blocks"],
            s["save_blocks"] * gib / s["save_s"] if s["save_s"] else 0.0,
            s["load_blocks"],
            s["load_blocks"] * gib / s["load_s"] if s["load_s"] else 0.0,
        )

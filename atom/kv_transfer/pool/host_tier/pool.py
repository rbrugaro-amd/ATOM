# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The scheduler's side of the host-memory tier: which blocks are also in
host memory, and bringing them back before a request that needs them is
admitted.

Why it exists. A P/D decode keeps the blocks of a conversation's last turn so
the next turn receives only its suffix. Those blocks are free between turns,
and a pool that running requests fill evicts them; the next turn then receives
its whole prompt again, which costs the prefill a full transfer. Host memory
is an order of magnitude larger than the pool, so a copy of every retained
block fits there, and a block copied back in is indistinguishable from one
that was never evicted.

How it fits the pool contract.

  save   When the last holder of a hashed block lets go, and the tier has no
         copy under that hash, the pool keeps one reference of its own and
         queues a copy out. The block stays held -- and so cannot be handed
         out and overwritten -- until every rank reports the copy done. A
         request may claim it meanwhile like any held block.
  load   `fetch_async` (asked by `BlockManager.shared_prefix_pending` before a
         request is probed or allocated) takes free blocks, holds them, and
         queues a copy in for the leading run of the chain the tier has.
         `poll_fetches` indexes them under their hashes and lets go, so they
         arrive "free and indexed": the walk that follows hits them and
         `allocate` claims them, exactly as for blocks that never left.

The pool never touches bytes. It hands `HostTierOps` to whoever dispatches
work to the rank workers (`take_ops`) and is told what finished
(`complete_ops`). Host slot `s` is the same slot on every rank, as block id
`b` is the same block on every rank.
"""

from __future__ import annotations

import array
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field

from atom.model_engine.block_pool import BlockPool, BlockRetirement

logger = logging.getLogger("atom")

#: Completion channel the rank workers report tier operations on.
HOST_TIER_CHANNEL = "kv_host_tier"


@dataclass(frozen=True)
class HostTierOps:
    """One batch of copies for every rank, reported back under `batch_id`.

    `saves` and `loads` are `(block id, host slot)` pairs. A batch succeeds or
    fails as a whole.
    """

    batch_id: str
    saves: tuple[tuple[int, int], ...] = ()
    loads: tuple[tuple[int, int], ...] = ()

    def __bool__(self) -> bool:
        return bool(self.saves or self.loads)


@dataclass
class _Entry:
    slot: int
    # The tokens the block stands for, as a digest: the block manager's chain
    # hash is 64 bits and is only checked against tokens on the last block of
    # a hit, so the tier checks every block it returns.
    token_digest: int
    # Loads reading this slot; it must not be recycled under them.
    readers: int = 0


@dataclass
class _Fetch:
    owner: Hashable
    # (block id, chain hash, tokens) in chain order.
    blocks: list[tuple[int, int, array.array]] = field(default_factory=list)
    batches: set[str] = field(default_factory=set)
    failed: bool = False
    dispatched: bool = False
    deadline: float = 0.0
    # (chain hash, tokens) of a fetch that waits for room, in chain order.
    plan: list[tuple[int, array.array]] = field(default_factory=list)


def _digest(token_ids) -> int:
    if not isinstance(token_ids, array.array):
        token_ids = array.array("i", token_ids)
    return hash(token_ids.tobytes())


class HostTierBlockPool(BlockPool):
    """`BlockPool` whose retained blocks are also kept in host memory.

    `host_blocks`      host slots per rank (the tier's capacity, in blocks).
    `min_free_blocks`  a fetch leaves at least this many blocks free for the
                       requests that are running.
    `max_pending`      blocks with a copy queued or in flight; past it a
                       released block is simply not saved.
    `fetch_timeout_s`  how long a request waits for its prefix once the copy
                       has blocks; past it the request goes on without (and
                       receives the blocks).
    `max_fetch_blocks` blocks that copies in may hold at once (default: an
                       eighth of the pool).
    `fetch_wait_s`     how long a fetch may wait for room before it is given
                       up. A fetch starts only when the pool has room for the
                       whole request, so a request that cannot run yet holds
                       no blocks.
    `landed_hold_s`    how long blocks that came back stay held for the
                       request that asked, so that nothing evicts them between
                       landing and its admission.
    """

    shares_content = True
    async_fetch = True
    # A copy from host memory lands within a step or two; the requests behind
    # the one waiting for it are admitted meanwhile.
    fetch_bounds_lookahead = False

    def __init__(
        self,
        num_blocks: int,
        *,
        host_blocks: int,
        min_free_blocks: int = 0,
        max_pending: int = 4096,
        max_batch_blocks: int = 256,
        fetch_timeout_s: float = 20.0,
        max_fetch_blocks: int | None = None,
        fetch_wait_s: float = 60.0,
        fetch_reserve_blocks: int = 4,
        landed_hold_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ):
        super().__init__(num_blocks, **kwargs)
        if host_blocks <= 0:
            raise ValueError(f"host_blocks must be positive, got {host_blocks}")
        self.host_blocks = int(host_blocks)
        self.min_free_blocks = max(0, int(min_free_blocks))
        self.max_pending = max(1, int(max_pending))
        self.max_batch_blocks = max(1, int(max_batch_blocks))
        self.fetch_timeout_s = float(fetch_timeout_s)
        self.max_fetch_blocks = max(
            1, int(max_fetch_blocks) if max_fetch_blocks else num_blocks // 8
        )
        self.fetch_wait_s = float(fetch_wait_s)
        self.fetch_reserve_blocks = max(0, int(fetch_reserve_blocks))
        self.landed_hold_s = float(landed_hold_s)
        # Fetches waiting for room, oldest first.
        self._deferred: OrderedDict[Hashable, _Fetch] = OrderedDict()
        # Blocks that came back, still held for their request: (blocks, until).
        self._landed_holds: list[tuple[list[int], float]] = []
        self._held_landed: set[int] = set()
        self._clock = clock
        # hash -> entry, least recently used first.
        self._tier: OrderedDict[int, _Entry] = OrderedDict()
        self._free_slots: list[int] = list(range(self.host_blocks - 1, -1, -1))
        # Saves not yet dispatched: block id -> (hash, slot, digest).
        self._save_queue: OrderedDict[int, tuple[int, int, int]] = OrderedDict()
        # Dispatched saves: batch id -> [(block id, hash, slot, digest)].
        self._save_batches: dict[str, list[tuple[int, int, int, int]]] = {}
        # Hashes with a save queued or in flight, and the blocks held for them.
        self._saving_hashes: set[int] = set()
        self._held_for_save: set[int] = set()
        # Loads not yet dispatched: (block id, slot, fetch).
        self._load_queue: list[tuple[int, int, _Fetch]] = []
        # Dispatched loads: batch id -> fetches it carries blocks of.
        self._load_batches: dict[str, list[_Fetch]] = {}
        self._fetches: dict[Hashable, _Fetch] = {}
        # Fetches whose copies all reported; indexed by `poll_fetches`.
        self._landed: list[_Fetch] = []
        self._held_for_load: set[int] = set()
        self._next_batch = 0
        # Batches in flight when `clear_index` ran: their blocks stay held
        # until the workers report, and nothing of them is kept.
        self._stale_batches: dict[str, list[int]] = {}
        self._epoch = 0
        self.stats = {
            "saves_queued": 0,
            "saves_done": 0,
            "saves_failed": 0,
            "saves_skipped_backlog": 0,
            "tier_evicted": 0,
            "fetches": 0,
            "fetch_blocks": 0,
            "fetch_blocks_landed": 0,
            "fetch_failed": 0,
            "fetch_no_room": 0,
            "fetch_token_mismatch": 0,
            "fetch_timed_out": 0,
            "fetch_waited": 0,
            "fetch_wait_expired": 0,
        }
        self._next_log = 0.0

    # ------------------------------- counts -------------------------------- #
    @property
    def tier_blocks(self) -> int:
        """Blocks the tier holds a copy of."""
        return len(self._tier)

    @property
    def pending_blocks(self) -> int:
        """Blocks held for a copy that has not been reported yet."""
        return (
            len(self._held_for_save) + len(self._held_for_load) + len(self._held_landed)
        )

    def has_pending_ops(self) -> bool:
        """Whether a copy is queued or in flight (work for the rank workers)."""
        return bool(
            self._save_queue
            or self._load_queue
            or self._save_batches
            or self._load_batches
            or self._stale_batches
        )

    def tier_stats(self) -> dict[str, int]:
        return {
            **self.stats,
            "tier_blocks": self.tier_blocks,
            "tier_capacity": self.host_blocks,
            "pending_blocks": self.pending_blocks,
        }

    # -------------------------------- save --------------------------------- #
    def free(self, block_id: int) -> None:
        block = self.blocks[block_id]
        if (
            block.ref_count == 1
            and block.hash != -1
            # Only the block the index names: one a `clear_index` or a
            # republish left behind still carries a hash, for content nobody
            # can ask for.
            and self._hash_to_block_id.get(block.hash) == block_id
            and block_id not in self._raw_unit_owner
            and block_id not in self._held_for_save
            and block_id not in self._held_for_load
            and block_id not in self._held_landed
        ):
            entry = self._tier.get(block.hash)
            if entry is not None:
                # Still wanted: the tier drops what was released longest ago.
                self._tier.move_to_end(block.hash)
            elif block.hash not in self._saving_hashes and self._queue_save(block):
                # The pool's own reference now holds the block: it stays used,
                # so nothing can overwrite it under the copy.
                return
        super().free(block_id)

    def _queue_save(self, block) -> bool:
        if len(self._held_for_save) >= self.max_pending:
            self.stats["saves_skipped_backlog"] += 1
            return False
        slot = self._take_slot()
        if slot < 0:
            return False
        self._save_queue[block.block_id] = (
            block.hash,
            slot,
            _digest(block.token_ids),
        )
        self._saving_hashes.add(block.hash)
        self._held_for_save.add(block.block_id)
        self.stats["saves_queued"] += 1
        return True

    def _take_slot(self) -> int:
        """A host slot for a new copy, recycling the coldest unread one."""
        if self._free_slots:
            return self._free_slots.pop()
        for h, entry in self._tier.items():
            if entry.readers == 0:
                del self._tier[h]
                self.stats["tier_evicted"] += 1
                return entry.slot
        return -1

    # -------------------------------- load --------------------------------- #
    def fetch_async(
        self,
        owner: Hashable,
        hashes: Sequence[int],
        tokens_of: Callable[[int], array.array],
    ) -> bool:
        if owner in self._fetches:
            return True
        run: list[tuple[int, _Entry, array.array]] = []
        for i, h in enumerate(hashes):
            entry = self._tier.get(h)
            if entry is None:
                break
            tokens = tokens_of(i)
            if entry.token_digest != _digest(tokens):
                self.stats["fetch_token_mismatch"] += 1
                break
            run.append((h, entry, tokens))
        if not run:
            return False
        fetch = _Fetch(owner)
        for h, entry, tokens in run:
            entry.readers += 1  # its slot is not recycled while this waits
            if not isinstance(tokens, array.array):
                tokens = array.array("i", tokens)
            fetch.plan.append((h, tokens))
        fetch.deadline = self._clock() + self.fetch_wait_s
        self._fetches[owner] = fetch
        self._deferred[owner] = fetch
        self.stats["fetches"] += 1
        self._start_deferred()
        if owner in self._deferred:
            self.stats["fetch_waited"] += 1
        return True

    def _start_deferred(self) -> None:
        """Give blocks to the waiting fetches the pool has room for.

        Room for the whole request, not only its prefix: a request that could
        not be admitted anyway must not sit on blocks the running ones need.
        """
        for owner, fetch in list(self._deferred.items()):
            n = len(fetch.plan)
            held = len(self._held_for_load)
            if held and held + n > self.max_fetch_blocks:
                continue
            room = len(self._free) - self.min_free_blocks
            if n + self.fetch_reserve_blocks > room:
                self.stats["fetch_no_room"] += 1
                continue
            del self._deferred[owner]
            for h, tokens in fetch.plan:
                entry = self._tier.get(h)
                block_id = self._take_free() if entry is not None else -1
                if block_id < 0:
                    break  # a leading run is still a prefix
                self.allocate(block_id)  # evicts what it held; ref_count is 1
                self._held_for_load.add(block_id)
                self._tier.move_to_end(h)
                fetch.blocks.append((block_id, h, tokens))
                self._load_queue.append((block_id, entry.slot, fetch))
            # Entries past what was taken are no longer read.
            for h, _ in fetch.plan[len(fetch.blocks) :]:
                self._unread(h)
            fetch.plan = []
            if not fetch.blocks:
                self._fetches.pop(owner, None)
                continue
            fetch.deadline = self._clock() + self.fetch_timeout_s
            self.stats["fetch_blocks"] += len(fetch.blocks)

    def _unread(self, h: int) -> None:
        entry = self._tier.get(h)
        if entry is not None and entry.readers:
            entry.readers -= 1

    def fetch_pending(self, owner: Hashable) -> bool:
        return owner in self._fetches

    def poll_fetches(self) -> None:
        self._release_landed()
        self._expire_fetches()
        self._start_deferred()
        landed, self._landed = self._landed, []
        for fetch in landed:
            if self._fetches.get(fetch.owner) is fetch:
                del self._fetches[fetch.owner]
            for block_id, h, tokens in fetch.blocks:
                self._held_for_load.discard(block_id)
                entry = self._tier.get(h)
                if entry is not None and entry.readers:
                    entry.readers -= 1
                if not fetch.failed:
                    self.publish(block_id, h, tokens)
                    self.stats["fetch_blocks_landed"] += 1
            ids = [b for b, _, _ in fetch.blocks]
            if fetch.failed:
                self.stats["fetch_failed"] += 1
            elif self.landed_hold_s > 0:
                # Indexed, and held a little longer: the request that asked is
                # admitted in the pass this poll opens, and until it has
                # claimed them nothing else may be handed these blocks.
                self._held_landed.update(ids)
                self._landed_holds.append((ids, self._clock() + self.landed_hold_s))
                continue
            # Lets go of the pool's reference: indexed, a block joins the
            # cached ones; failed, it has no hash and is vacant again.
            for block_id in ids:
                super().free(block_id)

    def _release_landed(self) -> None:
        """Let go of landed blocks their request has claimed, or did not."""
        if not self._landed_holds:
            return
        now = self._clock()
        keep = []
        for ids, until in self._landed_holds:
            if now < until and self.blocks[ids[0]].ref_count == 1:
                keep.append((ids, until))
                continue
            for block_id in ids:
                self._held_landed.discard(block_id)
                super().free(block_id)
        self._landed_holds = keep

    def _expire_fetches(self) -> None:
        if not self._fetches:
            return
        now = self._clock()
        for owner, fetch in list(self._fetches.items()):
            if now < fetch.deadline:
                continue
            del self._fetches[owner]  # the request stops waiting
            if self._deferred.pop(owner, None) is not None:
                # Never had room: nothing was taken, the request receives.
                self.stats["fetch_wait_expired"] += 1
                for h, _ in fetch.plan:
                    self._unread(h)
                continue
            self.stats["fetch_timed_out"] += 1
            if fetch.dispatched:
                # The workers may still write its blocks: they stay held, and
                # are indexed like any other when the copies report.
                continue
            self._load_queue = [q for q in self._load_queue if q[2] is not fetch]
            self._release_unloaded(fetch)

    def _release_unloaded(self, fetch: _Fetch) -> None:
        """Give back the blocks of a fetch no worker was told about."""
        for block_id, h, _ in fetch.blocks:
            self._held_for_load.discard(block_id)
            entry = self._tier.get(h)
            if entry is not None and entry.readers:
                entry.readers -= 1
            super().free(block_id)

    # ----------------------------- operations ------------------------------ #
    def take_ops(self) -> list[HostTierOps]:
        """The copies queued since the last call, cut into batches."""
        batches: list[HostTierOps] = []
        while self._save_queue:
            taken = []
            while self._save_queue and len(taken) < self.max_batch_blocks:
                block_id, (h, slot, digest) = self._save_queue.popitem(last=False)
                taken.append((block_id, h, slot, digest))
            batch_id = self._new_batch_id()
            self._save_batches[batch_id] = taken
            batches.append(
                HostTierOps(batch_id, saves=tuple((b, s) for b, _, s, _ in taken))
            )
        queue, self._load_queue = self._load_queue, []
        for start in range(0, len(queue), self.max_batch_blocks):
            part = queue[start : start + self.max_batch_blocks]
            batch_id = self._new_batch_id()
            fetches: list[_Fetch] = []
            for _, _, fetch in part:
                fetch.dispatched = True
                if batch_id not in fetch.batches:
                    fetch.batches.add(batch_id)
                    fetches.append(fetch)
            self._load_batches[batch_id] = fetches
            batches.append(
                HostTierOps(batch_id, loads=tuple((b, s) for b, s, _ in part))
            )
        return batches

    def _new_batch_id(self) -> str:
        self._next_batch += 1
        return f"{self._epoch}:{self._next_batch}"

    def complete_ops(self, batch_id: str, succeeded: bool) -> None:
        """Every rank reported `batch_id`; `succeeded` is false if any failed."""
        stale = self._stale_batches.pop(batch_id, None)
        if stale is not None:
            for block_id in stale:
                self._held_for_save.discard(block_id)
                self._held_for_load.discard(block_id)
                super().free(block_id)
            return
        saves = self._save_batches.pop(batch_id, None)
        if saves is not None:
            for block_id, h, slot, digest in saves:
                self._saving_hashes.discard(h)
                self._held_for_save.discard(block_id)
                if succeeded and h not in self._tier:
                    self._tier[h] = _Entry(slot, digest)
                    self.stats["saves_done"] += 1
                else:
                    self._free_slots.append(slot)
                    if not succeeded:
                        self.stats["saves_failed"] += 1
                # The pool's reference goes; a request that claimed the block
                # meanwhile keeps it.
                super().free(block_id)
            return
        fetches = self._load_batches.pop(batch_id, None)
        if fetches is None:
            return  # an older epoch, or a report repeated
        for fetch in fetches:
            fetch.batches.discard(batch_id)
            if not succeeded:
                fetch.failed = True
            if not fetch.batches and not self._queued(fetch):
                self._landed.append(fetch)

    def _queued(self, fetch: _Fetch) -> bool:
        return any(f is fetch for _, _, f in self._load_queue)

    # ------------------------- index and boundary -------------------------- #
    def clear_index(self) -> None:
        """Forget the tier with the index: its bytes describe the old content
        (weights about to change)."""
        self._epoch += 1
        # Copies the workers were already told about may still read or write
        # their blocks, so those stay held until the report comes in.
        for batch_id, saves in self._save_batches.items():
            self._stale_batches[batch_id] = [b for b, _, _, _ in saves]
        for batch_id, fetches in self._load_batches.items():
            self._stale_batches.setdefault(batch_id, []).extend(
                b for f in fetches for b, _, _ in f.blocks
            )
        # A fetch spread over several batches is listed under each; hold each
        # block once.
        seen: set[int] = set()
        for batch_id, blocks in self._stale_batches.items():
            self._stale_batches[batch_id] = [
                b for b in blocks if not (b in seen or seen.add(b))
            ]
        for ids, _ in self._landed_holds:
            for block_id in ids:
                self._held_landed.discard(block_id)
                super().free(block_id)
        self._landed_holds = []
        self._deferred.clear()
        # What was only queued never reached a worker.
        for block_id in self._save_queue:
            self._held_for_save.discard(block_id)
            super().free(block_id)
        for block_id, _, _ in self._load_queue:
            self._held_for_load.discard(block_id)
            super().free(block_id)
        self._tier.clear()
        self._free_slots = list(range(self.host_blocks - 1, -1, -1))
        self._save_queue.clear()
        self._save_batches.clear()
        self._saving_hashes.clear()
        self._load_queue.clear()
        self._load_batches.clear()
        self._fetches.clear()
        self._landed.clear()
        super().clear_index()

    def retire_top(self) -> BlockRetirement | None:
        top = self.num_blocks - 1
        if (
            top in self._held_for_save
            or top in self._held_for_load
            or top in self._held_landed
        ):
            # A copy names it by id; it cannot move until that reports.
            return None
        return super().retire_top()

    def flush(self) -> None:
        now = self._clock()
        if now < self._next_log:
            return
        self._next_log = now + 30.0
        s = self.stats
        if not (s["saves_queued"] or s["fetches"]):
            return
        logger.info(
            "[Host Tier] %d/%d blocks | saves: %d done, %d failed, %d skipped "
            "(backlog), %d recycled | fetches: %d (%d blocks, %d landed, %d "
            "failed, %d timed out, %d waited for room, %d gave up waiting, %d token "
            "mismatch) | %d waiting, %d blocks held for copies",
            self.tier_blocks,
            self.host_blocks,
            s["saves_done"],
            s["saves_failed"],
            s["saves_skipped_backlog"],
            s["tier_evicted"],
            s["fetches"],
            s["fetch_blocks"],
            s["fetch_blocks_landed"],
            s["fetch_failed"],
            s["fetch_timed_out"],
            s["fetch_waited"],
            s["fetch_wait_expired"],
            s["fetch_token_mismatch"],
            len(self._deferred),
            self.pending_blocks,
        )

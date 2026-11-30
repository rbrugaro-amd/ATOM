# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The scheduler's half of the host-memory tier (`HostTierBlockPool`).

What the tests hold the pool to is its contract with two callers that never
see each other: the block manager, for which a block copied back from host
memory has to be exactly a retained block, and the rank workers, whose copies
name blocks and host slots by id and so must never find either reused under
them.
"""

import array

from atom.kv_transfer.pool.host_tier.pool import HostTierBlockPool


def toks(*ids: int) -> array.array:
    return array.array("i", ids)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make(num_blocks=8, host_blocks=16, **kw) -> HostTierBlockPool:
    # The older tests look at the bookkeeping of one fetch; the waiting, the
    # cap and the hold after landing have tests of their own (`TestRoom`).
    kw.setdefault("landed_hold_s", 0)
    kw.setdefault("fetch_reserve_blocks", 0)
    kw.setdefault("max_fetch_blocks", num_blocks)
    return HostTierBlockPool(num_blocks, host_blocks=host_blocks, **kw)


def hold(pool: HostTierBlockPool, h: int) -> int:
    """A held block with content `h`, as a request that just filled it has."""
    block_id = pool.pop()
    pool.allocate(block_id)
    pool.publish(block_id, h, toks(h))
    return block_id


def report(pool: HostTierBlockPool, ok: bool = True) -> list:
    """Dispatch what is queued and report it, as the workers would."""
    batches = pool.take_ops()
    for ops in batches:
        pool.complete_ops(ops.batch_id, ok)
    return batches


def saved(pool: HostTierBlockPool, h: int) -> int:
    """Content `h` released and copied out: a cached block the tier also has."""
    block_id = hold(pool, h)
    pool.free(block_id)
    report(pool)
    return block_id


def balanced(pool: HostTierBlockPool) -> bool:
    return pool.num_used + pool.num_free == pool.num_usable_blocks


class TestSave:
    def test_a_released_block_stays_held_until_its_copy_reports(self):
        pool = make()
        b = hold(pool, 7)
        pool.free(b)
        # Still held: nothing can be handed this block and overwrite it.
        assert pool.is_used(b) and pool.num_free == 7 and balanced(pool)
        (ops,) = pool.take_ops()
        assert ops.saves == ((b, ops.saves[0][1]),) and not ops.loads
        assert pool.tier_blocks == 0
        pool.complete_ops(ops.batch_id, True)
        assert not pool.is_used(b) and pool.lookup(7) == b
        assert pool.tier_blocks == 1 and balanced(pool)

    def test_a_claim_during_the_copy_keeps_the_block(self):
        pool = make()
        b = hold(pool, 7)
        pool.free(b)
        pool.claim(b)  # the next turn hits it before the copy is done
        report(pool)
        assert pool.is_used(b) and pool.block(b).ref_count == 1
        pool.free(b)
        # Already in the tier: no second copy, and the block is free at once.
        assert not pool.is_used(b) and not pool.take_ops()

    def test_content_the_tier_has_is_not_copied_again(self):
        pool = make()
        b = saved(pool, 7)
        pool.claim(b)
        pool.free(b)
        assert not pool.take_ops() and pool.stats["saves_queued"] == 1

    def test_a_block_without_a_hash_is_not_saved(self):
        pool = make()
        b = pool.pop()
        pool.allocate(b)
        pool.free(b)
        assert not pool.take_ops() and not pool.is_used(b)

    def test_only_the_block_the_index_names_is_saved(self):
        pool = make()
        first, second = hold(pool, 7), hold(pool, 7)  # index now names `second`
        pool.free(first)
        assert not pool.take_ops() and not pool.is_used(first)
        pool.free(second)
        assert len(pool.take_ops()) == 1

    def test_a_failed_copy_leaves_no_tier_entry_and_frees_the_block(self):
        pool = make()
        b = hold(pool, 7)
        pool.free(b)
        report(pool, ok=False)
        assert pool.tier_blocks == 0 and not pool.is_used(b)
        assert pool.stats["saves_failed"] == 1 and balanced(pool)
        # The slot went back: the next save can use it.
        saved(pool, 8)
        assert pool.tier_blocks == 1

    def test_past_the_backlog_a_block_is_released_unsaved(self):
        pool = make(max_pending=1)
        a, b = hold(pool, 1), hold(pool, 2)
        pool.free(a)
        pool.free(b)
        assert pool.is_used(a) and not pool.is_used(b)
        assert pool.stats["saves_skipped_backlog"] == 1

    def test_a_full_tier_recycles_its_coldest_slot(self):
        pool = make(host_blocks=2)
        saved(pool, 1)
        saved(pool, 2)
        b1 = pool.lookup(1)
        pool.claim(b1)
        pool.free(b1)  # 1 is wanted again; 2 is now the coldest
        saved(pool, 3)
        assert pool.tier_blocks == 2 and pool.stats["tier_evicted"] == 1
        evict_all(pool)
        assert pool.fetch_async("r", [2], lambda i: toks(2)) is False
        assert pool.fetch_async("r", [1], lambda i: toks(1)) is True


def evict_all(pool: HostTierBlockPool) -> None:
    """Spend every free block on fresh content, as running requests do."""
    held = []
    while pool.has_free(1):
        b = pool.pop()
        pool.allocate(b)
        held.append(b)
    for b in held:
        pool.free(b)  # unhashed, so vacant again


class TestFetch:
    def test_an_evicted_prefix_comes_back_free_and_indexed(self):
        pool = make()
        for h in (1, 2, 3):
            saved(pool, h)
        evict_all(pool)
        assert [pool.lookup(h) for h in (1, 2, 3)] == [-1, -1, -1]

        assert pool.fetch_async("req", [1, 2, 3], lambda i: toks(i + 1)) is True
        assert pool.fetch_pending("req")
        (ops,) = pool.take_ops()
        assert len(ops.loads) == 3 and not ops.saves
        # Held while the workers write them.
        assert all(pool.is_used(b) for b, _ in ops.loads) and balanced(pool)
        pool.poll_fetches()
        assert pool.fetch_pending("req")  # nothing reported yet

        pool.complete_ops(ops.batch_id, True)
        pool.poll_fetches()
        assert not pool.fetch_pending("req")
        ids = [pool.lookup(h) for h in (1, 2, 3)]
        assert ids == [b for b, _ in ops.loads]
        assert not any(pool.is_used(b) for b in ids) and balanced(pool)
        assert pool.num_reusable_free == 3
        # What the block manager does next: claim them like any retained block.
        pool.claim_many(ids)
        assert all(pool.block(b).token_ids == toks(h) for b, h in zip(ids, (1, 2, 3)))

    def test_loads_read_the_slots_the_saves_wrote(self):
        pool = make()
        slots = {}
        for h in (1, 2):
            b = hold(pool, h)
            pool.free(b)
            (ops,) = pool.take_ops()
            slots[h] = ops.saves[0][1]
            pool.complete_ops(ops.batch_id, True)
        evict_all(pool)
        pool.fetch_async("req", [1, 2], lambda i: toks(i + 1))
        (ops,) = pool.take_ops()
        assert [s for _, s in ops.loads] == [slots[1], slots[2]]

    def test_only_the_leading_run_is_fetched(self):
        pool = make()
        for h in (1, 3):
            saved(pool, h)
        evict_all(pool)
        assert pool.fetch_async("req", [1, 2, 3], lambda i: toks(i + 1)) is True
        (ops,) = pool.take_ops()
        assert len(ops.loads) == 1

    def test_nothing_in_the_tier_does_not_hold_the_request(self):
        pool = make()
        assert pool.fetch_async("req", [1, 2], lambda i: toks(i + 1)) is False
        assert not pool.fetch_pending("req") and not pool.take_ops()

    def test_a_hash_standing_for_other_tokens_is_not_returned(self):
        pool = make()
        saved(pool, 1)
        evict_all(pool)
        assert pool.fetch_async("req", [1], lambda i: toks(99)) is False
        assert pool.stats["fetch_token_mismatch"] == 1

    def test_a_fetch_leaves_the_running_requests_their_blocks(self):
        pool = make(num_blocks=8, min_free_blocks=6)
        for h in (1, 2, 3):
            saved(pool, h)
        evict_all(pool)
        # 8 free, 6 kept back: a prefix of 3 waits, one of 2 goes.
        assert pool.fetch_async("big", [1, 2, 3], lambda i: toks(i + 1)) is True
        assert not pool.take_ops() and pool.fetch_pending("big")
        assert pool.fetch_async("small", [1, 2], lambda i: toks(i + 1)) is True
        (ops,) = pool.take_ops()
        assert len(ops.loads) == 2

    def test_a_failed_copy_indexes_nothing(self):
        pool = make()
        saved(pool, 1)
        evict_all(pool)
        pool.fetch_async("req", [1], lambda i: toks(1))
        (ops,) = pool.take_ops()
        pool.complete_ops(ops.batch_id, False)
        pool.poll_fetches()
        assert not pool.fetch_pending("req") and pool.lookup(1) == -1
        assert pool.num_free == 8 and pool.num_reusable_free == 0 and balanced(pool)
        assert pool.stats["fetch_failed"] == 1

    def test_a_slot_being_read_is_not_recycled(self):
        pool = make(num_blocks=8, host_blocks=1)
        saved(pool, 1)
        evict_all(pool)
        pool.fetch_async("req", [1], lambda i: toks(1))
        (load,) = pool.take_ops()
        # A save now finds the one slot busy and is skipped, not misdirected.
        b = hold(pool, 2)
        pool.free(b)
        assert not pool.take_ops() and not pool.is_used(b)
        pool.complete_ops(load.batch_id, True)
        pool.poll_fetches()
        assert pool.lookup(1) != -1

    def test_a_fetch_spans_batches_and_lands_once_all_report(self):
        pool = make(num_blocks=8, max_batch_blocks=2)
        for h in (1, 2, 3):
            saved(pool, h)
        evict_all(pool)
        pool.fetch_async("req", [1, 2, 3], lambda i: toks(i + 1))
        first, second = pool.take_ops()
        pool.complete_ops(first.batch_id, True)
        pool.poll_fetches()
        assert pool.fetch_pending("req") and pool.lookup(1) == -1
        pool.complete_ops(second.batch_id, True)
        pool.poll_fetches()
        assert [pool.lookup(h) != -1 for h in (1, 2, 3)] == [True] * 3

    def test_an_undispatched_fetch_that_times_out_gives_its_blocks_back(self):
        clock = Clock()
        pool = make(clock=clock, fetch_timeout_s=5)
        saved(pool, 1)
        evict_all(pool)
        pool.fetch_async("req", [1], lambda i: toks(1))
        clock.now = 6
        pool.poll_fetches()
        assert not pool.fetch_pending("req") and not pool.take_ops()
        assert pool.num_free == 8 and balanced(pool)
        assert pool.stats["fetch_timed_out"] == 1

    def test_a_dispatched_fetch_that_times_out_keeps_its_blocks_until_reported(self):
        clock = Clock()
        pool = make(clock=clock, fetch_timeout_s=5)
        saved(pool, 1)
        evict_all(pool)
        pool.fetch_async("req", [1], lambda i: toks(1))
        (ops,) = pool.take_ops()
        clock.now = 6
        pool.poll_fetches()
        # The request goes on; the block a worker may still write stays held.
        assert not pool.fetch_pending("req")
        assert pool.is_used(ops.loads[0][0])
        pool.complete_ops(ops.batch_id, True)
        pool.poll_fetches()
        assert pool.lookup(1) == ops.loads[0][0] and balanced(pool)


class TestClearIndex:
    def test_copies_in_flight_keep_their_blocks_until_they_report(self):
        pool = make()
        saved(pool, 1)
        evict_all(pool)
        b = hold(pool, 2)
        pool.free(b)
        (save,) = pool.take_ops()
        pool.fetch_async("req", [1], lambda i: toks(1))
        (load,) = pool.take_ops()
        queued = hold(pool, 3)
        pool.free(queued)  # queued, never dispatched

        pool.clear_index()
        assert pool.tier_blocks == 0 and not pool.fetch_pending("req")
        assert pool.is_used(b) and pool.is_used(load.loads[0][0])
        assert not pool.is_used(queued)
        pool.complete_ops(save.batch_id, True)
        pool.complete_ops(load.batch_id, True)
        pool.poll_fetches()
        assert pool.num_used == 0 and pool.tier_blocks == 0 and balanced(pool)
        assert pool.lookup(1) == -1 and pool.lookup(2) == -1
        # And the tier works again afterwards.
        saved(pool, 4)
        assert pool.tier_blocks == 1

    def test_a_block_that_outlived_the_index_is_not_saved_under_its_old_hash(self):
        pool = make()
        b = hold(pool, 1)
        pool.clear_index()
        pool.free(b)
        assert not pool.take_ops()


def test_the_top_block_cannot_retire_under_a_copy():
    pool = make(num_blocks=2)
    low, top = hold(pool, 1), hold(pool, 2)
    assert (low, top) == (0, 1)
    pool.free(top)
    assert pool.retire_top() is None
    report(pool)
    assert pool.retire_top() is not None


class TestRoom:
    """A fetch takes blocks only when the whole request would fit."""

    def _tier_of(self, pool, hashes):
        for h in hashes:
            saved(pool, h)
        evict_all(pool)

    def test_a_fetch_without_room_waits_and_holds_nothing(self):
        pool = make(num_blocks=8, fetch_reserve_blocks=2)
        self._tier_of(pool, (1, 2, 3))
        running = [pool.pop() for _ in range(5)]
        for b in running:
            pool.allocate(b)
        # 3 free, the request needs 3 + 2.
        assert pool.fetch_async("req", [1, 2, 3], lambda i: toks(i + 1)) is True
        assert pool.fetch_pending("req")
        assert not pool.take_ops() and pool.num_free == 3
        assert pool.stats["fetch_waited"] == 1

        pool.free(running.pop())
        pool.poll_fetches()
        assert not pool.take_ops()  # 4 free: still short
        pool.free(running.pop())
        pool.poll_fetches()
        (ops,) = pool.take_ops()
        assert len(ops.loads) == 3 and pool.num_free == 2

    def test_a_fetch_that_never_gets_room_is_given_up(self):
        clock = Clock()
        pool = make(num_blocks=4, clock=clock, fetch_wait_s=5, min_free_blocks=4)
        self._tier_of(pool, (1,))
        assert pool.fetch_async("req", [1], lambda i: toks(1)) is True
        clock.now = 6
        pool.poll_fetches()
        assert not pool.fetch_pending("req") and not pool.take_ops()
        assert pool.stats["fetch_wait_expired"] == 1 and balanced(pool)
        # Its slot is free to be recycled again.
        assert all(e.readers == 0 for e in pool._tier.values())

    def test_copies_in_hold_at_most_the_cap(self):
        pool = make(num_blocks=16, host_blocks=16, max_fetch_blocks=3)
        self._tier_of(pool, (1, 2, 3, 4))
        pool.fetch_async("a", [1, 2], lambda i: toks(i + 1))
        pool.fetch_async("b", [3, 4], lambda i: toks(i + 3))
        (first,) = pool.take_ops()
        assert len(first.loads) == 2 and pool.fetch_pending("b")
        pool.complete_ops(first.batch_id, True)
        pool.poll_fetches()  # lands a, which makes room under the cap for b
        pool.poll_fetches()
        (second,) = pool.take_ops()
        assert len(second.loads) == 2

    def test_one_fetch_larger_than_the_cap_still_runs_alone(self):
        pool = make(num_blocks=16, host_blocks=16, max_fetch_blocks=2)
        self._tier_of(pool, (1, 2, 3))
        pool.fetch_async("a", [1, 2, 3], lambda i: toks(i + 1))
        (ops,) = pool.take_ops()
        assert len(ops.loads) == 3

    def test_landed_blocks_stay_held_until_their_request_claims_them(self):
        clock = Clock()
        pool = make(num_blocks=8, clock=clock, landed_hold_s=2)
        self._tier_of(pool, (1, 2))
        pool.fetch_async("req", [1, 2], lambda i: toks(i + 1))
        (ops,) = pool.take_ops()
        pool.complete_ops(ops.batch_id, True)
        pool.poll_fetches()
        ids = [pool.lookup(1), pool.lookup(2)]
        # Indexed, and not on the free list: another request cannot evict them.
        assert all(pool.is_used(b) for b in ids) and pool.num_free == 6
        pool.claim_many(ids)  # the request is admitted
        pool.poll_fetches()
        assert all(pool.block(b).ref_count == 1 for b in ids)
        for b in ids:
            pool.free(b)
        assert not any(pool.is_used(b) for b in ids) and balanced(pool)
        assert not pool.take_ops()  # the tier has them already

    def test_landed_blocks_nobody_claims_are_let_go_after_the_hold(self):
        clock = Clock()
        pool = make(num_blocks=8, clock=clock, landed_hold_s=2)
        self._tier_of(pool, (1,))
        pool.fetch_async("req", [1], lambda i: toks(1))
        (ops,) = pool.take_ops()
        pool.complete_ops(ops.batch_id, True)
        pool.poll_fetches()
        pool.poll_fetches()
        assert pool.is_used(pool.lookup(1))
        clock.now = 3
        pool.poll_fetches()
        assert not pool.is_used(pool.lookup(1)) and balanced(pool)

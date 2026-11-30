# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The block manager over a pool with a host-memory tier.

The pool's own tests cover its bookkeeping. These hold the two together: a
prefix the pool evicted has to come back through the block manager's ordinary
hold (`shared_prefix_pending`), and once back, its walk and `allocate` must
treat the blocks exactly as retained ones.
"""

from atom.kv_transfer.pool.host_tier.pool import HostTierBlockPool
from atom.model_engine.block_manager import BlockManager
from tests.conftest import MockConfig


class _Connector:
    """The scheduler-side connector, as far as `make_block_pool` goes."""

    def __init__(self, host_blocks=64, **pool_args):
        self.host_blocks = host_blocks
        self.pool_args = pool_args
        self.pool: HostTierBlockPool | None = None

    def make_block_pool(self, config, num_blocks, **kwargs):
        self.pool = HostTierBlockPool(
            num_blocks, host_blocks=self.host_blocks, **self.pool_args, **kwargs
        )
        return self.pool


def _manager(num_blocks=8, **pool_args):
    cfg = MockConfig(
        num_kvcache_blocks=num_blocks, kv_cache_block_size=4, enable_prefix_caching=True
    )
    connector = _Connector(**pool_args)
    return BlockManager(cfg, kv_connector=connector), connector.pool


def _report(pool, ok=True):
    for ops in pool.take_ops():
        pool.complete_ops(ops.batch_id, ok)


def _finish_turn(bm, pool, seq_factory, tokens):
    """One request over `tokens`, hashed and released, its copies reported."""
    seq = seq_factory(tokens)
    bm.allocate(seq, bm.can_allocate(seq))
    bm.hash_blocks(seq, len(tokens))
    table = list(seq.block_table)
    bm.deallocate(seq)
    _report(pool)
    return table


def _evict_everything(bm, seq_factory, num_blocks=8):
    other = seq_factory(list(range(1000, 1000 + 4 * num_blocks)))
    bm.allocate(other, bm.can_allocate(other))
    bm.deallocate(other)


def test_a_retained_prefix_is_hit_without_the_tier(seq_factory):
    bm, pool = _manager()
    tokens = list(range(20))
    table = _finish_turn(bm, pool, seq_factory, tokens)
    assert pool.tier_blocks == 5

    seq = seq_factory(tokens)
    assert not bm.shared_prefix_pending(seq)  # all of it is still in the pool
    cached = bm.can_allocate(seq)
    bm.allocate(seq, cached)
    assert cached == 4 and list(seq.block_table[:4]) == table[:4]
    assert not pool.take_ops()


def test_an_evicted_prefix_is_held_for_then_claimed_like_a_retained_one(seq_factory):
    bm, pool = _manager()
    tokens = list(range(20))
    _finish_turn(bm, pool, seq_factory, tokens)
    _evict_everything(bm, seq_factory)
    assert pool.num_indexed == 0

    seq = seq_factory(tokens)
    assert bm.shared_prefix_pending(seq)
    (ops,) = pool.take_ops()
    # The last hash block is never matched by a walk, so it is not fetched.
    assert len(ops.loads) == 4
    assert bm.shared_prefix_pending(seq)  # still in flight
    pool.complete_ops(ops.batch_id, True)
    pool.poll_fetches()
    assert not bm.shared_prefix_pending(seq)

    cached = bm.can_allocate(seq)
    bm.allocate(seq, cached)
    assert cached == 4 and seq.num_cached_tokens == 16
    assert list(seq.block_table[:4]) == [b for b, _ in ops.loads]
    # And the turn after it extends the same chain.
    bm.hash_blocks(seq, len(tokens))
    bm.deallocate(seq)
    assert not pool.take_ops()  # every block of it is already in the tier


def test_a_partly_evicted_prefix_fetches_only_what_is_missing(seq_factory):
    bm, pool = _manager(num_blocks=12)
    tokens = list(range(20))
    table = _finish_turn(bm, pool, seq_factory, tokens)
    # Nine fresh blocks spend the seven vacant ones, then the two coldest
    # cached: the tail of the chain, which was released first.
    other = seq_factory(list(range(1000, 1036)))
    bm.allocate(other, bm.can_allocate(other))
    bm.deallocate(other)
    assert [pool.lookup(pool.block(b).hash) == b for b in table[:3]] == [True] * 3
    assert pool.num_indexed == 3

    seq = seq_factory(tokens)
    assert bm.shared_prefix_pending(seq)
    (ops,) = pool.take_ops()
    # Blocks 0-2 are in the pool and the last hash block is never matched,
    # so only block 3 of the chain is copied back.
    assert len(ops.loads) == 1
    pool.complete_ops(ops.batch_id, True)
    pool.poll_fetches()
    assert not bm.shared_prefix_pending(seq)
    cached = bm.can_allocate(seq)
    bm.allocate(seq, cached)
    assert cached == 4
    assert list(seq.block_table[:4]) == table[:3] + [ops.loads[0][0]]


def test_a_failed_fetch_leaves_the_request_to_receive_everything(seq_factory):
    bm, pool = _manager()
    tokens = list(range(20))
    _finish_turn(bm, pool, seq_factory, tokens)
    _evict_everything(bm, seq_factory)

    seq = seq_factory(tokens)
    assert bm.shared_prefix_pending(seq)
    _report(pool, ok=False)
    pool.poll_fetches()
    assert not bm.shared_prefix_pending(seq)
    assert bm.can_allocate(seq) == 0
    assert pool.num_free == pool.num_usable_blocks


# ── a P/D decode of a model with per-request state (Kimi-K3) ────────────────


def _stateful_manager(state_runtime=None, **overrides):
    from tests import test_state_checkpoint as sc

    connector = _Connector(host_blocks=256)
    cfg = sc.ckpt_config(num_kvcache_blocks=40, **overrides)
    bm = BlockManager(
        cfg,
        state_runtime=state_runtime or sc.DEFAULT_STATE_RUNTIME,
        kv_connector=connector,
    )
    return bm, connector.pool, sc


def _fill_and_release(bm, sc, first_token, num_tokens):
    """Unhashed content over `num_tokens`: what running requests spend."""
    seq = sc.stateful_seq(list(range(first_token, first_token + num_tokens)))
    hit = bm.can_allocate(seq)
    assert hit >= 0
    bm.allocate(seq, hit)
    bm.deallocate(seq)


def test_a_whole_state_receive_reuses_a_prefix_the_tier_brought_back():
    bm, pool, sc = _stateful_manager()
    tokens = list(range(40))
    first = sc.stateful_seq(tokens)
    sc.run_prompt(bm, first)
    bm.deallocate(first)
    _report(pool)
    assert pool.tier_blocks == 10
    # The pool hands every block out again.
    _fill_and_release(bm, sc, 5000, sc.BLOCK * pool.num_usable_blocks)
    assert pool.num_indexed == 0

    second = sc.pd_receive(tokens)
    assert bm.shared_prefix_pending(second)
    (ops,) = pool.take_ops()
    assert len(ops.loads) == 9
    pool.complete_ops(ops.batch_id, True)
    pool.poll_fetches()
    assert not bm.shared_prefix_pending(second)
    # The same answer as for a prefix that never left the pool
    # (`TestPdReceiveWithWholeState`): the full hit, and a fresh state slot for
    # the producer to write.
    assert bm.can_allocate(second) == 9
    bm.allocate(second, 9)
    assert second.num_cached_tokens == 9 * bm.hash_block_size
    assert second.state_fork_src == -1 and second.state_slot >= 0
    assert list(second.block_table[:9]) == [b for b, _ in ops.loads]


def test_page_backed_checkpoint_units_are_never_saved():
    from tests import test_state_checkpoint as sc

    bm, pool, _ = _stateful_manager(state_runtime=sc.PAGED_COPY_RUNTIME)
    first = sc.stateful_seq(list(range(40)))
    sc.run_prompt(bm, first)
    bm.deallocate(first)
    batches = pool.take_ops()
    saved = {b for ops in batches for b, _ in ops.saves}
    # Hashed prompt blocks only: a raw unit has no content hash to return under.
    assert saved and all(pool.block(b).hash != -1 for b in saved)
    for ops in batches:
        pool.complete_ops(ops.batch_id, True)
    assert pool.num_used + pool.num_free == pool.num_usable_blocks

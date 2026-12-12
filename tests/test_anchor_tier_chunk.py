"""`ATOM_SCHED_ANCHOR_TIER_CHUNK`: the prompt-end anchor (and the demand rung)
on the offload tier's chunk grid.

From ROCm/ATOM #4372 (`tests/test_queue_retention.py` there), plus the `multi`
composite a P/D producer with a CPU tier runs, which #4372 left unfloored.
"""

from conftest import MockConfig
from test_state_checkpoint import TestPromptEndAnchorTemplateMargin as _GridBase

from atom.model_engine.scheduler import Scheduler


class TestAnchorOnTierChunk:
    """`ATOM_SCHED_ANCHOR_TIER_CHUNK`: the prompt-end anchor on the tier's grid.

    The LMCache MP native-state tier stores a boundary only on its chunk grid,
    so an anchor between grid points never reaches the CPU tier.
    """

    def test_the_anchor_floors_to_the_tier_chunk(self):
        from test_state_checkpoint import (
            PROMPT,
            demand_config,
            make_block_manager,
            run_prompt_on_the_ladder,
        )
        from test_state_checkpoint import stateful_seq as sseq

        plain = make_block_manager(demand_config())
        first = sseq(PROMPT)
        run_prompt_on_the_ladder(plain, first)
        assert first.checkpoint_end_pos == 36  # 9 hash blocks of 4

        aligned = make_block_manager(demand_config())
        assert aligned.align_anchor_to_tier_chunk(8)
        second = sseq(PROMPT)
        run_prompt_on_the_ladder(aligned, second)
        assert second.checkpoint_end_pos == 32
        # and the next turn resumes from it
        third = sseq(PROMPT)
        assert aligned.can_allocate(third) == 8

    def test_only_a_coarser_multiple_of_the_hash_block_counts(self):
        from test_state_checkpoint import demand_config, make_block_manager

        bm = make_block_manager(demand_config())
        for chunk in (0, 4, 6, 2):
            assert not bm.align_anchor_to_tier_chunk(chunk)
        assert bm._anchor_chunk_tokens == 0

    def test_the_scheduler_takes_the_offload_connectors_chunk(self, monkeypatch):
        import types

        import atom.utils.forward_context as fc

        stub = types.SimpleNamespace(
            is_offload=True, chunk_size=8, make_block_pool=lambda *a, **k: None
        )
        monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: stub)
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        on = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert on.block_manager._anchor_chunk_tokens == 8
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "0")
        off = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert off.block_manager._anchor_chunk_tokens == 0


def test_the_scheduler_reads_the_chunk_behind_the_offload_shell(monkeypatch):
    """The offload shells report the base's `chunk_size = 0`; the tier's chunk
    is on the implementation behind `_impl` (an 11-26 run had the switch on
    and no anchor floored because of it)."""
    import types

    import atom.utils.forward_context as fc
    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
    from atom.kv_transfer.offload.mp.connector import LMCacheMPConnectorScheduler

    for cls in (LMCacheOffloadConnectorScheduler, LMCacheMPConnectorScheduler):

        def shell(config, cls=cls):  # the real shell, its implementation stubbed
            obj = cls.__new__(cls)
            obj._impl = types.SimpleNamespace(
                chunk_size=8, make_block_pool=lambda *a, **k: None
            )
            obj.bind_block_manager = lambda bm: None  # `_impl` is already set
            return obj

        assert shell(None).chunk_size == 0
        monkeypatch.setattr(fc, "get_kvconnector", lambda role, config: shell(config))
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        on = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert on.block_manager._anchor_chunk_tokens == 8, cls.__name__


def _offload_shell(chunk):
    """The real in-process LMCache offload shell, its implementation stubbed:
    `chunk_size` reads the base's 0, the tier's chunk sits on `_impl`."""
    import types

    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler

    obj = LMCacheOffloadConnectorScheduler.__new__(LMCacheOffloadConnectorScheduler)
    obj._impl = types.SimpleNamespace(
        chunk_size=chunk, make_block_pool=lambda *a, **k: None
    )
    obj.bind_block_manager = lambda bm: None
    return obj


def _multi(*subs):
    """A real `MultiConnectorScheduler` over `subs` (its __init__ builds subs
    from config, so it is skipped and the attributes it sets are set here)."""
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        MultiConnectorScheduler,
    )

    obj = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    obj._connectors = list(subs)
    obj.is_offload = any(getattr(c, "is_offload", False) for c in subs)
    return obj


class TestTierChunkThroughMulti:
    """A P/D producer with a CPU tier runs `multi` (mooncake + lmcache_offload).
    The composite's `chunk_size` forwards to the offload shell, which reads 0,
    so upstream #4372 warned and floored nothing there. The scheduler reads
    the chunk behind the shell inside the composite."""

    def _mooncake(self):
        import types

        return types.SimpleNamespace(
            is_offload=False,
            is_producer=True,
            chunk_size=0,
            make_block_pool=lambda *a, **k: None,
            bind_block_manager=lambda bm: None,
        )

    def test_multi_reads_zero_through_the_shell(self):
        multi = _multi(self._mooncake(), _offload_shell(8))
        assert multi.chunk_size == 0  # what #4372 read
        assert Scheduler._tier_chunk_tokens(multi) == 8

    def test_the_helper_on_each_connector_shape(self):
        import types

        assert Scheduler._tier_chunk_tokens(None) == 0
        assert Scheduler._tier_chunk_tokens(types.SimpleNamespace(chunk_size=8)) == 8
        assert Scheduler._tier_chunk_tokens(_offload_shell(16)) == 16
        assert Scheduler._tier_chunk_tokens(_multi(self._mooncake())) == 0

    def test_the_scheduler_floors_under_multi(self, monkeypatch):
        import atom.utils.forward_context as fc

        monkeypatch.setattr(
            fc,
            "get_kvconnector",
            lambda role, config: _multi(self._mooncake(), _offload_shell(8)),
        )
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        on = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert on.block_manager._anchor_chunk_tokens == 8
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "0")
        off = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert off.block_manager._anchor_chunk_tokens == 0

    def test_a_chunk_equal_to_the_hash_block_floors_nothing(self, monkeypatch):
        """Block 128 under DCP 8 hashes 1,024-token blocks, LMCache's chunk:
        every anchor is on the grid already, so the switch is a no-op."""
        import atom.utils.forward_context as fc

        monkeypatch.setattr(
            fc,
            "get_kvconnector",
            lambda role, config: _multi(self._mooncake(), _offload_shell(4)),
        )
        monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
        sched = Scheduler(MockConfig(enable_prefix_caching=True, kv_cache_block_size=4))
        assert sched.block_manager.hash_block_size == 4
        assert sched.block_manager._anchor_chunk_tokens == 0


class TestTierChunkFloorsTheDemandToo(_GridBase):
    """Main's grid contract (two forwards a turn, no demand cut above a
    floored anchor) with the floor from `ATOM_SCHED_ANCHOR_TIER_CHUNK`
    instead of the joint load."""

    def _grid_bm(self, interval=-1):
        self._monkeypatch.setenv("ATOM_STATE_CHECKPOINT_DEMAND", "1")
        bm = self._bm(interval=interval)
        assert bm._joint_chunk_tokens == 0
        assert bm.align_anchor_to_tier_chunk(self.CHUNK)
        return bm


for _name in [n for n in vars(_GridBase) if n.startswith("test_")]:
    if _name not in (
        "test_the_next_turn_cuts_no_demand_above_the_floored_anchor",
        "test_a_conversation_takes_two_forwards_a_turn",
        "test_the_next_turn_resumes_under_one_chunk_below_the_prompt_end",
    ):
        setattr(TestTierChunkFloorsTheDemandToo, _name, None)

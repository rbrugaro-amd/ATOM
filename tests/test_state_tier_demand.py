# SPDX-License-Identifier: MIT
"""ATOM_STATE_TIER_DEMAND (CPU only).

A prompt whose prefix LMCache holds but HBM lost (or never had, for a sibling
subagent after a shared header) finds no state image on a boundary the joint
load can serve (`no_rung_above_hbm`) and recomputes it whole. The HBM demand
rung cannot see that gap, so nothing ever stores an image there and every
later request over the same prefix recomputes it too. The tier demand places
the rung at the tier's chunk floor of that KV.
"""

import logging

import pytest
from test_state_checkpoint import PAGED_COPY_RUNTIME, ckpt_config, make_block_manager

from atom.model_engine.sequence import Sequence
from atom.model_engine.state_offload import StateOffloadIndex

BLOCK = 16
CHUNK = 4 * BLOCK
HEADER = 5 * CHUNK + 10  # a shared header, off the chunk grid


class TestStateTierDemand:
    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        for name in (
            "ATOM_STATE_TIER_DEMAND",
            "ATOM_TIER_LOOKUP_LOG",
            "OFFLOAD_STATE_SUPERSEDE",
            "ATOM_STATE_CHECKPOINT_END_MARGIN",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("ATOM_STATE_CHECKPOINT_DEMAND", "1")
        self._mp = monkeypatch
        self._next = iter(range(1000, 10**7))

    def _bm(self, *, tier_demand=True, log=False, supersede=0):
        if tier_demand:
            self._mp.setenv("ATOM_STATE_TIER_DEMAND", "1")
        if log:
            self._mp.setenv("ATOM_TIER_LOOKUP_LOG", "1")
        if supersede:
            self._mp.setenv("OFFLOAD_STATE_SUPERSEDE", str(supersede))
        bm = make_block_manager(
            ckpt_config(
                kv_cache_block_size=BLOCK,
                num_kvcache_blocks=600,
                max_num_batched_tokens=4096,
                max_model_len=4096,
                pool_entries={"state": 8},
                state_checkpoint_interval_tokens=-1,
                state_checkpoint_demand=True,
            ),
            state_runtime=PAGED_COPY_RUNTIME,
        )
        # The LMCache config is not importable here (as `_joint_bm` does).
        bm._joint_chunk_tokens = CHUNK
        index = StateOffloadIndex()
        bm.state_offload = index
        bm.paged_state_checkpoints.attach_offload(index)
        return bm, index

    def _fresh(self, n):
        return [next(self._next) for _ in range(n)]

    def _seq(self, tokens, tier_tokens):
        seq = Sequence(list(tokens), BLOCK, has_per_req_cache=True)
        # What the LMCache lookup answered: the header's whole chunks.
        seq.offload_joint.kv_prefix_tokens = tier_tokens
        return seq

    def _run(self, bm, seq):
        """Admit and prefill `seq` on the checkpoint cuts; returns where it
        resumed. Leaves it allocated."""
        hit = bm.can_allocate(seq)
        assert hit >= 0
        assert bm.allocate(seq, hit)
        resumed = seq.num_cached_tokens
        while seq.num_cached_tokens < seq.num_prompt_tokens:
            start = seq.num_cached_tokens
            target = bm.checkpoint_cut(seq, start, seq.num_prompt_tokens)
            chunk = (target or seq.num_prompt_tokens) - start
            bm.hash_blocks(seq, chunk, start_tokens=start)
            seq.num_cached_tokens = start + chunk
            bm.take_state_maintenance_ops()
            bm.complete_previous_state_batch()
        return resumed

    def _rung(self):
        return (HEADER // CHUNK) * CHUNK

    # ── Placement ──────────────────────────────────────────────────────────

    def test_off_by_default_the_tier_only_prefix_gets_no_rung(self):
        bm, _ = self._bm(tier_demand=False)
        header = self._fresh(HEADER)
        a = self._seq(header + self._fresh(100), self._rung())
        assert bm.can_allocate(a) == 0
        assert bm.joint_skips.get("no_rung_above_hbm") == 1, bm.joint_skips
        assert a.checkpoint_demand_pos == 0
        assert bm.tier_demands_recorded == 0

    def test_a_tier_only_prefix_gets_a_rung_at_its_chunk_floor(self):
        bm, _ = self._bm()
        header = self._fresh(HEADER)
        a = self._seq(header + self._fresh(100), self._rung())
        assert bm.can_allocate(a) == 0
        assert bm.joint_skips.get("no_rung_above_hbm") == 1, bm.joint_skips
        assert (a.checkpoint_demand_pos, a.checkpoint_demand_shared) == (
            self._rung(),
            True,
        )
        assert a.checkpoint_demand_pos % CHUNK == 0
        assert bm.checkpoint_funnel()["tier_demands_recorded"] == 1

    def test_counted_once_however_often_the_admission_is_retried(self):
        bm, _ = self._bm()
        a = self._seq(self._fresh(HEADER) + self._fresh(100), self._rung())
        for _ in range(4):
            assert bm.can_allocate(a) == 0
        assert a.checkpoint_demand_pos == self._rung()
        assert bm.tier_demands_recorded == 1

    def test_no_rung_where_the_tier_reaches_no_whole_chunk_past_hbm(self):
        bm, _ = self._bm()
        a = self._seq(self._fresh(HEADER) + self._fresh(100), CHUNK - BLOCK)
        bm.can_allocate(a)
        assert a.checkpoint_demand_pos == 0
        assert bm.tier_demands_recorded == 0

    def test_no_rung_that_leaves_the_final_forward_too_short(self):
        """Same `successor_room` rule as the prompt-end anchor."""
        bm, _ = self._bm()
        self._mp.setattr(bm, "min_final_prefill_rows", 2 * CHUNK)
        a = self._seq(self._fresh(HEADER) + self._fresh(40), self._rung())
        bm.can_allocate(a)
        assert a.checkpoint_demand_pos == 0

    # ── What it buys the next request over the prefix ────────────────────────

    def test_without_it_the_sibling_after_the_header_resumes_at_zero(self):
        bm, _ = self._bm(tier_demand=False)
        header = self._fresh(HEADER)
        self._run(bm, self._seq(header + self._fresh(100), self._rung()))
        b = self._seq(header + self._fresh(90), self._rung())
        assert self._run(bm, b) == 0

    def test_the_sibling_resumes_at_the_rung_from_hbm(self):
        bm, _ = self._bm()
        header = self._fresh(HEADER)
        self._run(bm, self._seq(header + self._fresh(100), self._rung()))
        b = self._seq(header + self._fresh(90), self._rung())
        assert self._run(bm, b) == self._rung()

    def test_the_sibling_resumes_at_the_rung_from_the_cpu_tier(self):
        """HBM lost both the header's KV and the rung's image; LMCache holds
        the KV and the CPU state tier the image: one joint boundary."""
        bm, index = self._bm()
        header = self._fresh(HEADER)
        a = self._seq(header + self._fresh(100), self._rung())
        self._run(bm, a)
        h = bm._chain_to(a, [], self._rung() // BLOCK)[-1]
        assert bm.paged_state_checkpoints.contains(h), "precondition: kept"
        victim = a.block_table[1]
        bm.deallocate(a)
        bm.kv.allocate(victim)  # evict one header block: the HBM walk stops
        bm.paged_state_checkpoints.unindex(h)
        index.note_stored(h)
        b = self._seq(header + self._fresh(90), self._rung())
        bm.can_allocate(b)
        assert b.offload_joint.boundary_tokens == self._rung(), bm.joint_skips
        assert bm.state_tier_boundaries == 1

    # ── OFFLOAD_STATE_SUPERSEDE ──────────────────────────────────────────

    def test_the_rung_is_filed_as_shared_so_supersede_keeps_it(self):
        bm, index = self._bm(supersede=1)
        header = self._fresh(HEADER)
        a = self._seq(header + self._fresh(100), self._rung())
        self._run(bm, a)
        rung = bm._chain_to(a, [], self._rung() // BLOCK)[-1]
        anchor = bm._chain_to(a, [], a.checkpoint_end_pos // BLOCK)[-1]
        assert rung in index._grid_hashes
        assert anchor not in index._grid_hashes

    # ── ATOM_TIER_LOOKUP_LOG ─────────────────────────────────────────────

    def test_the_lookup_log_names_the_tier_demand(self, caplog):
        bm, _ = self._bm(log=True)
        a = self._seq(self._fresh(HEADER) + self._fresh(100), self._rung())
        with caplog.at_level(logging.INFO, logger="atom"):
            bm.can_allocate(a)
        lines = [
            r.getMessage() for r in caplog.records if "[TIER-LOOKUP]" in r.getMessage()
        ]
        assert len(lines) == 1, lines
        line = lines[0]
        assert "outcome=no_rung_above_hbm" in line
        assert f"lmc={self._rung()} " in line and "hbm=0 " in line
        assert f"tier_demand={self._rung()}" in line

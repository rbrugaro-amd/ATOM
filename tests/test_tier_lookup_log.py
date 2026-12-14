# SPDX-License-Identifier: MIT
"""ATOM_TIER_LOOKUP_LOG (CPU only).

One `[TIER-LOOKUP]` line per committed admission: the HBM hit, the tier's KV
reach and the joint boundary or the reason there is none, so a run can count
its tier misses by reason per request.
"""

import logging

import pytest
from test_state_checkpoint import PAGED_COPY_RUNTIME, ckpt_config, make_block_manager

from atom.model_engine.sequence import Sequence
from atom.model_engine.state_offload import StateOffloadIndex

BLOCK = 16
CHUNK = 4 * BLOCK
HEADER = 5 * CHUNK + 10  # a shared header, off the chunk grid


class TestTierLookupLog:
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

    def _bm(self, *, log=False, supersede=0):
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

    def _rung(self):
        return (HEADER // CHUNK) * CHUNK

    # ── ATOM_TIER_LOOKUP_LOG ─────────────────────────────────────────────

    def test_one_line_per_admission_names_the_reason(self, caplog):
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
        assert "tier_demand=0" in line

    def test_a_kv_tier_miss_reads_lmc_zero(self, caplog):
        bm, _ = self._bm(log=True)
        a = self._seq(self._fresh(HEADER) + self._fresh(100), 0)
        with caplog.at_level(logging.INFO, logger="atom"):
            bm.can_allocate(a)
        (line,) = [
            r.getMessage() for r in caplog.records if "[TIER-LOOKUP]" in r.getMessage()
        ]
        assert "outcome=lmcache_within_hbm" in line and "lmc=0 " in line

    def test_silent_by_default(self, caplog):
        bm, _ = self._bm()
        a = self._seq(self._fresh(HEADER) + self._fresh(100), self._rung())
        with caplog.at_level(logging.INFO, logger="atom"):
            bm.can_allocate(a)
        assert not [r for r in caplog.records if "[TIER-LOOKUP]" in r.getMessage()]

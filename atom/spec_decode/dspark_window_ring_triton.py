# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The window ring's block-pass preparation in one launch.

`KimiK3DSparkGQASWAModel.prepare_ring_block` runs, per decode step,
`ring_block_slots`, the tag clear, `ring_window_avail` and `fill_ring_rows`
(`dspark_window_ring`): about 35 small int64 torch kernels, eager, between the
target's verify and the draft block. `prepare_ring_block_fused` writes the same
four results from one Triton program per block request
(``ATOM_K3_DSPARK_FUSED_RING_PREP``):

* ``slots`` -- the block rows' ring slots, -1 for pad rows;
* the tag plane -- -1 at those slots (the dump element where a row has none);
* ``row_tables`` / ``row_lens`` -- each block row's page table into its ring
  and key count, from the request's window availability.

The availability read sees every tag the torch sequence sees: a program
clears its own request's block rows, reads only its own request's ring, and
applies its own clear to what it read in registers. Real requests own distinct state slots. A pad row (slot
-1) reads slot 0's ring, as the torch sequence does, possibly mid-clear by
slot 0's own program -- but a pad row's table and length are overwritten by the
pad values whatever it reads, so its outputs do not depend on it.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# The batch split and the dump index change step to step; specializing on
# them would compile new variants mid-serving.
@triton.jit(do_not_specialize=["scheduled_bs", "dump"])
def _ring_block_prep_kernel(
    row_slots_ptr,  # [bs] int, -1 for none
    anchors_ptr,  # [bs] int
    block_pos_ptr,  # [bs, T] int
    slots_ptr,  # [bs, T] int64 out
    tag_ptr,  # tag plane, flat [state slots * R + 1] int32 (last = dump)
    row_tables_ptr,  # [>= bs * T, NCOL] int32 out
    row_lens_ptr,  # [>= bs * T] int32 out
    scheduled_bs,
    dump,
    stride_bp,
    stride_rt,
    T: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    E: tl.constexpr,
    PAGES: tl.constexpr,
    NCOL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.load(row_slots_ptr + b).to(tl.int64)
    a = tl.load(anchors_ptr + b).to(tl.int64)
    pad = (s < 0) | (b >= scheduled_bs)

    # ring_block_slots + the tag clear of the block rows
    o_t = tl.arange(0, BLOCK_T)
    m_t = o_t < T
    pos = tl.load(block_pos_ptr + b * stride_bp + o_t, mask=m_t, other=0).to(tl.int64)
    slot = tl.where(pad, -1, s * R + pos % R)
    tl.store(slots_ptr + b * T + o_t, slot, mask=m_t)
    tl.store(
        tag_ptr + tl.where(slot >= 0, slot, dump),
        tl.full([BLOCK_T], -1, tl.int32),
        mask=m_t,
    )

    # ring_window_avail: keys [anchor + 2 - W, anchor] that row 0 of the block reads
    lo = tl.maximum(a + 2 - W, 0)
    o_w = tl.arange(0, BLOCK_W)
    m_w = o_w < W - 1
    wpos = lo + o_w
    sc = tl.maximum(s, 0)
    have = tl.load(tag_ptr + sc * R + wpos % R, mask=m_w, other=0).to(tl.int64)
    # The torch sequence reads the tags after the clear above. Rather than
    # rely on this program's own stores being visible to its loads, apply the
    # clear in registers: a key whose ring cell is one of this request's
    # block rows reads -1.
    cleared = (wpos[:, None] % R == pos[None, :] % R) & m_t[None, :]
    cleared = tl.max(cleared.to(tl.int32), axis=1) > 0
    have = tl.where(cleared & (s >= 0) & (b < scheduled_bs), -1, have)
    missing = (have != wpos) & (wpos <= a) & m_w
    last_missing = tl.max(tl.where(missing, wpos, -1), axis=0)
    avail = tl.maximum(last_missing + 1, lo)

    # fill_ring_rows
    first = tl.maximum(pos - W + 1, 0)
    base = tl.where(avail > first, (avail + E - 1) // E, first // E)
    base = tl.minimum(base, pos // E)
    lens = tl.where(pad, 1, pos - base * E + 1)
    row = b * T + o_t
    tl.store(row_lens_ptr + row, lens.to(tl.int32), mask=m_t)
    o_c = tl.arange(0, BLOCK_C)
    m_c = o_c < NCOL
    tab = sc * PAGES + (base[:, None] + o_c[None, :]) % PAGES
    tab = tl.where(pad, 0, tab)
    tl.store(
        row_tables_ptr + row[:, None] * stride_rt + o_c[None, :],
        tab.to(tl.int32),
        mask=m_t[:, None] & m_c[None, :],
    )


def prepare_ring_block_fused(
    row_slots: torch.Tensor,  # [bs]
    anchors: torch.Tensor,  # [bs]
    block_positions: torch.Tensor,  # [bs, T]
    slots: torch.Tensor,  # [bs, T] int64 out
    scheduled_bs: int,
    tag_store: torch.Tensor,  # flat tag plane, one dump element past the tags
    ring_tokens: int,
    window: int,
    page_tokens: int,
    pages: int,
    row_tables: torch.Tensor,  # [>= bs * T, NCOL] int32 out
    row_lens: torch.Tensor,  # [>= bs * T] int32 out
) -> None:
    """`ring_block_slots` + tag clear + `ring_window_avail` + `fill_ring_rows`
    in one launch; the same values (`tests/test_dspark_window_ring_fused.py`)."""
    bs, T = block_positions.shape
    if bs == 0:
        return
    assert block_positions.stride(1) == 1 and slots.is_contiguous()
    assert tag_store.dim() == 1 and tag_store.dtype == torch.int32
    assert row_tables.stride(1) == 1 and row_lens.is_contiguous()
    ncol = row_tables.shape[1]
    _ring_block_prep_kernel[(bs,)](
        row_slots,
        anchors,
        block_positions,
        slots,
        tag_store,
        row_tables,
        row_lens,
        scheduled_bs,
        tag_store.shape[0] - 1,
        block_positions.stride(0),
        row_tables.stride(0),
        T=T,
        R=ring_tokens,
        W=window,
        E=page_tokens,
        PAGES=pages,
        NCOL=ncol,
        BLOCK_T=triton.next_power_of_2(T),
        BLOCK_W=triton.next_power_of_2(max(window - 1, 1)),
        BLOCK_C=triton.next_power_of_2(ncol),
        num_warps=4,
    )

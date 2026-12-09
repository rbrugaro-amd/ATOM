# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_K3_DSPARK_FUSED_RING_PREP: the one-launch ring block preparation writes
what the torch sequence of `prepare_ring_block` writes."""

import pytest
import torch

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

from atom.spec_decode import dspark_window_ring as m
from atom.spec_decode.dspark_window_ring_triton import prepare_ring_block_fused


def _reference(row_slots, anchors, block_positions, slots, sched, tag_store, R, W, E, pages, tables, lens):
    """`KimiK3DSparkGQA.prepare_ring_block`'s unfused body."""
    num_slots = (tag_store.shape[0] - 1) // R
    tags = tag_store[: num_slots * R].view(num_slots, R)
    m.ring_block_slots(row_slots, block_positions, sched, R, slots)
    dump = tag_store.shape[0] - 1
    tag_store.index_fill_(0, torch.where(slots >= 0, slots, dump).view(-1), -1)
    avail = m.ring_window_avail(tags, row_slots, anchors, W)
    m.fill_ring_rows(row_slots, block_positions, avail, sched, W, E, pages, tables, lens)


def _case(bs, sched, T, W, E, lookahead, num_slots, seed, slotless=()):
    g = torch.Generator().manual_seed(seed)
    R = m._cdiv(max(W + lookahead + E, W + 2 * (lookahead - 1)), E) * E
    pages = R // E
    ncol = m.window_table_cols(W, E)
    perm = torch.randperm(num_slots, generator=g)[:bs]
    row_slots = perm.to(torch.int32)
    for i in slotless:
        row_slots[i] = -1
    anchors = torch.randint(0, 3 * R, (bs,), generator=g)
    anchors[0] = 3  # a context shorter than the window
    block_positions = anchors.view(-1, 1) + torch.arange(1, T + 1)
    # tags: mostly the positions the ring should hold, with holes and stale rows
    tags = torch.full((num_slots, R), -1, dtype=torch.int32)
    for b in range(bs):
        s = int(row_slots[b])
        if s < 0:
            continue
        a = int(anchors[b])
        for p in range(max(0, a + 1 - R + T + 2), a + 1):
            tags[s, p % R] = p
        holes = torch.randint(0, R, (3,), generator=g)
        tags[s, holes] = torch.where(torch.rand(3, generator=g) < 0.5, -1, 7).to(torch.int32)
    tag_store = torch.cat([tags.view(-1), torch.tensor([5], dtype=torch.int32)])
    dev = "cuda"
    to = lambda t: t.to(dev)
    return dict(
        row_slots=to(row_slots), anchors=to(anchors), block_positions=to(block_positions),
        sched=sched, tag_store=to(tag_store), R=R, W=W, E=E, pages=pages, ncol=ncol,
    )


def _run(c, fused):
    bs, T = c["block_positions"].shape
    slots = torch.full((bs, T), 99, dtype=torch.int64, device="cuda")
    tables = torch.full((bs * T + 3, c["ncol"]), 77, dtype=torch.int32, device="cuda")
    lens = torch.full((bs * T + 3,), 77, dtype=torch.int32, device="cuda")
    tag_store = c["tag_store"].clone()
    if fused:
        prepare_ring_block_fused(
            c["row_slots"], c["anchors"], c["block_positions"], slots, c["sched"],
            tag_store, c["R"], c["W"], c["E"], c["pages"], tables, lens,
        )
    else:
        _reference(
            c["row_slots"], c["anchors"], c["block_positions"], slots, c["sched"],
            tag_store, c["R"], c["W"], c["E"], c["pages"], tables, lens,
        )
    return slots, tag_store, tables, lens


@pytest.mark.parametrize(
    "bs,sched,T,W,E,slotless",
    [
        (1, 1, 4, 2048, 64, ()),  # Kimi-K3.1 released draft geometry
        (2, 2, 4, 2048, 64, ()),
        (8, 5, 4, 2048, 64, (1,)),  # pad tail + a slotless row
        (16, 16, 4, 2048, 64, (3, 9)),
        (8, 8, 5, 10, 4, ()),  # tiny window: block rows alias the window's cells
        (6, 4, 3, 17, 8, (0,)),
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fused_matches_the_torch_sequence(bs, sched, T, W, E, slotless, seed):
    c = _case(bs, sched, T, W, E, lookahead=T + 1, num_slots=max(2 * bs, 4), seed=seed, slotless=slotless)
    want = _run(c, fused=False)
    got = _run(c, fused=True)
    for name, g, w in zip(("slots", "tags", "tables", "lens"), got, want):
        assert torch.equal(g, w), name


def test_flag_is_off_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_K3_DSPARK_FUSED_RING_PREP", raising=False)
    assert envs.ATOM_K3_DSPARK_FUSED_RING_PREP is False

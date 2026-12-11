# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_K3_MONO_ROUTE_STATS``: the distinct experts per (width, layer) are
read from K2's route pairs as K2 lays them out, and the switch is off by
default. CPU only: the recorder is plain tensor ops."""

import json

import torch

from atom.models.kimi_k3.mono import route_stats as rs
from atom.models.kimi_k3.mono.kernels.stages import moe as k2b
from atom.utils import envs

TOPK, E = k2b.TOPK, k2b.E


def _scratch(routes, offset, tag=129):
    """A scratch holding ``routes`` ([rows, TOPK] expert ids) as K2's route
    region at byte ``offset``: (value, tag) pairs, token t's ids at pairs
    t 2 TOPK + k and its weights at t 2 TOPK + TOPK + k."""
    rows = routes.shape[0]
    pairs = torch.zeros(rows, 2 * TOPK, 2, dtype=torch.int32)
    pairs[:, :TOPK, 0] = routes
    pairs[:, TOPK:, 0] = torch.tensor(0.0625).view(torch.int32)
    pairs[..., 1] = tag
    out = torch.zeros(offset + pairs.numel() * 4 + 64, dtype=torch.uint8)
    out[offset : offset + pairs.numel() * 4] = pairs.view(-1).view(torch.uint8)
    return out


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_MONO_ROUTE_STATS", raising=False)
    assert envs.ATOM_K3_MONO_ROUTE_STATS == ""


def test_distinct_experts_per_width_and_layer():
    g = torch.Generator().manual_seed(0)
    stats = rs.RouteStats("unused", [1, 2, 4], 80, "cpu")
    # 5 rows; layer 1: every row picks the same 16; layer 2: disjoint picks;
    # layer 4: random top-16 of 896
    same = torch.arange(TOPK).repeat(5, 1)
    disjoint = torch.arange(5 * TOPK).view(5, TOPK)
    rand = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(5)])
    for _ in range(3):
        stats.record(1, 5, _scratch(same, 256), 256)
        stats.record(2, 5, _scratch(disjoint, 8), 8)
        stats.record(4, 5, _scratch(rand, 0), 0)
        stats.end_step(5)
    want4 = len(set(rand.view(-1).tolist()))
    assert stats.steps[5] == 3 and stats.steps.sum() == 3
    assert stats.sums[5, 1] == 3 * TOPK
    assert stats.sums[5, 2] == 3 * 5 * TOPK
    assert stats.sums[5, 4] == 3 * want4
    # layers K2 does not run on stay out of the mean
    assert stats.sums[5, 0] == 0 and stats.sums[5, 3] == 0
    got = rs.summarize(stats.sums, stats.steps)
    assert list(got) == ["5"]
    assert got["5"]["steps"] == 3
    assert got["5"]["per_layer"][1] == TOPK
    assert got["5"]["mean_distinct"] == round((TOPK + 5 * TOPK + want4) / 3, 1)


def test_a_layer_mask_is_cleared_each_step():
    stats = rs.RouteStats("unused", [0], 16, "cpu")
    stats.record(0, 1, _scratch(torch.arange(TOPK).view(1, TOPK), 0), 0)
    stats.end_step(1)
    stats.record(0, 1, _scratch(torch.arange(TOPK, 2 * TOPK).view(1, TOPK), 0), 0)
    stats.end_step(1)
    assert stats.sums[1, 0] == 2 * TOPK


def test_ids_are_clamped_as_k2_reads_them():
    stats = rs.RouteStats("unused", [0], 16, "cpu")
    ids = torch.full((1, TOPK), E + 7, dtype=torch.int32)
    ids[0, 0] = -3
    stats.record(0, 1, _scratch(ids, 0), 0)
    stats.end_step(1)
    assert stats.sums[1, 0] == 2  # experts 0 and E - 1


def test_write_summary(tmp_path):
    stats = rs.RouteStats("unused", [0], 16, "cpu")
    stats.record(0, 2, _scratch(torch.arange(2 * TOPK).view(2, TOPK), 0), 0)
    stats.end_step(2)
    path = str(tmp_path / "rs.json")
    rs.write_summary(path, stats.sums, stats.steps)
    with open(path) as f:
        got = json.load(f)
    assert got["widths"]["2"]["mean_distinct"] == 2 * TOPK


def test_sampled_layers_only():
    stats = rs.RouteStats("unused", [3, 7], 16, "cpu")
    assert stats.samples(3) and stats.samples(7) and not stats.samples(5)
    stats.record(3, 1, _scratch(torch.arange(TOPK).view(1, TOPK), 0), 0)
    stats.record(7, 1, _scratch(torch.arange(TOPK).view(1, TOPK), 0), 0)
    stats.end_step(1)
    assert stats.sums[1].tolist() == [0, 0, 0, TOPK, 0, 0, 0, TOPK]

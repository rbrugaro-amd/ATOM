# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_KIMI_KDA_ONORM_FUSION: the fused KDA decode / verify kernel's output
norm + per-token FP8 quant epilogue against the launch it replaces,
`rmsnorm_gated`'s per-token quant of the same bf16 rows. Same codes, same
scales; the kernel's other outputs unchanged."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from atom.model_ops.fla_ops.replayssm import kda_onorm_counts
from atom.model_ops.kimi_k3.activations import _rmsnorm_gated_per_token_quant

from . import test_replayssm_kda_fused_gpu as base
from .test_replayssm_kda_fused_gpu import (
    DEV,
    HV,
    LP,
    SCENES,
    D,
    make_inputs,
    run_fused,
    step_args,
)

FP8 = torch.float8_e4m3fn
GATE_COL = 3 * LP
EPS = 1e-6


def onorm_args(inp, T):
    torch.manual_seed(7)
    w = (torch.rand(D, device=DEV) + 0.5).float()
    gate = inp["fused"][:, GATE_COL : GATE_COL + LP]
    y = torch.full((T, LP), float("nan"), device=DEV).to(FP8)
    ys = torch.full((T, 1), float("nan"), device=DEV)
    return (w, gate, EPS, y, ys, kda_onorm_counts(torch.device(DEV)))


def unfused_norm(o, onorm):
    w, gate, eps = onorm[:3]
    T = o.shape[0]
    return _rmsnorm_gated_per_token_quant(o, w, gate.view(T, HV, D), eps, FP8)


def run(inp, a, onorm, o):
    from atom.model_ops.fla_ops import replayssm

    orig = replayssm.replayssm_kda_fused_update

    def with_onorm(*args, **kw):
        return orig(*args, onorm=onorm, **kw)

    base.replayssm_kda_fused_update = with_onorm
    try:
        return run_fused(inp, a, o)
    finally:
        base.replayssm_kda_fused_update = orig


@pytest.mark.parametrize("scene", list(SCENES))
@pytest.mark.parametrize("graph", [False, True])
def test_onorm_epilogue_matches_the_norm_launch(scene, graph):
    lens, accepted, write_pos, fork = SCENES[scene]
    inp = make_inputs(lens, write_pos)
    a = step_args(lens, accepted, fork)
    T = sum(lens)
    out_plain = torch.empty(T, HV, D, device=DEV, dtype=torch.bfloat16)
    want_o, want_state = run_fused(inp, a, out_plain)
    want_y, want_s = unfused_norm(want_o, onorm_args(inp, T))

    onorm = onorm_args(inp, T)
    out = torch.empty_like(out_plain)
    got_o, got_state = run(inp, a, onorm, out)
    if graph:
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            got_o, got_state = run(inp, a, onorm, out)
        for _ in range(3):
            onorm[3].fill_(float("nan"))
            onorm[4].fill_(float("nan"))
            g.replay()
        torch.cuda.synchronize()
    assert torch.equal(got_o, want_o)
    for name in want_state:
        assert torch.equal(got_state[name], want_state[name]), name
    y, ys = onorm[3], onorm[4]
    assert torch.equal(ys, want_s)
    assert torch.equal(y.view(torch.uint8), want_y.view(torch.uint8))
    # Every sequence's counter is back at zero for the next layer.
    assert not onorm[5].any()


def test_padded_sequence_gets_zero_codes_and_scale():
    lens, accepted, write_pos, fork = SCENES["T20_fork_some_none"]
    inp = make_inputs(lens, write_pos)
    a = step_args(lens, accepted, fork)
    pad = len(lens) - 1
    a["slot_idx"] = a["slot_idx"].clone()
    a["slot_idx"][pad] = -1
    T = sum(lens)
    onorm = onorm_args(inp, T)
    o, _ = run(inp, a, onorm, None)
    want_y, want_s = unfused_norm(o, onorm)
    rows = slice(sum(lens[:pad]), T)
    assert not onorm[3][rows].view(torch.uint8).any()
    assert not onorm[4][rows].any()
    assert torch.equal(onorm[4], want_s)
    assert torch.equal(onorm[3].view(torch.uint8), want_y.view(torch.uint8))
    assert not onorm[5].any()


def test_many_launches_in_a_row_keep_the_counters_consistent():
    """Back-to-back launches (one per layer) share the counters."""
    lens, accepted, write_pos, fork = SCENES["T32_all_accepted"]
    inp = make_inputs(lens, write_pos)
    a = step_args(lens, accepted, fork)
    T = sum(lens)
    want_o, _ = run_fused(inp, a)
    want_y, want_s = unfused_norm(want_o, onorm_args(inp, T))
    outs = []
    for _ in range(16):
        onorm = onorm_args(inp, T)
        run(inp, a, onorm, None)
        outs.append(onorm)
    torch.cuda.synchronize()
    for onorm in outs:
        assert torch.equal(onorm[4], want_s)
        assert torch.equal(onorm[3].view(torch.uint8), want_y.view(torch.uint8))

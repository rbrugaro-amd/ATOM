# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1 with an FP8 in_proj and a bf16 f_b (``KdaPreBuild.fb_bf16``) is its
all-FP8 twin with f_b's plane widened.

A deployment that excludes ``f_b_proj`` alone from the online quant holds
in_proj per-token FP8 and f_b bf16. The ``fb_bf16`` build reads f_b plain
(``fb_loads`` / ``fb_offset``'s bf16 branch) and applies no f_b scale; the
rest of the build is the ``w8`` one. So on an f_b whose values are E4M3 values
(exact in bf16), launched against the all-FP8 build holding the same values in
the preshuffled plane with unit row scales, everything K1 writes must be
bit-equal: the f_b MFMA sees the same bf16 operands, and a unit scale is exact.
"""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("flydsl", reason="K1 is a FlyDSL kernel")
pytest.importorskip("aiter", reason="K1 launches through aiter's FlyDSL shim")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("K1 is gfx950 code", allow_module_level=True)

from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.uncached import uncached_bytes
from atom.mono.weights.packing import pack_ptpc_fp8

NB = 2  # AttnRes block sources
SL = k1.CONV_W - 1 + 7  # the conv window of a 7-token DSpark deployment
CUDA = {"device": "cuda"}
FP8 = torch.float8_e4m3fn


def _fp8(rows, cols, g, scale):
    """A random E4M3 matrix."""
    return (torch.randn(rows, cols, generator=g, **CUDA) * scale).to(FP8)


def _case(requests, qlen, seed=0):
    g = torch.Generator(**CUDA).manual_seed(seed)

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, **CUDA) * scale).to(dtype)

    s = requests * qlen
    slots = s + requests + 2
    table = torch.randperm(slots, generator=g, **CUDA).int()[:s].view(requests, qlen)
    accepted = torch.randint(1, qlen + 1, (requests,), generator=g, **CUDA).int()
    written = {
        "prefix": randn(s, k1.HIDDEN),
        "delta": randn(s, k1.HIDDEN, scale=0.5),
        "blocks": randn(s, NB, k1.HIDDEN),
        "conv_st": randn(slots, SL, k1.QKV, scale=0.5).transpose(1, 2),
        "core": torch.zeros(s, k1.PROJ, dtype=torch.bfloat16, **CUDA),
        "rstate": randn(slots, k1.NH, k1.HD, k1.HD, scale=0.5, dtype=torch.float32),
    }
    # in_proj as the production ptpc GEMM holds it: rows padded to 16, a row
    # scale each (the padded rows zero)
    w_in = torch.zeros(k1.NPROJ, k1.HIDDEN, dtype=FP8, **CUDA)
    w_in[: k1.FUSED] = _fp8(k1.FUSED, k1.HIDDEN, g, 2.0)
    fb = _fp8(k1.PROJ, k1.HD, g, 2.0)
    weights = {
        "ares_nw": 1 + randn(k1.HIDDEN, scale=0.1),
        "ares_qk": randn(k1.HIDDEN, scale=0.05),
        "in_nw": 1 + randn(k1.HIDDEN, scale=0.1),
        "w_in": pack_ptpc_fp8(w_in),
        "w_in_s": torch.rand(k1.NPROJ, generator=g, **CUDA) * 0.01 + 0.002,
        "fb_fp8": pack_ptpc_fp8(fb),
        "fb_ones": torch.ones(k1.PROJ, **CUDA),
        "fb_bf16": fb.to(torch.bfloat16).contiguous(),
        "conv_w": randn(k1.QKV, k1.CONV_W, scale=0.3, dtype=torch.float32),
        "a_log": torch.empty(k1.NH, **CUDA).uniform_(0.0, 2.7, generator=g),
        "dt_bias": randn(k1.PROJ, scale=0.5, dtype=torch.float32),
        "on_w": 1 + randn(k1.HD, scale=0.1, dtype=torch.float32),
    }
    key = k1.KdaPreBuild(
        tokens=s,
        qlen=qlen,
        nblocks=NB,
        delta=True,
        state_len=SL,
        w8=True,
        **k1.gemv_staging(s),
    )
    return key, weights, written, {"table": table, "accepted": accepted}


def _launch(key, weights, written, reads, fb_bf16: bool) -> dict:
    key = replace(key, fb_bf16=fb_bf16)
    out = {name: t.clone() for name, t in written.items()}
    w, p = weights, torch.Tensor.data_ptr
    scratch = uncached_bytes(-(-k1.scratch_bytes(key) // 16) * 16, out["core"].device)
    plain = uncached_bytes(k1.plain_bytes(key), out["core"].device)
    blocks, conv, rstate = out["blocks"], out["conv_st"], out["rstate"]
    w_fb, w_fb_s = (w["fb_bf16"], 0) if fb_bf16 else (w["fb_fp8"], p(w["fb_ones"]))
    args = k1.ABI.pack({
        "prefix": p(out["prefix"]), "delta": p(out["delta"]), "blocks": p(blocks),
        "blk_sm": blocks.stride(0), "blk_sr": blocks.stride(1),
        "ares_nw": p(w["ares_nw"]), "ares_qk": p(w["ares_qk"]),
        "in_nw": p(w["in_nw"]), "w_in": p(w["w_in"]), "w_fb": p(w_fb),
        "w_in_s": p(w["w_in_s"]), "w_fb_s": w_fb_s,
        "conv_w": p(w["conv_w"]), "conv_st": p(conv),
        "cs_seq": conv.stride(0), "cs_dim": conv.stride(1), "cs_tok": conv.stride(2),
        "a_log": p(w["a_log"]), "dt_bias": p(w["dt_bias"]), "on_w": p(w["on_w"]),
        "rstate": p(rstate), "rs_seq": rstate.stride(0),
        "st_idx": p(reads["table"]), "st_stride": reads["table"].stride(0),
        "num_acc": p(reads["accepted"]), "replay": 0,
        "core_out": p(out["core"]), "x_dbg": 0, "proj_dbg": 0,
        "scratch": p(scratch), "plain": p(plain), "layer": 1, "tl": 0,
    })  # fmt: skip
    _run_compiled(k1.build(key), *args, torch.cuda.current_stream())
    torch.cuda.synchronize()
    return out


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize(
    ("requests", "qlen"), [(4, 1), (2, 5), (4, 8)], ids=["decode", "verify5", "verify8"]
)
def test_a_bf16_fb_is_the_fp8_build_on_its_widened_plane(requests, qlen):
    key, weights, written, reads = _case(requests, qlen)
    assert not k1.lds_refusal(replace(key, fb_bf16=True))
    bf16 = _launch(key, weights, written, reads, fb_bf16=True)
    fp8 = _launch(key, weights, written, reads, fb_bf16=False)
    for name in written:
        assert torch.equal(_bits(bf16[name]), _bits(fp8[name])), name
    # the step ran: the core and the states moved
    assert bf16["core"].abs().sum() > 0
    assert not torch.equal(bf16["rstate"], written["rstate"])

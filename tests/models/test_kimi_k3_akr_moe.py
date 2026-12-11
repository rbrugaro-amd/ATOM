# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_K3_AKR_MOE`` (kimi_k3/akr_moe.py): off by default, its row cap, and --
on a gfx950 GPU with amd_kernels importable -- that the routed experts' weights
ATOM's Mxfp4MoEMethod preshuffles are byte for byte the layout the amd_kernels
experts entry reads (its own ``MoeWeights.from_checkpoint`` shuffles)."""

import pytest
import torch

from atom.models.kimi_k3 import akr_moe


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_AKR_MOE", raising=False)
    assert not akr_moe.enabled()

    class Block:
        prefix = "model.layers.3.block_sparse_moe"

    assert akr_moe.layer_chain(Block()) is None


@pytest.mark.parametrize(
    ("raw", "rows"), [(None, 192), ("128", 128), ("0", 1), ("500", 192), ("x", 192)]
)
def test_max_rows(monkeypatch, raw, rows):
    if raw is None:
        monkeypatch.delenv("ATOM_K3_AKR_MOE_MAX_M", raising=False)
    else:
        monkeypatch.setenv("ATOM_K3_AKR_MOE_MAX_M", raw)
    assert akr_moe.max_rows() == rows


def _gpu_with_amd_kernels():
    if not torch.cuda.is_available():
        return False
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return False
    try:
        import amd_kernels.moe.mxfp4_h3584_i3072_e896_top16  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _gpu_with_amd_kernels(), reason="gfx950 + amd_kernels")
def test_atom_mxfp4_preshuffle_is_the_amd_kernels_layout():
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight
    from amd_kernels.moe.mxfp4_h3584_i3072_e896_top16.host import MoeWeights

    E, I2, H = 896, 768, 3584
    g = torch.Generator(device="cuda").manual_seed(0)

    def u8(*shape, lo=0, hi=256):
        return torch.randint(
            lo, hi, shape, generator=g, dtype=torch.uint8, device="cuda"
        )

    w13, s13 = u8(E, I2, H // 2), u8(E, I2, H // 32, lo=118, hi=124)
    w2, s2 = u8(E, H, I2 // 4), u8(E, H, 12, lo=118, hi=124)
    ref = MoeWeights.from_checkpoint(w13, s13, w2, s2)
    fp4 = torch.float4_e2m1fn_x2
    # Mxfp4MoEMethod.process_weights_after_loading, the FlyDSL fused_moe path
    flat = {"experts_cnt": E, "is_guinterleave": False}
    a13 = moe_shuffle_weight(w13.view(fp4), gate_up=True, **flat)
    a2 = moe_shuffle_weight(w2.view(fp4), gate_up=False, **flat)
    as13 = moe_shuffle_scale(s13.reshape(-1, s13.shape[-1]), E, False, gate_up=True)
    as2 = moe_shuffle_scale(s2.reshape(-1, s2.shape[-1]), E, False, gate_up=False)
    got = MoeWeights.from_shuffled(a13, as13, a2, as2)
    for name in ("w13", "s13", "w2", "s2"):
        assert torch.equal(getattr(ref, name), getattr(got, name)), name

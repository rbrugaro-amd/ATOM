# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_K3_DSPARK_CTX_KV_FUSED`` (model_ops/triton_dspark_ctx_kv.py): the plan
admits only one pool's evenly spaced views, and -- on a GPU -- the one launch
writes what the per-layer path (k_norm, aiter RoPE, clamp,
``reshape_and_cache_flash``) writes into a DSpark window ring."""

import pytest
import torch

from atom.model_ops import triton_dspark_ctx_kv as ctx
from atom.utils import envs

# the K3.1 draft: 5 layers, 2 KV heads a rank, head_dim 64; the ring: 64-token pages
L, H, D, PAGE, SLOTS, PAGES = 5, 2, 64, 64, 3, 2


def _ring(device="cpu", dtype=torch.float8_e4m3fn, D=D):
    """`DSparkWindowRing.kv_page_view`'s views: K and V planes per layer."""
    kv = torch.zeros(2 * L, SLOTS, PAGES * PAGE * H * D, dtype=dtype, device=device)
    shape = (SLOTS * PAGES, PAGE, H, D)
    return kv, [(kv[2 * i].view(shape), kv[2 * i + 1].view(shape)) for i in range(L)]


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_DSPARK_CTX_KV_FUSED", raising=False)
    assert not envs.ATOM_K3_DSPARK_CTX_KV_FUSED


def test_plan_of_a_ring():
    kv, caches = _ring()
    plan = ctx.ctx_kv_plan(caches)
    assert plan is not None
    assert (plan.num_layers, plan.num_kv_heads, plan.head_dim, plan.page) == (
        L,
        H,
        D,
        PAGE,
    )
    plane = kv[0].numel()
    assert plan.k_step == plan.v_step == 2 * plane
    assert plan.v0.data_ptr() - plan.k0.data_ptr() == plane


def test_plan_refuses_what_one_launch_cannot_address():
    _, caches = _ring()
    assert ctx.ctx_kv_plan([caches[0], caches[2], caches[1]]) is None  # uneven
    _, other = _ring()
    assert ctx.ctx_kv_plan(caches[:2] + other[2:3]) is None  # another pool
    _, raw = _ring(dtype=torch.uint8)
    assert ctx.ctx_kv_plan(raw) is None  # an integer view would cast, not convert
    assert ctx.ctx_kv_plan([]) is None
    empty = torch.tensor([])
    assert ctx.ctx_kv_plan([(empty, empty)]) is None  # unbound


def _gpu():
    return (
        torch.cuda.is_available()
        and "gfx9" in torch.cuda.get_device_properties(0).gcnArchName
    )


@pytest.mark.skipif(not _gpu(), reason="needs a ROCm GPU with aiter")
@pytest.mark.parametrize("D", [64, 128])
def test_one_launch_matches_the_per_layer_writes(D):
    import aiter
    from aiter.rotary_embedding import get_rope

    torch.manual_seed(0)
    dev = "cuda"
    n, eps, max_pos = 37, 1e-6, 4096
    kv = (torch.randn(n, L * 2 * H * D, device=dev) * 3).to(torch.bfloat16)
    kv[:, ::97] *= 400  # past the FP8 range: the clamp
    w = (1 + 0.2 * torch.randn(L, D, device=dev)).to(torch.bfloat16)
    positions = torch.randint(0, max_pos, (n,), device=dev)
    slots = torch.randperm(SLOTS * PAGES * PAGE, device=dev)[:n]
    slots[::7] = -1
    rope = get_rope(
        D,
        rotary_dim=D,
        max_position=max_pos,
        base=10000,
        is_neox_style=True,
        dtype=torch.bfloat16,
    ).to(dev)
    scale = torch.ones(1, device=dev)

    _, ref = _ring(dev, D=D)
    fmax = torch.finfo(torch.float8_e4m3fn).max
    for i, (kc, vc) in enumerate(ref):
        k = kv[:, i * 2 * H * D : i * 2 * H * D + H * D].contiguous()
        v = kv[:, i * 2 * H * D + H * D : (i + 1) * 2 * H * D].contiguous()
        kf = k.view(-1, D).float()
        kf = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps) * w[i].float()
        k = kf.to(torch.bfloat16).view(n, H * D)
        k = rope(positions, k)
        k, v = k.clamp(-fmax, fmax), v.clamp(-fmax, fmax)
        aiter.reshape_and_cache_flash(
            k.view(-1, H, D), v.view(-1, H, D), kc, vc, slots, "fp8", scale, scale
        )

    _, out = _ring(dev, D=D)
    plan = ctx.ctx_kv_plan(out)
    cos = rope.cos_cache.view(rope.cos_cache.shape[0], -1)
    sin = rope.sin_cache.view(rope.sin_cache.shape[0], -1)
    ctx.triton_ctx_kv_norm_rope_cache(
        kv, positions, slots, w.float().contiguous(), cos, sin, eps, scale, scale, plan
    )
    torch.cuda.synchronize()
    for (rk, rv), (ok, ov) in zip(ref, out):
        for r, o in ((rk, ok), (rv, ov)):
            rf, of = r.float(), o.float()
            # same bytes but for rare one-ulp roundings of the norm's reduction
            assert (r.view(torch.uint8) != o.view(torch.uint8)).float().mean() < 0.01
            torch.testing.assert_close(of, rf, rtol=0.13, atol=2**-6)


def test_qk_fused_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_DSPARK_QK_FUSED", raising=False)
    assert not envs.ATOM_K3_DSPARK_QK_FUSED


@pytest.mark.skipif(not _gpu(), reason="needs a ROCm GPU with aiter")
def test_block_pass_matches_the_unfused_ops():
    """`triton_block_qkv_norm_rope_cache` against DualRMSNorm-equivalent norms,
    aiter RoPE and `reshape_and_cache_flash`, at the K3.1 draft's shapes."""
    import aiter
    from aiter.rotary_embedding import get_rope

    torch.manual_seed(1)
    dev, n, hq, hkv, d, eps, max_pos = "cuda", 41, 12, 2, 64, 1e-5, 8192
    qkv = (torch.randn(n, (hq + 2 * hkv) * d, device=dev) * 2).to(torch.bfloat16)
    qkv[:, -7] *= 500  # a V value past the FP8 range
    qw = (1 + 0.2 * torch.randn(d, device=dev)).to(torch.bfloat16)
    kw = (1 + 0.2 * torch.randn(d, device=dev)).to(torch.bfloat16)
    positions = torch.randint(0, max_pos, (n,), device=dev)
    slots = torch.randperm(SLOTS * PAGES * PAGE, device=dev)[:n]
    slots[::5] = -1
    rope = get_rope(
        d, rotary_dim=d, max_position=max_pos, base=10000, is_neox_style=True,
        dtype=torch.bfloat16,
    ).to(dev)  # fmt: skip
    scale = torch.ones(1, device=dev)
    fmax = torch.finfo(torch.float8_e4m3fn).max

    def norm(x, w, heads):
        xf = x.reshape(-1, d).float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
        return xf.to(torch.bfloat16).view(n, heads * d)

    q, k, v = qkv.split([hq * d, hkv * d, hkv * d], dim=-1)
    q, k = norm(q, qw, hq), norm(k, kw, hkv)
    q, k = rope(positions, q.contiguous(), k.contiguous())
    _, ref = _ring(dev, D=d)
    kc, vc = ref[0]
    aiter.reshape_and_cache_flash(
        k.clamp(-fmax, fmax).view(-1, hkv, d),
        v.clamp(-fmax, fmax).contiguous().view(-1, hkv, d),
        kc, vc, slots, "fp8", scale, scale,
    )  # fmt: skip

    _, out = _ring(dev, D=d)
    ok, ov = out[0]
    cos = rope.cos_cache.view(rope.cos_cache.shape[0], -1)
    sin = rope.sin_cache.view(rope.sin_cache.shape[0], -1)
    q_out = ctx.triton_block_qkv_norm_rope_cache(
        qkv, hq, hkv, positions, slots, qw, kw, cos, sin, eps, ok, ov, scale, scale
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(q_out.float(), q.float(), rtol=1.6e-2, atol=1.6e-2)
    for r, o in ((kc, ok), (vc, ov)):
        assert (r.view(torch.uint8) != o.view(torch.uint8)).float().mean() < 0.01
        torch.testing.assert_close(o.float(), r.float(), rtol=0.13, atol=2**-6)

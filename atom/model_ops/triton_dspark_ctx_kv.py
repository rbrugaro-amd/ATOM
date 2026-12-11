# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every DSpark GQA draft layer's context K/V write in one launch.

The Kimi-K3 DSpark GQA draft caches the projected target context as each
layer's K/V: per layer a k/v GEMM, the per-head K RMSNorm, neox RoPE on the
whole head, a saturating clamp to the FP8 range and `reshape_and_cache_flash`
(about seven launches and ~30 us a layer at 80 rows). Here the caller runs ONE
GEMM against the layers' k/v rows laid end to end (``[N, L * 2 * H * D]``),
and `triton_ctx_kv_norm_rope_cache` does the rest for every layer at once,
with the per-layer math and rounding of the unfused path: the norm in fp32
rounded to bf16, RoPE in fp32 rounded to bf16, then clamp and cast.

The caches must be one pool's views, evenly spaced (the DSpark window ring:
K and V planes of a layer, layers in order, `DSparkWindowRing.kv_page_view`)
and in the ``[blocks, page, H, D]`` layout `reshape_and_cache_flash` writes
(slot ``s`` -> block ``s // page``, row ``s % page``); `ctx_kv_plan` checks
that and returns None otherwise, which keeps the per-layer writes. A slot
below zero is not written, as in `reshape_and_cache_flash`.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import torch
import triton
import triton.language as tl


class CtxKvPlan(NamedTuple):
    """Where every layer's K and V land: layer 0's views and the even steps
    (in elements) to the others, the views' strides and page."""

    k0: torch.Tensor
    v0: torch.Tensor
    k_step: int
    v_step: int
    strides: tuple[int, int, int]
    page: int
    num_layers: int
    num_kv_heads: int
    head_dim: int


# What the kernel's store casts to: a uint8 view of an FP8 pool would take an
# integer cast, so it is not admitted.
_CACHE_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
    torch.bfloat16,
    torch.float16,
)


def _even_step(views: list[torch.Tensor]) -> int | None:
    size = views[0].element_size()
    deltas = [(b.data_ptr() - a.data_ptr()) for a, b in itertools.pairwise(views)]
    if not deltas:
        return 0
    if any(d != deltas[0] or d % size for d in deltas):
        return None
    return deltas[0] // size


def ctx_kv_plan(caches: list[tuple[torch.Tensor, torch.Tensor]]) -> CtxKvPlan | None:
    """The one-launch plan for these layers' ``(k_cache, v_cache)`` views, or
    None where they are not one pool's evenly spaced, alike 4-D views. Host
    integers only: no device work, so it is safe to build under capture."""
    if not caches:
        return None
    k0, v0 = caches[0]
    if k0.dim() != 4 or k0.numel() == 0 or k0.dtype not in _CACHE_DTYPES:
        return None
    for k, v in caches:
        if (
            k.shape != k0.shape
            or v.shape != k0.shape
            or k.stride() != k0.stride()
            or v.stride() != k0.stride()
            or k.dtype != k0.dtype
            or v.dtype != k0.dtype
            or k.stride(3) != 1
        ):
            return None
        if k.untyped_storage().data_ptr() != k0.untyped_storage().data_ptr():
            return None
        if v.untyped_storage().data_ptr() != v0.untyped_storage().data_ptr():
            return None
    k_step = _even_step([k for k, _ in caches])
    v_step = _even_step([v for _, v in caches])
    if k_step is None or v_step is None:
        return None
    _, page, heads, dim = k0.shape
    if dim % 2 or (dim // 2) & (dim // 2 - 1):
        return None  # the kernel's half-head tile is a power of two
    return CtxKvPlan(
        k0,
        v0,
        k_step,
        v_step,
        (k0.stride(0), k0.stride(1), k0.stride(2)),
        page,
        len(caches),
        heads,
        dim,
    )


@triton.jit
def _ctx_kv_norm_rope_cache_kernel(
    kv_ptr,
    kv_stride_n,
    pos_ptr,
    slot_ptr,
    knw_ptr,
    cos_ptr,
    sin_ptr,
    cs_stride,
    kc_ptr,
    vc_ptr,
    k_step,
    v_step,
    s_blk,
    s_tok,
    s_head,
    page,
    k_scale_ptr,
    v_scale_ptr,
    eps,
    fmax,
    H: tl.constexpr,
    D: tl.constexpr,
    QUANT: tl.constexpr,
):
    n = tl.program_id(0)
    layer = tl.program_id(1)
    slot = tl.load(slot_ptr + n).to(tl.int64)
    if slot < 0:
        return
    pos = tl.load(pos_ptr + n).to(tl.int64)
    blk = slot // page
    row = slot % page
    HALF: tl.constexpr = D // 2
    d = tl.arange(0, HALF)
    cos = tl.load(cos_ptr + pos * cs_stride + d).to(tl.float32)
    sin = tl.load(sin_ptr + pos * cs_stride + d).to(tl.float32)
    w1 = tl.load(knw_ptr + layer * D + d).to(tl.float32)
    w2 = tl.load(knw_ptr + layer * D + HALF + d).to(tl.float32)
    src = kv_ptr + n.to(tl.int64) * kv_stride_n + layer * (2 * H * D)
    dst = blk * s_blk + row * s_tok
    k_dst = kc_ptr + layer.to(tl.int64) * k_step + dst
    v_dst = vc_ptr + layer.to(tl.int64) * v_step + dst
    k_inv = 1.0 / tl.load(k_scale_ptr).to(tl.float32)
    v_inv = 1.0 / tl.load(v_scale_ptr).to(tl.float32)
    for h in tl.static_range(H):
        x1 = tl.load(src + h * D + d).to(tl.float32)
        x2 = tl.load(src + h * D + HALF + d).to(tl.float32)
        var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
        r = 1.0 / tl.sqrt(var + eps)
        # k_norm's bf16 output, then RoPE's bf16 output (neox, whole head)
        y1 = (x1 * r * w1).to(tl.bfloat16).to(tl.float32)
        y2 = (x2 * r * w2).to(tl.bfloat16).to(tl.float32)
        o1 = (y1 * cos - y2 * sin).to(tl.bfloat16).to(tl.float32)
        o2 = (y2 * cos + y1 * sin).to(tl.bfloat16).to(tl.float32)
        u1 = tl.load(src + H * D + h * D + d).to(tl.float32)
        u2 = tl.load(src + H * D + h * D + HALF + d).to(tl.float32)
        if QUANT:
            o1 = tl.minimum(tl.maximum(o1, -fmax), fmax) * k_inv
            o2 = tl.minimum(tl.maximum(o2, -fmax), fmax) * k_inv
            u1 = tl.minimum(tl.maximum(u1, -fmax), fmax) * v_inv
            u2 = tl.minimum(tl.maximum(u2, -fmax), fmax) * v_inv
        kd = k_dst + h * s_head
        vd = v_dst + h * s_head
        tl.store(kd + d, o1.to(kc_ptr.dtype.element_ty))
        tl.store(kd + HALF + d, o2.to(kc_ptr.dtype.element_ty))
        tl.store(vd + d, u1.to(vc_ptr.dtype.element_ty))
        tl.store(vd + HALF + d, u2.to(vc_ptr.dtype.element_ty))


def triton_ctx_kv_norm_rope_cache(
    kv: torch.Tensor,  # [N, L * 2 * H * D] bf16: per layer k then v
    positions: torch.Tensor,  # [N]
    slots: torch.Tensor,  # [N], < 0: not written
    k_norm_weight: torch.Tensor,  # [L, D] fp32
    cos: torch.Tensor,  # [P, D // 2]
    sin: torch.Tensor,  # [P, D // 2]
    eps: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    plan: CtxKvPlan,
) -> None:
    n = kv.shape[0]
    if n == 0:
        return
    L, H, D = plan.num_layers, plan.num_kv_heads, plan.head_dim
    assert kv.shape[1] == L * 2 * H * D and kv.stride(1) == 1, kv.shape
    assert k_norm_weight.shape == (L, D) and k_norm_weight.is_contiguous()
    assert (
        cos.shape[1] == D // 2 and cos.stride(1) == 1 and cos.stride() == sin.stride()
    )
    quant = plan.k0.element_size() == 1
    fmax = torch.finfo(plan.k0.dtype).max if quant else 0.0
    _ctx_kv_norm_rope_cache_kernel[(n, L)](
        kv,
        kv.stride(0),
        positions,
        slots,
        k_norm_weight,
        cos,
        sin,
        cos.stride(0),
        plan.k0,
        plan.v0,
        plan.k_step,
        plan.v_step,
        *plan.strides,
        plan.page,
        k_scale,
        v_scale,
        float(eps),
        float(fmax),
        H=H,
        D=D,
        QUANT=quant,
    )


# ---- the block pass: one layer's q/k norm + RoPE, K/V cache write, q out ----


def block_cache_ok(k_cache: torch.Tensor, v_cache: torch.Tensor) -> bool:
    """Whether `triton_block_qkv_norm_rope_cache` can write these views."""
    return (
        k_cache.dim() == 4
        and k_cache.numel() > 0
        and k_cache.dtype in _CACHE_DTYPES
        and v_cache.dtype == k_cache.dtype
        and v_cache.shape == k_cache.shape
        and v_cache.stride() == k_cache.stride()
        and k_cache.stride(3) == 1
    )


@triton.jit
def _block_qkv_norm_rope_cache_kernel(
    qkv_ptr,
    qkv_stride_n,
    q_out_ptr,
    pos_ptr,
    slot_ptr,
    qnw_ptr,
    knw_ptr,
    cos_ptr,
    sin_ptr,
    cs_stride,
    kc_ptr,
    vc_ptr,
    s_blk,
    s_tok,
    s_head,
    page,
    k_scale_ptr,
    v_scale_ptr,
    eps,
    fmax,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    QUANT: tl.constexpr,
):
    # one program a (row, head): q heads first, then the KV heads
    n = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    d = tl.arange(0, HALF)
    src = qkv_ptr + n.to(tl.int64) * qkv_stride_n
    if h >= HQ:
        slot = tl.load(slot_ptr + n).to(tl.int64)
        if slot < 0:
            return
    pos = tl.load(pos_ptr + n).to(tl.int64)
    cos = tl.load(cos_ptr + pos * cs_stride + d).to(tl.float32)
    sin = tl.load(sin_ptr + pos * cs_stride + d).to(tl.float32)
    x1 = tl.load(src + h * D + d).to(tl.float32)
    x2 = tl.load(src + h * D + HALF + d).to(tl.float32)
    r = 1.0 / tl.sqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D + eps)
    if h < HQ:
        w1 = tl.load(qnw_ptr + d).to(tl.float32)
        w2 = tl.load(qnw_ptr + HALF + d).to(tl.float32)
    else:
        w1 = tl.load(knw_ptr + d).to(tl.float32)
        w2 = tl.load(knw_ptr + HALF + d).to(tl.float32)
    # the norm's bf16 output, then RoPE's (neox, whole head)
    y1 = (x1 * r * w1).to(tl.bfloat16).to(tl.float32)
    y2 = (x2 * r * w2).to(tl.bfloat16).to(tl.float32)
    o1 = y1 * cos - y2 * sin
    o2 = y2 * cos + y1 * sin
    if h < HQ:
        q_dst = q_out_ptr + n.to(tl.int64) * (HQ * D) + h * D
        tl.store(q_dst + d, o1.to(q_out_ptr.dtype.element_ty))
        tl.store(q_dst + HALF + d, o2.to(q_out_ptr.dtype.element_ty))
    else:
        kh = h - HQ
        slot = tl.load(slot_ptr + n).to(tl.int64)
        dst = (slot // page) * s_blk + (slot % page) * s_tok + kh * s_head
        o1 = o1.to(tl.bfloat16).to(tl.float32)
        o2 = o2.to(tl.bfloat16).to(tl.float32)
        vs = src + (HQ + HKV) * D + kh * D
        u1 = tl.load(vs + d).to(tl.float32)
        u2 = tl.load(vs + HALF + d).to(tl.float32)
        if QUANT:
            k_inv = 1.0 / tl.load(k_scale_ptr).to(tl.float32)
            v_inv = 1.0 / tl.load(v_scale_ptr).to(tl.float32)
            o1 = tl.minimum(tl.maximum(o1, -fmax), fmax) * k_inv
            o2 = tl.minimum(tl.maximum(o2, -fmax), fmax) * k_inv
            u1 = tl.minimum(tl.maximum(u1, -fmax), fmax) * v_inv
            u2 = tl.minimum(tl.maximum(u2, -fmax), fmax) * v_inv
        tl.store(kc_ptr + dst + d, o1.to(kc_ptr.dtype.element_ty))
        tl.store(kc_ptr + dst + HALF + d, o2.to(kc_ptr.dtype.element_ty))
        tl.store(vc_ptr + dst + d, u1.to(vc_ptr.dtype.element_ty))
        tl.store(vc_ptr + dst + HALF + d, u2.to(vc_ptr.dtype.element_ty))


def triton_block_qkv_norm_rope_cache(
    qkv: torch.Tensor,  # [N, (HQ + 2 * HKV) * D] bf16: q, k, v
    num_heads: int,
    num_kv_heads: int,
    positions: torch.Tensor,  # [N]
    slots: torch.Tensor,  # [N], < 0: K/V not written
    q_norm_weight: torch.Tensor,  # [D]
    k_norm_weight: torch.Tensor,  # [D]
    cos: torch.Tensor,  # [P, D // 2]
    sin: torch.Tensor,
    eps: float,
    k_cache: torch.Tensor,  # [blocks, page, HKV, D]
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> torch.Tensor:
    """One draft layer's block pass up to the read: q and k per-head RMSNorm
    then neox RoPE (each rounded to bf16, as the unfused DualRMSNorm + RoPE
    path), K/V clamped to the cache's FP8 range and stored at ``slots``.
    Returns q, ``[N, HQ * D]`` in qkv's dtype."""
    n = qkv.shape[0]
    D = k_cache.shape[3]
    assert qkv.shape[1] == (num_heads + 2 * num_kv_heads) * D and qkv.stride(1) == 1
    assert k_cache.shape[2] == num_kv_heads and block_cache_ok(k_cache, v_cache)
    q_out = torch.empty((n, num_heads * D), dtype=qkv.dtype, device=qkv.device)
    if n == 0:
        return q_out
    quant = k_cache.element_size() == 1
    fmax = torch.finfo(k_cache.dtype).max if quant else 0.0
    _block_qkv_norm_rope_cache_kernel[(n, num_heads + num_kv_heads)](
        qkv,
        qkv.stride(0),
        q_out,
        positions,
        slots,
        q_norm_weight,
        k_norm_weight,
        cos,
        sin,
        cos.stride(0),
        k_cache,
        v_cache,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.shape[1],
        k_scale,
        v_scale,
        float(eps),
        float(fmax),
        HQ=num_heads,
        HKV=num_kv_heads,
        D=D,
        QUANT=quant,
    )
    return q_out

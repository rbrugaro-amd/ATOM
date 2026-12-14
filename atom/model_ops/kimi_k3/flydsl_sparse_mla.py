# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (C) 2024-2026, Advanced Micro Devices, Inc.
#
# The host side of vLLM's Kimi-K3.1 ROCm FlyDSL sparse MLA
# (vllm/models/kimi_k3/amd/ops/flydsl_sparse_mla.py @ ext/vllm-kimi-k31-278c367),
# cut down to the one call ATOM's DCP8 sparse decode makes. The kernel module
# (flydsl_sparse_mla_gfx950.py) is that tree's, verbatim. Its <= 16-head kernel
# was copied there from ROCm/aiter (MIT).
"""Kimi-K3.1 TP8/DCP8 decode: the sparse MLA on FlyDSL's many-head kernel
(``ATOM_K3_DSA_FLYDSL_MLA``, default off).

ATOM's DCP8 sparse decode attends the 96 gathered query heads (12 local x 8
ranks) over this rank's compacted share of every token's top-2048 with
``mla_decode_fwd`` in persistent mode: a per-layer ``_patch_work_kv_ranges``,
the ``mla_a8w8_qh32_qseqlen4_gqaratio32_lse_ps`` asm kernel and
``kn_mla_reduce_v1_ps`` (2 + 32 + 4 us a layer at B = 12 in the D1b trace),
plus a step-level ``kn_get_mla_metadata_v1_2`` (105 us). vLLM's InferenceX
decode runs the same math as one launch, ``sparse_mla_fp8ds_mh_..._qfp8_kv576_
fp8pv`` (23 us at the same B): the many-head kernel gathers each KV tile into
LDS once for all 96 heads.

The call ATOM makes fits the kernel's per-tensor mode exactly: an FP8 E4M3 Q
``[T, 96, 576]``, a plain (page size 1, not segmented, not shuffled) FP8 cache
of 576-byte rows with per-tensor scales (``kv_cache_dtype fp8``), a CSR index
stream (``dcp_sparse_kv_indptr`` / ``sparse_kv_indices``: this rank's owned
slots, compacted, every entry a valid slot) and an LSE output for the DCP
combine. The LSE is natural-log, as the fused combine
(``is_lse_base_on_e=True``) and the stock mailbox merge read it; a row with
no owned key gives out = 0 and lse = -inf, which both combines mask.

Numerics: Q and K stay FP8 (the per-tensor descales fold into the softmax
scale, V's into ``output_scale``); P is fp16 (``1``) or, as vLLM's run had it
(``K31_EXPERIMENT_FP8_PV=1``), FP8 (``fp8pv``). The asm path is FP8 too, with a
different accumulation order, so the outputs are close, not equal.

Everything here reads host metadata only, so it is safe under graph capture.
Kernels JIT-compile on first use: ``warmup`` runs before capture.
"""

from __future__ import annotations

import functools
import logging
import os

import torch

logger = logging.getLogger("atom")

KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
ROW_BYTES = KV_LORA_RANK + QK_ROPE_HEAD_DIM  # 576: per-tensor FP8 rows
HEADS = 96  # Kimi-K3.1: 12 local heads x DCP 8
LOG2E = 1.4426950408889634
# The index descriptor is sized in bytes (numel * 4) and kept inside i32.
_MAX_INDICES = 1 << 29
# Many-head configs (head groups per workgroup, waves_per_eu), MI355X: one
# 96-head workgroup a row fills 176-256 rows best, three 32-head ones
# elsewhere (vLLM's measured choice).
_ROW_WG = (6, 3)
_SPLIT_WG = (2, 2)

_LOGGED: set[str] = set()


def mode() -> str:
    """``0`` (off), ``1`` (fp16 PV) or ``fp8pv`` (FP8 PV, as vLLM ran)."""
    return os.environ.get("ATOM_K3_DSA_FLYDSL_MLA", "0")


def enabled() -> bool:
    return mode() in ("1", "fp8pv")


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _config(num_tokens: int) -> tuple[int, int]:
    return _ROW_WG if 176 <= num_tokens <= 256 else _SPLIT_WG


@functools.cache
def _launcher(config: tuple[int, int], return_lse: bool, pv_fp8: bool):
    from atom.model_ops.kimi_k3.flydsl_sparse_mla_gfx950 import (
        build_sparse_mla_fp8ds_mh_module,
    )

    return build_sparse_mla_fp8ds_mh_module(
        HEADS,
        return_lse,
        *config,
        row_stride=0,
        q_fp8=True,
        kv_per_tensor=True,
        pv_fp8=pv_fp8,
    )


def _run(launcher, *args) -> None:
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    _run_compiled(launcher, *args)


@functools.lru_cache(maxsize=16)
def _is_gfx950(device_index: int) -> bool:
    try:
        arch = torch.cuda.get_device_properties(device_index).gcnArchName
    except Exception:  # noqa: BLE001
        return False
    return arch.split(":")[0] == "gfx950"


def kv_rows(kv_cache: torch.Tensor) -> torch.Tensor | None:
    """The cache as ``[N, 576]`` uint8 rows, or None if it is not plain rows
    (a padded page pitch or a segmented / shuffled layout)."""
    if kv_cache.element_size() != 1 or kv_cache.shape[-1] != ROW_BYTES:
        return None
    if kv_cache.stride(-1) != 1:
        return None
    # Every leading dim must be dense rows of exactly 576 bytes.
    expect = ROW_BYTES
    for d in range(kv_cache.ndim - 2, -1, -1):
        if kv_cache.shape[d] != 1 and kv_cache.stride(d) != expect:
            return None
        expect *= kv_cache.shape[d]
    u8 = kv_cache if kv_cache.dtype == torch.uint8 else kv_cache.view(torch.uint8)
    return u8.reshape(-1, ROW_BYTES)


def call_reason(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    out: torch.Tensor | None = None,
) -> str | None:
    """Why ``forward`` cannot serve this call, or None. Host metadata only."""
    if not (torch.is_tensor(q) and q.ndim == 3):
        return "q is not [T, H, D]"
    if q.dtype != torch.float8_e4m3fn:
        return f"q dtype {q.dtype}, needs float8_e4m3fn"
    t, h, d = q.shape
    if h != HEADS:
        return f"{h} query heads, needs {HEADS}"
    if d != ROW_BYTES:
        return f"q head dim {d}, needs {ROW_BYTES}"
    if q.stride(2) != 1 or q.stride(0) % 4 or q.stride(1) % 4 or q.data_ptr() % 4:
        return "q strides / base not 4-byte aligned"
    out_row = KV_LORA_RANK * h if out is None else out.stride(0)
    if t * max(q.stride(0), out_row) >= 2**31:
        return "q / out past 32-bit row offsets"
    if kv_cache.device != q.device:
        return "kv cache on another device"
    kv = kv_rows(kv_cache)
    if kv is None:
        return "kv cache is not plain 576-byte FP8 rows"
    if kv.data_ptr() % 16:
        return "kv cache base not 16-byte aligned"
    for name, x in (("kv_indptr", kv_indptr), ("kv_indices", kv_indices)):
        if not torch.is_tensor(x) or x.device != q.device or x.ndim != 1:
            return f"{name} is not 1-D on q's device"
        if x.dtype not in (torch.int32, torch.int64):
            return f"{name} dtype {x.dtype}"
    if kv_indptr.numel() != t + 1:
        return f"kv_indptr has {kv_indptr.numel()} entries, needs {t + 1}"
    if kv_indices.numel() >= _MAX_INDICES:
        return "kv_indices too long"
    if out is not None:
        if out.dtype != torch.bfloat16 or out.ndim != 3 or out.device != q.device:
            return "out is not bf16 [T, H, >= 512]"
        if out.shape[0] != t or out.shape[1] != h or out.shape[2] < KV_LORA_RANK:
            return f"out shape {tuple(out.shape)}"
        if out.stride(2) != 1 or out.stride(0) % 2 or out.stride(1) % 2:
            return "out strides"
        if out.data_ptr() % 4:
            return "out base not 4-byte aligned"
    if not q.is_cuda:
        return "q is not on a GPU"
    idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    if not _is_gfx950(idx):
        return "needs gfx950"
    return None


def forward(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    softmax_scale: float,
    *,
    output_scale: float = 1.0,
    out: torch.Tensor | None = None,
    return_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sparse MLA of FP8 ``q`` ``[T, 96, 576]`` over the rows
    ``kv_indices[kv_indptr[t] : kv_indptr[t + 1]]`` of ``kv_cache``:
    ``(out [T, 96, 512] bf16, lse [T, 96] fp32 natural log or None)``.

    ``softmax_scale`` must already carry Q's and K's per-tensor descales,
    ``output_scale`` V's (K's). The caller checked ``call_reason``."""
    t = q.shape[0]
    if out is None:
        out = torch.empty(
            (t, HEADS, KV_LORA_RANK), dtype=torch.bfloat16, device=q.device
        )
    lse = (
        torch.empty((t, HEADS), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    if t == 0:
        return out, lse
    kv = kv_rows(kv_cache)
    if kv_indptr.dtype != torch.int32 or not kv_indptr.is_contiguous():
        kv_indptr = kv_indptr.to(torch.int32).contiguous()
    if kv_indices.dtype != torch.int32 or not kv_indices.is_contiguous():
        kv_indices = kv_indices.to(torch.int32).contiguous()
    n = kv_indices.numel()
    if n == 0:
        kv_indices = torch.zeros(1, dtype=torch.int32, device=q.device)
    _run(
        _launcher(_config(t), bool(return_lse), mode() == "fp8pv"),
        q,
        kv,
        kv_indices,
        kv_indptr,
        out,
        lse if lse is not None else out,  # unused without return_lse
        t,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        float(softmax_scale * LOG2E),
        max(n, 1) * 4,
        float(output_scale),
        torch.cuda.current_stream(q.device),
    )
    return out, lse


@functools.cache
def warmup(device_index: int) -> bool:
    """Compile every launcher ``forward`` can pick (both configs, with and
    without the LSE) on a one-row problem, before graph capture. False (and
    logged) when the kernel cannot be built here: the caller keeps its path."""
    if not _is_gfx950(device_index):
        _log_once("flydsl-mla-arch", "Kimi-K3 FlyDSL sparse MLA off: needs gfx950")
        return False
    dev = torch.device("cuda", device_index)
    try:
        q = torch.zeros((1, HEADS, ROW_BYTES), dtype=torch.float8_e4m3fn, device=dev)
        kv = torch.zeros((1, ROW_BYTES), dtype=torch.uint8, device=dev)
        indptr = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        indices = torch.zeros(1, dtype=torch.int32, device=dev)
        for config in (_SPLIT_WG, _ROW_WG):
            for ret_lse in (True, False):
                out = torch.empty(
                    (1, HEADS, KV_LORA_RANK), dtype=torch.bfloat16, device=dev
                )
                lse = torch.empty((1, HEADS), dtype=torch.float32, device=dev)
                _run(
                    _launcher(config, ret_lse, mode() == "fp8pv"),
                    q,
                    kv,
                    indices,
                    indptr,
                    out,
                    lse if ret_lse else out,
                    1,
                    q.stride(0),
                    q.stride(1),
                    out.stride(0),
                    out.stride(1),
                    LOG2E,
                    4,
                    1.0,
                    torch.cuda.current_stream(dev),
                )
        torch.cuda.synchronize(dev)
    except Exception as e:  # noqa: BLE001 - any failure keeps the asm path
        _log_once(
            "flydsl-mla-build",
            "Kimi-K3 FlyDSL sparse MLA off: the kernel did not build (%s: %s)",
            type(e).__name__,
            e,
        )
        return False
    _log_once(
        "flydsl-mla-on",
        "Kimi-K3 FlyDSL sparse MLA on for the DCP8 sparse decode (PV %s)",
        "fp8" if mode() == "fp8pv" else "fp16",
    )
    return True

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3.1 DCP8 decode: LSE combine + W_UV + output gate in one launch.

``ATOM_K3_DSA_FUSED_COMBINE`` routes a DSA layer's decode tail -- the V
up-projection of all 96 heads (project-before-merge), the DCP mailbox LSE
combine and the sigmoid output gate, three launches plus o_proj's fused gate
quant -- to Inferact/amd-kernels' ``dcp8_lse_combine_vup_mla_h12_kv512``
(FlyDSL), the kernel vLLM's Kimi-K3.1 decode runs. Each rank up-projects its
partial latent output of every head with a bf16 ``W_UV``, pushes each owner's
12 heads straight into the owner's IPC slot, and the owner weighs the 8
partials by their LSE, sums them in rank order in fp32 and multiplies by
``sigmoid(gate)``: ``[T, 12, 128]`` bf16, o_proj's input.

Numerics differ from the production tail in two places, both toward the
reference: ``W_UV`` is the dequantized bf16 ``kv_b_proj`` slice rather than a
per-tensor FP8 requantization of it, and the latent output is not quantized
for the up-projection. The kernel's contract (``reference.py`` of the package):
cosine > 0.9999 and max error <= 2^-7 of the row max against an fp32 reference;
deterministic.

Rows whose local shard is empty (``owned_counts == 0``) are masked by passing
the per-row counts as ``seq_lens`` with one "request" a row
(``query_start_loc = arange``): the kernel masks the LSE of a request whose
``seq_lens`` is 0.

The communicator is a collective: every DCP rank builds it once, from the same
layer, before the KV cache is sized and before any graph capture; every rank
then calls the kernel in the same order (a DCP group's lock-step decode).
"""

from __future__ import annotations

import logging

import torch

from atom.utils import envs

logger = logging.getLogger("atom")

HEADS, V_HEAD, KV_LORA, WORLD = 96, 128, 512, 8


class _State:
    def __init__(self) -> None:
        self.comm = None
        self.tried = False
        self.qsl: torch.Tensor | None = None
        self.reason_logged: set[str] = set()


_state = _State()


def enabled() -> bool:
    return envs.ATOM_K3_DSA_FUSED_COMBINE


def shape_supported(heads: int, v_head: int, kv_lora: int, world: int) -> bool:
    """The one shape the amd_kernels package covers: Kimi-K3.1's DCP8 MLA."""
    return (heads, v_head, kv_lora, world) == (HEADS, V_HEAD, KV_LORA, WORLD)


def prepare(dcp_group, heads: int, v_head: int, kv_lora: int, max_tokens: int) -> bool:
    """Build the combine's communicator once (a collective on ``dcp_group``).

    Returns whether the fused combine is available. Every rank reaches the same
    verdict: the host checks read only shapes and the environment, and the
    package's own factory agrees on the IPC mapping before returning.
    """
    if _state.tried:
        return _state.comm is not None
    _state.tried = True
    world = dcp_group.world_size
    if not shape_supported(heads, v_head, kv_lora, world):
        logger.warning(
            "ATOM_K3_DSA_FUSED_COMBINE: no kernel for %d heads x %d (kv_lora %d, "
            "DCP %d); the production combine stays",
            heads,
            v_head,
            kv_lora,
            world,
        )
        return False
    try:
        from amd_kernels.attention import mla_decode_common as mla
    except ImportError as error:
        logger.warning(
            "ATOM_K3_DSA_FUSED_COMBINE: amd_kernels not importable (%s); the "
            "production combine stays",
            error,
        )
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    kw = {
        "heads": heads,
        "v_head": v_head,
        "kv_lora": kv_lora,
        "max_tokens": max(1, min(int(max_tokens), 256)),
        "is_lse_base_on_e": True,
    }
    reason = mla.lse_combine_comm_blocker(
        dcp_group.rank_in_group, dcp_group.cpu_group, device, **kw
    )
    if reason is not None:
        logger.warning("ATOM_K3_DSA_FUSED_COMBINE off: %s", reason)
        return False
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        _state.comm = mla.lse_combine_comm(
            dcp_group.rank_in_group, dcp_group.cpu_group, device, **kw
        )
    finally:
        torch.set_default_dtype(prev)
    _state.qsl = torch.arange(
        _state.comm.max_tokens + 1, dtype=torch.int32, device=device
    )
    logger.info(
        "Kimi-K3 DSA fused combine on (LSE combine + W_UV + gate, up to %d rows)",
        _state.comm.max_tokens,
    )
    return True


def available() -> bool:
    return _state.comm is not None


def _log_once(reason: str) -> None:
    if reason not in _state.reason_logged:
        _state.reason_logged.add(reason)
        logger.info("ATOM_K3_DSA_FUSED_COMBINE declined a step: %s", reason)


def combine(
    attn_out: torch.Tensor,  # [T, >= 96, 512] bf16, this rank's partials
    lse: torch.Tensor,  # [T, >= 96] fp32
    w_uv_t: torch.Tensor,  # [96, 128, 512] bf16
    owned_counts: torch.Tensor | None,  # [>= T] int32, per row
    gate: torch.Tensor | None,  # [T, 1536] bf16, pre-sigmoid
) -> torch.Tensor | None:
    """This rank's 12 heads ``[T, 12, 128]`` of the combined, up-projected (and,
    with ``gate``, gated) output, or None when the call is not the kernel's
    (the caller runs the production tail). Host-only checks: safe in capture."""
    comm = _state.comm
    if comm is None:
        return None
    from amd_kernels.attention import mla_decode_common as mla

    rows = attn_out.shape[0]
    if lse.dim() == 3 and lse.shape[-1] == 1:
        lse = lse.squeeze(-1)
    if lse.dtype != torch.float32:
        lse = lse.float()
    out = torch.empty(
        (rows, HEADS // WORLD, V_HEAD), dtype=torch.bfloat16, device=attn_out.device
    )
    seq_lens = qsl = None
    if owned_counts is not None:
        seq_lens = owned_counts[:rows]
        if seq_lens.dtype != torch.int32:
            seq_lens = seq_lens.to(torch.int32)
        qsl = _state.qsl[: rows + 1]
    if gate is not None and not gate.is_contiguous():
        gate = gate.contiguous()
    args = (comm, attn_out, lse, w_uv_t, out, seq_lens, qsl, gate)
    reason = mla.lse_combine_vup_blocker(*args)
    if reason is not None:
        _log_once(reason)
        return None
    return mla.lse_combine_vup(*args)

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3.1 TP8 decode: the attention output's all-reduce, the MLP-site AttnRes
mix and post_attention_layernorm in one launch (``ATOM_K3_AKR_ATTNRES_AR``,
default off), on Inferact/amd-kernels' ``norm/allreduce_attnres_rmsnorm_h7168_ranks8``
(Apache-2.0, FlyDSL; entry ``norm/attnres_rmsnorm_common``) -- the kernel vLLM's
``vllm/models/kimi_k3/amd/akr_attnres.py`` runs after o_proj.

ATOM's decode runs, per MoE layer, o_proj's partial through the custom
all-reduce (``cross_device_reduce_2stage``) and then ``_attn_res_fused``
(prefix += attention output, the block mix, the RMSNorm). Here the post-attention
op (``KimiDecoderLayer.post_attention_forward``) hands o_proj's partial to one
kernel instead: a two-phase reduce-scatter / all-gather through persistent
mailboxes, the prefix add, the mix over the bank's live rows and the RMSNorm.

Numerics: the partials are summed in rank order in fp32 and rounded once to
bf16; the new prefix is ``bf16(prefix + delta)`` and the mix reads that rounded
prefix (ATOM's kernel mixes the fp32 sum and stores its bf16 rounding). The
output (bf16) feeds the router and the latent down projection, as before; a
site whose out_norm folds an FP8 quant for its consumer (dense MLP layers) keeps
the unfused path.

The prefix is updated in place (the kernel's contract): it is the self-attention
site's fresh prefix output, which nothing reads after this site. A call the
kernel does not take (rows, layouts: the entry's blocker) all-reduces and runs
the stock AttnRes, logged once. Collective: every rank decides from shapes
alone, so all take the same branch.

Co-residency: the kernel spins on peer mailboxes, one workgroup a row. It is
launched on the compute stream after o_proj, with no other-stream work in
flight (the DSA indexer exchange joins before the sparse MLA, the previous
layer's shared experts before its latent tail).
"""

import logging
import os

import torch

logger = logging.getLogger("atom")

HIDDEN = 7168
_LOGGED: set = set()
# device index -> the communicator (one per rank and stream; collective to build)
_COMM: dict = {}


def enabled() -> bool:
    return os.environ.get("ATOM_K3_AKR_ATTNRES_AR", "0") == "1"


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _lib():
    from amd_kernels.norm import attnres_rmsnorm_common

    return attnres_rmsnorm_common


def _comm(device):
    comm = _COMM.get(device.index)
    if comm is None:
        from aiter.dist.parallel_state import get_tp_group

        tp = get_tp_group()
        comm = _lib().prepare_attnres_comm(
            tp.rank_in_group, tp.cpu_group, device, hidden=HIDDEN
        )
        _COMM[device.index] = comm
    return comm


def _bf16(w: torch.Tensor) -> torch.Tensor:
    w = w.detach().reshape(-1)
    return w if w.dtype == torch.bfloat16 else w.to(torch.bfloat16).contiguous()


class SiteFusion:
    """One decoder layer's MLP-site AttnRes on the fused kernel, or the reason
    it cannot run there (``reason``)."""

    def __init__(self, layer) -> None:
        self.reason = None
        try:
            self._bind(layer)
        except Exception as e:  # noqa: BLE001 - any failure keeps the stock path
            self.reason = f"{type(e).__name__}: {e}"

    def _bind(self, layer) -> None:
        lib = _lib()
        if not lib.available():
            raise RuntimeError("needs gfx950 with FlyDSL")
        site = layer.mlp_attn_res
        if not site.enabled or site.out_norm is None:
            raise RuntimeError("needs an enabled AttnRes with an output norm")
        if site.out_quant_dtype is not None:
            raise RuntimeError("its out_norm folds the consumer's quant")
        if layer.hidden_size != HIDDEN:
            raise RuntimeError(f"hidden {layer.hidden_size}, needs {HIDDEN}")
        if site.num_blocks is None:
            raise RuntimeError("needs a bounded bank read")
        self.site = site
        self.norm_w = _bf16(site.norm.weight)
        self.qk_w = _bf16(site.proj.weight)
        self.out_w = _bf16(site.out_norm.weight)
        self.eps = float(site.eps)
        self.out_eps = float(site.out_eps)
        self.comm = _comm(self.out_w.device)
        why = self.comm if isinstance(self.comm, str) else None
        if why:  # the entry's reason
            raise RuntimeError(why)

    def __call__(
        self,
        partial: torch.Tensor,
        prefix: torch.Tensor | None,
        block_residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``(hidden, prefix)`` = the site's ``(out_norm(mix), prefix +
        all-reduce(partial))``, or None when the kernel does not take the call
        (nothing launched, nothing communicated)."""
        if self.reason is not None:
            return None
        bank = self.site.window(block_residual)
        num_blocks = self.site.num_blocks if bank is not None else 0
        args = (
            partial,
            prefix,
            bank,
            self.norm_w,
            self.qk_w,
            num_blocks,
            -1,
            self.out_w,
            self.eps,
            self.out_eps,
        )
        why = _lib().allreduce_attnres_rmsnorm_blocker(self.comm, *args)
        if why is not None:
            _log_once(
                "attnres:" + why.split(":")[-1][:40],
                "Kimi-K3 fused all-reduce + AttnRes declined a call: %s",
                why,
            )
            return None
        return self.comm.allreduce_attnres_rmsnorm(*args)


def site_fusion(layer) -> SiteFusion | None:
    """The layer's fused MLP-site AttnRes (bound on first use, collective:
    every rank reaches a layer's first decode step together), or None when the
    switch is off."""
    if not enabled():
        return None
    fusion = getattr(layer, "_akr_attnres", None)
    if fusion is None:
        fusion = layer._akr_attnres = SiteFusion(layer)
        if fusion.reason is not None:
            _log_once(
                "attnres-off:" + fusion.reason,
                "Kimi-K3 fused all-reduce + AttnRes off for layer %d: %s",
                layer.layer_idx,
                fusion.reason,
            )
        else:
            _log_once(
                "attnres:on",
                "Kimi-K3 fused all-reduce + AttnRes + RMSNorm on (o_proj -> MLP site)",
            )
    return fusion


# ---- the layer-input site (ATOM_K3_AKR_ATTNRES_INPUT) ------------------------
#
# vLLM's other use of the kernel: the MoE's final all-reduce is deferred into
# the next layer's input AttnRes. Layer L's akr MoE chain then hands back its
# TP partial (``LayerChain.forward(defer=True)``), and layer L + 1's
# self-attention site (prefix add, block mix, the bank write when a block
# closes, input_layernorm) runs with that all-reduce in one launch, plus the
# per-token FP8 quant where input_layernorm folds one for its consumer (the
# KDA in_proj). Both ends decide per step from the row count alone
# (``InputSite.defers``), so they always agree; a step either takes neither.


def input_enabled() -> bool:
    return os.environ.get("ATOM_K3_AKR_ATTNRES_INPUT", "0") == "1"


def input_fp8_enabled() -> bool:
    """``ATOM_K3_AKR_ATTNRES_INPUT_FP8`` (default off): where the input site
    folds a per-token FP8 quant for its consumer (the KDA in_proj), the fused
    kernel writes the FP8 codes + per-row scale itself (amd_kernels
    ``quant_out``, an overlay of the norm package) instead of a bf16 output
    and a separate ``dynamic_per_token_scaled_quant`` launch (4-5 us at every
    KDA layer)."""
    return os.environ.get("ATOM_K3_AKR_ATTNRES_INPUT_FP8", "0") == "1"


def _kernel_quant_out() -> bool:
    try:
        from amd_kernels.norm.allreduce_attnres_rmsnorm_h7168_ranks8 import host
    except Exception:  # noqa: BLE001
        return False
    return bool(getattr(host, "QUANT_OUT", False))


class InputSite:
    """Layer ``layer``'s self-attention site fed by ``prev``'s deferred MoE
    partial. Bound on first use (collective); ``reason`` when it cannot."""

    def __init__(self, layer, prev) -> None:
        self.layer, self.prev = layer, prev
        self.reason = None
        self._bound = False

    def _bind(self) -> None:
        self._bound = True
        try:
            from atom.models.kimi_k3 import akr_moe

            lib = _lib()
            if not lib.available():
                raise RuntimeError("needs gfx950 with FlyDSL")
            site = self.layer.self_attention_attn_res
            if not site.enabled or site.out_norm is None or site.num_blocks is None:
                raise RuntimeError("needs an enabled, bounded AttnRes with out_norm")
            if self.layer.hidden_size != HIDDEN:
                raise RuntimeError(f"hidden {self.layer.hidden_size}, needs {HIDDEN}")
            chain = akr_moe.layer_chain(self.prev.block_sparse_moe)
            if chain is None or chain.reason is not None:
                raise RuntimeError("the previous layer runs no akr MoE chain")
            self.chain = chain
            self.site = site
            self.quant = site.out_quant_dtype
            # The kernel's FP8 output is e4m3fn with a per-row fp32 scale.
            self.quant_out = (
                self.quant is not None
                and input_fp8_enabled()
                and self.quant == torch.float8_e4m3fn
                and _kernel_quant_out()
            )
            if self.quant is not None and input_fp8_enabled() and not self.quant_out:
                _log_once(
                    "attnres-in-fp8-off",
                    "Kimi-K3 fused AttnRes FP8 output off: needs e4m3fn and an "
                    "amd_kernels with quant_out (quant dtype %s)",
                    self.quant,
                )
            closes = site.block_size is not None and (
                site.layer_idx % site.block_size == 0
            )
            self.write_idx = site.layer_idx // site.block_size if closes else -1
            # bank rows the call reads (and writes, when the block closes)
            self.bank_rows = site.num_blocks + (1 if closes else 0)
            self.norm_w = _bf16(site.norm.weight)
            self.qk_w = _bf16(site.proj.weight)
            self.out_w = _bf16(site.out_norm.weight)
            self.eps = float(site.eps)
            self.out_eps = float(site.out_eps)
            self.comm = _comm(self.out_w.device)
            why = self.comm if isinstance(self.comm, str) else None
            if why:
                raise RuntimeError(why)
        except Exception as e:  # noqa: BLE001 - any failure keeps the stock path
            self.reason = f"{type(e).__name__}: {e}"
            _log_once(
                "attnres-in-off:" + self.reason,
                "Kimi-K3 fused all-reduce + AttnRes off at layer %d's input: %s",
                self.layer.layer_idx,
                self.reason,
            )
        else:
            _log_once(
                "attnres-in:on",
                "Kimi-K3 fused all-reduce + AttnRes + RMSNorm on at the layer "
                "inputs (MoE final all-reduce deferred)",
            )

    def defers(self, rows: int) -> bool:
        """Whether a step of ``rows`` rows defers ``prev``'s final all-reduce
        into this site: a function of the rows and of load-time state only,
        the same at both ends of every rank."""
        if not self._bound:
            self._bind()
        if self.reason is not None:
            return False
        from atom.models.kimi_k3 import akr_moe

        moe = self.prev.block_sparse_moe
        return (
            1 <= rows <= min(akr_moe.max_rows(), self.comm_rows())
            and not moe.takes_row_tail(rows)
            # a drafter tap on prev's output reads the whole sum
            and not self.prev._forward_hooks
            and not self.prev._forward_pre_hooks
        )

    def comm_rows(self) -> int:
        from amd_kernels.norm.allreduce_attnres_rmsnorm_h7168_ranks8 import kernel

        return kernel.MAX_ROWS

    def __call__(self, partial, prefix, block_residual):
        """``(hidden, prefix_out)`` of the site on ``prefix + all-reduce(partial)``:
        ``hidden`` bf16, or ``(fp8, scale)`` where the site folds the quant;
        ``prefix_out`` None when the block closes (banked)."""
        bank = None if block_residual is None else block_residual[:, : self.bank_rows]
        args = (
            partial,
            prefix,
            bank,
            self.norm_w,
            self.qk_w,
            self.site.num_blocks if bank is not None else 0,
            self.write_idx if bank is not None else -1,
            self.out_w,
            self.eps,
            self.out_eps,
        )
        quant_out = getattr(self, "quant_out", False)
        if quant_out:
            why = _lib().allreduce_attnres_rmsnorm_blocker(
                self.comm, *args, quant_out=True
            )
            if why is None:
                try:
                    (codes, scale), pout = self.comm.allreduce_attnres_rmsnorm(
                        *args, quant_out=True
                    )
                except Exception as e:  # noqa: BLE001 - the kernel did not build
                    # Deterministic (the same JIT on every rank), so every rank
                    # drops to the bf16 call below together; nothing launched.
                    self.quant_out = False
                    _log_once(
                        "attnres-in-fp8-fail",
                        "Kimi-K3 fused AttnRes FP8 output off: %s: %s",
                        type(e).__name__,
                        e,
                    )
                    return self(partial, prefix, block_residual)
                _log_once(
                    "attnres-in-fp8:on",
                    "Kimi-K3 fused AttnRes writes the KDA in_proj's FP8 input "
                    "(per-token quant in the same launch)",
                )
                return (codes, scale), (None if self.write_idx >= 0 else pout)
        why = _lib().allreduce_attnres_rmsnorm_blocker(self.comm, *args)
        if why is not None:
            # the partial still needs its all-reduce: the stock site on the sum
            _log_once(
                "attnres-in-declined:" + why.split(":")[-1][:40],
                "Kimi-K3 fused all-reduce + AttnRes declined a layer input: %s",
                why,
            )
            from aiter.dist.communication_op import tensor_model_parallel_all_reduce

            return self.site(
                prefix,
                block_residual,
                tensor_model_parallel_all_reduce(partial),
                None,
                close_block=True,
            )
        out, pout = self.comm.allreduce_attnres_rmsnorm(*args)
        if self.quant is not None:
            from aiter import QuantType, get_hip_quant

            out = get_hip_quant(QuantType.per_Token)(out, quant_dtype=self.quant)
        return out, (None if self.write_idx >= 0 else pout)


def input_site(layer):
    """The layer's ``InputSite`` (set at model build), or None."""
    return getattr(layer, "_akr_input", None)

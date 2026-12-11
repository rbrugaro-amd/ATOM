# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3.1 latent-MoE decode chain on the amd_kernels entries (``ATOM_K3_AKR_MOE``,
default off): vLLM's "kdamoe" MoE layer (``vllm/models/kimi_k3/amd/akr_moe.py``,
Inferact/amd-kernels ``moe/latent_moe_common`` + ``gemm/bf16_common``, Apache-2.0,
FlyDSL) on ATOM's production (non-mono) decode path, TP8, up to
``ATOM_K3_AKR_MOE_MAX_M`` rows:

  router GEMM + sigmoid/bias top-16 + BM16 sort aux, one launch
     (``router_sigmoid_bias_topk``, ``moe_sort_from_aux``)
  -> latent down projection with the MXFP4 activation quant in its epilogue
     (``bf16_latent_down_mxfp4_quant``)
  -> shared experts fork (ATOM's ``KimiMLP``, TP partial, on ``alt_stream``)
  -> routed experts, stage 1 + SiTUv2 + stage 2, slot sum (``mxfp4_moe_experts``)
  -> shared experts join (before the 8-rank tail kernel: nothing may run on
     another stream while its workgroups spin)
  -> latent all-reduce + RMSNorm + this rank's 896-column up-projection shard,
     added in place into the shared partial (``allreduce_latent_rmsnorm_up_proj``)
  -> one all-reduce of the [M, 7168] sum (ATOM's custom all-reduce).

ATOM's production path instead runs ~12 kernels here (router GEMM, top-k, two
sorting launches, the down GEMM, the activation quant + sort, the two expert
stages, the latent all-reduce, RMSNorm, the replicated [7168 x 3584] up
projection) plus the shared experts' own all-reduce on the alt stream.

Weights: no copies. The router and down-projection weights are read in the
checkpoint (row) layout, the experts' as views of the aiter-layout parameters
``FusedMoE`` holds, the up projection as this rank's row shard of the replicated
weight. A layer whose weights an entry rejects (its ``*_blocker``) keeps the
production path, logged once. The kernels need gfx950 and FlyDSL >= 0.5.5, and
``amd_kernels`` importable (a mount of the Inferact/amd-kernels checkout).
"""

import logging
import os

import torch

logger = logging.getLogger("atom")

MAX_M = 192
UP_ROWS = 896  # hidden / TP: the up-projection shard a rank owns
_LOGGED: set = set()


def enabled() -> bool:
    return os.environ.get("ATOM_K3_AKR_MOE", "0") == "1"


def max_rows() -> int:
    """Rows up to which a layer runs the chain (``ATOM_K3_AKR_MOE_MAX_M``, 1 .. 192;
    default 192)."""
    try:
        return max(1, min(MAX_M, int(os.environ.get("ATOM_K3_AKR_MOE_MAX_M", MAX_M))))
    except ValueError:
        return MAX_M


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _lib():
    from amd_kernels.moe import latent_moe_common

    return latent_moe_common


def _gemm():
    from amd_kernels.gemm import bf16_common

    return bf16_common


# device index -> the latent tail communicator (one per rank, collective to build)
_COMM: dict = {}
# (device index, rows) -> the router's sort aux (shared by the layers: they run in order)
_AUX: dict = {}
# device index -> [MAX_M, H] zeros: the chain's "shared" return (``deferred``)
_ZEROS: dict = {}


def _zeros(device, hidden: int) -> torch.Tensor:
    z = _ZEROS.get(device.index)
    if z is None:
        z = _ZEROS[device.index] = torch.zeros(
            MAX_M, hidden, dtype=torch.bfloat16, device=device
        )
    return z


def _comm(device):
    comm = _COMM.get(device.index)
    if comm is None:
        from aiter.dist.parallel_state import get_tp_group

        tp = get_tp_group()
        comm = _lib().prepare_latent_tail_comm(
            tp.rank_in_group,
            tp.cpu_group,
            device,
            up_rows=UP_ROWS,
            latent=3584,
        )
        _COMM[device.index] = comm
    return comm


def _aux(gate_w: torch.Tensor, m: int, topk: int) -> dict:
    key = (gate_w.device.index, m)
    aux = _AUX.get(key)
    if aux is None:
        aux = _AUX[key] = _lib().router_aux(
            gate_w, m, gate_w.device, topk=topk, zero_moe_buf=False
        )
    return aux


class LayerChain:
    """One ``KimiSparseMoeBlock``'s views for the chain, or the reason it cannot
    run it (``reason``)."""

    def __init__(self, moe) -> None:
        self.reason = None
        try:
            self._bind(moe)
        except Exception as e:  # noqa: BLE001 - any failure keeps the production path
            self.reason = f"{type(e).__name__}: {e}"

    def _bind(self, moe) -> None:
        lib = _lib()
        if not lib.available():
            raise RuntimeError("needs gfx950 with FlyDSL")
        if moe.tp_size != 8 or not moe.use_latent_moe or moe.shared_experts is None:
            raise RuntimeError("needs TP8 latent MoE with shared experts")
        if moe.routed_expert_norm is None:
            raise RuntimeError("needs the latent RMSNorm")
        ex = moe.experts
        qm = getattr(ex, "quant_method", None)
        # the aiter layouts (shuffle_weight / e8m0_shuffle) the entries read:
        # Mxfp4MoEMethod's FlyDSL-path preshuffle on gfx950, not GUGU rows
        if type(qm).__name__ != "Mxfp4MoEMethod" or getattr(
            qm, "is_guinterleave", False
        ):
            raise RuntimeError(
                f"experts {type(qm).__name__}: needs Mxfp4MoEMethod, no GU interleave"
            )
        if getattr(ex, "w13_swizzle_layout", None) is not None:
            raise RuntimeError("experts swizzled for another kernel")
        w = (ex.w13_weight, ex.w13_weight_scale, ex.w2_weight, ex.w2_weight_scale)
        self.weights = lib.prepare_moe_weights(*(t.data for t in w))
        why = self.weights if isinstance(self.weights, str) else None
        if why:  # the entry's reason
            raise RuntimeError(why)
        self.gate_w = moe.gate.weight.data
        self.bias = moe.gate.e_score_correction_bias.data
        self.topk = moe.top_k
        why = lib.router_sigmoid_bias_topk_weight_blocker(
            self.gate_w, self.bias, topk=self.topk
        )
        if why:
            raise RuntimeError(why)
        self.down_w = moe.routed_expert_down_proj.weight.data
        why = _gemm().bf16_latent_down_mxfp4_quant_weight_reason(self.down_w)
        if why:
            raise RuntimeError(why)
        up = moe.routed_expert_up_proj.weight.data
        if up.dtype != torch.bfloat16 or tuple(up.shape) != (moe.hidden_dim, 3584):
            raise RuntimeError(
                f"up_proj {up.dtype} {tuple(up.shape)}, needs bf16 [H, 3584]"
            )
        from aiter.dist.parallel_state import get_tp_group

        self.rank = get_tp_group().rank_in_group
        self.up_w = up[self.rank * UP_ROWS : (self.rank + 1) * UP_ROWS]
        self.norm_w = moe.routed_expert_norm.weight.data
        self.eps = float(moe.routed_expert_norm.eps)
        self.comm = _comm(self.up_w.device)
        why = self.comm if isinstance(self.comm, str) else None
        if why:
            raise RuntimeError(why)
        self.zeros = _zeros(self.up_w.device, moe.hidden_dim)

    def eligible(self, x: torch.Tensor) -> bool:
        return (
            self.reason is None
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and 1 <= x.shape[0] <= max_rows()
        )

    def deferred(self, m: int) -> torch.Tensor:
        """The (all-zero, read-only) second return of a block whose callers take
        two tensors (``KimiSparseMoeBlock.forward`` -> the next AttnRes's
        ``add_hidden2``; the post-attention op's schema has no optional): the
        chain's first return is already the whole output."""
        return self.zeros[:m]

    def forward(self, moe, x: torch.Tensor, defer: bool = False) -> torch.Tensor:
        """The routed + shared output of the layer, [M, H] bf16, all-reduced;
        with ``defer`` this rank's TP partial of it (the next layer's input
        site reduces it, ATOM_K3_AKR_ATTNRES_INPUT)."""
        from aiter.dist.communication_op import tensor_model_parallel_all_reduce

        lib, gl = _lib(), _gemm()
        m = x.shape[0]
        x = x.contiguous()
        aux = _aux(self.gate_w, m, self.topk)
        lib.router_sigmoid_bias_topk(
            x, self.gate_w, self.bias, 1.0, topk=self.topk, shuffled=False, aux=aux
        )
        sort = lib.moe_sort_from_aux(aux, weights=self.weights)
        codes, scales = gl.bf16_latent_down_mxfp4_quant(x, self.down_w, shuffled=False)
        # the shared experts fork after the down projection: its placement-
        # sensitive kernel (and the router) never run beside them (as vLLM)
        current = torch.cuda.current_stream()
        alt = moe.alt_stream
        if alt is not None:
            alt.wait_stream(current)
            with torch.cuda.stream(alt):
                shared = moe.shared_experts(x)
        else:
            shared = moe.shared_experts(x)
        routed = lib.mxfp4_moe_experts(codes, scales, self.weights, sort, reduce=True)
        if alt is not None:
            # join before the 8-rank tail kernel spins: no aux-stream kernel may
            # be in flight beside it (co-residency), and it reads ``shared``
            current.wait_stream(alt)
            shared.record_stream(current)
        lib.allreduce_latent_rmsnorm_up_proj(
            self.comm,
            routed,
            self.norm_w,
            self.up_w,
            shared.narrow(1, self.rank * UP_ROWS, UP_ROWS),
            None,
            self.eps,
        )
        if defer:
            return shared
        return tensor_model_parallel_all_reduce(shared)


def layer_chain(moe) -> LayerChain | None:
    """The block's chain (bound on first use, collective: every rank reaches a
    layer's first decode step together), or None when the switch is off."""
    if not enabled():
        return None
    chain = getattr(moe, "_akr_chain", None)
    if chain is None:
        chain = moe._akr_chain = LayerChain(moe)
        if chain.reason is not None:
            _log_once(
                "akr:" + chain.reason,
                "Kimi-K3 akr MoE chain off for %s: %s",
                moe.prefix,
                chain.reason,
            )
        else:
            _log_once("akr:on", "Kimi-K3 akr MoE chain on (up to %d rows)", max_rows())
    return chain

# SPDX-License-Identifier: Apache-2.0
"""aiter ``MegaMoEInternode`` for ``--moe-backend mega`` when EP spans nodes.

``MegaMoEInternode`` (``aiter.ops.flydsl.kernels.mega_moe_internode``,
ROCm/aiter#7297, #8082) is the gfx95x MegaMoE whose expert-parallel group
spans 2, 4 or 8 nodes of 8 GPUs: dispatch, GEMM1, activation, GEMM2 and
combine in one persistent kernel, the cross-node legs over mori's cco rails.
``MegaMoEV2`` (the single-node operator ``--moe-backend mega`` builds
otherwise) moves rows over xGMI only, so a multi-node EP group selects this
one instead (``spans_nodes``).

The operator differs from ``MegaMoEV2`` where ATOM meets it:

* Weights. A4W4 / A8W4 take GEMM1 in the plain FlyDSL preshuffle (gate rows
  then up rows, ``shuffle_weight`` 16x16, ``shuffle_scale``) -- the bytes the
  standard MXFP4 method writes with gate/up interleave off -- and GEMM2 in the
  A16W4 preshuffle (``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4``), as
  aiter's ``test_megamoe_internode.py`` prepares them. The method lays the
  layer's own parameters out that way in place (``build_internode_weights``);
  no second copy is kept.
* One instance per process, shared by every shape-identical MoE layer: the
  weights are runtime pointer arguments (``bind_weights``), so a CUDA graph
  captured after a bind keeps that layer's weights. It is built when the
  first layer's quant method sets up its experts -- every rank, the same
  order, before the KV budget is measured and before any capture -- because
  construction is collective (cco unique id broadcast, symmetric window,
  barrier).
* Capacity. ``max_tok_per_rank`` is a power of two shared by all ranks; the
  method asks for the configured ``max_num_batched_tokens`` rounded up to one
  (``internode_capacity``). Every forward moves the compiled capacity, so a
  decode server should keep ``--max-num-batched-tokens`` at its decode width.
* Transport. Its cco communicator is its own; it needs neither MoRI's EP
  all2all manager nor ``MORI_SHMEM_HEAP_SIZE`` (aiter's docstring), so this
  path never builds that manager and its symmetric heap.
* Tuning. aiter selects the stage tiles from its tune table
  (``AITER_CONFIG_MEGAMOE_INTERNODE`` overrides the CSV). The selected row is
  checked to be the same on every EP rank before the first forward
  (``check_settings_agree``): a rank on another table would build a different
  window layout and hang or corrupt its peers.
* Output. ``forward`` returns a view of an operator-owned buffer that the next
  forward overwrites; every layer shares that buffer, so the layer gets a copy.
* Concurrency. One forward in flight per instance, on one stream, and every
  CTA resident: no shared-expert side stream next to it, no TBO.
* Shared expert (``ATOM_MEGA_INTERNODE_SHARED_IN=1``). A latent MoE block at
  TP 1 whose shared MLP is per-token FP8 (``ptpc_fp8``) can hand it to the
  operator (aiter ``shared_in``): the kernel computes it on CTAs that would
  wait for the dispatch, and the layer gets its rows next to the routed ones
  (``FusedMoE.forward_shared_in``). The operator is then built with the shared
  expert's dims, which the block attaches to the layer before loading.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Callable

import torch

from atom.utils import envs

logger = logging.getLogger("atom")

GPUS_PER_NODE = 8
# Node counts aiter's operator accepts (`MegaMoEInternode._validate_args`).
SUPPORTED_NODES = (2, 4, 8)
COMM_QUANTS = ("fp8", "none")
QUANTS = ("a4w4",)

# key -> operator; one per distinct construction, normally exactly one.
_OPS: dict[tuple, Any] = {}
_SETTINGS_AGREED: set[tuple] = set()


def spans_nodes(ep_size: int, local_ep_size: int) -> bool:
    """Whether an EP group of ``ep_size`` ranks, ``local_ep_size`` of them on
    each node, crosses a node boundary."""
    return int(local_ep_size) > 0 and int(ep_size) > int(local_ep_size)


def internode_capacity(max_num_tokens: int) -> int:
    """The operator's ``max_tok_per_rank``: a power of two covering
    ``max_num_tokens``. Every rank derives it from the same config."""
    rows = max(int(max_num_tokens), 1)
    return 1 << (rows - 1).bit_length()


def check_internode_layout(
    *,
    ep_size: int,
    local_ep_size: int,
    num_experts: int,
    topk: int,
    num_fused_shared_experts: int,
    gate_up_interleave: bool,
    hidden_pad: int,
    intermediate_pad: int,
    has_bias: bool,
    activation_name: str,
) -> None:
    """Refuse a layer the operator cannot run, before anything is allocated.

    The same answer on every rank (config only), so no rank raises alone."""
    if local_ep_size != GPUS_PER_NODE or ep_size % GPUS_PER_NODE:
        raise ValueError(
            "MegaMoEInternode runs 8 EP ranks per node; got "
            f"ep_size={ep_size}, {local_ep_size} per node"
        )
    if ep_size // GPUS_PER_NODE not in SUPPORTED_NODES:
        raise ValueError(
            f"MegaMoEInternode spans {SUPPORTED_NODES} nodes; got "
            f"{ep_size // GPUS_PER_NODE}"
        )
    if num_experts % ep_size:
        raise ValueError(
            f"{num_experts} routed experts do not split over {ep_size} EP ranks"
        )
    if not 1 <= topk <= 16:
        raise ValueError(f"MegaMoEInternode routes top-1..16, got top-{topk}")
    if num_fused_shared_experts:
        raise ValueError(
            "MegaMoEInternode routes the routed experts only; this layer fuses "
            f"{num_fused_shared_experts} shared expert(s) into the dispatch"
        )
    if gate_up_interleave:
        raise ValueError(
            "MegaMoEInternode reads GEMM1 with gate rows before up rows; unset "
            "ATOM_MOE_GU_ITLV (and MXFP8 activations, which force it)"
        )
    if hidden_pad or intermediate_pad:
        raise ValueError(
            "MegaMoEInternode takes unpadded expert weights; got "
            f"hidden_pad={hidden_pad}, intermediate_pad={intermediate_pad}"
        )
    if has_bias:
        raise ValueError("MegaMoEInternode has no expert bias")
    if activation_name not in ("silu", "situv2"):
        raise ValueError(
            f"MegaMoEInternode runs SiLU or SiTUv2 gates, got {activation_name}"
        )


def activation_name(activation: Any) -> str:
    """aiter's ``ActivationType`` as the operator's ``act`` string."""
    name = str(getattr(activation, "name", activation)).lower()
    return name.rsplit(".", 1)[-1]


def situ_betas(act: str, beta: Any, linear_beta: Any) -> tuple[float, float]:
    """The SiTUv2 coefficients as the floats the operator takes. A SiTUv2
    model must give both (Kimi-K3: ``activation_situ_beta`` /
    ``activation_situ_linear_beta``); the operator's 1.0 default would change
    the activation silently. SiLU ignores them."""
    if act != "situv2":
        return 1.0, 1.0
    if beta is None or linear_beta is None:
        raise ValueError(
            "a SiTUv2 MoE needs activation_situ_beta and "
            "activation_situ_linear_beta from the model config"
        )
    return _as_float(beta), _as_float(linear_beta)


def _as_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("MegaMoEInternode takes one SiTUv2 beta per model")
        return float(value.reshape(()).item())
    return float(value)


def build_internode_weights(layer: torch.nn.Module) -> None:
    """Lay the layer's raw (checkpoint-order) MXFP4 experts out as the
    operator reads them, in place.

    w13 [E, 2*inter, hidden/2] + e8m0 [E, 2*inter, hidden/32]: the plain FlyDSL
    preshuffle (gate rows, then up rows). w2 [E, hidden, inter/2] + e8m0
    [E, hidden, inter/32]: the A16W4 preshuffle. Mirrors aiter's
    ``op_tests/multigpu_tests/test_megamoe_internode.py`` ``prepare_weights``."""
    from aiter.ops.shuffle import (
        shuffle_scale,
        shuffle_scale_a16w4,
        shuffle_weight,
        shuffle_weight_a16w4,
    )

    w13 = layer.w13_weight.data
    experts = int(w13.shape[0])
    if experts != int(layer.local_num_experts):
        raise RuntimeError(
            "MegaMoEInternode weights must hold exactly this rank's routed "
            f"experts: weights={experts}, local={layer.local_num_experts}"
        )
    layer.w13_weight.data = shuffle_weight(w13, layout=(16, 16)).contiguous()
    s13 = layer.w13_weight_scale.data
    s13 = s13.reshape(-1, s13.shape[-1])
    layer.w13_weight_scale.data = shuffle_scale(s13).contiguous()

    w2 = layer.w2_weight.data
    layer.w2_weight.data = shuffle_weight_a16w4(w2, 16, False).contiguous()
    s2 = layer.w2_weight_scale.data
    s2 = s2.reshape(-1, s2.shape[-1])
    layer.w2_weight_scale.data = shuffle_scale_a16w4(s2, experts, False).contiguous()
    layer.w13_weight.is_shuffled = True
    layer.w2_weight.is_shuffled = True


def _operator_class():
    from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode

    return MegaMoEInternode


def operator_settings(op: Any) -> tuple:
    """What a rank's operator was built with that its peers must share:
    geometry, capacity, wires, and the tune row its environment selected."""
    s2 = getattr(op, "_s2_tuned", None) or {}
    return (
        op.world_size,
        op.model_dim,
        op.inter_dim,
        op.experts,
        op.topk,
        op.quant,
        op.mtpr,
        op.comm_quant,
        op.act,
        op.situ_beta,
        op.situ_linear_beta,
        repr(getattr(op, "_shared", None)),
        tuple(sorted((getattr(op, "_s1_tile", None) or {}).items())),
        tuple(sorted((str(k), str(v)) for k, v in s2.items())),
        getattr(op, "buffer_layout", None),
    )


def check_settings_agree(
    op: Any, gather: Callable[[Any], list], key: tuple | None = None
) -> None:
    """Refuse an EP group whose ranks built different operators.

    Collective over the EP group (``gather`` is its all_gather_object), once
    per operator, right after construction and before any forward."""
    settings = operator_settings(op)
    if key is not None and key in _SETTINGS_AGREED:
        return
    gathered = gather(settings)
    if any(s != gathered[0] for s in gathered):
        differing = [i for i, s in enumerate(gathered) if s != gathered[0]]
        raise RuntimeError(
            "MegaMoEInternode was built differently across EP ranks (tune table "
            "via AITER_CONFIG_MEGAMOE_INTERNODE, ATOM_MEGA_INTERNODE_COMM_QUANT, "
            f"or max_num_batched_tokens); ranks {differing} differ from rank 0: "
            f"{gathered[differing[0]]} vs {gathered[0]}"
        )
    if key is not None:
        _SETTINGS_AGREED.add(key)


def _gather_over_ep_group(value: Any) -> list:
    import torch.distributed as dist
    from aiter.dist.parallel_state import get_ep_group

    ep = get_ep_group()
    gathered = [None] * ep.world_size
    dist.all_gather_object(gathered, value, group=ep.cpu_group)
    return gathered


def get_or_build_internode_op(
    *,
    rank: int,
    world_size: int,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    mtpr: int,
    act: str,
    situ_beta: float,
    situ_linear_beta: float,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    quant: str = "a4w4",
    comm_quant: str | None = None,
    shared_expert_dims: tuple[int, int] | None = None,
    operator_cls: Callable[..., Any] | None = None,
    gather: Callable[[Any], list] | None = None,
) -> Any:
    """The process's operator for this geometry, built on first use.

    ``shared_expert_dims``: (hidden, intermediate) of a shared expert the
    kernel computes too (see the module docstring), else None.
    ``operator_cls`` / ``gather`` default to aiter's operator and the EP
    group's all_gather_object; tests pass their own."""
    comm_quant = comm_quant or envs.ATOM_MEGA_INTERNODE_COMM_QUANT
    if comm_quant not in COMM_QUANTS:
        raise ValueError(
            f"ATOM_MEGA_INTERNODE_COMM_QUANT must be one of {COMM_QUANTS}, "
            f"got {comm_quant!r}"
        )
    if quant not in QUANTS:
        raise ValueError(f"MegaMoEInternode is wired for {QUANTS}, got {quant!r}")
    key = (
        rank,
        world_size,
        model_dim,
        inter_dim,
        experts,
        topk,
        quant,
        mtpr,
        act,
        situ_beta,
        situ_linear_beta,
        comm_quant,
        shared_expert_dims,
    )
    op = _OPS.get(key)
    if op is not None:
        return op
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "MegaMoEInternode must be built before graph capture: its "
            "construction is collective and allocates a symmetric window"
        )
    cls = operator_cls or _operator_class()
    free_before = _free_bytes()
    with torch.inference_mode(False), torch.no_grad():
        op = cls(
            rank=rank,
            world_size=world_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            quant=quant,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            max_tok_per_rank=mtpr,
            act=act,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            comm_quant=comm_quant,
            gpus_per_node=GPUS_PER_NODE,
            **(
                {
                    "shared_expert_dims": tuple(shared_expert_dims),
                    "shared_block_m": envs.ATOM_MEGA_INTERNODE_SHARED_BLOCK_M,
                    "shared_ctas": envs.ATOM_MEGA_INTERNODE_SHARED_CTAS,
                }
                if shared_expert_dims is not None
                else {}
            ),
        )
    check_settings_agree(op, gather or _gather_over_ep_group, key)
    _OPS[key] = op
    free_after = _free_bytes()
    if rank == 0:
        s1 = getattr(op, "_s1_tile", None) or {}
        logger.info(
            "[MEGA-INTERNODE] built: ep=%d experts/rank=%d hidden=%d inter=%d "
            "top-%d quant=%s comm_quant=%s act=%s betas=(%s, %s) "
            "max_tok_per_rank=%d shared=%s stage1=%s stage2=%s kernel=%s device_bytes=%s",
            world_size,
            experts // world_size,
            model_dim,
            inter_dim,
            topk,
            quant,
            comm_quant,
            act,
            situ_beta,
            situ_linear_beta,
            mtpr,
            shared_expert_dims,
            dict(s1),
            dict(getattr(op, "_s2_tuned", None) or {}),
            getattr(op, "stage1_kernel_name", None),
            (
                None
                if free_before is None or free_after is None
                else free_before - free_after
            ),
        )
    return op


def _free_bytes() -> int | None:
    if not torch.cuda.is_available():
        return None
    try:
        return int(torch.cuda.mem_get_info()[0])
    except RuntimeError:
        return None


def close_internode_ops() -> None:
    """Close every operator this process built (collective, as building was).
    Every close is attempted; the first error is raised after all ran."""
    ops = list(_OPS.values())
    _OPS.clear()
    _SETTINGS_AGREED.clear()
    error = None
    for op in reversed(ops):
        try:
            op.close()
        except Exception as exc:  # noqa: BLE001 - re-raised below
            logger.exception("MegaMoEInternode close failed")
            error = error or exc
    if error is not None:
        raise error


def _layer_index(layer) -> int | None:
    """The MoE layer's model layer number: its ``layer_id`` when set, else the
    first integer in its prefix (``model.layers.<n>.<...>.experts``)."""
    layer_id = getattr(layer, "layer_id", None)
    if layer_id is not None:
        return int(layer_id)
    import re

    match = re.search(r"\.(\d+)\.", str(getattr(layer, "prefix", "")))
    return int(match.group(1)) if match else None


class MegaInternodeFusedExperts:
    """``MegaMoEInternode`` as the whole-pipeline ``fused_experts`` backend.

    Reached by duck typing from ``Mxfp4MoEMethod.apply``'s
    ``self.fused_experts(...)`` tail, like ``MegaFusedExperts``; not an
    ``nn.Module`` (it holds the layer, which would otherwise become a
    submodule cycle)."""

    def __init__(
        self, layer: torch.nn.Module, op: Any, recorder: "RouteRecorder | None" = None
    ) -> None:
        self._layer = layer
        self._op = op
        self._recorder = recorder
        self._shared_in = None

    @property
    def op(self) -> Any:
        return self._op

    @property
    def supports_shared_in(self) -> bool:
        """Whether the operator was built with a shared expert."""
        return getattr(self._op, "_shared", None) is not None

    @contextmanager
    def shared_in_call(self, shared_in: Any):
        """Run the one forward inside the block with ``shared_in`` (an aiter
        ``SharedExpertInput``); the yielded object's ``shared`` then holds the
        shared expert's rows. The layer's forward owns the call, inside its
        custom op, so every eager call and every capture sees it."""
        if not self.supports_shared_in:
            raise RuntimeError("the MegaMoEInternode operator has no shared expert")
        if self._shared_in is not None:
            raise RuntimeError("nested MegaMoEInternode shared_in calls")
        result = _SharedResult()
        self._shared_in = (shared_in, result)
        try:
            yield result
        finally:
            self._shared_in = None
        if result.shared is None:
            raise RuntimeError("the MoE forward did not reach MegaMoEInternode")

    def __call__(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w1: torch.Tensor | None = None,
        w2: torch.Tensor | None = None,
        w1_scale: torch.Tensor | None = None,
        w2_scale: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        x_scale: torch.Tensor | None = None,
        **_ignored,
    ) -> torch.Tensor:
        if apply_router_weight_on_input:
            raise NotImplementedError(
                "MegaMoEInternode weights routes after GEMM2 only"
            )
        if x_scale is not None:
            raise ValueError("MegaMoEInternode quantizes bf16 rows itself")
        layer = self._layer
        if int(topk_ids.shape[1]) != int(self._op.topk):
            raise ValueError(
                f"routing gives top-{topk_ids.shape[1]}, the operator was built "
                f"for top-{self._op.topk}"
            )
        if self._recorder is not None:
            self._recorder.stage(_layer_index(layer), topk_ids, topk_weights)
        # The layer's own parameters, in the operator's layout since loading.
        self._op.bind_weights(
            w1 if w1 is not None else layer.w13_weight,
            w1_scale if w1_scale is not None else layer.w13_weight_scale,
            w2 if w2 is not None else layer.w2_weight,
            w2_scale if w2_scale is not None else layer.w2_weight_scale,
        )
        pending = self._shared_in
        with torch.inference_mode(False), torch.no_grad():
            out = self._op.forward(
                hidden_states.contiguous(),
                topk_weights.to(torch.float32).contiguous(),
                topk_ids.to(torch.int32).contiguous(),
                mask_invalid_slots=True,
                **({"shared_in": pending[0]} if pending is not None else {}),
            )
        if pending is not None:
            out, shared = out
            if pending[1].shared is not None:
                raise RuntimeError("one shared_in call reached the operator twice")
            # The operator's buffers are shared by every layer it serves.
            pending[1].shared = shared.clone()
        return out.clone()


class _SharedResult:
    """The shared rows of one ``shared_in_call``."""

    shared: torch.Tensor | None = None


class RouteRecorder:
    """Records the routing MegaMoEInternode receives on this rank, for skew
    analysis and replay in aiter's operator test
    (``ATOM_MEGA_INTERNODE_ROUTE_DUMP``: a directory). Debug only.

    Graph-safe: every forward copies its top-k ids and weights into a
    per-layer device buffer (``stage``; captured into CUDA graphs like any
    other copy), and the model runner calls ``end_step`` after each forward.
    Steps are counted on every rank alike (DP lockstep); recording starts at
    the first step after ``<dir>/START`` appears (checked every
    ``check_every`` steps) and keeps ``limit`` steps, each a snapshot of all
    layers taken in stream order after the step, then writes
    ``<dir>/route_rank<rank>.pt``: a list of ``(step, layer_id, topk_ids int32
    [rows, k], topk_weights float16 [rows, k])``. Equal step numbers on two
    ranks are the same collective step."""

    def __init__(self, directory: str, rank: int, limit: int, check_every: int = 16,
                 capacity: int = 256, topk: int = 16):
        self._dir = directory
        self._rank = int(rank)
        self._limit = int(limit)
        self._check_every = max(int(check_every), 1)
        self._capacity = int(capacity)
        self._topk = int(topk)
        self._ids: dict[int, torch.Tensor] = {}
        self._wts: dict[int, torch.Tensor] = {}
        self._rows: dict[int, torch.Tensor] = {}
        self._steps = 0
        self._active = False
        self._kept = 0
        self._out: list = []
        self._written = False

    def stage(self, layer_id, topk_ids: torch.Tensor, topk_weights: torch.Tensor):
        """Copy this forward's routing into the layer's device buffer."""
        if self._written:
            return
        layer = -1 if layer_id is None else int(layer_id)
        if layer not in self._ids:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return  # buffers are allocated by the eager warm-up first
            dev = topk_ids.device
            self._ids[layer] = torch.full(
                (self._capacity, self._topk), -1, dtype=torch.int32, device=dev
            )
            self._wts[layer] = torch.zeros(
                (self._capacity, self._topk), dtype=torch.float16, device=dev
            )
            self._rows[layer] = torch.zeros(1, dtype=torch.int32, device=dev)
        rows = min(int(topk_ids.shape[0]), self._capacity)
        self._ids[layer][:rows].copy_(topk_ids[:rows])
        self._wts[layer][:rows].copy_(topk_weights[:rows])
        self._rows[layer].fill_(rows)

    def end_step(self) -> None:
        """After a forward: count the step; snapshot it when armed."""
        if self._written:
            return
        step = self._steps
        self._steps += 1
        if not self._active:
            if step % self._check_every:
                return
            import os

            self._active = os.path.exists(os.path.join(self._dir, "START"))
            if not self._active:
                return
        for layer in sorted(self._ids):
            rows = int(self._rows[layer].item())
            self._out.append(
                (
                    step,
                    layer,
                    self._ids[layer][:rows].to("cpu", copy=True),
                    self._wts[layer][:rows].to("cpu", copy=True),
                )
            )
        self._kept += 1
        if self._kept >= self._limit:
            self.flush()

    def flush(self) -> None:
        if self._written or not self._out:
            return
        import os

        os.makedirs(self._dir, exist_ok=True)
        torch.save(self._out, os.path.join(self._dir, f"route_rank{self._rank}.pt"))
        self._written = True
        logger.info(
            "[MEGA-INTERNODE] wrote %d steps of routing to %s", self._kept, self._dir
        )


_RECORDERS: dict[int, RouteRecorder] = {}


def route_recorder(rank: int) -> RouteRecorder | None:
    """The rank's one recorder, shared by every layer, when
    ``ATOM_MEGA_INTERNODE_ROUTE_DUMP`` names a directory, else None."""
    directory = envs.ATOM_MEGA_INTERNODE_ROUTE_DUMP
    if not directory:
        return None
    if rank not in _RECORDERS:
        _RECORDERS[rank] = RouteRecorder(
            directory, rank, envs.ATOM_MEGA_INTERNODE_ROUTE_DUMP_STEPS
        )
    return _RECORDERS[rank]


def end_routing_step() -> None:
    """Model-runner hook after each forward (no-op unless recording)."""
    for recorder in _RECORDERS.values():
        recorder.end_step()

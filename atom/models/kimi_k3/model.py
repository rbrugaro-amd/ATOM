# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Inference-only Kimi-K3 text model.

The checkpoint is multimodal, but ATOM serves the text path here.  The language
weights live under ``language_model.*`` in the checkpoint, so this module keeps
the same object hierarchy and skips the vision tower/projector tensors.
"""

import itertools
import logging
import weakref
from functools import lru_cache
from typing import ClassVar, NamedTuple

import torch
from aiter import ActivationType, QuantType, dtypes
from aiter.dist.communication_op import tensor_model_parallel_all_reduce
from aiter.dist.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from einops import rearrange
from torch import nn

from atom.config import Config, QuantizationConfig, get_current_atom_config
from atom.distributed.dcp_utils import get_dcp_world_size
from atom.distributed.tp_row_comm import (
    SITE_MOE_FRONT,
    SITE_MOE_INPUT,
    SITE_RESIDUAL,
    pad_rows,
)
from atom.distributed.tp_rows import TpRowShard
from atom.model_ops.attention_mla import (
    MLAModules,
    qrep_tp_override,
)
from atom.model_ops.attention_residual import AttnRes
from atom.model_ops.base_attention import Attention
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.fla_ops.fused_sigmoid_gating import (
    fused_sigmoid_gating_delta_rule_update,
)
from atom.model_ops.fla_ops.replayssm import (
    replayssm_kda_fused_update,
    replayssm_sigmoid_gating_delta_rule,
)
from atom.model_ops.fla_ops.state_checkpoint import write_state_checkpoints
from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    MergedReplicatedLinear,
    ReplicatedLinear,
    RowParallelLinear,
    mxfp4_k_pad_align,
    use_fp4_non_shuffle_triton_gemm,
    use_mxfp4_preshuffle_triton_gemm,
    uses_mxfp4_n32k4_scale,
)
from atom.model_ops.mamba_ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from atom.model_ops.module_dispatch_ops import (
    maybe_dual_stream_forward_op,
    maybe_dual_stream_split_forward_op,
)
from atom.model_ops.moe import FusedMoE
from atom.model_ops.rotary_embedding import NoPositionalRotaryEmbedding
from atom.model_ops.triton_fused_sigmoid_mul_quant import fused_sigmoid_mul_maybe_quant
from atom.model_ops.utils import atom_parameter
from atom.models.deepseek_v2 import (
    FusedIndexerProjection,
    Indexer,
    indexer_projection_fusable,
)
from atom.models.kimi_k3 import akr_attnres, akr_moe
from atom.models.kimi_k3.mono.plan import kda_metadata as step_kda_metadata
from atom.models.utils import (
    IntermediateTensors,
    PPMissingLayer,
    make_layers,
    maybe_prefix,
    pp_holds_embedding,
)
from atom.plugin.prepare import is_plugin_mode
from atom.quant_spec import effective_layer_quant
from atom.utils import envs, mark_spliting_op
from atom.utils.custom_register import direct_register_custom_op
from atom.utils.decorators import mark_trace, support_torch_compile
from atom.utils.forward_context import get_forward_context
from atom.utils.region_graph import (
    eager_region,
    prefill_token_graph_capture,
    token_graph,
)
from atom.utils.tbo.ubatching import tbo_active

logger = logging.getLogger("atom")

# TP8/gfx950 Kimi-K3.1-Pro at C1: 4K was the lowest tested prefill with
# lower first-choices-chunk TTFT (4K/8K/12K/16K tested). Below 4K is unmeasured;
# this floor does not locate the exact crossover. Other TP widths are
# unmeasured and stay replicated.
_MOE_ROW_SHARD_MIN_TOKENS = 4096
_MOE_ROW_SHARD_TP_SIZE = 8
_local_front_logged = False


def row_local_front(
    gate: nn.Module, down_proj: nn.Module, hidden_rows: torch.Tensor, rows
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(router_logits, routed_input)` of every row of a row-sharded step,
    with the router gate and the latent down-projection run on this rank's
    rows only.

    Both are replicated GEMMs, so running them on all rows on every rank
    repeats the same work TP times. Here each rank projects its own rows and
    all-gathers the logits and the latent (`SITE_MOE_FRONT`, never
    quantized). Two gathers rather than one of `[latent | logits]`: their
    outputs are already the contiguous tensors the fused MoE takes, and on
    MI355X TP8 that beats one gather plus the two split copies. Every row
    sees the same weights and the same input, so only the GEMM kernel the
    smaller row count selects can change the result."""
    global _local_front_logged
    if not _local_front_logged:
        _local_front_logged = True
        logger.info(
            "Kimi-K3 row tail: router gate + latent down-projection on local "
            "rows (%d rows per rank of %d), then all-gathered",
            hidden_rows.shape[0],
            rows.num_tokens,
        )
    router_logits = rows.gather(gate(hidden_rows), SITE_MOE_FRONT)
    routed_input = rows.gather(down_proj(hidden_rows), SITE_MOE_FRONT)
    return router_logits, routed_input


@lru_cache(maxsize=32)
def _log_fused_kda_route(tp_size, max_seqs, num_heads, capacity):
    # After pool qualification; deduplicate the same geometry across layers.
    log = logging.getLogger("atom")
    if capacity:
        log.info(
            "Fused KDA one-wave guard: at most %d padded requests per step and "
            "%d rows per verify window (tp=%d, local_heads=%d); other steps use "
            "the split fallback.",
            max_seqs,
            capacity,
            tp_size,
            num_heads,
        )
    else:
        log.info(
            "Fused KDA off: f_b_proj or the ReplaySSM pool does not qualify "
            "(tp=%d, local_heads=%d); decode and verify use the split path.",
            tp_size,
            num_heads,
        )


class RoutedRows(NamedTuple):
    """Every row of a row-tail step as the routed experts take it, routed
    and quantized on the rows' owner (`row_local_routed_front`):
    `FusedMoE.forward_routed_rows(*rows)`."""

    x: torch.Tensor  # [T, latent / 2] MXFP4 (fp4x2)
    topk_weights: torch.Tensor  # [T, top_k]
    topk_ids: torch.Tensor  # [T, top_k]
    x_scale: torch.Tensor  # [T, latent / 32] e8m0


_routed_front_logged = False


def row_local_routed_front(
    gate: nn.Module,
    down_proj: nn.Module,
    experts: FusedMoE,
    hidden_rows: torch.Tensor,
    rows,
) -> RoutedRows:
    """`row_local_front` that moves what the routed experts take instead of
    the router logits and the bf16 latent (ATOM_K3_ROW_TAIL_ROUTED_WIRE).

    The owner runs the gate and the latent down-projection on its rows as
    `row_local_front` does, then routes them (`FusedMoE.route_rows`: the
    per-row top-k `forward` runs) and quantizes the latent to the experts'
    MXFP4 (`quantize_rows_for_experts`: the per-row quant fused_moe runs
    first). One gather then moves fp4 data, top-k weights and ids and e8m0
    scales, 2,032 instead of 8,960 bytes a row at K3.1's 896 experts and
    3,584 latent. Every step is per row, so the experts see the bytes
    `row_local_front` + `forward` would hand them."""
    global _routed_front_logged
    if not _routed_front_logged:
        _routed_front_logged = True
        logger.info(
            "Kimi-K3 row tail: routing + MXFP4 latent on local rows (%d rows per "
            "rank of %d), then all-gathered as top-k + fp4 + scales",
            hidden_rows.shape[0],
            rows.num_tokens,
        )
    router_logits = gate(hidden_rows)
    latent = down_proj(hidden_rows)
    topk_weights, topk_ids = experts.route_rows(latent, router_logits)
    x, x_scale = experts.quantize_rows_for_experts(latent)
    return RoutedRows(*rows.gather_parts([x, topk_weights, topk_ids, x_scale]))


def _text_config(config):
    return getattr(config, "text_config", config)


def _normalize_kimi_config(config) -> None:
    """Fill the aliases expected by shared ATOM MoE/GDN infrastructure."""

    config.n_routed_experts = getattr(config, "n_routed_experts", config.num_experts)
    config.num_experts_per_tok = getattr(
        config, "num_experts_per_tok", config.num_experts_per_token
    )
    config.n_shared_experts = getattr(
        config, "n_shared_experts", getattr(config, "num_shared_experts", 0)
    )
    config.norm_topk_prob = getattr(
        config, "norm_topk_prob", getattr(config, "moe_renormalize", True)
    )
    config.scoring_func = getattr(
        config, "scoring_func", getattr(config, "moe_router_activation_func", "sigmoid")
    )
    config.n_group = getattr(config, "n_group", getattr(config, "num_expert_group", 1))

    lin = getattr(config, "linear_attn_config", {}) or {}
    config.linear_num_key_heads = getattr(
        config, "linear_num_key_heads", lin.get("num_heads", config.num_attention_heads)
    )
    config.linear_num_value_heads = getattr(
        config,
        "linear_num_value_heads",
        lin.get("num_heads", config.num_attention_heads),
    )
    config.linear_key_head_dim = getattr(
        config, "linear_key_head_dim", lin.get("head_dim", config.qk_nope_head_dim)
    )
    config.linear_value_head_dim = getattr(
        config, "linear_value_head_dim", lin.get("head_dim", config.v_head_dim)
    )
    config.linear_conv_kernel_dim = getattr(
        config, "linear_conv_kernel_dim", lin.get("short_conv_kernel_size", 4)
    )
    config.kimi_full_attn_layers = [int(i) - 1 for i in lin.get("full_attn_layers", [])]
    config.kimi_kda_layers = [int(i) - 1 for i in lin.get("kda_layers", [])]

    # Keep the logical Q/K head width available to shared model infrastructure.
    config.head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    if getattr(config, "rope_parameters", None) is None:
        config.rope_parameters = {
            "rope_theta": getattr(config, "rope_theta", 10000.0),
            "rope_type": "default",
        }


def _kda_packed_modules_mapping(
    kda_layer_indices: list[int],
) -> dict[str, tuple[str, int]]:
    mapping = {
        ".gate_proj": (".gate_up_proj", 0),
        ".up_proj": (".gate_up_proj", 1),
        ".q_a_proj": (".fused_qkv_a_proj", 0),
        ".kv_a_proj_with_mqa": (".fused_qkv_a_proj", 1),
    }
    projection_names = ("q_proj", "k_proj", "v_proj", "g_proj")
    for layer_idx in kda_layer_indices:
        prefix = f".layers.{layer_idx}.self_attn."
        for shard_id, projection_name in enumerate(projection_names):
            mapping[f"{prefix}{projection_name}"] = (f"{prefix}in_proj", shard_id)
    return mapping


def _kimi_packed_modules_mapping(config) -> dict[str, tuple[str, int]]:
    mapping = _kda_packed_modules_mapping(config.kimi_kda_layers)
    for layer_idx in getattr(config, "dsa_layer_indices", ()):
        prefix = f".layers.{layer_idx}.self_attn."
        mapping[f"{prefix}indexer.wk"] = (f"{prefix}fused_qkv_a_proj", 2)
        mapping[f"{prefix}indexer.weights_proj"] = (f"{prefix}fused_qkv_a_proj", 3)
    return mapping


def _extract_layer_idx(prefix: str) -> int:
    for part in reversed(prefix.split(".")):
        if part.isdigit():
            return int(part)
    return 0


# RMSNorm+quant fusion is scheme-agnostic: the aiter fused RMSNorm kernels
# (RMSNorm._aiter_rms_quant and deepseek's _fuse_rmsnorm_quant) emit any of these
# dynamic activation quant layouts, so a preceding norm can fold the quant for a
# Linear that runs one of them.
_RMS_FUSABLE_QUANT_TYPES = (
    QuantType.per_1x32,
    QuantType.per_1x128,
    QuantType.per_Token,
)


def _is_e8m0_blockscale(
    quant_config: QuantizationConfig | None, quant_type: QuantType
) -> bool:
    """Whether a per_1x128 consumer runs E8M0 block scales (same test as
    LinearBase). The MLA q/kv norm then emits E8M0 scales; the FP32-scale o_proj
    producer stands down."""
    return (
        quant_config is not None
        and quant_type.value == QuantType.per_1x128.value
        and quant_config.blockscale_e8m0_scale
    )


def _routed_mxfp4_source(
    quant_config: QuantizationConfig | None, prefixes: tuple[str, ...]
) -> torch.dtype | None:
    """ATOM_K3_ROUTED_MXFP4: the pre-#2776 latent routed projections.

    The checkpoint stores `routed_expert_{up,down}_proj` in BF16, which
    `QuantizationConfig` now keeps unquantized. When the checkpoint's own
    scheme for them is MXFP4 per_1x32, drop them from that set so they resolve
    to it again, and return BF16 as their source dtype: the Linear loads the
    BF16 weight and quantizes it to MXFP4 after load. None (stay BF16) otherwise.
    """
    if quant_config is None:
        return None
    from atom.model_loader.weight_utils import checkpoint_layer_key

    keys = {checkpoint_layer_key(p) for p in prefixes}
    stored = quant_config._stored_unquantized
    quant_config._stored_unquantized = stored - keys
    for p in prefixes:
        spec = quant_config.get_layer_quant_config(p)
        if not (
            spec.quant_type == QuantType.per_1x32
            and spec.quant_dtype == getattr(torch, "float4_e2m1fn_x2", None)
        ):
            quant_config._stored_unquantized = stored
            return None
    return torch.bfloat16


class SituAndMul(nn.Module):
    def __init__(
        self,
        beta: float = 1.0,
        linear_beta: float | None = None,
        fused_quant: bool = False,
    ):
        super().__init__()
        self.beta = beta
        self.linear_beta = linear_beta
        # Fuse per-token FP8 quant into the activation only when the consuming
        # down_proj runs a8w8 per-token FP8 AND linear_beta is set (the aiter
        # kernel always applies the linear-beta tanh to the up half).
        self.fused_quant = fused_quant and linear_beta is not None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        from atom.model_ops.kimi_k3 import situ_and_mul_maybe_quant

        # Always (activation, scale): (fp8, scale) when fused, else (bf16, None),
        # so KimiMLP takes the same down_proj(x_scale=) call site.
        return situ_and_mul_maybe_quant(
            x, self.beta, self.linear_beta, quant=self.fused_quant
        )


class KimiRMSNormGated(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float,
        quant_type: QuantType | None = None,
        quant_dtype: torch.dtype | None = None,
        weight_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.weight = atom_parameter(torch.ones(hidden_size, dtype=weight_dtype))
        self.variance_epsilon = eps
        # When ``quant_type`` names a fusable per-token scheme, the per-head
        # sigmoid-gated norm also emits (quantized, scale) so the consuming
        # o_proj skips its standalone quant; otherwise it returns a bf16 tensor.
        self.quant_type = quant_type
        self.quant_dtype = quant_dtype

    def forward(self, x: torch.Tensor, gate: torch.Tensor, *, is_prefill: bool = False):
        from atom.model_ops.kimi_k3 import rmsnorm_gated

        return rmsnorm_gated(
            x,
            self.weight,
            gate,
            self.variance_epsilon,
            quant_type=self.quant_type,
            quant_dtype=self.quant_dtype,
            is_prefill=is_prefill,
        )


def _sharded_vector_loader(tp_rank: int, tp_size: int):
    def loader(param: nn.Parameter, loaded_weight: torch.Tensor):
        shard = loaded_weight.narrow(0, tp_rank * param.numel(), param.numel())
        param.data.copy_(shard.to(param.dtype).view_as(param))

    return loader


class KimiMLP(nn.Module):
    def __init__(
        self,
        config,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ):
        super().__init__()
        hidden_size = hidden_size or config.hidden_size
        intermediate_size = intermediate_size or config.intermediate_size
        # An MXFP4 down_proj's K is the per-rank intermediate (33792 / TP8 = 4224
        # on the dense layer), which the MXFP4 GEMMs cannot take unaligned. The
        # pair pads it together (gate_up zero rows, down zero columns); situ(0) *
        # 0 == 0, so the activation's padded tail is exactly zero.
        intermediate_pad = mxfp4_k_pad_align(quant_config, f"{prefix}.down_proj")
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
            output_pad_align=intermediate_pad,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
            input_pad_align=intermediate_pad,
        )
        if config.hidden_act != "situ":
            raise ValueError(f"Unsupported Kimi-K3 activation: {config.hidden_act}")
        # Fuse SiTUv2 + activation quant when down_proj is a8w8 per-token FP8
        # (ptpc_fp8): the fused kernel emits (fp8, scale) so down_proj skips its
        # standalone quant. gate_up/down share a scheme, so probe down_proj.
        down_type, down_dtype = effective_layer_quant(
            quant_config, f"{prefix}.down_proj"
        )
        self._fuse_act_quant = (
            down_type == QuantType.per_Token and down_dtype == dtypes.fp8
        )
        self.act_fn = SituAndMul(
            beta=getattr(config, "activation_situ_beta", None) or 1.0,
            linear_beta=getattr(config, "activation_situ_linear_beta", None),
            fused_quant=self._fuse_act_quant,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # `x` arrives as a (fp8, scale) tuple when the preceding RMSNorm fused its
        # activation quant (dense-MLP layers)
        x_scale = None
        if isinstance(x, tuple):
            x, x_scale = x
        # act_fn always returns (activation, scale): (fp8, scale) when it fused the
        # down_proj activation quant, else (bf16, None) so down_proj self-quantizes.
        act, act_scale = self.act_fn(self.gate_up_proj(x, x_scale))
        return self.down_proj(act, x_scale=act_scale)


class KimiSparseMoeBlock(nn.Module):
    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
    ):
        super().__init__()
        self.config = config
        self.prefix = prefix
        self.alt_stream = alt_stream
        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_token
        self.tp_size = get_tensor_model_parallel_world_size()
        self.use_latent_moe = (
            getattr(config, "routed_expert_hidden_size", None) is not None
        )
        self.moe_hidden_size = (
            config.routed_expert_hidden_size
            if self.use_latent_moe
            else config.hidden_size
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = atom_parameter(
            torch.empty(config.num_experts, dtype=torch.float32)
        )
        self.experts = FusedMoE(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_token,
            hidden_size=self.moe_hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            renormalize=config.moe_renormalize,
            quant_config=quant_config,
            use_grouped_topk=getattr(config, "use_grouped_topk", True),
            num_expert_group=getattr(config, "num_expert_group", 1),
            topk_group=getattr(config, "topk_group", 1),
            scoring_func=config.moe_router_activation_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            activation=ActivationType.Situv2,
            config=config,
            prefix=f"{prefix}.experts",
            # inter=3072/TP8=384 is a 128-multiple; pad to 128 (not the 256
            # default) to avoid padding the MXFP4 MoE intermediate up to 512.
            pad_align=128,
        )
        if getattr(config, "num_shared_experts", 0):
            self.shared_experts = KimiMLP(
                config,
                intermediate_size=config.moe_intermediate_size
                * config.num_shared_experts,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )
        else:
            self.shared_experts = None

        if self.use_latent_moe:
            down_proj_prefix = f"{prefix}.routed_expert_down_proj"
            up_proj_prefix = f"{prefix}.routed_expert_up_proj"
            routed_source = (
                _routed_mxfp4_source(quant_config, (down_proj_prefix, up_proj_prefix))
                if envs.ATOM_K3_ROUTED_MXFP4
                else None
            )
            self.routed_expert_down_proj = ReplicatedLinear(
                config.hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=quant_config,
                source_quant_dtype=routed_source,
                prefix=down_proj_prefix,
            )
            self.routed_expert_up_proj = ReplicatedLinear(
                self.moe_hidden_size,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                source_quant_dtype=routed_source,
                prefix=up_proj_prefix,
            )
            up_proj_quant_type, up_proj_quant_dtype = effective_layer_quant(
                quant_config, up_proj_prefix
            )
            latent_moe_use_norm = getattr(config, "latent_moe_use_norm", False)
            fp4_triton_active = up_proj_quant_type == QuantType.per_1x32 and (
                use_fp4_non_shuffle_triton_gemm()
                or use_mxfp4_preshuffle_triton_gemm(up_proj_quant_dtype)
            )
            # RMSNorm's generic MXFP4 fusion always emits shuffled scales. Triton
            # needs an M-dependent layout, so its routed path uses the existing
            # layout-aware fused producer explicitly in forward.
            self.fuse_routed_triton_mxfp4_quant = (
                latent_moe_use_norm
                and up_proj_quant_type == QuantType.per_1x32
                and up_proj_quant_dtype == dtypes.fp4x2
                and fp4_triton_active
            )
            self.fuse_routed_norm_quant = latent_moe_use_norm and (
                (
                    up_proj_quant_type == QuantType.per_1x32
                    and up_proj_quant_dtype == dtypes.fp4x2
                    and not fp4_triton_active
                )
                or (
                    up_proj_quant_type in (QuantType.per_1x128, QuantType.per_Token)
                    and up_proj_quant_dtype == dtypes.fp8
                )
            )
            self.routed_expert_norm = (
                RMSNorm(
                    self.moe_hidden_size,
                    eps=config.rms_norm_eps,
                    fused_quant=self.fuse_routed_norm_quant,
                    quant_config=quant_config,
                    prefix=up_proj_prefix,
                )
                if latent_moe_use_norm
                else None
            )

        # Dual-stream gate: overlap the shared-expert GEMMs (on alt_stream) with
        # the routed-expert path (on the main stream). Only meaningful when a
        # shared branch exists and an alt_stream was threaded in. TBO already
        # provides its own overlap, so the two are mutually exclusive.
        self._dual_stream_token_threshold = envs.ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD
        self._dual_stream_decode_token_threshold = self._dual_stream_token_threshold
        tbo_enabled = get_current_atom_config().enable_tbo
        self._use_dual_stream = (
            self.shared_experts is not None
            and self.alt_stream is not None
            and envs.ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD > 0
            and not tbo_enabled
            and self.experts.allows_concurrent_shared_stream
        )
        # The decoder owns row sharding of the post-attention residual and tail.
        self.row_shardable = (
            self.use_latent_moe
            and self.shared_experts is not None
            and self.tp_size == _MOE_ROW_SHARD_TP_SIZE
            and not tbo_enabled
        )
        # Row tail: shared experts and their reduce-scatter on alt_stream,
        # overlapped with router -> latent down -> routed experts.
        self._row_tail_shared_overlap = (
            self.row_shardable
            and self.alt_stream is not None
            and envs.ATOM_K3_ROW_TAIL_SHARED_OVERLAP
            and self.experts.allows_concurrent_shared_stream
        )
        # Row tail: router gate + latent down-projection on this rank's rows,
        # then all-gathered (`row_local_front`).
        self.row_tail_local_front = (
            self.row_shardable and envs.ATOM_K3_ROW_TAIL_LOCAL_FRONT
        )
        # With the local front: route and quantize the latent on the owner
        # and gather what the experts take (`row_local_routed_front`), and
        # gather the shared experts' FP8 input instead of the bf16 MoE input
        # (`row_tail_moe_input`). Both ask the experts / gate_up at the first
        # row-tail step whether they take it (`_routed_wire_takes`,
        # `_moe_input_fp8_takes`); a refusal is logged once and runs the
        # plain path.
        self.row_tail_routed_wire = (
            self.row_tail_local_front and envs.ATOM_K3_ROW_TAIL_ROUTED_WIRE
        )
        self.row_tail_moe_input_fp8 = (
            self.row_tail_local_front and envs.ATOM_K3_ROW_TAIL_MOE_INPUT_FP8
        )
        self._row_tail_wire_check = envs.ATOM_K3_ROW_TAIL_WIRE_CHECK and (
            self.row_tail_routed_wire or self.row_tail_moe_input_fp8
        )
        self._routed_wire_by_rows: dict[int, bool] = {}
        self._moe_input_fp8_ok: bool | None = None
        self._wire_checks: dict[str, list[int]] = {}
        if self._use_dual_stream:
            # Register self so `maybe_dual_stream_split_forward` can look this module up
            # by prefix from static_forward_context (the op is Dynamo-opaque).
            cc = get_current_atom_config().compilation_config
            cc.static_forward_context[self.prefix] = self

        # Whether the routed + shared add can be deferred past this module, i.e.
        # whether both branches are already full-rank when they are handed back.
        # Static (config only), so the dispatch below never branches on anything
        # a traced graph can see. See `split_moe_forward` for the two cases:
        # the latent path all-reduces each branch separately BEFORE the add, and
        # at tp_size 1 there is no collective at all. The remaining case --
        # non-latent with TP -- must sum before its single deferred all-reduce,
        # and deferring there would cost a second collective to save one add.
        self._defer_shared_add = self.shared_experts is not None and (
            self.use_latent_moe or self.tp_size == 1
        )

    def _apply_routed_norm_and_up_proj(
        self, routed_output: torch.Tensor
    ) -> torch.Tensor:
        if self.routed_expert_norm is not None:
            if self.fuse_routed_triton_mxfp4_quant:
                from atom.models.deepseek_v2 import (
                    _fuse_rmsnorm_quant,
                    _mxfp4_activation_quant_layout,
                )

                shuffle, scale_shuffle_padding = _mxfp4_activation_quant_layout(
                    routed_output.shape[0]
                )
                (routed_output, routed_output_scale), _, _, _ = _fuse_rmsnorm_quant(
                    routed_output,
                    self.routed_expert_norm.weight,
                    self.routed_expert_norm.eps,
                    dtype_quant=dtypes.fp4x2,
                    shuffle=shuffle,
                    scale_shuffle_padding=scale_shuffle_padding,
                )
                return self.routed_expert_up_proj(
                    routed_output, x_scale=routed_output_scale
                )
            routed_output = self.routed_expert_norm(routed_output)
        if isinstance(routed_output, tuple):
            routed_output, routed_output_scale = routed_output
            return self.routed_expert_up_proj(
                routed_output, x_scale=routed_output_scale
            )
        return self.routed_expert_up_proj(routed_output)

    def forward(
        self, hidden_states: torch.Tensor, defer_final: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns ``(first, shared)``, where ``shared`` may be None.

        ``defer_final`` (ATOM_K3_AKR_ATTNRES_INPUT, decided by the next
        layer's `akr_attnres.InputSite.defers`): the akr chain hands back its
        TP partial, which the next layer's input site all-reduces.

        When both tensors are present, the next apply_attn_res folds them
        into its prefix. Deferring that add removes a [T, H] kernel and its
        HBM round-trip.

        When ``shared`` is None, ``first`` is the module's *complete* output --
        either because there are no shared experts, or because the two branches
        were summed inside this module (the non-latent TP path must sum before
        its single deferred all-reduce; see `split_moe_forward`). Callers must
        therefore treat ``first`` as the whole result and not as a routed
        partial that is still owed a shared add.
        """
        # ATOM_K3_AKR_MOE: the amd_kernels latent-MoE decode chain (akr_moe), off
        # by default; a step it does not take (rows, dtype, a rejected layer)
        # runs the production path below
        chain = akr_moe.layer_chain(self)
        if (
            chain is not None
            and chain.eligible(hidden_states)
            and not torch.compiler.is_compiling()
        ):
            # a second (zero) tensor: the deferral callers (the post-attention
            # op) take two; the first is the whole output (or, deferred, its
            # TP partial)
            return chain.forward(self, hidden_states, defer=defer_final), (
                chain.deferred(hidden_states.shape[0])
            )
        if defer_final:
            raise RuntimeError(
                f"{self.prefix}: the final all-reduce was deferred, but the akr "
                "chain did not take the step"
            )
        if self._use_dual_stream:
            if self._defer_shared_add:
                # maybe_dual_stream_split_forward hands both branches back unsummed,
                # so the deferral survives the custom-op boundary and the next
                # layer's attn_res absorbs the add. (The single-tensor op cannot:
                # torch's schema inference has no representation for the
                # optional second tensor, which is why this second op exists.)
                return maybe_dual_stream_split_forward_op(hidden_states, self.prefix)
            # Nothing to defer -- either no shared branch, or the branches must
            # be summed before their collective. Both dispatch targets of the
            # single-tensor op sum internally.
            summed = maybe_dual_stream_forward_op(hidden_states, self.prefix)
            return summed, None
        return self.split_moe_forward(hidden_states)

    def routed_expert_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Routed-expert path only. For the latent MoE this includes the routed
        all-reduce (required before the nonlinear routed_expert_norm); the shared
        branch is handled by the caller."""
        router_logits = self.gate(hidden_states)
        routed_input = (
            self.routed_expert_down_proj(hidden_states)
            if self.use_latent_moe
            else hidden_states
        )
        routed_output = self.experts(routed_input, router_logits)
        if self.use_latent_moe:
            # self.experts runs with reduce_results=False, so routed_output is a
            # TP-partial sum over the sharded expert intermediate. routed_expert_norm
            # is a (nonlinear) RMSNorm, so it must operate on the FULL sum:
            # sum_r norm(partial_r) != norm(sum_r partial_r). All-reduce here first;
            # routed_expert_norm/up_proj are replicated, so the result stays full.
            if self.tp_size > 1:
                routed_output = tensor_model_parallel_all_reduce(routed_output)
            routed_output = self._apply_routed_norm_and_up_proj(routed_output)
        return routed_output

    def single_stream_moe_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Single-tensor dispatch target for `maybe_dual_stream_forward`.

        The op's schema can't carry a tuple, so this sums what
        `split_moe_forward` hands back. Only reached via the dual-stream
        dispatcher; `forward` calls `split_moe_forward` directly otherwise.
        """
        routed, shared = self.split_moe_forward(hidden_states)
        return routed if shared is None else routed + shared

    def single_stream_split_moe_forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unsummed dispatch target for `maybe_dual_stream_split_forward`.

        The split op reaches this whenever dual-stream is gated OFF for a given
        call (above the token threshold, under TBO, mid token-graph recording), so
        it has to defer exactly like the dual-stream target -- otherwise the
        deferral would silently stop above the threshold, where the [T, H] add
        it saves is largest.
        """
        return self._assert_split(self.split_moe_forward(hidden_states))

    def takes_row_tail(self, num_tokens: int) -> bool:
        """Row-shard eligible TP8 blocks outside capture/TBO, above the stream threshold
        and at least the row floor, for the decoder's post-attention path."""
        return (
            self.row_shardable
            and num_tokens > self._dual_stream_token_threshold
            and num_tokens >= _MOE_ROW_SHARD_MIN_TOKENS
            and not torch.cuda.is_current_stream_capturing()
            and not tbo_active()
        )

    def _routed_wire_takes(self, num_tokens: int) -> bool:
        """Whether this `num_tokens` row-tail step takes the routed wire
        (ATOM_K3_ROW_TAIL_ROUTED_WIRE and the experts accept it)."""
        if not self.row_tail_routed_wire:
            return False
        ok = self._routed_wire_by_rows.get(num_tokens)
        if ok is None:
            reason = self.experts.routed_wire_refusal(num_tokens)
            ok = reason is None
            if len(self._routed_wire_by_rows) < 4096:
                self._routed_wire_by_rows[num_tokens] = ok
            if not ok and not getattr(self, "_routed_wire_refusal_logged", False):
                self._routed_wire_refusal_logged = True
                logger.warning(
                    "%s: ATOM_K3_ROW_TAIL_ROUTED_WIRE declined at %d rows (%s); "
                    "gathering logits and the bf16 latent",
                    self.prefix,
                    num_tokens,
                    reason,
                )
        return ok

    def _moe_input_fp8_takes(self) -> bool:
        """Whether the row tail gathers the shared experts' FP8 input
        (ATOM_K3_ROW_TAIL_MOE_INPUT_FP8 and gate_up quantizes per token)."""
        if not self.row_tail_moe_input_fp8:
            return False
        if self._moe_input_fp8_ok is None:
            gate_up = self.shared_experts.gate_up_proj
            self._moe_input_fp8_ok = bool(gate_up.per_token_fp8_input())
            if not self._moe_input_fp8_ok:
                logger.warning(
                    "%s: ATOM_K3_ROW_TAIL_MOE_INPUT_FP8 declined: the shared "
                    "gate_up is not a per-token FP8 input layer (%s, %s)",
                    self.prefix,
                    gate_up.quant_type,
                    gate_up.params_dtype,
                )
        return self._moe_input_fp8_ok

    def row_tail_front(self, hidden_rows: torch.Tensor, rows):
        """The routed experts' input of every row of a row-tail step built
        on the rows' owner: `RoutedRows` under the routed wire, else
        `(router_logits, routed_input)` (`row_local_front`); None without
        ATOM_K3_ROW_TAIL_LOCAL_FRONT."""
        if not self.row_tail_local_front:
            return None
        if self._routed_wire_takes(rows.num_tokens):
            return row_local_routed_front(
                self.gate,
                self.routed_expert_down_proj,
                self.experts,
                hidden_rows,
                rows,
            )
        return row_local_front(
            self.gate, self.routed_expert_down_proj, hidden_rows, rows
        )

    def row_tail_moe_input(self, hidden_rows: torch.Tensor, rows, front):
        """The gathered MoE input for `row_sharded_moe`: the shared experts'
        `(fp8, scale)` input when the front feeds the routed experts and
        gate_up takes it (ATOM_K3_ROW_TAIL_MOE_INPUT_FP8), quantized here
        on the owner by gate_up's own per-token quant; else bf16 rows."""
        if front is None or not self._moe_input_fp8_takes():
            return rows.gather(hidden_rows, SITE_MOE_INPUT)
        q, scale = self.shared_experts.gate_up_proj.quantize_input(hidden_rows)
        return tuple(rows.gather_parts([q, scale]))

    def _wire_check(self, what: str, got: torch.Tensor, want: torch.Tensor) -> None:
        """ATOM_K3_ROW_TAIL_WIRE_CHECK: count and log whether a wire path's
        output equals the plain path's, bit for bit (debug only: syncs)."""
        same = torch.equal(got, want)
        diff = (got.float() - want.float()).abs().max().item() if not same else 0.0
        counts = self._wire_checks.setdefault(what, [0, 0])
        counts[0] += 1
        counts[1] += int(not same)
        if counts[0] in (1, 2, 10, 100, 1000) or (not same and counts[1] <= 3):
            logger.info(
                "Kimi-K3 row tail wire check %s %s rows=%d: bitwise=%s max_abs_diff=%.3e "
                "(%d of %d checks differ)",
                self.prefix,
                what,
                got.shape[0],
                same,
                diff,
                counts[1],
                counts[0],
            )

    def row_sharded_moe(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        rows,
        prefix_rows: torch.Tensor,
        front: tuple[torch.Tensor, torch.Tensor] | RoutedRows | None = None,
        check: tuple | None = None,
    ) -> torch.Tensor:
        """Scatter routed/shared partials, normalize and project local rows,
        fold prefix/routed/shared in FP32, then cast once and gather.

        With `_row_tail_shared_overlap` the shared experts and their
        reduce-scatter run on `alt_stream` while the main stream runs the
        router, latent down-projection and routed experts. The shared
        reduce-scatter is then issued before the routed one on every rank,
        and the main stream waits for it before its own, so collectives on
        the TP communicator never run concurrently. Same kernels, same
        inputs: the result is unchanged.

        `front`: `(router_logits, routed_input)` of every row, already
        gathered (`row_local_front`), or the routed experts' own input
        (`RoutedRows`, `row_local_routed_front`); `hidden_states` then feeds
        only the shared experts, and may be their `(fp8, scale)` input
        (`row_tail_moe_input`). The caller gathers it before this method, so
        before the alt stream forks.

        `check` (ATOM_K3_ROW_TAIL_WIRE_CHECK, debug): `(bf16 hidden,
        plain front)`; the plain path also runs and is compared."""
        overlap = getattr(self, "_row_tail_shared_overlap", False)
        if overlap:
            current = torch.cuda.current_stream()
            alt = self.alt_stream
            alt.wait_stream(current)
            with torch.cuda.stream(alt):
                shared_output = rows.scatter(self.shared_experts(hidden_states))
        if isinstance(front, RoutedRows):
            routed_output = self.experts.forward_routed_rows(*front)
        else:
            if front is None:
                router_logits = self.gate(hidden_states)
                routed_input = self.routed_expert_down_proj(hidden_states)
            else:
                router_logits, routed_input = front
            routed_output = self.experts(routed_input, router_logits)
        if check is not None:
            check_hidden, check_front = check
            if isinstance(front, RoutedRows):
                self._wire_check(
                    "routed",
                    routed_output,
                    self.experts(check_front[1], check_front[0]),
                )
            if isinstance(hidden_states, tuple):
                self._wire_check(
                    "shared",
                    self.shared_experts(hidden_states),
                    self.shared_experts(check_hidden),
                )
        if overlap:
            # hidden_states (read on alt) is freed on `current`, after this.
            current.wait_stream(alt)
            shared_output.record_stream(current)
        routed_output = self._apply_routed_norm_and_up_proj(rows.scatter(routed_output))
        if not overlap:
            shared_output = rows.scatter(self.shared_experts(hidden_states))
        # Match apply_attn_res's order without mutating the caller's prefix.
        output = prefix_rows.to(dtype=torch.float32, copy=True)
        output.add_(routed_output)
        output.add_(shared_output)
        return rows.gather(output.to(routed_output.dtype))

    @staticmethod
    def _assert_split(
        pair: tuple[torch.Tensor, torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Both returns of the split op must be real tensors (its schema has no
        optional). `_defer_shared_add` gates every call, so a None here means
        that flag and `split_moe_forward` have drifted apart."""
        routed, shared = pair
        assert shared is not None, (
            "maybe_dual_stream_split_forward requires an unsummed shared output, but "
            "the MoE summed it; _defer_shared_add disagrees with split_moe_forward"
        )
        return routed, shared

    def split_moe_forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Routed and shared branches, returned unsummed where deferring is
        legal. See `forward` for why the add is worth deferring."""
        identity = hidden_states
        routed_output = self.routed_expert_forward(hidden_states)
        if self.use_latent_moe:
            if self.shared_experts is not None:
                # Shared branch is TP-partial (down_proj is row-parallel); reduce
                # it separately. Both branches are full after their own
                # all-reduce, so the add between them is deferrable.
                shared_output = self.shared_experts(identity)
                if self.tp_size > 1:
                    shared_output = tensor_model_parallel_all_reduce(shared_output)
                return routed_output, shared_output
            return routed_output, None
        # Non-latent path: routed experts and shared experts are both TP-partial
        # and everything after them is linear, so a single deferred all-reduce
        # over their sum is correct.
        if self.shared_experts is not None:
            shared_output = self.shared_experts(identity)
            if self.tp_size == 1:
                # No collective to batch, so the add is free to defer.
                return routed_output, shared_output
            # With TP the branches must be summed BEFORE the all-reduce: both are
            # partial here, and while all_reduce is linear (so reducing them
            # separately would also be correct), that would cost two collectives
            # to save one elementwise add. Sum first, hand back a single tensor.
            routed_output = routed_output + shared_output
        if self.tp_size > 1:
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        return routed_output, None

    def dual_stream_moe_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Summed dual-stream dispatch target, for callers that cannot defer."""
        routed, shared = self._dual_stream_split(hidden_states)
        return routed if shared is None else routed + shared

    def dual_stream_split_moe_forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unsummed dual-stream dispatch target for `maybe_dual_stream_split_forward`."""
        return self._assert_split(self._dual_stream_split(hidden_states))

    def _dual_stream_split(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dual-stream MoE, branches unsummed where deferring is legal.

        Mirrors `split_moe_forward`'s contract (and its reasoning about which
        collectives allow the add to be deferred); the difference here is only
        that the shared branch runs on `alt_stream`.
        """
        # Queue routed pre-AR work first on the current stream, then run the
        # shared-expert path on alt_stream. The latent path keeps both all-reduces
        # on their respective streams while preserving shared AR -> routed AR
        # order on the single TP communicator.
        current = torch.cuda.current_stream()
        alt = self.alt_stream
        alt.wait_stream(current)

        if self.use_latent_moe:
            router_logits = self.gate(hidden_states)
            routed_input = self.routed_expert_down_proj(hidden_states)
            routed_output = self.experts(routed_input, router_logits)
        else:
            routed_output = self.routed_expert_forward(hidden_states)

        with torch.cuda.stream(alt):
            shared_output = self.shared_experts(hidden_states)
            if self.use_latent_moe and self.tp_size > 1:
                shared_output = tensor_model_parallel_all_reduce(shared_output)

        if self.use_latent_moe:
            if self.tp_size > 1:
                current.wait_stream(alt)
                routed_output = tensor_model_parallel_all_reduce(routed_output)

            routed_output = self._apply_routed_norm_and_up_proj(routed_output)

            if self.tp_size == 1:
                current.wait_stream(alt)
            # shared_output was produced on alt but is consumed on `current`
            # (here, or -- when the add is deferred -- by the next layer's
            # attn_res, which also runs on `current`). Either way the allocator
            # must not recycle it while that consumer is still pending.
            shared_output.record_stream(current)
            # Both branches are full-rank after their own all-reduce, so the add
            # between them is deferrable: hand them back for the next layer's
            # attn_res to fold into its on-load.
            return routed_output, shared_output

        # Non-latent: shared has no AR yet.
        current.wait_stream(alt)
        shared_output.record_stream(current)
        if self.tp_size == 1:
            # No collective to batch, so the add is free to defer.
            return routed_output, shared_output
        # With TP both branches are partial and a single deferred AR covers
        # their sum, so they must be summed BEFORE it (see split_moe_forward).
        routed_output = tensor_model_parallel_all_reduce(routed_output + shared_output)
        return routed_output, None


class KimiFullAttention(nn.Module):
    def __init__(
        self,
        atom_config: Config,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
    ):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.scaling = self.q_head_dim**-0.5
        self.tp_size = get_tensor_model_parallel_world_size()
        self.num_local_heads = self.num_heads // self.tp_size
        self.layer_num = _extract_layer_idx(prefix)
        # A DSA layer's indexer key and head-weight projections ride in its
        # fused q_a/kv_a projection.
        has_indexer = self.layer_num in getattr(config, "dsa_layer_indices", ())

        projection_sizes = [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim]
        self.projection_split_sizes = [
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
        ]
        if has_indexer:
            if not indexer_projection_fusable(quant_config, prefix):
                raise ValueError(
                    "Indexer projection fusion requires unquantized BF16 projections"
                )
            projection_sizes += [config.index_head_dim, config.index_n_heads]
            self.projection_split_sizes += [config.index_head_dim, config.index_n_heads]
            self.fused_qkv_a_proj = FusedIndexerProjection(
                self.hidden_size,
                projection_sizes,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.fused_qkv_a_proj",
                require_checkpoint_shards=not bool(
                    getattr(atom_config, "load_dummy", None)
                ),
            )
        else:
            self.fused_qkv_a_proj = MergedReplicatedLinear(
                self.hidden_size,
                projection_sizes,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
            )
        self.q_a_layernorm = RMSNorm(
            self.q_lora_rank, eps=1e-6, prefix=f"{prefix}.q_a_layernorm"
        )
        # DCP Query Replication: {} unless QREP is on -- see qrep_tp_override.
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.q_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
            **qrep_tp_override(self.tp_size),
        )
        self.kv_a_layernorm = RMSNorm(
            self.kv_lora_rank, eps=1e-6, prefix=f"{prefix}.kv_a_layernorm"
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.g_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.g_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        rope_parameters = getattr(config, "rope_parameters", None) or {}
        rope_theta = rope_parameters.get("rope_theta") or 10000.0
        # max_position_embeddings field only exists in the text config
        _text_max_pos = getattr(config, "max_position_embeddings", None)
        rope_max_position = int(
            _text_max_pos or getattr(atom_config, "max_model_len", None) or 16384
        )
        self.rotary_emb = NoPositionalRotaryEmbedding(
            head_size=self.qk_rope_head_dim,
            rotary_dim=self.qk_rope_head_dim,
            max_position_embeddings=rope_max_position,
            base=rope_theta,
        )
        self.indexer = (
            Indexer(
                atom_config,
                config,
                self.hidden_size,
                self.q_lora_rank,
                quant_config,
                atom_config.index_cache_dtype,
                prefix=f"{prefix}.indexer",
                external_k_weights=True,
            )
            if has_indexer
            else None
        )
        if self.indexer is not None:
            # A DCP prefill's top-k exchange runs there while `self.attn`
            # projects q (`sparse_attn_indexer`).
            self.indexer.exchange_stream = alt_stream
        # ATOM_K3_DSA_INDEXER_STREAM: a DCP decode's candidate exchange runs on
        # the alt stream too, while the main stream runs g_proj and the MLA
        # query/KV prologue; the layer's sparse MLA joins it.
        self.dsa_indexer_stream = (
            self.indexer is not None
            and alt_stream is not None
            and get_dcp_world_size() > 1
            and envs.ATOM_K3_DSA_INDEXER_STREAM
        )
        if self.dsa_indexer_stream:
            self.indexer.decode_exchange_stream = alt_stream
        mla_modules = MLAModules(
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            qk_head_dim=self.q_head_dim,
            v_head_dim=self.v_head_dim,
            rotary_emb=self.rotary_emb,
            q_proj=self.q_b_proj,
            kv_b_proj=self.kv_b_proj,
            o_proj=nn.Identity(),
            indexer=self.indexer,
            is_sparse=self.indexer is not None,
            topk_tokens=config.index_topk if self.indexer is not None else None,
        )
        self.attn = Attention(
            self.num_local_heads,
            self.kv_lora_rank + self.qk_rope_head_dim,
            self.scaling,
            num_kv_heads=1,
            kv_cache_dtype=atom_config.kv_cache_dtype,
            layer_num=self.layer_num,
            use_mla=True,
            mla_modules=mla_modules,
            prefix=prefix,
        )
        # Prefill token graphs record the MLA head (`forward_prefill_split`);
        # ATOM's own graphs only, a plugin's host records its own way.
        if not is_plugin_mode():
            self.attn.impl.split_prefill_recording = True
        # ATOM_K3_DSA_FUSED_COMBINE: the attention takes the output gate and
        # applies it in its fused decode combine (the impl decided at build
        # whether the kernel is there).
        self.gate_in_attn = not is_plugin_mode() and bool(
            getattr(self.attn.impl, "dsa_fused_combine", False)
        )

        qknorm_type, qknorm_dtype = effective_layer_quant(
            quant_config, f"{prefix}.q_b_proj"
        )
        self.qknorm_e8m0_scale = _is_e8m0_blockscale(quant_config, qknorm_type)
        self.fuse_qknorm_quant = qknorm_dtype in (dtypes.fp8, dtypes.fp4x2)
        self.qknorm_dtype = qknorm_dtype if self.fuse_qknorm_quant else torch.bfloat16
        self.qknorm_quant_type_value = (
            qknorm_type.value if self.fuse_qknorm_quant else QuantType.No.value
        )
        if self.indexer is not None:
            self.indexer.quantized_q = self.fuse_qknorm_quant
        # input_layernorm fuses its activation quant only when BOTH consumers of
        # the normed hidden state -- fused_qkv_a_proj and g_proj -- run with the
        # same fusable RMSNorm quant scheme (else a mismatched consumer mis-GEMMs).
        a_scheme = effective_layer_quant(quant_config, f"{prefix}.fused_qkv_a_proj")
        g_scheme = effective_layer_quant(quant_config, f"{prefix}.g_proj")
        self.fuse_input_norm_quant = (
            a_scheme[0] in _RMS_FUSABLE_QUANT_TYPES and a_scheme == g_scheme
        )
        self.input_quant_prefix = f"{prefix}.fused_qkv_a_proj"
        # Fuse sigmoid(g_proj) * attn_out + activation quant into one triton kernel
        # when o_proj runs FP8 in a scheme the fused kernel emits: per-token
        # (ptpc_fp8) or per-1x128 block.
        o_type, o_dtype = effective_layer_quant(quant_config, f"{prefix}.o_proj")
        self.fuse_sigmoid_mul_quant = (
            o_dtype == dtypes.fp8
            and o_type in (QuantType.per_Token, QuantType.per_1x128)
            and not _is_e8m0_blockscale(quant_config, o_type)
        )
        # .value, like qknorm_quant_type_value above: comparing the pybind11
        # QuantType inside forward() graph-breaks Dynamo.
        self.o_proj_quant_type_value = (
            o_type.value if self.fuse_sigmoid_mul_quant else QuantType.No.value
        )

    def _mla_inputs(self, positions: torch.Tensor, hidden_states):
        """``fused_qkv_a_proj``, the q_a / kv_a RMSNorms (+ q's activation quant)
        and the indexer: ``(hidden_states, hidden_states_scale, q, q_scale, kv,
        k_rope)``, the MLA module's inputs and g_proj's."""
        # deepseek_v2 pattern: one _fuse_rmsnorm_quant kernel does q_a norm +
        # kv_a norm (+ q-activation quant), then q's scale is forwarded into the
        # MLA module (q_proj consumes it).
        from atom.models.deepseek_v2 import _fuse_rmsnorm_quant

        # hidden_states is a (fp8, scale) tuple when input_layernorm fused the
        # quant; both fused_qkv_a_proj and g_proj consume it directly.
        hidden_states_scale = None
        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states

        projected = torch.split(
            self.fused_qkv_a_proj(hidden_states, hidden_states_scale),
            self.projection_split_sizes,
            dim=-1,
        )
        q_c, kv_c, k_rope = projected[:3]
        q_shuffle = False
        q_scale_shuffle_padding = False
        if self.qknorm_dtype == dtypes.fp4x2:
            from atom.model_ops.linear import use_triton_gemm
            from atom.models.deepseek_v2 import _mxfp4_activation_quant_layout

            if not use_triton_gemm() or uses_mxfp4_n32k4_scale(self.q_b_proj):
                q_shuffle, q_scale_shuffle_padding = _mxfp4_activation_quant_layout(
                    q_c.shape[0]
                )
        (q, q_scale), _, kv, _ = _fuse_rmsnorm_quant(
            q_c,
            self.q_a_layernorm.weight,
            self.q_a_layernorm.eps,
            kv_c,
            self.kv_a_layernorm.weight,
            self.kv_a_layernorm.eps,
            None,
            dtype_quant=self.qknorm_dtype,
            shuffle=q_shuffle,
            scale_shuffle_padding=q_scale_shuffle_padding,
            group_size=128,
            quant_type=self.qknorm_quant_type_value,
            output_unquantized_inp1=False,
            transpose_scale=True,
            e8m0_scale=self.qknorm_e8m0_scale,
        )
        if self.indexer is not None:
            # Projection weights retain checkpoint precision; the indexer owns
            # the FP8 MQA/cache representation.
            self.indexer(
                hidden_states,
                q,
                q_scale,
                positions,
                projected_k_weights=(projected[3], projected[4]),
            )
        return hidden_states, hidden_states_scale, q, q_scale, kv, k_rope

    def _gated_core(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        fuse_o_quant: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """sigmoid(g_proj) * attention output, i.e. ``o_proj``'s input, and its
        activation scale when ``o_proj`` runs fp8 and ``fuse_o_quant`` (else
        None, with the core in bf16)."""
        hidden_states, hidden_states_scale, q, q_scale, kv, k_rope = self._mla_inputs(
            positions, hidden_states
        )
        if self.gate_in_attn:
            # The attention gates its own output (fused into the decode combine,
            # applied there otherwise); o_proj quantizes its bf16 input itself.
            gate = self.g_proj(hidden_states, hidden_states_scale)
            attn_out = self.attn(q, kv, k_rope, positions, q_scale=q_scale, qkv=gate)
            return attn_out, None
        if self.dsa_indexer_stream:
            # g_proj ahead of the attention, so it runs beside the indexer's
            # side-stream exchange rather than after the sparse MLA's join.
            gate = self.g_proj(hidden_states, hidden_states_scale)
            attn_out = self.attn(q, kv, k_rope, positions, q_scale=q_scale)
            return self._gate(
                attn_out, hidden_states, hidden_states_scale, fuse_o_quant, gate=gate
            )
        attn_out = self.attn(q, kv, k_rope, positions, q_scale=q_scale)
        return self._gate(attn_out, hidden_states, hidden_states_scale, fuse_o_quant)

    def _gate(
        self,
        attn_out: torch.Tensor,
        x: torch.Tensor,
        x_scale: torch.Tensor | None,
        fuse_o_quant: bool = True,
        gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """sigmoid(g_proj(``x``)) * ``attn_out`` and its activation scale when
        ``o_proj`` runs fp8 and ``fuse_o_quant`` (else None, with the core in
        bf16). ``gate``: g_proj(``x``) when the caller already ran it."""
        if gate is None:
            gate = self.g_proj(x, x_scale)
        # BF16 output gating uses the shared fused sigmoid/mul. When o_proj
        # runs FP8, the same helper also folds in its activation quantization.
        return fused_sigmoid_mul_maybe_quant(
            attn_out,
            gate,
            quant=self.fuse_sigmoid_mul_quant and fuse_o_quant,
            quant_type_value=self.o_proj_quant_type_value,
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        attn_out, attn_scale = self._gated_core(positions, hidden_states)
        return self.o_proj(attn_out, x_scale=attn_scale)

    def forward_pre_o(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """``forward`` without ``o_proj``: the bf16 gated core, for the mono K2
        kernel that applies ``o_proj`` itself. K2 reads a bf16 core against
        ``o_proj``'s bf16 or FP8 weight, so the core is never quantized here."""
        attn_out, _ = self._gated_core(positions, hidden_states, fuse_o_quant=False)
        return attn_out

    def forward_latent(self, positions: torch.Tensor, hidden_states):
        """K3 mono decode, ``ATOM_MONO_MLA_POST``: ``forward_pre_o`` up to the MLA
        decode's latent output -- no v-up, g_proj or output gate, which the
        layer's K2 launch runs. Returns ``(o [rows, heads, kv_lora_rank] bf16,
        hidden_states, hidden_states_scale)``; the last two are g_proj's input."""
        hidden_states, hidden_states_scale, q, q_scale, kv, k_rope = self._mla_inputs(
            positions, hidden_states
        )
        fc = get_forward_context()
        if fc.context.is_dummy_run:
            return (
                self._dummy_attn_out(q.shape[0], q.device, latent=True),
                hidden_states,
                hidden_states_scale,
            )
        impl = self.attn.impl
        kv_cache = fc.kv_cache_data[f"layer_{impl.layer_num}"].k_cache
        meta = fc.attn_metadata
        q_out = impl.decode_q_out(q, q_scale, kv, k_rope, positions, kv_cache, meta)
        o = impl.decode_latent(q_out, kv_cache, meta)
        return o, hidden_states, hidden_states_scale

    def forward_prepped(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        q_out: torch.Tensor,
        latent_out: bool = False,
    ) -> torch.Tensor:
        """K3 mono decode, ``ATOM_MONO_MLA_PREP``: ``forward_pre_o`` (or, with
        ``latent_out``, ``forward_latent``'s latent) from where the preceding
        layer's K2 launch stopped: the MLA decode's ``q_out`` and this step's
        KV-cache rows written. ``x`` / ``x_scale``: the seam's per-token FP8
        activation, g_proj's input."""
        fc = get_forward_context()
        impl = self.attn.impl
        if fc.context.is_dummy_run:
            attn_out = self._dummy_attn_out(q_out.shape[0], q_out.device, latent_out)
        else:
            kv_cache = fc.kv_cache_data[f"layer_{impl.layer_num}"].k_cache
            meta = fc.attn_metadata
            decode = impl.decode_latent if latent_out else impl.decode
            attn_out = decode(q_out, kv_cache, meta)
        if latent_out:
            return attn_out
        attn_out, _ = self._gate(attn_out, x, x_scale, fuse_o_quant=False)
        return attn_out

    def _dummy_attn_out(self, rows: int, device, latent: bool) -> torch.Tensor:
        """What the attention returns on a dummy run (``forward_impl``'s
        uninitialized output): the latent ``[rows, heads, kv_lora_rank]``, or
        v-up's output."""
        if latent:
            shape = (rows, self.num_local_heads, self.kv_lora_rank)
        else:
            # the MLA module's o_proj is an identity: v-up's heads x v_head_dim
            shape = (rows, self.num_local_heads * self.v_head_dim)
        dtype = get_current_atom_config().torch_dtype
        return torch.empty(shape, dtype=dtype, device=device)


def _kda_attention_with_output_fake(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    # The mixer output (o_proj) is always bf16 even when the input activation is
    # fp8 (fused input_layernorm+quant), so pin the dtype rather than empty_like.
    return torch.empty(
        hidden_states.shape, dtype=torch.bfloat16, device=hidden_states.device
    )


@mark_spliting_op(
    is_custom=True,
    gen_fake=_kda_attention_with_output_fake,
    mutates_args=[],
)
def kda_attention_with_output(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    """Opaque splitting-op boundary for the KDA mixer.

    The KDA recurrence reads the forward context, calls fla causal-conv/kda
    kernels and mutates the per-request conv/ssm cache in place. torch.compile
    (level 3) mis-compiles that stateful path into garbage if it is allowed to
    trace through it, so the whole mixer is wrapped in a custom op — inductor
    treats it as opaque and the piecewise backend splits the graph here,
    exactly as the GDN path does via aiter.linear_attention_with_output_base.

    A prefill token-graph recording breaks only around the recurrence
    (`_kda_recurrence`): the projections, the gated norm and ``o_proj`` with
    its all-reduce are sized by the bucket alone, so they land in the graph.
    The capture's warmup forward runs the same split, as an MLA layer's does
    (`prefill_token_graph_capture`), so they first run at the bucket's shape
    outside the capture. Otherwise the mixer is one region (`_kda_mixer`) on a
    recording or inside a graph capture, and a plain call when nothing
    records, a drafter's eager step under a replay included.
    """
    fwd_ctx = get_forward_context()
    if fwd_ctx.tr_graph != "record" and not fwd_ctx.in_hipgraph:
        return _kda(hidden_states, hidden_states_scale, layer_name)
    if prefill_token_graph_capture():
        self = get_current_atom_config().compilation_config.static_forward_context[
            layer_name
        ]
        return self._forward_prefill_split(hidden_states, hidden_states_scale)
    return _kda_mixer(hidden_states, hidden_states_scale, layer_name)


def _kda(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    self = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return self._forward_impl(hidden_states, hidden_states_scale)


# The whole KDA mixer as one TR-graph break.
_kda_mixer = eager_region()(_kda)


@eager_region()
def _kda_recurrence(
    mixed_qkv: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    """A prefill's causal conv and KDA recurrence, ``[T, heads, head_dim]``:
    the TR-graph break of a split KDA layer, whose launches follow each
    request's rows and state slots. It runs every row of the bucket: the KDA
    metadata names the requests' rows and slots alone, so the kernels skip the
    pad rows past them, and the output rows there are don't-care."""
    self = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return self._live_prefill_recurrence(mixed_qkv, gate, beta)


class KimiKDAAttention(nn.Module):
    @property
    def mamba_type(self) -> str:
        return "kimi_kda"

    def __init__(
        self,
        atom_config: Config,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.linear_num_key_heads
        # The recurrence controls, short convolutions and output norm are small
        # and run in FP32, whatever the large projections are stored in.
        control_dtype = torch.float32
        self.head_dim = config.linear_key_head_dim
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.num_local_heads = self.num_heads // self.tp_size
        self.proj_size = self.num_heads * self.head_dim
        self.local_proj_size = self.num_local_heads * self.head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.prefix = prefix
        self.layer_num = _extract_layer_idx(prefix)
        self.activation = "silu"
        self.base_linear_attention = True

        # Register under a stable name so the kda_attention_with_output custom op
        # can recover this module from the forward context. The op is the
        # graph-split boundary that keeps torch.compile from tracing (and
        # mis-compiling) the stateful KDA recurrence.
        self.layer_name = prefix
        compilation_config = atom_config.compilation_config
        if self.layer_name in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer: {self.layer_name}")
        compilation_config.static_forward_context[self.layer_name] = self

        # The top-level model maps four separate checkpoint projections
        # directly into this fused [q | k | v | g] parameter. Mapping keys
        # include the KDA layer index so KimiFullAttention.g_proj is untouched.
        self.in_proj = MergedColumnParallelLinear(
            self.hidden_size,
            [
                self.proj_size,
                self.proj_size,
                self.proj_size,
                self.proj_size,
            ],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj",
        )
        # Keep beta separate so the fused in-proj output width remains the
        # tile-aligned 4 * local_proj_size. Beta is widened to fp32 in _run_kda.
        self.b_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.b_proj",
        )

        self.q_conv1d = ColumnParallelLinear(
            self.conv_kernel_size,
            self.proj_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_conv1d",
        )
        self.k_conv1d = ColumnParallelLinear(
            self.conv_kernel_size,
            self.proj_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.k_conv1d",
        )
        self.v_conv1d = ColumnParallelLinear(
            self.conv_kernel_size,
            self.proj_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.v_conv1d",
        )
        for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d):
            conv.weight.data = conv.weight.data.unsqueeze(1).to(control_dtype)

        self.A_log = atom_parameter(
            torch.empty(self.num_local_heads, dtype=control_dtype)
        )
        self.dt_bias = atom_parameter(
            torch.empty(self.local_proj_size, dtype=control_dtype)
        )
        # Lower bound of the KDA forget gate (Kimi uses -5.0). Consumed by both
        # the fla prefill path (_run_kda) and the fused decode kernel.
        self._kda_gate_lower_bound = (
            getattr(config, "linear_attn_config", {}) or {}
        ).get("gate_lower_bound", None)
        loader = _sharded_vector_loader(self.tp_rank, self.tp_size)
        self.A_log.weight_loader = loader
        self.dt_bias.weight_loader = loader

        self.f_a_proj = ReplicatedLinear(
            self.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.f_a_proj",
        )
        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            self.proj_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        # rmsnorm_gated fuses only per-token FP8; otherwise o_proj quantizes itself.
        o_type, o_dtype = effective_layer_quant(quant_config, f"{prefix}.o_proj")
        o_norm_fuses_quant = o_type == QuantType.per_Token and o_dtype == dtypes.fp8
        self.o_norm = KimiRMSNormGated(
            self.head_dim,
            eps=config.rms_norm_eps,
            quant_type=o_type if o_norm_fuses_quant else None,
            quant_dtype=o_dtype if o_norm_fuses_quant else None,
            weight_dtype=control_dtype,
        )
        self.o_proj = RowParallelLinear(
            self.proj_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # The decoder's input_layernorm can fuse its activation quant into the
        # single fused in_proj GEMM (q|k|v|g|b|f_a) that consumes the normed hidden
        # state; the (fp8, scale) rides the splitting custom op into _forward_impl.
        # Enabled for any fusable RMSNorm quant scheme (fp8 / fp4x2).
        in_proj_type, _ = effective_layer_quant(quant_config, f"{prefix}.in_proj")
        self.fuse_input_norm_quant = in_proj_type in _RMS_FUSABLE_QUANT_TYPES
        self.input_quant_prefix = f"{prefix}.in_proj"

        # f_a is a column slice of the fused in_proj output, so it needs a
        # row-contiguous copy before f_b_proj's GEMM. When f_b_proj runs
        # per-token FP8 it would then ALSO quantize that copy -- two [T, head_dim]
        # round-trips. Decided by f_b_proj's own resolved scheme (the consuming
        # GEMM is what dictates the activation layout): under ptpc the slice is
        # gathered and quantized by one kernel instead, and under any other
        # scheme this stays False and the plain .contiguous() path runs.
        f_b_type, f_b_dtype = effective_layer_quant(quant_config, f"{prefix}.f_b_proj")
        self.fuse_f_a_quant = (
            f_b_type == QuantType.per_Token and f_b_dtype == dtypes.fp8
        )
        # Unquantized f_b_proj: hand it the f_a column slice in place
        # (ATOM_K3_KDA_F_A_STRIDED). Read once here, not in the traced forward.
        self.f_a_strided = envs.ATOM_K3_KDA_F_A_STRIDED and not self.fuse_f_a_quant
        self._fused_kda_max_seqs = None
        self._fused_kda_pool = None

    def get_streaming_deferred_modules(self) -> tuple[nn.Module, ...]:
        """Children that must remain unquantized until KDA fuses their weights."""
        return self.in_proj, self.f_a_proj

    def process_weights_after_loading(self) -> None:
        """Fuse all hidden-input projections into the single in-proj (one GEMM).

        Upstream already loads q/k/v/g into a single ``in_proj``
        (``MergedColumnParallelLinear``) via ``packed_modules_mapping``. Here we
        extend that fused weight in place with the two remaining projections that
        also consume ``hidden_states`` -- ``b_proj`` (beta) and ``f_a_proj`` --
        so ``forward`` runs one ``self.in_proj(...)`` producing
        ``[q | k | v | g | b | f_a]`` instead of three separate launches. The
        tail storage is then released (the modules stay as empty shells; their
        bf16 post-load hooks are no-ops and never re-run). Runs once; idempotent.

        f_b_proj is NOT fused: it consumes ``f_a_proj``'s output, not
        ``hidden_states``, so it is a data-dependent second GEMM and cannot ride
        the same launch.

        Fused output width is ``4*local_proj + num_local_heads + head_dim``. The
        two small tails (``b`` = num_local_heads, ``f_a`` = head_dim) make N a
        non-multiple of the GEMM tile, so the fused shape may fall back to an
        untuned tgemm config until one is tuned for it; the saved launches
        dominate on the launch-bound decode path.

        Assumes bf16 (unquantized) attention weights, which the Kimi-K3
        checkpoint guarantees (``re:.*self_attn.*`` is in the quant ignore
        list). A quantized-attention checkpoint would need per-shard scale
        handling and is rejected loudly rather than silently mis-fused.
        """
        if getattr(self, "_in_proj_fused", False):
            return
        # Order defines the forward-time slice boundaries below; keep in sync.
        # in_proj already holds the fused [q | k | v | g] (4 * local_proj_size);
        # b_proj and f_a_proj are appended as the two tails.
        tails = (self.b_proj, self.f_a_proj)
        assert all(m.quant_type == QuantType.No for m in (self.in_proj, *tails)), (
            "KDA in-proj fusion assumes unquantized (bf16) attention weights; "
            "this checkpoint quantizes self_attn projections."
        )
        fused = torch.cat(
            [self.in_proj.weight.data, *[m.weight.data for m in tails]], dim=0
        ).contiguous()
        # Grow in_proj's weight in place so the existing module (and its
        # unquantized tgemm.mm path) produces the wide fused output directly.
        self.in_proj.weight = nn.Parameter(fused, requires_grad=False)
        # Release the tail weight storage. The modules stay as empty shells;
        # their bf16 post-load hooks are no-ops and are never re-run.
        for m in tails:
            m.weight.data = m.weight.data.new_empty(0)

        # Pre-concatenate the static q/k/v causal-conv weights once here instead
        # of rebuilding the [3*local_proj_size, K] tensor on every forward.
        self.conv_weight = torch.cat(
            [
                self.q_conv1d.weight.view(self.local_proj_size, self.conv_kernel_size),
                self.k_conv1d.weight.view(self.local_proj_size, self.conv_kernel_size),
                self.v_conv1d.weight.view(self.local_proj_size, self.conv_kernel_size),
            ],
            dim=0,
        ).contiguous()
        self._in_proj_fused = True

    def _init_fused_kda_decode(self) -> None:
        """Cache device/model constants once after normal or cached-weight loading."""
        supported = (
            get_gfx_runtime() == "gfx950"
            and self.head_dim == 128
            and self.conv_kernel_size == 4
            and self.activation == "silu"
        )
        # Static for the deployment, and final here: this runs on the first
        # forward, after f_b_proj's online quantization.
        plain_fb = (
            self.f_b_proj.quant_type == QuantType.No and self.f_b_proj.bias is None
        )
        if supported and not plain_fb and self.tp_rank == 0:
            _log_fused_kda_route(self.tp_size, 0, self.num_local_heads, 0)
        # One program per sequence/head; admit only batches that fit one wave.
        num_cus = get_cu_num() if supported and plain_fb else 0
        self._fused_kda_max_seqs = num_cus // self.num_local_heads
        self._fused_kda_pool = None

    def _fused_kda_query_capacity(self, cache) -> int:
        """Qualify fixed pool layouts once, refreshing when their tensors change."""
        conv, state, records = cache.k_cache, cache.v_cache, cache.replay_buf_k
        weight = self.f_b_proj.weight
        previous = self._fused_kda_pool
        if (
            previous is not None
            and previous[0]() is conv
            and previous[1]() is state
            and previous[2]() is records
            and previous[3]() is weight
        ):
            return previous[4]
        hd = self.head_dim
        capacity = 0
        if (
            weight.dtype == torch.bfloat16
            and weight.shape == (self.local_proj_size, hd)
            and weight.is_contiguous()
            and conv.dtype == torch.bfloat16
            and state.shape[1:] == (self.num_local_heads, hd, hd)
            and state.stride()[1:] == (hd * hd, hd, 1)
        ):
            window = (
                conv.shape[2]
                if conv.shape[1] == 3 * self.local_proj_size
                else conv.shape[1]
            )
            capacity = min(8, window - 2, records.shape[2] // 2)
        if self.tp_rank == 0:
            _log_fused_kda_route(
                self.tp_size,
                self._fused_kda_max_seqs,
                self.num_local_heads,
                capacity,
            )
        # Parent post-load precedes f_b's online quantization. First use sees
        # its final weight; weak references do not retain replaced allocations.
        self._fused_kda_pool = (
            weakref.ref(conv),
            weakref.ref(state),
            weakref.ref(records),
            weakref.ref(weight),
            capacity,
        )
        return capacity

    def _run_kda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
        output_final_state: bool,
        cu_cpu: torch.Tensor | None = None,
    ):
        from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn

        # A host copy of `cu_seqlens` lets the kernel plan without reading the
        # device tensor back (ATOM_KDA_HOST_CU_SEQLENS); passed only when set,
        # for an aiter without the argument.
        extra = {} if cu_cpu is None else {"cu_seqlens_cpu": cu_cpu}
        return chunk_kimi_delta_attn(
            q=q,
            k=k,
            v=v,
            g=g,
            # Keep beta in fp32: the sigmoid b = sigmoid(beta) is applied
            # in-kernel with use_beta_sigmoid_in_kernel, and triton's sigmoid
            # follows the input dtype -- a bf16 beta yields a bf16 write
            # strength, which erodes the delta-rule state update across the 71
            # KDA layers (measured gsm8k regression). b_proj stays bf16; only
            # this reduction is widened.
            beta=beta.float(),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=self._kda_gate_lower_bound is not None,
            lower_bound=self._kda_gate_lower_bound,
            cu_seqlens=cu_seqlens,
            # V-first state, matching the layout mamba_v_cache holds and the
            # fused decode kernel writes. Without it the state comes back
            # K-first and decode reads it transposed.
            state_v_first=True,
            **extra,
        )

    def _prefill_kda(self, q, k, v, gate, beta, initial, ckpt):
        """Run prefill with the interior checkpoint heads described by ``ckpt``.

        A head rides the same call as one more sequence: the kernel keeps only
        final states, and one `cu_seqlens` a step is what its host-side cache
        holds. Returns the rows' output and final states, then the heads'.
        """
        num_rows, num_tokens = initial.shape[0], q.shape[1]
        tokens, cu = ckpt["kda_tokens"], ckpt["kda_cu"]
        q, k, v, gate, beta = (x.index_select(1, tokens) for x in (q, k, v, gate, beta))
        initial = initial.index_select(0, ckpt["kda_rows"])
        out, state = self._run_kda(
            q, k, v, gate, beta, initial, cu, True, cu_cpu=ckpt.get("kda_cu_cpu")
        )
        return out[:, :num_tokens], state[:num_rows], state[num_rows:]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states is a (fp8, scale) tuple when input_layernorm fused the
        # per-token quant; carry the scale through the opaque splitting custom op
        # so in_proj consumes it in _forward_impl.
        hidden_states_scale = None
        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        # Route through the opaque custom op so torch.compile splits the graph
        # here instead of tracing the stateful recurrence in _forward_impl.
        return torch.ops.aiter.kda_attention_with_output(
            hidden_states, hidden_states_scale, self.layer_name
        )

    @mark_trace
    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fwd_ctx = get_forward_context()
        kda_metadata = getattr(fwd_ctx.attn_metadata, "kda_metadata", None)
        if kda_metadata is None:
            # Native ATOM/SGLang integrations still expose the shared legacy
            # field. vLLM 0.26+ uses the dedicated KDA metadata adapter.
            kda_metadata = getattr(fwd_ctx.attn_metadata, "gdn_metadata", None)
        if kda_metadata is None:
            # Output is bf16 even when the input activation is fp8 (fused quant).
            return torch.zeros(
                hidden_states.shape, dtype=torch.bfloat16, device=hidden_states.device
            )

        cache = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"]
        conv_state = cache.k_cache
        ssm_state = cache.v_cache
        if conv_state.size(1) != self.local_proj_size * 3:
            conv_state = conv_state.transpose(-1, -2)

        num_actual_tokens = kda_metadata.num_actual_tokens
        hidden_states = hidden_states[:num_actual_tokens]
        if hidden_states_scale is not None:
            hidden_states_scale = hidden_states_scale[:num_actual_tokens]
        # Single fused in-proj GEMM producing [q | k | v | g]; slice out each
        # part. `out_gate` is the KDA output gate consumed at o_norm below
        # (computed here so it rides the same GEMM instead of a separate one
        # after the recurrence). in_proj's weight was grown in
        # process_weights_after_loading to the fused [q | k | v | g | b | f_a],
        # so this single unquantized call emits all six; f_b_proj stays a
        # separate GEMM because it consumes f_a's output, not hidden_states.
        lp = self.local_proj_size
        nlh = self.num_local_heads
        hd = self.head_dim
        fused_in = self.in_proj(hidden_states, x_scale=hidden_states_scale)
        # No .contiguous() needed: mixed_qkv is a column slice (feature stride 1,
        # row stride N_fused). Both causal-conv consumers read the token stride
        # from the tensor itself — causal_conv1d_fn uses x.stride(1) after
        # transpose (channel-last: stride(0)==1), and causal_conv1d_update only
        # requires x.stride(1)==1 (feature-contiguous, which the slice preserves).
        mixed_qkv = fused_in[..., : 3 * lp]
        out_gate = fused_in[..., 3 * lp : 4 * lp]
        # beta is widened to fp32 inside _run_kda (see the note there): the KDA
        # delta-rule write strength must stay fp32 for accuracy.
        beta = fused_in[..., 4 * lp : 4 * lp + nlh].unsqueeze(0)
        # f_a feeds a second GEMM (f_b_proj) and is a column slice of the fused
        # output, so it needs a unit row stride rather than the fused N_fused one.
        # Under a per-token FP8 f_b_proj that copy would be followed by a quant
        # of the same [T, head_dim]; strided_per_token_quant does the gather AND the
        # quant in one kernel, so only the quantized result is ever written.
        # Otherwise the plain contiguous copy runs and f_b_proj quantizes (or
        # not) exactly as before.
        f_a_view = fused_in[..., 4 * lp + nlh : 4 * lp + nlh + hd]
        # One program serves each sequence/head; the one-wave guard is an
        # admission policy, not a kernel legality constraint. Use the padded
        # request bucket so replay never changes the selected path.
        num_seqs = 0
        if kda_metadata.num_prefills == 0 and getattr(kda_metadata, "replayssm", False):
            if self._fused_kda_max_seqs is None:
                self._init_fused_kda_decode()
            if self._fused_kda_max_seqs > 0:
                num_seqs = kda_metadata.num_decodes or kda_metadata.num_spec_decodes
                if num_seqs > self._fused_kda_max_seqs:
                    num_seqs = 0
        fused = (
            num_seqs > 0
            and fused_in.dtype == torch.bfloat16
            and 1
            <= kda_metadata.replayssm_max_query_len
            <= self._fused_kda_query_capacity(cache)
        )
        if fused:
            gate = None
        elif self.fuse_f_a_quant:
            from atom.model_ops.kimi_k3 import strided_per_token_quant

            f_a, f_a_scale = strided_per_token_quant(f_a_view, dtypes.fp8)
            gate = self.f_b_proj(f_a, x_scale=f_a_scale)
        elif getattr(self, "f_a_strided", False):
            # The BF16 GEMM reads the slice with the fused row stride as its
            # leading dimension (hipBLASLt / Torch / Triton); aiter's tgemm
            # makes the dense copy itself for a backend that cannot (FlyDSL,
            # skinny, asm), so the copy below runs only where it is needed.
            gate = self.f_b_proj(f_a_view)
        else:
            # Not .contiguous(): it returns a one-row view as is (size-1 dims
            # ignore strides), handing the GEMM the fused row stride, which
            # the gfx950 FlyDSL bf16 path rejects. A fresh buffer is aligned.
            f_a = torch.empty(
                f_a_view.shape, dtype=f_a_view.dtype, device=f_a_view.device
            )
            gate = self.f_b_proj(f_a.copy_(f_a_view))
        if gate is not None:
            gate = rearrange(gate, "t (h d) -> 1 t h d", d=self.head_dim)
        # Prefill returns its own contiguous output. Allocate this buffer only
        # for decode/spec-decode, where the recurrence writes into it directly.
        if kda_metadata.num_prefills <= 0:
            out = fused_in.new_empty(
                (num_actual_tokens, self.num_local_heads, self.head_dim)
            )

        conv_weights = self.conv_weight
        state_indices = kda_metadata.non_spec_state_indices_tensor
        # Slot the incoming state is READ from. It differs from the write slot
        # for exactly one forward: the prefix-cache hit that forks off a
        # checkpoint (BlockManager._attach_state_group reads `state_fork_src`
        # and writes a freshly popped group). Reading the write slot there
        # resumes from whatever the recycled group still held. Under pp=1 only
        # prefill carries a fork, since the checkpoint is taken between prompt
        # chunks; under pp>1 it lands after the prompt, so the decode and
        # spec-decode branches below read it too.
        # Falling back to the write slot leaves every non-fork forward
        # bit-identical. Mirrors attention_gdn.py.
        state_indices_in = kda_metadata.non_spec_state_indices_in_tensor
        if state_indices_in is None:
            state_indices_in = state_indices
        query_start_loc = kda_metadata.non_spec_query_start_loc

        if kda_metadata.num_prefills > 0:
            q, k, v = causal_conv1d_fn(
                mixed_qkv.transpose(0, 1),
                conv_weights,
                None,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=kda_metadata.has_initial_state,
                cache_indices=state_indices,
                cache_indices_in=state_indices_in,
                query_start_loc=query_start_loc,
                k_dim_size=self.local_proj_size,
                v_dim_size=self.local_proj_size,
                metadata=kda_metadata,
            )
            q = rearrange(q, "t (h d) -> 1 t h d", d=self.head_dim)
            k = rearrange(k, "t (h d) -> 1 t h d", d=self.head_dim)
            v = rearrange(v, "t (h d) -> 1 t h d", d=self.head_dim)
            # Fused masked gather: ssm_state[state_indices] with fresh
            # sequences (~has_initial_state) written as zeros in one pass,
            # replacing the gather + separate zero-write.
            from atom.model_ops.kimi_k3 import gather_kda_initial_state

            initial = gather_kda_initial_state(
                ssm_state, state_indices_in, kda_metadata.has_initial_state
            )
            ckpt = getattr(kda_metadata, "ssm_checkpoints", None)
            if ckpt is not None and "kda_tokens" in ckpt:
                kda_out, last_state, head_states = self._prefill_kda(
                    q, k, v, gate, beta, initial, ckpt
                )
            else:
                kda_out, last_state = self._run_kda(
                    q,
                    k,
                    v,
                    gate,
                    beta,
                    initial,
                    query_start_loc,
                    True,
                    cu_cpu=getattr(kda_metadata, "non_spec_query_start_loc_cpu", None),
                )
                head_states = last_state
            # last_state already has ssm_state's dtype (fla preserves the
            # initial_state dtype; the gathered initial is allocated as such),
            # so no .to() cast is needed.
            ssm_state[state_indices] = last_state
            if ckpt is not None:
                write_state_checkpoints(
                    head_states,
                    ssm_state,
                    mixed_qkv,
                    conv_state,
                    ckpt["rows"],
                    ckpt["slots"],
                    ckpt["offs"],
                    ckpt["is_end"],
                    ckpt["runtime"],
                    query_start_loc,
                    query_start_loc,
                    chunk_size=1,
                    conv_state_len=kda_metadata.ssm_conv_state_len,
                    h_rows=ckpt["h_rows"],
                )
            # o_norm only reads this tensor, so keep the contiguous KDA output
            # instead of materializing an identical copy into `out`.
            assert kda_out.dtype == fused_in.dtype, (
                "KDA output dtype must match the former fused_in-backed output "
                f"buffer: got {kda_out.dtype} vs {fused_in.dtype}"
            )
            assert kda_out.is_contiguous(), "KDA output must be contiguous for o_norm"
            out = kda_out.squeeze(0)
        elif fused:
            if kda_metadata.num_decodes > 0:
                cu, accepted = query_start_loc, None
                conv_idx, conv_idx_in = state_indices, state_indices_in
            else:
                cu = kda_metadata.spec_query_start_loc
                accepted = kda_metadata.num_accepted_tokens
                # Only column zero is live under ReplaySSM, even for a fork.
                conv_idx = kda_metadata.spec_state_indices_tensor[:, 0]
                spec_in = kda_metadata.spec_state_indices_in_tensor
                conv_idx_in = None if spec_in is None else spec_in[:, 0]
            replayssm_kda_fused_update(
                mixed_qkv,
                f_a_view,
                beta,
                conv_state,
                conv_weights,
                self.f_b_proj.weight,
                self.A_log,
                self.dt_bias,
                ckpt=ssm_state,
                buf_k=cache.replay_buf_k,
                buf_u=cache.replay_buf_u,
                buf_g=cache.replay_buf_g,
                write_pos=kda_metadata.write_pos,
                slot_idx=kda_metadata.slot_idx[:num_seqs],
                cu_seqlens=cu[: num_seqs + 1],
                max_query_len=kda_metadata.replayssm_max_query_len,
                conv_state_indices=conv_idx[:num_seqs],
                conv_state_indices_in=(
                    None if conv_idx_in is None else conv_idx_in[:num_seqs]
                ),
                num_accepted_tokens=accepted,
                o=out,
                lower_bound=self._kda_gate_lower_bound,
                fork_slots=kda_metadata.replayssm_fork_slots,
            )
        elif kda_metadata.num_decodes > 0:
            # Slice the per-token cache-slot indices once (used for both the
            # conv update and the fused recurrence below).
            decode_state_indices = state_indices[:num_actual_tokens]
            decode_state_indices_in = state_indices_in[:num_actual_tokens]
            q, k, v = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weights,
                self.local_proj_size,
                self.local_proj_size,
                None,
                self.activation,
                conv_state_indices=decode_state_indices,
                conv_state_indices_in=decode_state_indices_in,
                validate_data=False,
            )
            q = rearrange(q, "t (h d) -> 1 t h d", d=self.head_dim)
            k = rearrange(k, "t (h d) -> 1 t h d", d=self.head_dim)
            v = rearrange(v, "t (h d) -> 1 t h d", d=self.head_dim)
            # Fused KDA decode: the kernel gathers the initial state from
            # ssm_state[decode_state_indices], writes the final state back to
            # the same slots inplace (inplace_final_state), and writes the
            # recurrence output straight into `out`. This folds the manual
            # gather / scatter-back / out.copy_ that the fla path required into
            # one kernel. is_kda + lower_bound select the per-K-channel,
            # lower-bounded sigmoid gate that Kimi-KDA uses (beta stays raw
            # logits; the kernel applies sigmoid in fp32 internally).
            if getattr(kda_metadata, "replayssm", False):
                # ReplaySSM: one checkpoint per request; the per-token state
                # snapshots this pool used to hold are rebuilt from the
                # (k, u, g) records on demand.
                nd = kda_metadata.num_decodes
                replayssm_sigmoid_gating_delta_rule(
                    q,
                    k,
                    v,
                    gate,
                    beta,
                    self.A_log,
                    self.dt_bias,
                    ckpt=ssm_state,
                    buf_k=cache.replay_buf_k,
                    buf_u=cache.replay_buf_u,
                    buf_g=cache.replay_buf_g,
                    flush_arrivals=cache.replay_flush_arrivals,
                    flush_wait=cache.replay_flush_wait,
                    write_pos=kda_metadata.write_pos,
                    slot_idx=kda_metadata.slot_idx[:nd],
                    cu_seqlens=query_start_loc[: nd + 1],
                    max_query_len=kda_metadata.replayssm_max_query_len,
                    o=out,
                    use_qk_l2norm_in_kernel=True,
                    lower_bound=self._kda_gate_lower_bound,
                    fork_slots=kda_metadata.replayssm_fork_slots,
                )
            else:
                fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=gate,
                    b=beta,
                    dt_bias=self.dt_bias,
                    q=q,
                    k=k,
                    v=v,
                    o=out,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=query_start_loc[: kda_metadata.num_decodes + 1],
                    ssm_state_indices=decode_state_indices,
                    ssm_state_indices_in=decode_state_indices_in,
                    use_qk_l2norm_in_kernel=True,
                    is_kda=True,
                    lower_bound=self._kda_gate_lower_bound,
                )
        elif kda_metadata.num_spec_decodes > 0:
            # Speculative-decode pass
            spec_state_indices = kda_metadata.spec_state_indices_tensor
            spec_query_start_loc = kda_metadata.spec_query_start_loc
            num_accepted_tokens = kda_metadata.num_accepted_tokens
            # Under pp>1 the first verify after the prompt can fork off a
            # checkpoint: the builder then ships the source as the read side.
            spec_state_indices_in = kda_metadata.spec_state_indices_in_tensor
            nsd = kda_metadata.num_spec_decodes
            q, k, v = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weights,
                self.local_proj_size,
                self.local_proj_size,
                None,
                self.activation,
                # First reserved slot per seq holds the resume state; the kernel
                # walks forward via num_accepted_tokens + query_start_loc.
                conv_state_indices=spec_state_indices[:nsd, 0],
                conv_state_indices_in=(
                    None
                    if spec_state_indices_in is None
                    else spec_state_indices_in[:nsd, 0]
                ),
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                # Verify window: sizes the conv rollback window and hence the
                # kernel's NP2_STATELEN tile. Under ReplaySSM the slot table
                # keeps its [bs, mtp_k+1] shape but only column 0 is live, so
                # read the window off the metadata instead of the table width.
                max_query_len=(
                    kda_metadata.replayssm_max_query_len
                    if getattr(kda_metadata, "replayssm", False)
                    else spec_state_indices.size(-1)
                ),
                validate_data=False,
            )
            q = rearrange(q, "t (h d) -> 1 t h d", d=self.head_dim)
            k = rearrange(k, "t (h d) -> 1 t h d", d=self.head_dim)
            v = rearrange(v, "t (h d) -> 1 t h d", d=self.head_dim)
            if getattr(kda_metadata, "replayssm", False):
                replayssm_sigmoid_gating_delta_rule(
                    q,
                    k,
                    v,
                    gate,
                    beta,
                    self.A_log,
                    self.dt_bias,
                    ckpt=ssm_state,
                    buf_k=cache.replay_buf_k,
                    buf_u=cache.replay_buf_u,
                    buf_g=cache.replay_buf_g,
                    flush_arrivals=cache.replay_flush_arrivals,
                    flush_wait=cache.replay_flush_wait,
                    write_pos=kda_metadata.write_pos,
                    slot_idx=kda_metadata.slot_idx[:nsd],
                    cu_seqlens=spec_query_start_loc[: nsd + 1],
                    max_query_len=kda_metadata.replayssm_max_query_len,
                    o=out,
                    use_qk_l2norm_in_kernel=True,
                    lower_bound=self._kda_gate_lower_bound,
                    fork_slots=kda_metadata.replayssm_fork_slots,
                )
            else:
                fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=gate,
                    b=beta,
                    dt_bias=self.dt_bias,
                    q=q,
                    k=k,
                    v=v,
                    o=out,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=spec_query_start_loc[
                        : kda_metadata.num_spec_decodes + 1
                    ],
                    # 2D [bs, 1+num_spec]: per-token snapshot slots. Paired with
                    # num_accepted_tokens the kernel reads the resume state from
                    # slot[num_accepted-1] and writes a snapshot after each token.
                    ssm_state_indices=spec_state_indices,
                    ssm_state_indices_in=spec_state_indices_in,
                    num_accepted_tokens=num_accepted_tokens,
                    use_qk_l2norm_in_kernel=True,
                    is_kda=True,
                    lower_bound=self._kda_gate_lower_bound,
                )
        else:
            out.zero_()

        normed = self.o_norm(
            out,
            rearrange(out_gate, "t (h d) -> t h d", d=self.head_dim),
            is_prefill=kda_metadata.num_prefills > 0,
        )
        # A fused per-token quant makes o_norm return (quantized, scale); feed it
        # straight to o_proj's x_scale path. Otherwise it is a bf16 tensor.
        if isinstance(normed, tuple):
            o_fp8, o_scale = normed
            return self.o_proj(o_fp8, x_scale=o_scale)
        return self.o_proj(rearrange(normed, "t h d -> t (h d)"))

    # ---- The prefill split's steps (`_forward_prefill_split`): those of
    # `_forward_impl`'s prefill, apart so a token-graph recording can break
    # around the recurrence. `_forward_impl` keeps them inline: the plugins call
    # it directly, outside the op, and would pay for every call.

    def _state(self, fwd_ctx):
        """This layer's conv and SSM state, the conv state channel-major as the
        causal conv reads it."""
        cache = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"]
        conv_state = cache.k_cache
        if conv_state.size(1) != self.local_proj_size * 3:
            conv_state = conv_state.transpose(-1, -2)
        return conv_state, cache.v_cache

    def _recurrence_gate_beta(self, gate: torch.Tensor, beta: torch.Tensor):
        """``gate`` [T, heads * head_dim] and ``beta`` [T, heads] as the
        recurrence takes them: [1, T, heads, head_dim] and [1, T, heads]."""
        return (
            rearrange(gate, "t (h d) -> 1 t h d", d=self.head_dim),
            beta.unsqueeze(0),
        )

    def _project_in(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The mixer's input projections, ``[T, ...]`` each and sized by the
        rows alone: ``(mixed_qkv, out_gate, beta, gate)``."""
        # Single fused in-proj GEMM producing [q | k | v | g]; slice out each
        # part. `out_gate` is the KDA output gate `_project_out`'s o_norm
        # consumes (computed here so it rides the same GEMM instead of a
        # separate one after the recurrence). in_proj's weight was grown in
        # process_weights_after_loading to the fused [q | k | v | g | b | f_a],
        # so this single unquantized call emits all six; f_b_proj stays a
        # separate GEMM because it consumes f_a's output, not hidden_states.
        lp = self.local_proj_size
        nlh = self.num_local_heads
        hd = self.head_dim
        fused_in = self.in_proj(hidden_states, x_scale=hidden_states_scale)
        # No .contiguous() needed: mixed_qkv is a column slice (feature stride 1,
        # row stride N_fused). Both causal-conv consumers read the token stride
        # from the tensor itself — causal_conv1d_fn uses x.stride(1) after
        # transpose (channel-last: stride(0)==1), and causal_conv1d_update only
        # requires x.stride(1)==1 (feature-contiguous, which the slice preserves).
        mixed_qkv = fused_in[..., : 3 * lp]
        out_gate = fused_in[..., 3 * lp : 4 * lp]
        # beta is widened to fp32 inside _run_kda (see the note there): the KDA
        # delta-rule write strength must stay fp32 for accuracy.
        beta = fused_in[..., 4 * lp : 4 * lp + nlh]
        # f_a feeds a second GEMM (f_b_proj) and is a column slice of the fused
        # output, so it needs a unit row stride rather than the fused N_fused one.
        # Under a per-token FP8 f_b_proj that copy would be followed by a quant
        # of the same [T, head_dim]; strided_per_token_quant does the gather AND the
        # quant in one kernel, so only the quantized result is ever written.
        # Otherwise the plain contiguous copy runs and f_b_proj quantizes (or
        # not) exactly as before.
        f_a_view = fused_in[..., 4 * lp + nlh : 4 * lp + nlh + hd]
        if self.fuse_f_a_quant:
            from atom.model_ops.kimi_k3 import strided_per_token_quant

            f_a, f_a_scale = strided_per_token_quant(f_a_view, dtypes.fp8)
            gate = self.f_b_proj(f_a, x_scale=f_a_scale)
        elif getattr(self, "f_a_strided", False):
            # The BF16 GEMM reads the slice with the fused row stride as its
            # leading dimension (hipBLASLt / Torch / Triton); aiter's tgemm
            # makes the dense copy itself for a backend that cannot (FlyDSL,
            # skinny, asm), so the copy below runs only where it is needed.
            gate = self.f_b_proj(f_a_view)
        else:
            # Not .contiguous(): it returns a one-row view as is (size-1 dims
            # ignore strides), handing the GEMM the fused row stride, which
            # the gfx950 FlyDSL bf16 path rejects. A fresh buffer is aligned.
            f_a = torch.empty(
                f_a_view.shape, dtype=f_a_view.dtype, device=f_a_view.device
            )
            gate = self.f_b_proj(f_a.copy_(f_a_view))
        return mixed_qkv, out_gate, beta, gate

    def _prefill_recurrence(
        self, mixed_qkv, gate, beta, kda_metadata, conv_state, ssm_state
    ) -> torch.Tensor:
        """A prefill's causal conv and chunked recurrence, reading and writing
        each request's conv/ssm state slots: ``[T, heads, head_dim]``.
        ``gate`` is ``[1, T, heads, head_dim]``, ``beta`` ``[1, T, heads]``."""
        conv_weights = self.conv_weight
        state_indices = kda_metadata.non_spec_state_indices_tensor
        state_indices_in = kda_metadata.non_spec_state_indices_in_tensor
        if state_indices_in is None:
            state_indices_in = state_indices
        query_start_loc = kda_metadata.non_spec_query_start_loc
        q, k, v = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            conv_weights,
            None,
            activation=self.activation,
            conv_states=conv_state,
            has_initial_state=kda_metadata.has_initial_state,
            cache_indices=state_indices,
            cache_indices_in=state_indices_in,
            query_start_loc=query_start_loc,
            k_dim_size=self.local_proj_size,
            v_dim_size=self.local_proj_size,
            metadata=kda_metadata,
        )
        q = rearrange(q, "t (h d) -> 1 t h d", d=self.head_dim)
        k = rearrange(k, "t (h d) -> 1 t h d", d=self.head_dim)
        v = rearrange(v, "t (h d) -> 1 t h d", d=self.head_dim)
        # Fused masked gather: ssm_state[state_indices] with fresh
        # sequences (~has_initial_state) written as zeros in one pass,
        # replacing the gather + separate zero-write.
        from atom.model_ops.kimi_k3 import gather_kda_initial_state

        initial = gather_kda_initial_state(
            ssm_state, state_indices_in, kda_metadata.has_initial_state
        )
        kda_out, last_state = self._run_kda(
            q,
            k,
            v,
            gate,
            beta,
            initial,
            query_start_loc,
            True,
        )
        # last_state already has ssm_state's dtype (fla preserves the
        # initial_state dtype; the gathered initial is allocated as such),
        # so no .to() cast is needed.
        ssm_state[state_indices] = last_state
        # `_kda_recurrence` returns this tensor itself, and `_project_out`'s
        # o_norm reads it (on a replay, the copy the region's step makes).
        assert kda_out.dtype == mixed_qkv.dtype, (
            "o_norm reads the KDA output in the projections' dtype: got "
            f"{kda_out.dtype} vs {mixed_qkv.dtype}"
        )
        assert kda_out.is_contiguous(), "KDA output must be contiguous for o_norm"
        return kda_out.squeeze(0)

    def _project_out(self, out: torch.Tensor, out_gate: torch.Tensor) -> torch.Tensor:
        """A prefill's gated output norm and ``o_proj`` (its all-reduce
        included)."""
        normed = self.o_norm(
            out,
            rearrange(out_gate, "t (h d) -> t h d", d=self.head_dim),
            is_prefill=True,
        )
        # A fused per-token quant makes o_norm return (quantized, scale); feed it
        # straight to o_proj's x_scale path. Otherwise it is a bf16 tensor.
        if isinstance(normed, tuple):
            o_fp8, o_scale = normed
            return self.o_proj(o_fp8, x_scale=o_scale)
        return self.o_proj(rearrange(normed, "t h d -> t (h d)"))

    def _forward_prefill_split(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """A prefill token-graph recording of the mixer: everything but the
        recurrence (`_kda_recurrence`) is recorded at the bucket's rows."""
        mixed_qkv, out_gate, beta, gate = self._project_in(
            hidden_states, hidden_states_scale
        )
        out = _kda_recurrence(mixed_qkv, gate, beta, self.layer_name)
        return self._project_out(out, out_gate)

    def _live_prefill_recurrence(
        self,
        mixed_qkv: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """`_prefill_recurrence` for `_kda_recurrence`, on the live step's
        metadata and state: ``[T, heads, head_dim]``. The recording's dummy
        prefill touches no state and hands back zeros, as
        `MLAAttention._prefill_attend` does; a live step without KDA metadata
        is a bug, not a step to skip."""
        fwd_ctx = get_forward_context()
        if fwd_ctx.context.is_dummy_run:
            return mixed_qkv.new_zeros(
                (mixed_qkv.shape[0], self.num_local_heads, self.head_dim)
            )
        kda_metadata = step_kda_metadata(fwd_ctx)
        assert (
            kda_metadata is not None
        ), f"{self.layer_name}: a live KDA prefill replay has no KDA metadata"
        conv_state, ssm_state = self._state(fwd_ctx)
        gate, beta = self._recurrence_gate_beta(gate, beta)
        return self._prefill_recurrence(
            mixed_qkv, gate, beta, kda_metadata, conv_state, ssm_state
        )


# K3 post-attention: reduce the attention partial, then run residual and MoE.
# The registered layer returns (prefix, routed, shared), all [T, H] tensors.
# Row-shape decisions stay inside this op; sharded steps return sum/real zeros.


def kimi_k3_post_attention_forward(
    attn_partial: torch.Tensor,
    prefix_sum: torch.Tensor | None,
    block_residual: torch.Tensor | None,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    self = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return self.post_attention_forward(attn_partial, prefix_sum, block_residual)


def _kimi_k3_post_attention_forward_fake(
    attn_partial: torch.Tensor,
    prefix_sum: torch.Tensor | None,
    block_residual: torch.Tensor | None,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(attn_partial),
        torch.empty_like(attn_partial),
        torch.empty_like(attn_partial),
    )


kimi_k3_post_attention_forward_op = direct_register_custom_op(
    op_name="kimi_k3_post_attention_forward",
    op_func=kimi_k3_post_attention_forward,
    mutates_args=(),
    fake_impl=_kimi_k3_post_attention_forward_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


# ATOM_K3_AKR_ATTNRES_INPUT: a layer's self-attention AttnRes site, whose
# `pending_add` is the previous layer's MoE TP partial on the steps that defer
# its final all-reduce (`akr_attnres.InputSite.defers`) and the reduced output
# otherwise. Returns (y, y_scale, prefix_out): y bf16, or FP8 with its
# per-token scale where input_layernorm folds the quant (else y_scale is empty);
# prefix_out empty where the site closes a block.


def _akr_input_site_shapes(prefix, layer):
    site = layer.self_attention_attn_res
    rows = prefix.shape[0]
    quant = site.out_quant_dtype
    y_dtype = prefix.dtype if quant is None else quant
    return rows, y_dtype, quant is not None, layer._akr_input_closes


def kimi_k3_akr_input_site(
    prefix: torch.Tensor,
    block_residual: torch.Tensor | None,
    pending_add: torch.Tensor | None,
    pending_add2: torch.Tensor | None,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    self = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    rows, _, quant, closes = _akr_input_site_shapes(prefix, self)
    if pending_add is not None and self._akr_input.defers(rows):
        hidden, prefix_out = self._akr_input(pending_add, prefix, block_residual)
    else:
        hidden, prefix_out = self.self_attention_attn_res(
            prefix, block_residual, pending_add, pending_add2, close_block=True
        )
    if quant:
        y, y_scale = hidden
    else:
        y, y_scale = hidden, prefix.new_empty((0,), dtype=torch.float32)
    if closes or prefix_out is None:
        prefix_out = prefix.new_empty((0,))
    return y, y_scale, prefix_out


def _kimi_k3_akr_input_site_fake(
    prefix: torch.Tensor,
    block_residual: torch.Tensor | None,
    pending_add: torch.Tensor | None,
    pending_add2: torch.Tensor | None,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    self = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    rows, y_dtype, quant, closes = _akr_input_site_shapes(prefix, self)
    y = torch.empty((rows, prefix.shape[1]), dtype=y_dtype, device=prefix.device)
    y_scale = prefix.new_empty((rows, 1) if quant else (0,), dtype=torch.float32)
    prefix_out = prefix.new_empty((0,)) if closes else torch.empty_like(prefix)
    return y, y_scale, prefix_out


kimi_k3_akr_input_site_op = direct_register_custom_op(
    op_name="kimi_k3_akr_input_site",
    op_func=kimi_k3_akr_input_site,
    mutates_args=(),
    fake_impl=_kimi_k3_akr_input_site_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


# K3 attention-input AttnRes mix of a layer whose predecessor's row tail may
# hand it the residual on each rank's own rows (ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES).
# Returns (mixed, scale, prefix), all fresh tensors; scale is a (1,) dummy
# unless the mix is quantized. Like the row tail, it decides inside whether
# this step's rows are local, so every output keeps its full [T, ...] shape.


def kimi_k3_attn_res_rows_forward(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor | None,
    add_hidden: torch.Tensor | None,
    add_hidden2: torch.Tensor | None,
    layer_name: str,
    quant_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    self = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return self.attn_res_rows_forward(
        prefix_sum, block_residual, add_hidden, add_hidden2
    )


def _kimi_k3_attn_res_rows_forward_fake(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor | None,
    add_hidden: torch.Tensor | None,
    add_hidden2: torch.Tensor | None,
    layer_name: str,
    quant_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mixed = torch.empty_like(prefix_sum, dtype=quant_dtype or prefix_sum.dtype)
    scale = prefix_sum.new_empty(
        (prefix_sum.shape[0], 1) if quant_dtype is not None else (1,),
        dtype=torch.float32,
    )
    return mixed, scale, torch.empty_like(prefix_sum)


kimi_k3_attn_res_rows_forward_op = direct_register_custom_op(
    op_name="kimi_k3_attn_res_rows_forward",
    op_func=kimi_k3_attn_res_rows_forward,
    mutates_args=(),
    fake_impl=_kimi_k3_attn_res_rows_forward_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)

# Any gather site but SITE_MOE_INPUT is exact on every row-tail backend.
_SITE_ATTN_INPUT = "attn_input"


def _gather_rows_exact(rows: TpRowShard, x: torch.Tensor) -> torch.Tensor:
    """This rank's real rows of ``x`` -> all ``[T, ...]`` rows, bytes unchanged.

    A 1- or 4-byte tensor (an fp8 activation, its fp32 scales) travels as
    bf16 words, which every backend copies verbatim."""
    wire = x if x.element_size() == 2 else x.view(torch.bfloat16)
    wire = pad_rows(wire, rows.chunk - wire.shape[0])
    out = rows.gather(wire, _SITE_ATTN_INPUT)
    return out if x.element_size() == 2 else out.view(x.dtype)


class _ResidualRowsStay:
    """``rows`` for a row tail whose residual stays on this rank's rows: its
    residual gather (`SITE_RESIDUAL`) places them in a ``[T, ...]`` tensor
    instead (`TpRowShard.place`); every other call goes to ``rows``."""

    def __init__(self, rows: TpRowShard) -> None:
        self.rows = rows

    def __getattr__(self, name):
        return getattr(self.rows, name)

    def gather(self, x: torch.Tensor, site: str = SITE_RESIDUAL) -> torch.Tensor:
        if site == SITE_RESIDUAL:
            return self.rows.place(x)
        return self.rows.gather(x, site)


class KimiDecoderLayer(nn.Module):
    def __init__(
        self,
        atom_config: Config,
        prefix: str,
        layer_num: int = 0,
        alt_stream: torch.cuda.Stream | None = None,
    ):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        quant_config = atom_config.quant_config
        self.config = config
        self.layer_idx = layer_num
        self.hidden_size = config.hidden_size
        if layer_num in config.kimi_kda_layers:
            self.self_attn = KimiKDAAttention(
                atom_config, quant_config, prefix=f"{prefix}.self_attn"
            )
            self.is_linear_attn = True
        else:
            self.self_attn = KimiFullAttention(
                atom_config,
                quant_config,
                prefix=f"{prefix}.self_attn",
                alt_stream=alt_stream,
            )
            self.is_linear_attn = False

        if (
            config.num_experts is not None
            and layer_num >= config.first_k_dense_replace
            and layer_num % getattr(config, "moe_layer_freq", 1) == 0
        ):
            self.block_sparse_moe = KimiSparseMoeBlock(
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                alt_stream=alt_stream,
            )
        else:
            self.mlp = KimiMLP(
                config, quant_config=quant_config, prefix=f"{prefix}.mlp"
            )
        # An MoE layer whose tail can row-shard hands o_proj's partial sum to
        # `kimi_k3_post_attention_forward`, which reduces it: an all-reduce, or
        # on a row-sharded step a reduce-scatter.
        self.layer_name = prefix
        self.post_attention_op = (
            hasattr(self, "block_sparse_moe") and self.block_sparse_moe.row_shardable
        )
        if self.post_attention_op:
            self.self_attn.o_proj.reduce_results = False
            cc = get_current_atom_config().compilation_config
            cc.static_forward_context[prefix] = self
        # Set by `wire_row_handoffs` (ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES): weak
        # references to the neighbour this layer's row tail may hand its
        # residual to on local rows, and the one it may receive it from;
        # `receives_rows` routes forward() through `attn_res_rows_forward`.
        self._rows_handoff_to = None
        self._rows_handoff_from = None
        self.receives_rows = False
        # Fuse the activation quant into input_layernorm when the attention input
        # projection(s) run with a fusable quant scheme (self_attn decides and
        # exposes the flag + representative prefix). The normed output then flows
        # to the attention as a (fp8, scale) tuple instead of a bf16 tensor + a
        # standalone quant op.
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            fused_quant=self.self_attn.fuse_input_norm_quant,
            quant_config=(
                quant_config if self.self_attn.fuse_input_norm_quant else None
            ),
            prefix=self.self_attn.input_quant_prefix,
        )
        # Fuse post_attention_layernorm's quant into the dense-MLP gate_up_proj.
        # MoE layers are skipped: their router gate is unquantized and the routed
        # experts are excluded, so the normed output has mixed-precision consumers.
        if hasattr(self, "mlp"):
            ffn_type, _ = effective_layer_quant(
                quant_config, f"{prefix}.mlp.gate_up_proj"
            )
            self.fuse_ffn_norm_quant = ffn_type in _RMS_FUSABLE_QUANT_TYPES
        else:
            self.fuse_ffn_norm_quant = False
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            fused_quant=self.fuse_ffn_norm_quant,
            quant_config=quant_config if self.fuse_ffn_norm_quant else None,
            prefix=f"{prefix}.mlp.gate_up_proj",
        )

        self.use_attn_residuals = (
            getattr(config, "attn_res_block_size", None) is not None
        )
        if self.use_attn_residuals:
            self.self_attention_res_norm = RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
                prefix=f"{prefix}.self_attention_res_norm",
            )
            self.mlp_res_norm = RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
                prefix=f"{prefix}.mlp_res_norm",
            )
            self.self_attention_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.self_attention_res_proj",
            )
            self.mlp_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.mlp_res_proj",
            )
        # Built in both modes: a disabled AttnRes is the ordinary pre-norm
        # residual step, which is exactly what this layer used to open-code.
        # Both sites feed a rmsnorm, so both fold it into the kernel's store.
        # The projs/norms above stay the parameter owners; these only alias
        # them (see AttnRes).
        self.self_attention_attn_res = AttnRes(
            getattr(self, "self_attention_res_proj", None),
            getattr(self, "self_attention_res_norm", None),
            out_norm=self.input_layernorm,
            enabled=self.use_attn_residuals,
            # Only this site closes blocks to bank the running prefix.
            block_size=getattr(config, "attn_res_block_size", None),
            layer_idx=layer_num,
        )
        self.mlp_attn_res = AttnRes(
            getattr(self, "mlp_res_proj", None),
            getattr(self, "mlp_res_norm", None),
            out_norm=self.post_attention_layernorm,
            enabled=self.use_attn_residuals,
            # Shift the read bound to include this layer's block close.
            block_size=getattr(config, "attn_res_block_size", None),
            layer_idx=layer_num + 1,
        )
        # ATOM_K3_AKR_ATTNRES_INPUT (set by KimiLinearModel): this layer's
        # input site (an akr_attnres.InputSite) and the next layer, whose
        # input site may take this layer's MoE partial.
        self._akr_input = None
        self._akr_next = None

    def _ffn(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the FFN, leaving the MoE's routed/shared add to the caller.

        The next apply_attn_res folds a returned second tensor into its prefix
        as ``add_hidden2``. A dense MLP has nothing to defer.
        """
        if hasattr(self, "block_sparse_moe"):
            nxt = self._akr_next
            defer = nxt is not None and nxt._akr_input.defers(hidden_states.shape[0])
            if defer:
                return self.block_sparse_moe(hidden_states, defer_final=True)
            return self.block_sparse_moe(hidden_states)
        return self.mlp(hidden_states), None

    def _mlp(
        self,
        attn_out: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        block_residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """mlp_attn_res and the FFN on the reduced attention output; returns
        ``(prefix_sum, ffn_out, shared)``."""
        hidden_states, prefix_sum = self.mlp_attn_res(
            prefix_sum, block_residual, attn_out
        )
        hidden_states, shared = self._ffn(hidden_states)
        return prefix_sum, hidden_states, shared

    def _post_attention(
        self,
        attn_out: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        block_residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """`_mlp` on the attention's output, which is o_proj's partial sum
        on a `post_attention_op` layer."""
        if self.post_attention_op:
            return kimi_k3_post_attention_forward_op(
                attn_out, prefix_sum, block_residual, self.layer_name
            )
        return self._mlp(attn_out, prefix_sum, block_residual)

    def post_attention_forward(
        self,
        attn_partial: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        block_residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reduce o_proj's partial and run residual/MoE, locally on sharded steps.

        Sharded steps gather the normalized MoE input, then its tail gathers
        the whole residual. Both addends are real zeros so auxiliary readers
        and compiler-created clones can load them without pointer markers.
        """
        moe = self.block_sparse_moe
        if not moe.takes_row_tail(attn_partial.shape[0]):
            # ATOM_K3_AKR_ATTNRES_AR: the all-reduce, the MLP-site AttnRes and
            # post_attention_layernorm in one amd_kernels launch
            fusion = akr_attnres.site_fusion(self)
            fused = (
                None
                if fusion is None
                else fusion(attn_partial, prefix_sum, block_residual)
            )
            if fused is not None:
                hidden_states, prefix_sum = fused
                hidden_states, shared = self._ffn(hidden_states)
                return prefix_sum, hidden_states, shared
            attn_out = tensor_model_parallel_all_reduce(attn_partial)
            return self._mlp(attn_out, prefix_sum, block_residual)
        rows = TpRowShard(
            attn_partial.shape[0],
            moe.tp_size,
            get_tensor_model_parallel_rank(),
            # NCCL unless ATOM_K3_ROW_TAIL_COMM picks an aiter backend.
            row_tail=True,
        )
        window = self.mlp_attn_res.window(block_residual)
        hidden_rows, prefix_rows = self.mlp_attn_res(
            None if prefix_sum is None else rows.shard(prefix_sum),
            None if window is None else rows.shard(window),
            rows.scatter(attn_partial),
        )
        front = moe.row_tail_front(hidden_rows, rows)
        check = None
        if moe._row_tail_wire_check and front is not None:
            check = (
                rows.gather(hidden_rows, SITE_MOE_INPUT),
                row_local_front(
                    moe.gate, moe.routed_expert_down_proj, hidden_rows, rows
                ),
            )
        # Handing off on local rows, the residual is placed, not gathered: the
        # next layer's `attn_res_rows_forward` reads only this rank's rows.
        tail_rows = (
            _ResidualRowsStay(rows)
            if self.hands_off_rows(attn_partial.shape[0])
            else rows
        )
        residual = moe.row_sharded_moe(
            moe.row_tail_moe_input(hidden_rows, rows, front),
            tail_rows,
            prefix_rows,
            front,
            check,
        )
        return residual, torch.zeros_like(residual), torch.zeros_like(residual)

    def hands_off_rows(self, num_tokens: int) -> bool:
        """Whether this step's row tail leaves the residual on each rank's own
        rows for the next layer (`attn_res_rows_forward`).

        The sender's row tail and the receiver's mix both ask this, of the
        sender, in the same forward, so they agree. Needs a wired receiver
        (`wire_row_handoffs`), a row-tail step, and no hook that could read
        the hand-off whole: a forward hook on the sender (a drafter's aux tap
        of its output) or a pre-hook on the receiver (a tap of its input).
        """
        receiver = None if self._rows_handoff_to is None else self._rows_handoff_to()
        return (
            receiver is not None
            and not self._forward_hooks
            and not receiver._forward_pre_hooks
            and self.block_sparse_moe.takes_row_tail(num_tokens)
        )

    def attn_res_rows_forward(
        self,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor | None,
        add_hidden: torch.Tensor | None,
        add_hidden2: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``self_attention_attn_res`` of a wired receiver, as
        ``(mixed, scale, prefix)`` (scale a (1,) dummy unless quantized).

        When the sender handed its residual off on local rows, only this
        rank's rows of ``prefix_sum`` are valid: the mix runs on those rows,
        with the whole step's launch config so each row has the bits the
        whole-step mix gives it, and its output (normed, maybe fp8) is
        all-gathered in place of the residual. ``prefix`` then holds this
        rank's rows only, which is all this layer's row tail reads.
        """
        site = self.self_attention_attn_res
        num_tokens = prefix_sum.shape[0]
        sender = None if self._rows_handoff_from is None else self._rows_handoff_from()
        if (
            block_residual is None
            or sender is None
            or not sender.hands_off_rows(num_tokens)
        ):
            mixed, prefix = site(
                prefix_sum, block_residual, add_hidden, add_hidden2, close_block=True
            )
            if prefix is prefix_sum:
                prefix = prefix.clone()
            if isinstance(mixed, tuple):
                return mixed[0], mixed[1], prefix
            return mixed, mixed.new_empty((1,), dtype=torch.float32), prefix
        rows = TpRowShard(
            num_tokens,
            self.block_sparse_moe.tp_size,
            get_tensor_model_parallel_rank(),
            row_tail=True,
        )
        own = slice(rows.start, rows.start + rows.real_rows)
        prefix = torch.empty_like(prefix_sum)
        mixed, _ = site.mix_rows(
            prefix_sum[own],
            block_residual[own],
            None if add_hidden is None else add_hidden[own],
            None if add_hidden2 is None else add_hidden2[own],
            config_tokens=num_tokens,
            prefix_buffer=None if add_hidden is None else prefix[own],
        )
        if add_hidden is None:
            prefix[own].copy_(prefix_sum[own])
        if isinstance(mixed, tuple):
            # fp8 data and scales in one call: one launch under
            # ATOM_K3_ROW_TAIL_AG_GROUPED, else one exact gather each.
            data, scale = rows.gather_parts(
                [pad_rows(t, rows.chunk - t.shape[0]) for t in mixed]
            )
            return data, scale, prefix
        return (
            _gather_rows_exact(rows, mixed),
            mixed.new_empty((1,), dtype=torch.float32),
            prefix,
        )

    def _attention_input_on_rows(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor | None,
        pending_add: torch.Tensor | None,
        pending_add2: torch.Tensor | None,
    ):
        """``self_attention_attn_res`` of a wired receiver, through the opaque
        `attn_res_rows_forward`; returns what the site returns."""
        quant_dtype = self.self_attention_attn_res.out_quant_dtype
        mixed, scale, prefix_sum = kimi_k3_attn_res_rows_forward_op(
            hidden_states,
            block_residual,
            pending_add,
            pending_add2,
            self.layer_name,
            quant_dtype,
        )
        return (mixed if quant_dtype is None else (mixed, scale)), prefix_sum

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor | None = None,
        pending_add: torch.Tensor | None = None,
        pending_add2: torch.Tensor | None = None,
    ):
        # Both sites go through AttnRes in either mode: with residuals enabled
        # it mixes the block candidates, and without it degenerates to the
        # ordinary pre-norm residual step. input_layernorm and
        # post_attention_layernorm are its out_norms, so hidden_states comes
        # back already normed at both.
        if getattr(self, "receives_rows", False):
            # A wired receiver (ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES); never closes.
            hidden_states, prefix_sum = self._attention_input_on_rows(
                hidden_states, block_residual, pending_add, pending_add2
            )
        elif getattr(self, "_akr_input", None) is not None:
            # ATOM_K3_AKR_ATTNRES_INPUT: the previous layer's MoE may have
            # handed back its TP partial; the op all-reduces it in the site
            y, y_scale, prefix_out = kimi_k3_akr_input_site_op(
                hidden_states,
                block_residual,
                pending_add,
                pending_add2,
                self.layer_name,
            )
            site = self.self_attention_attn_res
            hidden_states = y if site.out_quant_dtype is None else (y, y_scale)
            prefix_sum = None if self._akr_input_closes else prefix_out
        else:
            hidden_states, prefix_sum = self.self_attention_attn_res(
                hidden_states,
                block_residual,
                pending_add,
                pending_add2,
                close_block=True,
            )

        if self.is_linear_attn:
            hidden_states = self.self_attn(hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states)

        # Replicated steps leave routed/shared adds to the next attn_res.
        # A row-sharded step returns the whole residual with real zero addends.
        prefix_sum, hidden_states, shared = self._post_attention(
            hidden_states, prefix_sum, block_residual
        )
        return prefix_sum, hidden_states, shared, block_residual

    @staticmethod
    def aux_hidden_state(output: tuple) -> torch.Tensor | None:
        """Reconstruct this layer's post-layer hidden state from ``forward``'s
        return, for a drafter tapping it as an aux hidden state.

        This is the HF reference's ``output.hidden_states[layer_idx + 1]`` --
        the plain residual stream after this layer, which the reference forms as
        ``prefix_sum = prefix_sum + hidden_states`` before returning. It is
        what a draft trained on that stream reads (the MLA DSpark draft); a
        draft trained on the attn-residual mixture over the bank (the DSpark GQA
        draft) reads ``aggregate_hidden_state`` instead. forward()
        deliberately does not: it hands the FFN output back unapplied so the
        NEXT layer's attn_res kernel can fold it into its on-load, and an MoE
        layer defers its routed and shared outputs separately so that same fold
        absorbs their sum too. So add the pendings back here. Each is None on
        the layers that already folded it in.

        This lives on the layer rather than in the drafter because it is a
        property of THIS layer's return protocol -- it has to change in lockstep
        with forward().
        """
        prefix_sum, *pendings, _block_residual = output
        if prefix_sum is None:
            return None
        for pending in pendings:
            if pending is not None:
                prefix_sum = prefix_sum + pending
        return prefix_sum

    def check_aggregate_source(self, next_layer: "KimiDecoderLayer") -> None:
        """Refuse a ``next_layer`` that cannot score ``aggregate_hidden_state``,
        and fold its score weight now, outside the traced forward the
        aggregate runs in."""
        own, res = self.self_attention_attn_res, next_layer.self_attention_attn_res
        for layer, site in ((self, own), (next_layer, res)):
            if not site.enabled or not site.block_size:
                raise ValueError(
                    f"aggregate of target layer {self.layer_idx}: target layer "
                    f"{layer.layer_idx} has no enabled attn-residual"
                )
        if res.score_weight is None:
            res.process_weights_after_loading()
        if res.score_weight is None:
            raise RuntimeError(
                f"aggregate of target layer {self.layer_idx}: target layer "
                f"{next_layer.layer_idx}'s attn-residual has no score weight"
            )

    def aggregate_hidden_state(
        self, output: tuple, next_layer: "KimiDecoderLayer"
    ) -> torch.Tensor | None:
        """The attn-residual mixture ``next_layer`` forms over ``forward``'s
        return, un-normed.

        This is ``next_layer.self_attention_attn_res`` without its out_norm:
        the same bank, the same prefix and pendings folded on-load, the same
        score weight. ``check_aggregate_source`` must have accepted
        ``next_layer`` first.

        The bank holds one snapshot per block closed at or below this
        layer. Only those are read: a caller may hand a fixed-size bank whose
        later slots are not yet written this step.
        """
        prefix_sum, pending_add, pending_add2, block_residual = output
        if prefix_sum is None:
            return None
        res = next_layer.self_attention_attn_res
        if block_residual is None:
            raise RuntimeError("aggregate expected a bank")
        from atom.model_ops.kimi_k3 import apply_attn_res

        mixed, _ = apply_attn_res(
            prefix_sum,
            res.window(block_residual),
            res.score_weight,
            res.eps,
            pending_add,
            None,
            res.out_eps,
            pending_add2,
        )
        return mixed


def wire_row_handoffs(layers) -> int:
    """ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES: let each row-tail layer hand its
    residual to the next on each rank's own rows, where the next one's
    attention-input mix can run on them (`AttnRes.mixes_rows`: it mixes and
    does not close a block). ``layers`` are the stage's resident layers in
    order; the last one never hands off. Returns how many were wired."""
    wired = 0
    for sender, receiver in itertools.pairwise(layers):
        if (
            getattr(sender, "post_attention_op", False)
            and getattr(receiver, "post_attention_op", False)
            and receiver.self_attention_attn_res.mixes_rows
        ):
            sender._rows_handoff_to = weakref.ref(receiver)
            receiver._rows_handoff_from = weakref.ref(sender)
            receiver.receives_rows = True
            wired += 1
    return wired


# Per phase: a prefill recording splits the MLA and KDA layers around their
# regions, a decode one (TR_HYBRID) runs each as one region, and a decode
# bucket is recorded first at the shapes a prefill bucket of its rows has.
@token_graph(per_phase=True)
@support_torch_compile
class KimiLinearModel(nn.Module):
    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        _normalize_kimi_config(config)
        self.config = config
        self.vocab_size = config.vocab_size

        if pp_holds_embedding(atom_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Shared second stream for dual-stream MoE (shared-expert GEMMs overlap the
        # routed path) and a DSA layer's top-k exchange (overlaps its q path).
        # Created once and threaded into every decoder layer; only created when
        # the model has shared experts or DSA layers.
        self.alt_stream = None
        if getattr(config, "num_shared_experts", 0) or getattr(
            config, "dsa_layer_indices", ()
        ):
            self.alt_stream = torch.cuda.Stream()
        _alt_stream = self.alt_stream

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix, layer_num=None: KimiDecoderLayer(
                atom_config,
                prefix=prefix,
                layer_num=layer_num or 0,
                alt_stream=_alt_stream,
            ),
            prefix=f"{prefix}.layers",
            layer_num_offset=0,
        )
        if envs.ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES:
            resident = list(self.layers[self.start_layer : self.end_layer])
            wired = wire_row_handoffs(resident)
            logger.info(
                "Kimi-K3 row tail: %d of %d layer hand-offs keep the residual on "
                "local rows (ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES)",
                wired,
                max(len(resident) - 1, 0),
            )
        self._wire_akr_input_sites()
        use_attn_residuals = getattr(config, "attn_res_block_size", None) is not None
        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, prefix=f"{prefix}.norm"
            )
            if use_attn_residuals:
                self.output_attn_res_norm = RMSNorm(
                    config.hidden_size,
                    eps=config.rms_norm_eps,
                    prefix=f"{prefix}.output_attn_res_norm",
                )
                self.output_attn_res_proj = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.output_attn_res_proj",
                )
            # self.norm folds into the kernel's store, so the mix it returns is
            # the model's final hidden state. Disabled, this is just self.norm
            # applied to the pending adds -- the old non-residual tail.
            self.output_attn_res = AttnRes(
                getattr(self, "output_attn_res_proj", None),
                getattr(self, "output_attn_res_norm", None),
                out_norm=self.norm,
                enabled=use_attn_residuals,
            )
        else:
            self.norm = PPMissingLayer()

    def _wire_akr_input_sites(self) -> None:
        """ATOM_K3_AKR_ATTNRES_INPUT: pair each akr-chain MoE layer with the
        next layer, whose input site may take its TP partial. Static (the
        graph runs the op on those layers); each step decides the deferral."""
        if not (akr_attnres.input_enabled() and akr_moe.enabled()):
            return
        cc = get_current_atom_config().compilation_config
        for i in range(self.start_layer + 1, self.end_layer):
            prev, cur = self.layers[i - 1], self.layers[i]
            site = cur.self_attention_attn_res
            if not (prev.post_attention_op and site.enabled and site.block_size):
                continue
            cur._akr_input = akr_attnres.InputSite(cur, prev)
            cur._akr_input_closes = site.layer_idx % site.block_size == 0
            # A plain attribute: through nn.Module.__setattr__ the next layer
            # would become a submodule of this one, renaming its parameters
            # (the checkpoint's names would then miss them).
            object.__setattr__(prev, "_akr_next", cur)
            cc.static_forward_context.setdefault(cur.layer_name, cur)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        hidden_states = torch.zeros(
            (batch_size, self.config.hidden_size), dtype=dtype, device=device
        )
        block_size = getattr(self.config, "attn_res_block_size", None)
        blocks = 0 if block_size is None else -(-self.start_layer // block_size)
        block_residual = hidden_states.new_zeros(
            batch_size, blocks, self.config.hidden_size
        )
        return IntermediateTensors(
            {"hidden_states": hidden_states, "block_residual": block_residual}
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def block_bank(
        self, hidden_states: torch.Tensor, received_blocks: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Allocate writable capacity, restoring a preceding PP stage's prefix."""
        block_size = getattr(self.config, "attn_res_block_size", None)
        if block_size is None:
            return None
        if self.start_layer > 0 and received_blocks is None:
            raise ValueError("received block prefix is missing for this PP stage")
        tokens, hidden = hidden_states.shape
        blocks = -(-self.config.num_hidden_layers // block_size)
        bank = hidden_states.new_empty(tokens, blocks, hidden)
        if received_blocks is not None:
            written = -(-self.start_layer // block_size)
            if received_blocks.shape != (tokens, written, hidden):
                raise ValueError("received block prefix does not match this PP stage")
            bank[:, :written].copy_(received_blocks)
        return bank

    def block_bank_prefix(self, bank: torch.Tensor | None) -> torch.Tensor | None:
        """Only initialized slots cross PP; keep the wire tensor contiguous."""
        if bank is None:
            return None
        block_size = self.config.attn_res_block_size
        return bank[:, : -(-self.end_layer // block_size)].contiguous()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_tokens(input_ids)
            )
            block_residual = self.block_bank(hidden_states)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            block_residual = self.block_bank(
                hidden_states, intermediate_tensors["block_residual"]
            )

        # Each layer hands its FFN output back unapplied (pending_add), and an MoE
        # layer hands its shared-expert output back separately (pending_add2); the
        # next layer's attn_res kernel folds both into its prefix on-load.
        pending_add = pending_add2 = None
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states, pending_add, pending_add2, block_residual = layer(
                positions,
                hidden_states,
                block_residual,
                pending_add=pending_add,
                pending_add2=pending_add2,
            )

        if not get_pp_group().is_last_rank:
            if pending_add is not None:
                hidden_states = hidden_states + pending_add
            if pending_add2 is not None:
                hidden_states = hidden_states + pending_add2
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "block_residual": self.block_bank_prefix(block_residual),
                }
            )
        hidden_states, _ = self.output_attn_res(
            hidden_states, block_residual, pending_add, pending_add2
        )
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_experts + (self.config.num_shared_experts or 0),
        )


class KimiLinearForCausalLM(nn.Module):
    packed_modules_mapping = _kda_packed_modules_mapping([])
    weights_mapping: ClassVar[dict[str, str]] = {
        "weight_packed": "weight",
    }

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        _normalize_kimi_config(config)
        self.config = config
        self.quant_config = atom_config.quant_config
        self.packed_modules_mapping = _kimi_packed_modules_mapping(config)
        self.model = KimiLinearModel(atom_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.lm_head(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()


class KimiK3ForCausalLM(nn.Module):
    skip_weight_prefixes: ClassVar[list[str]] = ["vision_tower.", "mm_projector."]
    quant_exclude_name_mapping: ClassVar[dict[str, str]] = {
        "language_model.model.": "language_model.model.",
        "language_model.lm_head": "language_model.lm_head",
    }
    packed_modules_mapping = KimiLinearForCausalLM.packed_modules_mapping
    weights_mapping = KimiLinearForCausalLM.weights_mapping

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        root_config = atom_config.hf_config
        rebuilt_quant_config = False
        if (
            hasattr(root_config, "text_config")
            and root_config.text_config is not root_config
        ):
            _normalize_kimi_config(root_config.text_config)
            if (
                getattr(root_config, "quantization_config", None) is None
                and getattr(root_config.text_config, "quantization_config", None)
                is not None
            ):
                atom_config.quant_config = QuantizationConfig(
                    root_config.text_config,
                    atom_config.online_quant_config,
                )
                rebuilt_quant_config = True
        else:
            _normalize_kimi_config(root_config)
        self.config = _text_config(root_config)
        self.quant_config = atom_config.quant_config
        self.packed_modules_mapping = _kimi_packed_modules_mapping(self.config)
        if rebuilt_quant_config:
            self.quant_config.remap_layer_name(
                self.config,
                packed_modules_mapping=self.packed_modules_mapping,
                quant_exclude_name_mapping=self.quant_exclude_name_mapping,
            )
        self.language_model = KimiLinearForCausalLM(
            atom_config=atom_config,
            prefix=maybe_prefix(prefix, "language_model"),
        )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # The loader matches expert entries as substrings of full checkpoint
        # names, so keep these generic enough to match each layer's
        # `block_sparse_moe.experts.{id}.w*.weight` entries.
        return self.language_model.get_expert_mapping()


def _vision_config(atom_config: Config):
    vision_config = getattr(
        getattr(atom_config, "multimodal_config", None), "vision_config", None
    )
    if vision_config is None:
        raise ValueError(
            "Kimi-K3 needs the full HF config (with `vision_config`) to "
            "build its vision tower. Start the server with "
            "--trust-remote-code."
        )
    return vision_config


class KimiK3ForConditionalGeneration(KimiK3ForCausalLM):
    """Kimi-K3 with the MoonViT3d vision tower attached.

    Adds `vision_tower` / `mm_projector` next to the language stack, matching
    the checkpoint layout so no weight renaming is needed. Image embeddings are
    produced once per prefill by `ModelRunner.run_model` and scattered over the
    `<|media_pad|>` positions that the input processor expanded.
    """

    # Vision weights belong to this model, so nothing is skipped by default.
    # `__init__` re-adds the skips on pipeline ranks that hold no tower.
    skip_weight_prefixes: ClassVar[list[str]] = []
    vision_weight_prefixes: ClassVar[tuple[str, ...]] = (
        "vision_tower.",
        "mm_projector.",
    )

    @classmethod
    def encoder_only_modules(cls, atom_config: Config) -> dict[str, nn.Module]:
        """The vision modules alone, by attribute name, for ``--encoder-only``
        (``atom.model_engine.encoder_only``)."""
        from atom.models.kimi_k3_vl import build_vision_modules

        names = ("vision_tower", "mm_projector")
        return dict(zip(names, build_vision_modules(_vision_config(atom_config))))

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__(atom_config, prefix=prefix)

        vision_config = _vision_config(atom_config)

        # The tower only runs where the token embeddings are produced.
        self.has_vision_tower = get_pp_group().is_first_rank
        if not self.has_vision_tower:
            self.vision_tower = PPMissingLayer()
            self.mm_projector = PPMissingLayer()
            self.skip_weight_prefixes = list(self.vision_weight_prefixes)
            self.media_placeholder_token_id = None
            return

        from atom.models.kimi_k3_vl import build_vision_modules

        self.vision_tower, self.mm_projector = build_vision_modules(vision_config)
        self.media_placeholder_token_id = getattr(
            atom_config.multimodal_config, "media_placeholder_token_id", 163605
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def get_vision_embeddings(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        if not self.has_vision_tower:
            raise RuntimeError(
                "Kimi-K3 image embeddings were requested on a pipeline rank "
                "that holds no vision tower; they belong on the first rank."
            )
        return self.mm_projector(self.vision_tower(pixel_values, grid_thw))

    def merge_multimodal_embeddings(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        vision_embeds: torch.Tensor,
    ) -> torch.Tensor:
        mask = input_ids == self.media_placeholder_token_id
        num_placeholders = int(mask.sum())
        if num_placeholders != vision_embeds.shape[0]:
            raise ValueError(
                f"Kimi-K3 got {vision_embeds.shape[0]} image embeddings for "
                f"{num_placeholders} placeholder tokens. The prompt's "
                "`<|media_pad|>` runs must be expanded to (h//2)*(w//2) tokens "
                "per image, and an image prefill without embedding spans must "
                "not be chunked."
            )
        inputs_embeds[mask] = vision_embeds.to(inputs_embeds.dtype)
        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        # Stay on the inputs_embeds path once vision embeddings exist; the
        # language model would otherwise re-embed input_ids and drop them.
        if inputs_embeds is None and get_pp_group().is_first_rank:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

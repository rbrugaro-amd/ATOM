# SPDX-License-Identifier: MIT
"""`--moe-backend mega` across nodes: ATOM's side of aiter's MegaMoEInternode.

Host-side only: the operator class and the EP all_gather are passed in, so
these tests run without AITER and claim nothing about the kernel, the cco
transport or graph replay. The weight-layout test runs where AITER imports.
"""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.fused_moe import flydsl_mega_internode as mi


@pytest.fixture(autouse=True)
def _fresh_cache():
    mi._OPS.clear()
    mi._SETTINGS_AGREED.clear()
    yield
    mi._OPS.clear()
    mi._SETTINGS_AGREED.clear()


class FakeOperator:
    """Records what ATOM hands the operator; forward returns the shared
    output buffer the real operator returns (overwritten by the next call)."""

    built = 0

    def __init__(self, **kwargs):
        FakeOperator.built += 1
        self.kwargs = kwargs
        self.world_size = kwargs["world_size"]
        self.model_dim = kwargs["model_dim"]
        self.inter_dim = kwargs["inter_dim"]
        self.experts = kwargs["experts"]
        self.topk = kwargs["topk"]
        self.quant = kwargs["quant"]
        self.mtpr = kwargs["max_tok_per_rank"]
        self.comm_quant = kwargs["comm_quant"]
        self.act = kwargs["act"]
        self.situ_beta = kwargs["situ_beta"]
        self.situ_linear_beta = kwargs["situ_linear_beta"]
        self._s1_tile = {"split_local": True, "tile_group": 2}
        self._s2_tuned = {"gemm2_bm": 64}
        self.buffer_layout = "legacy"
        self.bound = []
        self.closed = False
        self._output = torch.zeros(self.mtpr, self.model_dim)

    def bind_weights(self, w1, w1_scale, w2, w2_scale):
        self.bound.append((w1, w1_scale, w2, w2_scale))

    def forward(self, x, wts, ids, *, mask_invalid_slots=None):
        assert mask_invalid_slots is True
        assert wts.dtype == torch.float32 and ids.dtype == torch.int32
        rows = x.shape[0]
        self._output[:rows] = x * float(len(self.bound))
        return self._output[:rows]

    def close(self):
        self.closed = True


def _build(gather=None, **overrides):
    w = torch.zeros(4, dtype=torch.uint8)
    args = {
        "rank": 0,
        "world_size": 16,
        "model_dim": 3584,
        "inter_dim": 3072,
        "experts": 896,
        "topk": 16,
        "mtpr": 256,
        "act": "situv2",
        "situ_beta": 4.0,
        "situ_linear_beta": 25.0,
        "w1": w,
        "w1_scale": w,
        "w2": w,
        "w2_scale": w,
        "comm_quant": "fp8",
        "operator_cls": FakeOperator,
        "gather": gather or (lambda value: [value] * 16),
    }
    args.update(overrides)
    return mi.get_or_build_internode_op(**args)


@pytest.mark.parametrize(
    "ep, local, spans",
    [(16, 8, True), (32, 8, True), (8, 8, False), (8, 4, True), (1, 1, False)],
)
def test_spans_nodes(ep, local, spans):
    assert mi.spans_nodes(ep, local) is spans


@pytest.mark.parametrize(
    "tokens, capacity", [(1, 1), (200, 256), (256, 256), (257, 512), (0, 1)]
)
def test_capacity_is_the_power_of_two_covering_the_batch(tokens, capacity):
    assert mi.internode_capacity(tokens) == capacity


def _layout(**overrides):
    args = {
        "ep_size": 16,
        "local_ep_size": 8,
        "num_experts": 896,
        "topk": 16,
        "num_fused_shared_experts": 0,
        "gate_up_interleave": False,
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "has_bias": False,
        "activation_name": "situv2",
    }
    args.update(overrides)
    mi.check_internode_layout(**args)


def test_kimi_k3_ep16_layout_is_accepted():
    _layout()


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"local_ep_size": 4, "ep_size": 8}, "8 EP ranks per node"),
        ({"ep_size": 48}, "spans"),
        ({"num_experts": 900}, "do not split"),
        ({"num_fused_shared_experts": 1}, "shared expert"),
        ({"gate_up_interleave": True}, "ATOM_MOE_GU_ITLV"),
        ({"hidden_pad": 256}, "unpadded"),
        ({"has_bias": True}, "bias"),
        ({"activation_name": "gelu"}, "SiLU or SiTUv2"),
        ({"topk": 17}, "top-1..16"),
    ],
)
def test_layouts_the_operator_cannot_run_are_refused(overrides, match):
    with pytest.raises(ValueError, match=match):
        _layout(**overrides)


def test_activation_names_follow_aiter_enum_names():
    assert mi.activation_name(SimpleNamespace(name="Situv2")) == "situv2"
    assert mi.activation_name(SimpleNamespace(name="Silu")) == "silu"
    assert mi.activation_name("ActivationType.Silu") == "silu"


def test_situv2_needs_the_model_betas():
    assert mi.situ_betas("situv2", 4.0, torch.tensor([25.0])) == (4.0, 25.0)
    assert mi.situ_betas("silu", None, None) == (1.0, 1.0)
    with pytest.raises(ValueError, match="activation_situ_beta"):
        mi.situ_betas("situv2", None, 25.0)


def test_one_operator_per_geometry_built_once():
    FakeOperator.built = 0
    first = _build()
    second = _build(w1=torch.ones(4, dtype=torch.uint8))
    assert first is second and FakeOperator.built == 1
    assert first.kwargs["max_tok_per_rank"] == 256
    assert first.kwargs["gpus_per_node"] == 8
    assert (first.situ_beta, first.situ_linear_beta) == (4.0, 25.0)
    assert _build(mtpr=512) is not first


def test_comm_quant_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("ATOM_MEGA_INTERNODE_COMM_QUANT", "none")
    assert _build(comm_quant=None).comm_quant == "none"
    monkeypatch.setenv("ATOM_MEGA_INTERNODE_COMM_QUANT", "fp4")
    with pytest.raises(ValueError, match="ATOM_MEGA_INTERNODE_COMM_QUANT"):
        _build(comm_quant=None, mtpr=512)


def test_ranks_on_different_tune_rows_are_refused():
    def gather(value):
        other = list(value)
        # Rank 9 read another tune table: its Stage-1 row differs.
        other[11] = tuple(sorted({"split_local": False, "tile_group": 2}.items()))
        return [value] * 9 + [tuple(other)] + [value] * 6

    with pytest.raises(RuntimeError, match=r"ranks \[9\]"):
        _build(gather=gather)
    assert not mi._OPS, "a refused operator must not be cached"


def test_agreement_is_checked_once_per_operator():
    calls = []

    def gather(value):
        calls.append(value)
        return [value] * 16

    _build(gather=gather)
    _build(gather=gather)
    assert len(calls) == 1


def test_fused_experts_bind_the_layers_own_weights_and_copy_the_output():
    op = _build()
    layers = [
        SimpleNamespace(
            w13_weight=torch.full((2,), i, dtype=torch.uint8),
            w13_weight_scale=torch.full((2,), 10 + i, dtype=torch.uint8),
            w2_weight=torch.full((2,), 20 + i, dtype=torch.uint8),
            w2_weight_scale=torch.full((2,), 30 + i, dtype=torch.uint8),
        )
        for i in range(2)
    ]
    x = torch.ones(3, 3584)
    weights = torch.rand(3, 16, dtype=torch.float64)
    ids = torch.randint(0, 896, (3, 16), dtype=torch.int64)
    outs = []
    for layer in layers:
        experts = mi.MegaInternodeFusedExperts(layer, op)
        outs.append(experts(hidden_states=x, topk_weights=weights, topk_ids=ids))
    # Each call bound that layer's parameters, in w1, w1_scale, w2, w2_scale order.
    assert [b[0][0].item() for b in op.bound] == [0, 1]
    assert [b[3][0].item() for b in op.bound] == [30, 31]
    # The first layer's result survives the second forward into the shared buffer.
    assert outs[0][0, 0].item() == 1.0 and outs[1][0, 0].item() == 2.0


def test_fused_experts_refuse_what_the_operator_cannot_do():
    op = _build()
    experts = mi.MegaInternodeFusedExperts(SimpleNamespace(), op)
    x = torch.ones(1, 3584)
    with pytest.raises(ValueError, match="top-8"):
        experts(
            hidden_states=x,
            topk_weights=torch.ones(1, 8),
            topk_ids=torch.zeros(1, 8, dtype=torch.int32),
        )
    with pytest.raises(NotImplementedError):
        experts(
            hidden_states=x,
            topk_weights=torch.ones(1, 16),
            topk_ids=torch.zeros(1, 16, dtype=torch.int32),
            apply_router_weight_on_input=True,
        )


def test_close_closes_every_operator_and_forgets_them():
    a = _build()
    b = _build(mtpr=512)
    mi.close_internode_ops()
    assert a.closed and b.closed and not mi._OPS


def test_weights_match_the_standard_gemm1_layout_and_a16w4_gemm2():
    shuffle = pytest.importorskip("aiter.ops.shuffle")
    experts, inter, hidden = 2, 256, 512
    gen = torch.Generator().manual_seed(0)
    raw = {
        "w13_weight": torch.randint(
            0, 255, (experts, 2 * inter, hidden // 2), dtype=torch.uint8, generator=gen
        ),
        "w13_weight_scale": torch.randint(
            100,
            130,
            (experts, 2 * inter, hidden // 32),
            dtype=torch.uint8,
            generator=gen,
        ),
        "w2_weight": torch.randint(
            0, 255, (experts, hidden, inter // 2), dtype=torch.uint8, generator=gen
        ),
        "w2_weight_scale": torch.randint(
            100, 130, (experts, hidden, inter // 32), dtype=torch.uint8, generator=gen
        ),
    }
    layer = SimpleNamespace(
        local_num_experts=experts,
        **{
            k: torch.nn.Parameter(v.clone(), requires_grad=False)
            for k, v in raw.items()
        },
    )
    mi.build_internode_weights(layer)
    # GEMM1: what the standard MXFP4 method writes with gate/up interleave off.
    assert torch.equal(
        layer.w13_weight.data,
        shuffle.moe_shuffle_weight(
            raw["w13_weight"], experts, is_guinterleave=False, gate_up=True
        ),
    )
    assert torch.equal(
        layer.w13_weight_scale.data,
        shuffle.moe_shuffle_scale(
            raw["w13_weight_scale"].reshape(-1, hidden // 32),
            experts,
            is_guinterleave=False,
            gate_up=True,
        ),
    )
    # GEMM2: the A16W4 preshuffle aiter's internode test feeds the operator.
    assert torch.equal(
        layer.w2_weight.data, shuffle.shuffle_weight_a16w4(raw["w2_weight"], 16, False)
    )
    assert torch.equal(
        layer.w2_weight_scale.data,
        shuffle.shuffle_scale_a16w4(
            raw["w2_weight_scale"].reshape(-1, inter // 32), experts, False
        ),
    )


def test_mega_selects_the_internode_method_when_ep_spans_nodes(monkeypatch):
    moe_mod = pytest.importorskip("atom.model_ops.moe")  # needs aiter
    config = SimpleNamespace(moe_backend="mega")
    monkeypatch.setattr(moe_mod, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(moe_mod, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(moe_mod, "get_gfx", lambda: "gfx950")

    def moe(ep, local, use_ep=True):
        pc = SimpleNamespace(ep_size=ep, local_ep_size=local, use_ep=use_ep)
        return SimpleNamespace(moe_parallel_config=pc)

    internode = moe_mod.MegaInternodeMxfp4MoEMethod
    assert moe_mod._mxfp4_moe_method_cls(moe(16, 8)) is internode
    assert moe_mod._mxfp4_moe_method_cls(moe(8, 8)) is moe_mod.MegaMxfp4MoEMethod
    assert moe_mod._mxfp4_moe_method_cls(moe(16, 8, use_ep=False)) is (
        moe_mod.MegaMxfp4MoEMethod
    )
    assert moe_mod._mxfp4_moe_method_cls(None) is moe_mod.MegaMxfp4MoEMethod
    monkeypatch.setattr(moe_mod, "get_gfx", lambda: "gfx1250")
    assert moe_mod._mxfp4_moe_method_cls(moe(16, 8)) is moe_mod.MegaMxfp4MoEMethod
    config.moe_backend = "standard"
    assert moe_mod._mxfp4_moe_method_cls(moe(16, 8)) is moe_mod.Mxfp4MoEMethod
    # Still a Mega method for the backend checks; never next to a shared stream.
    assert issubclass(internode, moe_mod.MegaMxfp4MoEMethod)
    assert (
        internode.shared_stream_allowed(None, None, model_dim=1, inter_dim=1) is False
    )


def test_route_recorder_snapshots_armed_steps(tmp_path, monkeypatch):
    monkeypatch.setenv("ATOM_MEGA_INTERNODE_ROUTE_DUMP", str(tmp_path))
    monkeypatch.setenv("ATOM_MEGA_INTERNODE_ROUTE_DUMP_STEPS", "2")
    monkeypatch.setattr(mi, "_RECORDERS", {})
    rec = mi.route_recorder(3)
    assert rec is mi.route_recorder(3)
    rec._check_every = 2

    def step(value, rows=4):
        for layer in (1, 2):
            ids = torch.full((rows, 16), value + layer, dtype=torch.int64)
            rec.stage(layer, ids, torch.rand(rows, 16))
        mi.end_routing_step()

    step(0)
    step(10)  # steps 0, 1: not armed
    (tmp_path / "START").touch()
    step(20)  # step 2: armed (2 % 2 == 0)
    step(30, rows=3)
    step(40)  # beyond the limit: already written
    rows = torch.load(tmp_path / "route_rank3.pt")
    assert [(r[0], r[1]) for r in rows] == [(2, 1), (2, 2), (3, 1), (3, 2)]
    assert rows[0][2][0, 0].item() == 21 and rows[2][2].shape == (3, 16)
    assert rows[0][2].dtype == torch.int32 and rows[0][3].dtype == torch.float16


def test_no_recorder_without_the_env(monkeypatch):
    monkeypatch.delenv("ATOM_MEGA_INTERNODE_ROUTE_DUMP", raising=False)
    monkeypatch.setattr(mi, "_RECORDERS", {})
    assert mi.route_recorder(0) is None


def test_route_layer_index_falls_back_to_the_prefix():
    assert mi._layer_index(SimpleNamespace(layer_id=7, prefix="x")) == 7
    layer = SimpleNamespace(
        layer_id=None, prefix="model.layers.45.block_sparse_moe.experts"
    )
    assert mi._layer_index(layer) == 45
    assert mi._layer_index(SimpleNamespace(prefix="experts")) is None

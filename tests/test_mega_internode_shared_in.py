# SPDX-License-Identifier: MIT
"""ATOM_MEGA_INTERNODE_SHARED_IN: the shared expert handed to MegaMoEInternode.

Host-side, with a fake operator: what ATOM builds the operator with, what one
`shared_in_call` hands its forward and gets back, and how the Kimi-K3 block
routes its branches through it. Nothing here runs the kernel (aiter's
op_tests/multigpu_tests/test_megamoe_internode.py --shared-in does, on 2 nodes).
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


class FakeSharedOperator:
    """Returns (routed, shared) views of operator-owned buffers, as aiter's
    operator does with ``shared_in``; ``_shared`` is set when built with the
    shared expert's dims."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        for name in ("world_size", "model_dim", "inter_dim", "experts", "topk",
                     "quant", "comm_quant", "act", "situ_beta", "situ_linear_beta"):
            setattr(self, name, kwargs[name])
        self.mtpr = kwargs["max_tok_per_rank"]
        dims = kwargs.get("shared_expert_dims")
        self._shared = None if dims is None else ("layout", tuple(dims))
        self._output = torch.zeros(self.mtpr, self.model_dim)
        self._shared_output = (
            torch.zeros(self.mtpr, dims[0]) if dims is not None else None
        )
        self.calls = []

    def bind_weights(self, *weights):
        pass

    def forward(self, x, wts, ids, *, mask_invalid_slots=None, shared_in=None):
        self.calls.append(shared_in)
        rows = x.shape[0]
        self._output[:rows] = x
        if shared_in is None:
            return self._output[:rows]
        sh_rows = shared_in.x_fp8.shape[0]
        self._shared_output[:sh_rows] = shared_in.x_fp8.float() * 2
        return self._output[:rows], self._shared_output[:sh_rows]

    def close(self):
        pass


def _build(shared_expert_dims=None, **overrides):
    w = torch.zeros(4, dtype=torch.uint8)
    args = dict(
        rank=0, world_size=16, model_dim=3584, inter_dim=3072, experts=896,
        topk=16, mtpr=64, act="situv2", situ_beta=4.0, situ_linear_beta=25.0,
        w1=w, w1_scale=w, w2=w, w2_scale=w, comm_quant="fp8",
        shared_expert_dims=shared_expert_dims,
        operator_cls=FakeSharedOperator,
        gather=lambda value: [value] * 16,
    )
    args.update(overrides)
    return mi.get_or_build_internode_op(**args)


def _layer():
    t = torch.zeros(2, dtype=torch.uint8)
    return SimpleNamespace(w13_weight=t, w13_weight_scale=t, w2_weight=t, w2_weight_scale=t)


def _route(rows):
    return dict(
        hidden_states=torch.ones(rows, 3584),
        topk_weights=torch.rand(rows, 16),
        topk_ids=torch.randint(0, 896, (rows, 16)),
    )


def test_without_dims_the_operator_gets_no_shared_arguments():
    op = _build()
    assert "shared_expert_dims" not in op.kwargs
    assert not mi.MegaInternodeFusedExperts(_layer(), op).supports_shared_in


def test_shared_dims_and_tuning_reach_the_operator(monkeypatch):
    monkeypatch.setenv("ATOM_MEGA_INTERNODE_SHARED_BLOCK_M", "64")
    monkeypatch.setenv("ATOM_MEGA_INTERNODE_SHARED_CTAS", "96")
    op = _build(shared_expert_dims=(7168, 6144))
    assert op.kwargs["shared_expert_dims"] == (7168, 6144)
    assert op.kwargs["shared_block_m"] == 64 and op.kwargs["shared_ctas"] == 96
    assert mi.MegaInternodeFusedExperts(_layer(), op).supports_shared_in


def test_shared_block_m_defaults_to_128(monkeypatch):
    monkeypatch.delenv("ATOM_MEGA_INTERNODE_SHARED_BLOCK_M", raising=False)
    op = _build(shared_expert_dims=(7168, 6144))
    assert op.kwargs["shared_block_m"] == 128 and op.kwargs["shared_ctas"] == 0


def test_with_and_without_a_shared_expert_are_separate_operators():
    assert _build() is not _build(shared_expert_dims=(7168, 6144))


def test_shared_in_call_hands_the_input_over_and_copies_both_outputs():
    op = _build(shared_expert_dims=(7168, 6144))
    experts = mi.MegaInternodeFusedExperts(_layer(), op)
    shared_in = SimpleNamespace(x_fp8=torch.full((3, 7168), 1.5))
    with experts.shared_in_call(shared_in) as result:
        routed = experts(**_route(3))
    assert op.calls == [shared_in]
    assert routed.shape == (3, 3584) and result.shared.shape == (3, 7168)
    assert result.shared[0, 0].item() == 3.0
    # Both are copies: the next forward overwrites the operator's buffers.
    op._shared_output.zero_()
    op._output.zero_()
    assert result.shared[0, 0].item() == 3.0 and routed[0, 0].item() == 1.0
    # Outside the call the plain forward runs.
    plain = experts(**_route(2))
    assert op.calls[-1] is None and plain.shape == (2, 3584)


def test_shared_in_call_refuses_misuse():
    plain = mi.MegaInternodeFusedExperts(_layer(), _build())
    with pytest.raises(RuntimeError, match="no shared expert"):
        with plain.shared_in_call(SimpleNamespace()):
            pass
    experts = mi.MegaInternodeFusedExperts(
        _layer(), _build(shared_expert_dims=(7168, 6144))
    )
    shared_in = SimpleNamespace(x_fp8=torch.ones(1, 7168))
    with pytest.raises(RuntimeError, match="nested"):
        with experts.shared_in_call(shared_in):
            with experts.shared_in_call(shared_in):
                pass
    # A call that never reached the operator would leave the shared rows unset.
    with pytest.raises(RuntimeError, match="did not reach"):
        with experts.shared_in_call(shared_in):
            pass
    # The failed calls left no pending input behind.
    experts(**_route(1))
    assert experts.op.calls[-1] is None


def test_kimi_block_routes_both_branches_through_one_call():
    """`_shared_in_forward`: the shared input is quantized as gate_up_proj
    would, the routed input is the latent down-projection, and the routed rows
    get the latent norm + up-proj; the two branches come back unsummed."""
    from atom.models.kimi_k3.model import KimiSparseMoeBlock

    seen = {}
    x = torch.randn(4, 16)

    def quant_func(t, quant_dtype=None, scale=None):
        seen["quant"] = (t, quant_dtype, scale)
        return t + 1, torch.ones(t.shape[0], 1)

    def forward_shared_in(routed_input, logits, x_q, x_scale):
        seen["experts"] = (routed_input, logits, x_q, x_scale)
        return routed_input * 10, x_q * 100

    block = SimpleNamespace(
        shared_experts=SimpleNamespace(
            gate_up_proj=SimpleNamespace(quant_func=quant_func, params_dtype="fp8")
        ),
        routed_expert_down_proj=lambda t: t[:, :8],
        gate=lambda t: t[:, :2],
        experts=SimpleNamespace(forward_shared_in=forward_shared_in),
        _apply_routed_norm_and_up_proj=lambda t: torch.cat([t, t], dim=1) + 0.5,
    )
    routed, shared = KimiSparseMoeBlock._shared_in_forward(block, x)
    q_in, q_dtype, q_scale = seen["quant"]
    assert q_in is x and q_dtype == "fp8" and q_scale is None
    routed_input, logits, x_q, x_scale = seen["experts"]
    assert torch.equal(routed_input, x[:, :8]) and torch.equal(logits, x[:, :2])
    assert torch.equal(x_q, x + 1) and x_scale.shape == (4, 1)
    assert torch.equal(routed, torch.cat([x[:, :8] * 10] * 2, dim=1) + 0.5)
    assert torch.equal(shared, (x + 1) * 100)


def test_kimi_block_runs_dense_when_the_backend_did_not_take_it():
    from atom.models.kimi_k3.model import KimiSparseMoeBlock

    block = SimpleNamespace(
        prefix="model.layers.3.block_sparse_moe",
        experts=SimpleNamespace(shared_in_ready=lambda: False),
        shared_experts=SimpleNamespace(gate_up_proj=None, down_proj=None),
    )
    assert KimiSparseMoeBlock._shared_in_ok(block) is False
    # Decided once.
    assert block._shared_in_checked is False

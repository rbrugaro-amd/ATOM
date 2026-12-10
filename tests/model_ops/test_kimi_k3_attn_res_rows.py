# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An attention-residual site run on some rows of a step (`AttnRes.mix_rows`,
`apply_attn_res_rows`) keeps the whole step's launch config and writes its
prefix where the caller asks. CPU: the dispatch and the argument checks."""

import inspect
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def modules():
    from torch._dynamo.backends.registry import lookup_backend

    lookup_backend("eager")
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            ops=load("atom.model_ops.kimi_k3.attention_residual"),
            package=load("atom.model_ops.kimi_k3"),
            AttnRes=load("atom.model_ops.attention_residual").AttnRes,
        )


def _site(modules, layer_idx, block_size=4, enabled=True, out_norm=None):
    norm = SimpleNamespace(weight=torch.ones(8), variance_epsilon=1e-6)
    proj = SimpleNamespace(weight=torch.ones(1, 8))
    site = modules.AttnRes(
        proj if enabled else None,
        norm if enabled else None,
        out_norm=out_norm,
        enabled=enabled,
        block_size=block_size,
        layer_idx=layer_idx,
    )
    if enabled:
        site.process_weights_after_loading()
    return site


@pytest.mark.parametrize(
    "layer_idx,block_size,enabled,mixes",
    [
        (5, 4, True, True),  # mid-block, one closed slot
        (4, 4, True, False),  # closes a block
        (0, 4, True, False),  # closes, and no candidates yet
        (3, 4, True, True),
        (5, None, True, False),  # unbounded site: bank width decides at run time
        (5, 4, False, False),  # residuals off
    ],
)
def test_mixes_rows_is_the_mixing_non_closing_site(
    modules, layer_idx, block_size, enabled, mixes
):
    site = _site(modules, layer_idx, block_size, enabled)
    assert site.mixes_rows is mixes
    if not mixes:
        with pytest.raises(ValueError, match="mixing, non-closing"):
            site.mix_rows(torch.ones(2, 8), torch.ones(2, 2, 8), config_tokens=16)


@pytest.mark.parametrize("quant", [False, True])
@pytest.mark.parametrize("add", [False, True])
def test_mix_rows_launches_with_the_step_config(monkeypatch, modules, quant, add):
    seen = []
    signature = inspect.signature(modules.ops._apply_attn_res_impl)

    def implementation(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        seen.append(bound.arguments)
        x = args[0]
        if quant:
            return x.to(torch.float8_e4m3fn), x.new_ones(x.shape[0], 1), x + 1
        return x * 2, x + 1

    monkeypatch.setattr(modules.ops, "_apply_attn_res_impl", implementation)
    out_norm = SimpleNamespace(weight=torch.full((8,), 2.0), variance_epsilon=1e-5)
    site = _site(modules, 5, out_norm=out_norm)
    monkeypatch.setattr(
        type(site),
        "out_quant_dtype",
        property(lambda self: torch.float8_e4m3fn if quant else None),
    )
    x, bank = torch.ones(3, 8), torch.ones(3, 2, 8)
    buffer = torch.empty(3, 8)
    mixed, prefix = site.mix_rows(
        x,
        bank,
        x if add else None,
        x if add else None,
        config_tokens=24,
        prefix_buffer=buffer if add else None,
    )
    (args,) = seen
    assert args["config_tokens"] == 24 and args["num_blocks"] == 2
    assert args["prefix_sum"] is x and args["block_residual"] is bank
    assert args["out_norm_weight"] is out_norm.weight and args["out_eps"] == 1e-5
    assert args["score_weight"] is site.score_weight
    assert args["quant_dtype"] == (torch.float8_e4m3fn if quant else None)
    assert args["prefix_buffer"] is (buffer if add else None)
    assert args["close_block"] is False
    if quant:
        assert mixed[0].dtype == torch.float8_e4m3fn and mixed[1].shape == (3, 1)
    else:
        assert torch.equal(mixed, x * 2)
    assert torch.equal(prefix, x + 1)
    assert modules.package.apply_attn_res_rows is modules.ops.apply_attn_res_rows


def test_prefix_buffer_needs_an_add_and_the_prefix_layout(modules):
    x, bank, weight = torch.ones(2, 8), torch.ones(2, 3, 8), torch.ones(8)
    impl = modules.ops._apply_attn_res_impl
    with pytest.raises(ValueError, match="needs add_hidden"):
        impl(x, bank, weight, 1e-6, prefix_buffer=torch.empty(2, 8))
    with pytest.raises(ValueError, match="needs add_hidden"):
        impl(
            x,
            bank,
            weight,
            1e-6,
            add_hidden=x,
            num_blocks=1,
            close_block=True,
            prefix_buffer=torch.empty(2, 8),
        )
    for bad in (
        torch.empty(3, 8),
        torch.empty(2, 8, dtype=torch.bfloat16),
        torch.empty(8, 2).t(),
    ):
        with pytest.raises(ValueError, match="prefix-dtype buffer"):
            impl(x, bank, weight, 1e-6, add_hidden=x, prefix_buffer=bad)

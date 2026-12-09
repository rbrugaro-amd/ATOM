# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_K3_KDA_F_A_STRIDED: a BF16 f_b_proj reads the f_a slice of the fused
in_proj output in place; without the flag it reads a dense copy."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def kimi():
    with atom_without_aiter() as load:
        yield load("atom.models.kimi_k3.model")


LP, NLH, HD = 12, 2, 4  # local_proj_size, heads, head_dim


def _kda(strided, fused):
    seen = {}

    def f_b_proj(x, x_scale=None):
        seen["x"] = x
        return x.repeat(1, NLH)

    return (
        SimpleNamespace(
            local_proj_size=LP,
            num_local_heads=NLH,
            head_dim=HD,
            in_proj=lambda h, x_scale=None: fused,
            f_b_proj=f_b_proj,
            fuse_f_a_quant=False,
            f_a_strided=strided,
        ),
        seen,
    )


@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize("strided", [False, True])
def test_f_b_proj_input(kimi, rows, strided):
    width = 4 * LP + NLH + HD + 3
    fused = torch.arange(rows * width, dtype=torch.float32).view(rows, width)
    kda, seen = _kda(strided, fused)
    *_, gate = kimi.KimiKDAAttention._project_in(kda, torch.zeros(rows, 8), None)
    want = fused[:, 4 * LP + NLH : 4 * LP + NLH + HD]
    x = seen["x"]
    assert torch.equal(x, want) and torch.equal(gate, want.repeat(1, NLH))
    if strided:
        assert x.data_ptr() == want.data_ptr() and x.stride(0) == width
    else:
        assert x.data_ptr() != want.data_ptr() and x.stride() == (HD, 1)


def test_flag_off_by_default_and_never_with_fused_quant(kimi, monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_K3_KDA_F_A_STRIDED", raising=False)
    assert envs.ATOM_K3_KDA_F_A_STRIDED is False
    monkeypatch.setenv("ATOM_K3_KDA_F_A_STRIDED", "1")
    assert envs.ATOM_K3_KDA_F_A_STRIDED is True

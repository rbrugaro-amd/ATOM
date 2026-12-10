# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_KDA_HOST_CU_SEQLENS: the KDA prefill call carries `cu_seqlens_cpu` when
the step has a host copy, and nothing new otherwise."""

import sys
import types

import pytest
import torch

from atom.utils import envs

# The Kimi-K3 model module's import probes the GPU arch (aiter Triton helpers).
requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="kimi_k3.model needs a GPU to import"
)


def _fake_kernel(monkeypatch):
    calls = []

    def chunk_kimi_delta_attn(**kw):
        calls.append(kw)
        return "out", "state"

    mod = types.ModuleType("aiter.ops.triton.kimi_delta_attn")
    mod.chunk_kimi_delta_attn = chunk_kimi_delta_attn
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.kimi_delta_attn", mod)
    return calls


def _layer():
    from atom.models.kimi_k3 import model as kimi

    cls = next(
        c
        for c in vars(kimi).values()
        if isinstance(c, type) and "_run_kda" in vars(c) and "_prefill_kda" in vars(c)
    )
    layer = object.__new__(cls)
    layer.A_log = torch.zeros(1)
    layer.dt_bias = torch.zeros(1)
    layer._kda_gate_lower_bound = None
    return layer


@requires_gpu
def test_run_kda_passes_the_host_copy_only_when_given(monkeypatch):
    calls = _fake_kernel(monkeypatch)
    layer = _layer()
    x = torch.zeros(1, 4, 1, 2)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    layer._run_kda(x, x, x, x, x, None, cu, True)
    assert "cu_seqlens_cpu" not in calls[-1]
    cpu = torch.tensor([0, 4], dtype=torch.int32)
    layer._run_kda(x, x, x, x, x, None, cu, True, cu_cpu=cpu)
    assert calls[-1]["cu_seqlens_cpu"] is cpu
    assert calls[-1]["cu_seqlens"] is cu


@requires_gpu
def test_prefill_kda_hands_the_checkpoint_offsets_over(monkeypatch):
    calls = _fake_kernel(monkeypatch)
    layer = _layer()

    def run(q, k, v, g, b, initial, cu, final, cu_cpu=None):
        calls.append({"cu": cu, "cu_cpu": cu_cpu})
        return torch.zeros(1, q.shape[1], 1, 2), torch.zeros(3, 2)

    layer._run_kda = run
    x = torch.zeros(1, 4, 1, 2)
    ckpt = {
        "kda_tokens": torch.tensor([0, 1, 2, 3, 0, 1]),
        "kda_cu": torch.tensor([0, 4, 6], dtype=torch.int32),
        "kda_rows": torch.tensor([0, 0]),
    }
    layer._prefill_kda(x, x, x, x, x, torch.zeros(1, 2), ckpt)
    assert calls[-1]["cu_cpu"] is None
    ckpt["kda_cu_cpu"] = torch.tensor([0, 4, 6], dtype=torch.int32)
    layer._prefill_kda(x, x, x, x, x, torch.zeros(1, 2), ckpt)
    assert calls[-1]["cu_cpu"] is ckpt["kda_cu_cpu"]


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("ATOM_KDA_HOST_CU_SEQLENS", raising=False)
    assert envs.ATOM_KDA_HOST_CU_SEQLENS is False
    monkeypatch.setenv("ATOM_KDA_HOST_CU_SEQLENS", "1")
    assert envs.ATOM_KDA_HOST_CU_SEQLENS is True

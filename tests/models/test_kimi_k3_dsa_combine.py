# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_K3_DSA_FUSED_COMBINE`` (model_ops/kimi_k3/dsa_combine.py): off by default,
the one covered shape, and the fallbacks that keep the production tail. The
kernel's own 8-rank numerics are checked by scratch combine_check.py (torchrun)
against the amd_kernels reference, including the per-row empty-shard mask."""

import types

import pytest

from atom.model_ops.kimi_k3 import dsa_combine
from atom.utils import envs


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(dsa_combine, "_state", dsa_combine._State())


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_DSA_FUSED_COMBINE", raising=False)
    assert not dsa_combine.enabled()
    assert not envs.ATOM_K3_DSA_FUSED_COMBINE
    monkeypatch.setenv("ATOM_K3_DSA_FUSED_COMBINE", "1")
    assert dsa_combine.enabled()


@pytest.mark.parametrize(
    ("shape", "ok"),
    [
        ((96, 128, 512, 8), True),
        ((128, 128, 512, 8), False),  # DeepSeek / GLM heads
        ((96, 128, 512, 4), False),  # DCP4
        ((96, 192, 512, 8), False),
    ],
)
def test_shape_supported(shape, ok):
    assert dsa_combine.shape_supported(*shape) is ok


def test_prepare_refuses_an_uncovered_shape_without_a_collective():
    group = types.SimpleNamespace(world_size=4, rank_in_group=0, cpu_group=None)
    assert dsa_combine.prepare(group, 96, 128, 512, 120) is False
    assert not dsa_combine.available()
    # tried once: a second layer does not retry (every rank agrees)
    assert dsa_combine.prepare(group, 96, 128, 512, 120) is False


def test_combine_without_a_communicator_falls_back():
    assert dsa_combine.combine(None, None, None, None, None) is None

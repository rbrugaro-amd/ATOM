# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""[endpoints-local] `ATOM_K3_DRAFT_ATTN` parsing for the DSpark GQA draft read.

Unset, empty, `aiter` and `verify` keep upstream's `DSparkGQABlockAttention`
read (None). That keeps the flag inert when it is unset. Any split-KV mode is
returned normalised. Anything else raises: a misspelt mode must not silently
fall back to the aiter read.
"""

from __future__ import annotations

import pytest

from atom.spec_decode import draft_kv
from atom.spec_decode.draft_kv import draft_block_attn_mode

_ENV = "ATOM_K3_DRAFT_ATTN"


def test_unset_is_the_aiter_read(monkeypatch):
    monkeypatch.delenv(_ENV, raising=False)
    assert draft_block_attn_mode() is None


@pytest.mark.parametrize("value", ["", "aiter", "verify", " AITER ", "Verify"])
def test_aiter_spellings_are_the_aiter_read(monkeypatch, value):
    monkeypatch.setenv(_ENV, value)
    assert draft_block_attn_mode() is None


@pytest.mark.parametrize(
    "value, mode",
    [
        ("split_kv", "split_kv"),
        ("split_kv_fast", "split_kv_fast"),
        ("split_kv_bf16", "split_kv_bf16"),
        (" Split_KV_FAST ", "split_kv_fast"),
    ],
)
def test_split_kv_modes(monkeypatch, value, mode):
    monkeypatch.setenv(_ENV, value)
    assert draft_block_attn_mode() == mode


@pytest.mark.parametrize("value", ["aiter_ua", "bogus", "split-kv"])
def test_unknown_modes_raise(monkeypatch, value):
    monkeypatch.setenv(_ENV, value)
    with pytest.raises(ValueError, match=_ENV):
        draft_block_attn_mode()


def test_mode_list_tracks_the_kernel_module():
    """The parser spells the modes out so it need not import triton; keep them
    in step with the module that implements them (minus its `aiter_ua`)."""
    splitkv = pytest.importorskip("atom.model_ops.attentions.dspark_draft_attn_splitkv")
    assert set(draft_kv._DRAFT_ATTN_MODES) == set(splitkv.MODES) - {"aiter_ua"}

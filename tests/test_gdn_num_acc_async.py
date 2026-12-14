# SPDX-License-Identifier: MIT
"""ATOM_K3_NUM_ACC_ASYNC picks how `prepare_num_accepted_tokens` writes the row.

Unset (or "1") keeps upstream's one non-blocking copy; "blocking" is one
blocking copy; "0" is the reset plus per-request stores. All must publish the
same values into the same storage. CPU only, like test_gdn_num_accepted_tokens.
"""

import os

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from test_gdn_num_accepted_tokens import (
    STEPS,
    gdn_attn,
    make_builder,
    per_element_reference,
)


class CopyCalls(TorchDispatchMode):
    """Record (op, non_blocking) for in-place writes into one storage."""

    def __init__(self, storage_ptr):
        super().__init__()
        self.storage_ptr = storage_ptr
        self.writes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name
        target = args[0] if args else None
        if (
            name.endswith("_")
            and isinstance(target, torch.Tensor)
            and target.untyped_storage().data_ptr() == self.storage_ptr
        ):
            nb = kwargs.get("non_blocking", args[2] if len(args) > 2 else False)
            self.writes.append((name, bool(nb)))
        return func(*args, **kwargs)


@pytest.mark.skipif(
    "ATOM_K3_NUM_ACC_ASYNC" in os.environ, reason="flag set in the environment"
)
def test_unset_flag_reads_empty():
    assert gdn_attn._NUM_ACC_ASYNC == ""


@pytest.mark.parametrize("mode", ["", "0", "1", "2", "blocking"])
def test_values_match_on_every_path(monkeypatch, mode):
    monkeypatch.setattr(gdn_attn, "_NUM_ACC_ASYNC", mode)
    builder = make_builder(None)
    ptr = builder.num_accepted_tokens.data_ptr()
    oracle = torch.ones(builder.num_accepted_tokens.shape, dtype=torch.int32)
    for num_bonus in STEPS:
        builder.model_runner.tokenID_processor.num_bonus = num_bonus
        builder.prepare_num_accepted_tokens(batch=None)
        per_element_reference(oracle, num_bonus)
        assert builder.num_accepted_tokens.tolist() == oracle.tolist(), num_bonus
        assert builder.num_accepted_tokens.data_ptr() == ptr


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("", [("aten::copy_", True)]),
        ("2", [("aten::copy_", True)]),
        ("1", [("aten::copy_", True)]),
        ("blocking", [("aten::copy_", False)]),
    ],
)
def test_copy_paths_issue_one_copy(monkeypatch, mode, expected):
    monkeypatch.setattr(gdn_attn, "_NUM_ACC_ASYNC", mode)
    builder = make_builder([1, 0, 3])
    rec = CopyCalls(builder.num_accepted_tokens.untyped_storage().data_ptr())
    with rec:
        builder.prepare_num_accepted_tokens(batch=None)
    assert rec.writes == expected


def test_store_path_resets_then_stores_per_request(monkeypatch):
    monkeypatch.setattr(gdn_attn, "_NUM_ACC_ASYNC", "0")
    builder = make_builder([1, 0, 3])
    rec = CopyCalls(builder.num_accepted_tokens.untyped_storage().data_ptr())
    with rec:
        builder.prepare_num_accepted_tokens(batch=None)
    names = [n for n, _ in rec.writes]
    assert names[0] == "aten::fill_"
    assert len(names) == 1 + 3

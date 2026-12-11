# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DCP decode top-k input dump (``ATOM_DCP_TOPK_DUMP``, debug only, off).

Unset, it writes nothing. Set, it writes once per rank, only for a plane whose
longest local row reaches the minimum, and only the live columns.
"""

import pytest
import torch

dcp_ops = pytest.importorskip("atom.model_ops.dcp_ops")


@pytest.fixture(autouse=True)
def _reset():
    dcp_ops._TOPK_DUMP_DONE.clear()
    yield
    dcp_ops._TOPK_DUMP_DONE.clear()


def _plane(lens, width=64):
    logits = torch.arange(len(lens) * width, dtype=torch.float32)
    logits = logits.reshape(len(lens), width)
    return logits, torch.tensor(lens, dtype=torch.int32)


def test_unset_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("ATOM_DCP_TOPK_DUMP", raising=False)
    logits, lens = _plane([10, 50])
    dcp_ops._maybe_dump_local_topk_inputs(logits, lens, 0)
    assert list(tmp_path.iterdir()) == []
    assert not dcp_ops._TOPK_DUMP_DONE


def test_below_minimum_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("ATOM_DCP_TOPK_DUMP", str(tmp_path / "d"))
    monkeypatch.setenv("ATOM_DCP_TOPK_DUMP_MIN_LOCAL", "51")
    logits, lens = _plane([10, 50])
    dcp_ops._maybe_dump_local_topk_inputs(logits, lens, 0)
    assert list(tmp_path.iterdir()) == []


def test_writes_live_columns_once_per_rank(tmp_path, monkeypatch):
    monkeypatch.setenv("ATOM_DCP_TOPK_DUMP", str(tmp_path / "d"))
    monkeypatch.setenv("ATOM_DCP_TOPK_DUMP_MIN_LOCAL", "40")
    logits, lens = _plane([10, 50, 7])
    dcp_ops._maybe_dump_local_topk_inputs(logits, lens, 3)
    got = torch.load(tmp_path / "d.rank3.pt")
    assert torch.equal(got["lens"], lens)
    assert torch.equal(got["logits"], logits[:, :50])
    # a second qualifying call on the same rank does not overwrite it
    dcp_ops._maybe_dump_local_topk_inputs(logits * 0, lens, 3)
    assert torch.equal(torch.load(tmp_path / "d.rank3.pt")["logits"], logits[:, :50])
    # another rank writes its own file
    dcp_ops._maybe_dump_local_topk_inputs(logits, lens, 4)
    assert (tmp_path / "d.rank4.pt").exists()

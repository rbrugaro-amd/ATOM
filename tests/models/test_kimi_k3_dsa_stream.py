# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_K3_DSA_INDEXER_STREAM``: off by default; the side stream a DCP decode's
indexer exchange takes; and the sparse MLA's join, which waits once and clears."""

import types

import pytest
import torch

from atom.model_ops import attention_mla
from atom.model_ops.indexer import indexer_forward
from atom.utils import envs


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_DSA_INDEXER_STREAM", raising=False)
    assert not envs.ATOM_K3_DSA_INDEXER_STREAM
    monkeypatch.setenv("ATOM_K3_DSA_INDEXER_STREAM", "1")
    assert envs.ATOM_K3_DSA_INDEXER_STREAM


def test_decode_exchange_stream(monkeypatch):
    side = object()
    monkeypatch.setattr(indexer_forward, "tbo_active", lambda: False)
    monkeypatch.setattr(indexer_forward, "graph_records_single_stream", lambda: False)
    assert indexer_forward._decode_exchange_stream(None) is None
    assert indexer_forward._decode_exchange_stream(side) is side
    # TBO's micro-batches own the streams: stay on the current one
    monkeypatch.setattr(indexer_forward, "tbo_active", lambda: True)
    assert indexer_forward._decode_exchange_stream(side) is None
    # a graph window ATOM_GRAPH_SIDE_STREAMS keeps on one stream
    monkeypatch.setattr(indexer_forward, "tbo_active", lambda: False)
    monkeypatch.setattr(indexer_forward, "graph_records_single_stream", lambda: True)
    assert indexer_forward._decode_exchange_stream(side) is None


def test_indexer_has_no_decode_stream_by_default():
    import inspect

    from atom.models import deepseek_v2

    # set to None in `Indexer.__init__`; only KimiFullAttention arms it (flag on)
    assert "self.decode_exchange_stream = None" in inspect.getsource(deepseek_v2)


class _Stream:
    def __init__(self):
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)


def test_join_waits_once_and_clears(monkeypatch):
    stream = _Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: stream)
    done = object()
    meta = types.SimpleNamespace(index_exchange_done=done)
    attention_mla._join_index_exchange(meta)
    assert stream.waited == [done]
    assert meta.index_exchange_done is None
    attention_mla._join_index_exchange(meta)  # joined already: no second wait
    assert stream.waited == [done]


def test_join_without_exchange_is_a_noop(monkeypatch):
    stream = _Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: stream)
    attention_mla._join_index_exchange(types.SimpleNamespace(index_exchange_done=None))
    attention_mla._join_index_exchange(types.SimpleNamespace())
    assert stream.waited == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fork_join_orders_a_captured_graph():
    """The fork/join shape the indexer op and the sparse MLA use, inside a CUDA
    graph: the side stream's write is visible to the main stream after the join."""
    side = torch.cuda.Stream()
    x = torch.zeros(1 << 20, device="cuda")
    out = torch.empty_like(x)
    meta = types.SimpleNamespace(index_exchange_done=None)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            x.add_(1.0)
        meta.index_exchange_done = side.record_event()
        attention_mla._join_index_exchange(meta)
        out.copy_(x)
    for i in range(3):
        g.replay()
        torch.cuda.synchronize()
        assert torch.all(out == float(i + 1))

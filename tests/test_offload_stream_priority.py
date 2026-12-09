# SPDX-License-Identifier: MIT
"""ATOM_OFFLOAD_STREAM_PRIORITY: the offload staging side streams' priority."""

from contextlib import nullcontext

import pytest
import torch

from atom.kv_transfer.offload import atom_lmcache_staging as staging
from atom.utils import envs

_ENV = "ATOM_OFFLOAD_STREAM_PRIORITY"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "default"),
        ("", "default"),
        ("default", "default"),
        ("high", "high"),
        (" HIGH ", "high"),
    ],
)
def test_env_parsing(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, raw)
    assert envs.ATOM_OFFLOAD_STREAM_PRIORITY == expected


@pytest.mark.parametrize("raw", ["low", "1", "max"])
def test_env_rejects_unknown_values(monkeypatch, raw):
    monkeypatch.setenv(_ENV, raw)
    with pytest.raises(ValueError, match=_ENV):
        envs.ATOM_OFFLOAD_STREAM_PRIORITY


class _FakeStream:
    created: list[dict] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeStream.created.append(kwargs)

    @staticmethod
    def priority_range():
        # (least, greatest), as torch reports it.
        return (0, -4)


@pytest.fixture
def fake_streams(monkeypatch):
    """CPU-safe: no device runtime is touched."""
    _FakeStream.created = []
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    # Upstream's staging buffers create their ready/free events up front.
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **kw: object())
    return _FakeStream


def test_default_creates_streams_exactly_as_before(monkeypatch, fake_streams):
    monkeypatch.delenv(_ENV, raising=False)
    assert staging.offload_stream_priority() is None
    state = staging._ThreadTransferState(torch.device("cuda", 0), True)
    # No priority keyword at all: the pre-existing torch.cuda.Stream() call.
    assert fake_streams.created == [{}, {}]
    assert state.pack_stream is not state.copy_stream


def test_high_creates_both_side_streams_at_greatest_priority(
    monkeypatch, fake_streams
):
    monkeypatch.setenv(_ENV, "high")
    assert staging.offload_stream_priority() == -4
    state = staging._ThreadTransferState(torch.device("cuda", 0), True)
    assert fake_streams.created == [{"priority": -4}, {"priority": -4}]
    assert state.pack_stream.kwargs == state.copy_stream.kwargs == {"priority": -4}


def test_pinned_forward_stream_is_not_replaced(monkeypatch, fake_streams):
    """A connector that stages on the forward's stream gets no side streams."""
    monkeypatch.setenv(_ENV, "high")
    forward = object()
    state = staging._ThreadTransferState(
        torch.device("cuda", 0), True, compute_stream_provider=lambda: forward
    )
    assert fake_streams.created == []
    assert state.pack_stream is forward and state.copy_stream is forward


def test_cpu_state_creates_no_streams(monkeypatch, fake_streams):
    monkeypatch.setenv(_ENV, "high")
    state = staging._ThreadTransferState(torch.device("cpu"), False)
    assert fake_streams.created == []
    assert state.pack_stream is None and state.copy_stream is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
@pytest.mark.parametrize("mode", ["default", "high"])
def test_streams_get_the_requested_priority_on_device(monkeypatch, mode):
    monkeypatch.setenv(_ENV, mode)
    device = torch.device("cuda", torch.cuda.current_device())
    state = staging._ThreadTransferState(device, True)
    expected = torch.cuda.Stream.priority_range()[1] if mode == "high" else 0
    assert state.pack_stream.priority == expected
    assert state.copy_stream.priority == expected
    assert state.pack_stream != state.copy_stream

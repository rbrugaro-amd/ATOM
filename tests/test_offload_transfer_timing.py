# SPDX-License-Identifier: MIT
"""OFFLOAD_PROFILE GPU-event timing of staged offload transfers."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from atom.kv_transfer.offload import atom_lmcache_staging as staging
from atom.kv_transfer.offload._block_gpu_connector import BlockGPUConnector


class _GpuClock:
    """Fake device time: an event records the clock when it is recorded."""

    now = 0.0


class _FakeEvent:
    def __init__(self, enable_timing=False, blocking=False):
        self.enable_timing = enable_timing
        self.t = None

    def record(self, _stream=None):
        self.t = _GpuClock.now

    def synchronize(self):
        pass

    def elapsed_time(self, end):
        assert self.enable_timing and end.enable_timing
        return end.t - self.t


class _FakeStream:
    def wait_event(self, _event):
        pass

    def synchronize(self):
        pass


def _host_clock(monkeypatch, *values):
    ticks = iter(values)
    monkeypatch.setattr(
        staging, "time", SimpleNamespace(perf_counter=lambda: next(ticks))
    )


@pytest.fixture
def fake_cuda_events(monkeypatch):
    _GpuClock.now = 0.0
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    # Fake streams complete on synchronize(); the real fence needs a device.
    monkeypatch.setattr(staging, "fence_submitted_work", lambda s: s.synchronize())


def _connector(monkeypatch, *, profile: bool):
    monkeypatch.setenv("OFFLOAD_GPU_STAGING_CHUNKS", "2")
    monkeypatch.delenv("OFFLOAD_GPU_STAGING_MAX_BYTES", raising=False)
    monkeypatch.delenv("OFFLOAD_RELEASE_GPU_STAGING_AFTER_TRANSFER", raising=False)
    if profile:
        monkeypatch.setenv("OFFLOAD_PROFILE", "1")
    else:
        monkeypatch.delenv("OFFLOAD_PROFILE", raising=False)
    codec = SimpleNamespace(device=torch.device("cpu"), bytes_per_block=3)
    return BlockGPUConnector(codec, block_size=4, chunk_size=8)


def test_no_timer_without_profile_or_off_device(monkeypatch):
    connector = _connector(monkeypatch, profile=False)
    monkeypatch.setattr(connector, "_use_cuda", lambda: True)
    assert connector._transfer_timer() is None

    connector = _connector(monkeypatch, profile=True)
    assert connector._transfer_timer() is None  # CPU device: no events
    monkeypatch.setattr(connector, "_use_cuda", lambda: True)
    assert isinstance(connector._transfer_timer(), staging.StagingTimer)


def test_summary_is_empty_until_the_final_fence(fake_cuda_events, monkeypatch):
    _host_clock(monkeypatch, 1.0, 1.1)
    timer = staging.StagingTimer()
    timer.begin(_FakeStream())
    assert timer.summary(10, leg_names={"a": "pack_ms", "b": "copy_ms"}) == {}
    timer.end(_FakeStream())
    assert timer.summary(10, leg_names={"a": "pack_ms", "b": "copy_ms"}) == {}


def _harness_state():
    pack, copy = _FakeStream(), _FakeStream()

    @contextmanager
    def stream_ctx(_stream):
        yield

    return SimpleNamespace(
        begin_transfer=lambda: None,
        pack_stream=pack,
        copy_stream=copy,
        stream_ctx=stream_ctx,
        staging_buffer=SimpleNamespace(
            tensor=None,
            ready_event=_FakeEvent(),
            free_event=_FakeEvent(),
            free_event_valid=False,
        ),
    )


@pytest.mark.parametrize("direction", ["d2h", "h2d"])
def test_profiled_transfer_reports_leg_span_sync_and_queue(
    fake_cuda_events, monkeypatch, direction
):
    connector = _connector(monkeypatch, profile=True)
    state = _harness_state()
    monkeypatch.setattr(connector, "_use_cuda", lambda: True)
    monkeypatch.setattr(connector, "_assert_fused_chunk_major_available", lambda: None)
    monkeypatch.setattr(connector, "_thread_state", lambda: state)

    def gpu_work(ms):
        def run(*_args, **_kwargs):
            _GpuClock.now += ms

        return run

    # The pack kernel (either direction) takes 2 ms per group, the host copy 3.
    connector.codec.gpu_to_chunk_major_device_buffer = gpu_work(2.0)
    connector.codec.chunk_major_device_buffer_to_gpu = gpu_work(2.0)
    monkeypatch.setattr(connector, "_slice_to_memory_objs", gpu_work(3.0))
    monkeypatch.setattr(connector, "_memory_objs_to_slice", gpu_work(3.0))
    # Host: begin at 100 s, fence entered at +8 ms, returned at +25 ms.
    _host_clock(monkeypatch, 100.0, 100.008, 100.025)

    memory_objs = [
        SimpleNamespace(tensor=torch.zeros(6, dtype=torch.uint8)),
        SimpleNamespace(tensor=torch.zeros(6, dtype=torch.uint8)),
        SimpleNamespace(tensor=torch.zeros(3, dtype=torch.uint8)),
    ]
    transfer = (
        connector.batched_from_gpu
        if direction == "d2h"
        else connector.batched_to_gpu
    )
    transfer(memory_objs, [0, 8, 16], [8, 16, 17], block_ids=list(range(5)))

    stats = connector.last_transfer_stats()
    assert stats["transfer_succeeded"] == 1
    assert stats["groups"] == 2
    assert stats["pack_ms"] == pytest.approx(4.0)
    assert stats["copy_ms"] == pytest.approx(6.0)
    assert stats["transfer_ms"] == pytest.approx(10.0)
    assert stats["sync_ms"] == pytest.approx(17.0)
    # 25 ms host span - 10 ms GPU span.
    assert stats["queue_ms"] == pytest.approx(15.0)
    assert stats["effective_gbps"] == pytest.approx(15 / (10.0 * 1e6))


def test_unprofiled_transfer_records_no_timing_events(monkeypatch):
    connector = _connector(monkeypatch, profile=False)
    state = _harness_state()
    monkeypatch.setattr(connector, "_use_cuda", lambda: True)
    monkeypatch.setattr(connector, "_assert_fused_chunk_major_available", lambda: None)
    monkeypatch.setattr(connector, "_thread_state", lambda: state)
    monkeypatch.setattr(staging, "fence_submitted_work", lambda s: s.synchronize())

    def no_timing_event(*_args, **kwargs):
        raise AssertionError("an unprofiled transfer created an event")

    monkeypatch.setattr(torch.cuda, "Event", no_timing_event)
    connector.codec.gpu_to_chunk_major_device_buffer = lambda *a, **k: None
    monkeypatch.setattr(connector, "_slice_to_memory_objs", lambda *a, **k: None)
    connector.batched_from_gpu(
        [SimpleNamespace(tensor=torch.zeros(6, dtype=torch.uint8))],
        [0],
        [8],
        block_ids=[0, 1],
    )
    stats = connector.last_transfer_stats()
    assert stats["transfer_succeeded"] == 1
    assert "pack_ms" not in stats and "queue_ms" not in stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_timer_on_device_streams():
    device = torch.device("cuda", torch.cuda.current_device())
    state = staging._ThreadTransferState(device, True)
    src = torch.randint(0, 255, (4, 1 << 20), dtype=torch.uint8, device=device)
    host = torch.empty((4, 1 << 20), dtype=torch.uint8).pin_memory()
    timer = staging.StagingTimer()
    timer.begin(state.pack_stream)

    def ensure(buf, nbytes):
        if buf.tensor is None:
            buf.tensor = torch.empty(1 << 20, dtype=torch.uint8, device=device)
        return buf.tensor[:nbytes]

    staging.run_staged_pipeline(
        state,
        list(range(4)),
        stage_a=staging._PipelineStage(
            state.pack_stream, lambda i, buf: buf.copy_(src[i])
        ),
        stage_b=staging._PipelineStage(
            state.copy_stream,
            lambda i, buf: host[i].copy_(buf, non_blocking=True),
        ),
        ensure_buffer=ensure,
        group_nbytes=lambda _i: 1 << 20,
        timer=timer,
    )
    out = timer.summary(4 << 20, leg_names={"a": "pack_ms", "b": "copy_ms"})
    assert torch.equal(host, src.cpu())
    assert out["pack_ms"] > 0 and out["copy_ms"] > 0
    assert out["transfer_ms"] >= max(out["pack_ms"], out["copy_ms"])
    assert out["queue_ms"] >= 0 and out["sync_ms"] >= 0

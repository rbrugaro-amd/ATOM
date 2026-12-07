# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The K3 state-tier store gathers the same bytes from segments as from views.

`StateByteCodec._put` prefers `backend.page_unit_segments` (raw addresses into
one Triton gather) over `page_unit_views` + `pack` (one tensor view per unit
per MLA row, built in Python under the store thread's GIL). Switching a K3
store to the former is only safe if the blob is byte-identical, so every test
here builds a K3-shaped image the way the HBM copy plan writes it into PAGE
units, gathers it both ways on CPU memory, and compares -- and compares both
with the Active Slot's own bytes, which is what the load path scatters the blob
back into.

The layouts are the two `_KimiMLAGDNCommon.state_transfer` names:
`kda-paged-state-v1` (conv-all-layers, ssm-all-layers) and `-v2` (the same
plus kpool-tail-all-layers).

Also here: env parsing for `ATOM_GC_PAUSE_LOG_MS`, the GC pause logger.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.attentions.pool_layout.page_unit_geometry import (
    PageUnitGeometryMixin,
)
from atom.model_ops.attentions.pool_layout.paged_state_copy import (
    plan_segmented_copy,
)

# ---------------------------------------------------------------------------
# A K3-shaped pool and state slot, on CPU
# ---------------------------------------------------------------------------

ROWS = 5  # MLA layers holding the PAGE units
ENTRY = 72  # MLA row entry width (elements)
LOGICAL_BS = 4  # tokens per logical block (unit)
RATIO = 2  # block_ratio: physical blocks per logical block
N_LOGICAL = 24  # logical blocks in the pool
STATE_LAYERS = 3  # KDA layers
SLOTS = 2  # Active Slots in the state pool
CONV = (4, 64)  # per-layer conv state, bf16
SSM = (4, 16, 16)  # per-layer ssm state, fp32
TAIL = 7  # per-layer kpool tail, bf16 (odd: the image ends mid-element row)


class _FakeK3(PageUnitGeometryMixin):
    """The mixin over a pool shaped like `MlaKvPool.cache.view("kv")`."""

    def __init__(self, cache, image_bytes, index_cache=None):
        index_bytes = 0
        if index_cache is not None:
            index_bytes = index_cache.shape[0] * index_cache.stride(1)
            index_bytes *= index_cache.element_size()
        region = LOGICAL_BS * ENTRY * cache.element_size()
        spec = SimpleNamespace(
            page_unit_bytes=ROWS * region + index_bytes, image_bytes=image_bytes
        )
        self.model_runner = SimpleNamespace(
            block_size=LOGICAL_BS, state_runtime=SimpleNamespace(checkpoint_spec=spec)
        )
        self.kv_pool = SimpleNamespace(cache=SimpleNamespace(view=lambda _: cache))
        self._index = index_cache

    def _page_unit_index_cache(self):
        # Upstream returns the index cache's planes as a tuple (FP4: keys and
        # scales), empty without an indexer.
        return () if self._index is None else (self._index,)


def _pool(index_layers=0):
    phys_bs = LOGICAL_BS // RATIO
    gen = torch.Generator().manual_seed(0)
    cache = torch.randint(
        -1000, 1000, (ROWS, N_LOGICAL * RATIO, phys_bs, ENTRY), generator=gen
    ).to(torch.bfloat16)
    index = None
    if index_layers:
        index = torch.randint(
            0, 255, (index_layers, N_LOGICAL, LOGICAL_BS, 16), dtype=torch.uint8
        )
    return cache, index


def _slot_planes(with_tail):
    """`_checkpoint_plane_tensors` order: conv, ssm, then the kpool tail."""
    gen = torch.Generator().manual_seed(1)
    conv = torch.randn((STATE_LAYERS, SLOTS, *CONV), generator=gen).to(torch.bfloat16)
    ssm = torch.randn((STATE_LAYERS, SLOTS, *SSM), generator=gen)
    planes = [conv, ssm]
    if with_tail:
        tail = torch.randn((STATE_LAYERS, SLOTS, TAIL), generator=gen)
        planes.append(tail.to(torch.bfloat16))
    return planes


def _slot_segments(planes, slot):
    """One Active Slot as the stream `conv-all-layers,ssm-all-layers[,tail]`."""
    return [plane[layer, slot] for plane in planes for layer in range(STATE_LAYERS)]


def _nbytes(t):
    return t.numel() * t.element_size()


def _store_into_units(geom, planes, slot, unit_ids):
    """What `execute_paged_state_copies` does for a store, on CPU memory.

    The plan is the shipped one: the slot stream cut against
    `_page_unit_stream_sizes`, addressed through `_page_unit_bases`.
    """
    src = _slot_segments(planes, slot)
    sizes = [_nbytes(t) for t in src]
    image = sum(sizes)
    plan = plan_segmented_copy(
        sizes, geom._page_unit_stream_sizes(len(unit_ids)).tolist(), image
    )
    out = np.empty((plan.num_spans, 3), dtype=np.int64)
    src_bases = np.array([[t.data_ptr() for t in src]], dtype=np.int64)
    plan.write_descriptor(out, src_bases, geom._page_unit_bases([unit_ids]))
    for s, d, n in out.tolist():
        ctypes.memmove(d, s, n)
    return torch.cat([t.reshape(-1).view(torch.uint8) for t in src])


def _pack_views(views):
    """`StagedTransfer.pack`'s output: the views back to back, as bytes."""
    return torch.cat([v.contiguous().reshape(-1).view(torch.uint8) for v in views])


def _pack_segments(ptrs, sizes):
    """`StagedTransfer.pack_segments`'s output, read from the raw addresses."""
    assert len(ptrs) == len(sizes)
    blob = b"".join(ctypes.string_at(int(p), int(n)) for p, n in zip(ptrs, sizes))
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8)


def _units_for(image_bytes, geom):
    return math.ceil(
        image_bytes / geom.model_runner.state_runtime.checkpoint_spec.page_unit_bytes
    )


UNIT_SETS = [
    "ascending",
    "shuffled",
    "high_ids",
]


def _pick_units(kind, n):
    if kind == "ascending":
        return list(range(n))
    if kind == "shuffled":
        rng = np.random.default_rng(7)
        return rng.permutation(N_LOGICAL)[:n].tolist()
    return list(range(N_LOGICAL - 1, N_LOGICAL - 1 - n, -1))


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("units_kind", UNIT_SETS)
@pytest.mark.parametrize("slot", [0, 1])
def test_segments_and_views_gather_the_same_image(version, units_kind, slot):
    cache, _ = _pool()
    planes = _slot_planes(with_tail=version == "v2")
    image_bytes = sum(_nbytes(t) for t in _slot_segments(planes, slot))
    geom = _FakeK3(cache, image_bytes)
    unit_ids = _pick_units(units_kind, _units_for(image_bytes, geom))
    want = _store_into_units(geom, planes, slot, unit_ids)

    views = geom.page_unit_views(unit_ids)
    ptrs, sizes = geom.page_unit_segments(unit_ids)

    # Same segments, one for one: address, size, order.
    assert [v.data_ptr() for v in views] == ptrs.tolist()
    assert [_nbytes(v) for v in views] == sizes.tolist()
    assert int(sizes.sum()) == image_bytes
    # Same bytes, and they are the slot's bytes: the load scatters exactly
    # this stream back over `state_entry_views`.
    by_views = _pack_views(views)
    by_segments = _pack_segments(ptrs, sizes)
    assert torch.equal(by_views, by_segments)
    assert torch.equal(by_segments, want)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_load_path_reads_the_segment_blob_back_into_the_slot(version):
    """Scatter the segment blob over a fresh slot, as `StagedTransfer.unpack`
    does over `state_entry_views`: every plane comes back bit-exact."""
    cache, _ = _pool()
    planes = _slot_planes(with_tail=version == "v2")
    image_bytes = sum(_nbytes(t) for t in _slot_segments(planes, 0))
    geom = _FakeK3(cache, image_bytes)
    unit_ids = _pick_units("shuffled", _units_for(image_bytes, geom))
    _store_into_units(geom, planes, 0, unit_ids)
    blob = _pack_segments(*geom.page_unit_segments(unit_ids))

    restored = [torch.zeros_like(p) for p in planes]
    off = 0
    for dst in _slot_segments(restored, 1):
        n = _nbytes(dst)
        dst.reshape(-1).view(torch.uint8).copy_(blob[off : off + n])
        off += n
    assert off == blob.numel()
    for got, src in zip(restored, planes):
        assert torch.equal(got[:, 1].view(torch.uint8), src[:, 0].view(torch.uint8))


@pytest.mark.parametrize(
    "image_bytes",
    [
        1,  # inside the first region
        LOGICAL_BS * ENTRY * 2,  # exactly one region
        LOGICAL_BS * ENTRY * 2 * ROWS,  # exactly one unit
        LOGICAL_BS * ENTRY * 2 * ROWS + 3,  # odd byte into the next unit
        LOGICAL_BS * ENTRY * 2 * ROWS * 3 - 1,  # one byte short of three units
    ],
)
def test_the_trim_matches_at_every_boundary(image_bytes):
    cache, _ = _pool()
    geom = _FakeK3(cache, image_bytes)
    unit_ids = _pick_units("shuffled", _units_for(image_bytes, geom))
    views = geom.page_unit_views(unit_ids)
    ptrs, sizes = geom.page_unit_segments(unit_ids)
    assert [_nbytes(v) for v in views] == sizes.tolist()
    assert torch.equal(_pack_views(views), _pack_segments(ptrs, sizes))


def test_no_image_size_keeps_whole_units_both_ways():
    cache, _ = _pool()
    geom = _FakeK3(cache, 0)
    unit_ids = [5, 1, 9]
    views = geom.page_unit_views(unit_ids)
    ptrs, sizes = geom.page_unit_segments(unit_ids)
    assert len(views) == len(ptrs) == ROWS * len(unit_ids)
    assert torch.equal(_pack_views(views), _pack_segments(ptrs, sizes))


def test_an_index_cache_is_taken_exactly_as_the_views_take_it():
    """`_page_unit_regions` appends index layers for a sparse-indexer model
    and, on 83d073f0b, `page_unit_views` gathers them (`plane[unit]`) after the
    MLA rows of each unit; the segments must name the same bytes in the same
    order (the series' base left them out of both paths)."""
    cache, index = _pool(index_layers=2)
    geom = _FakeK3(cache, 0, index_cache=index)
    assert len(geom._page_unit_regions()[0]) == ROWS + 2
    unit_ids = [3, 0]
    views = geom.page_unit_views(unit_ids)
    ptrs, sizes = geom.page_unit_segments(unit_ids)
    assert len(views) == len(ptrs) == (ROWS + 2) * len(unit_ids)
    assert [v.data_ptr() for v in views] == ptrs.tolist()
    assert torch.equal(_pack_views(views), _pack_segments(ptrs, sizes))


def test_a_unit_past_the_logical_count_is_refused():
    cache, _ = _pool()
    geom = _FakeK3(cache, 0)
    with pytest.raises(IndexError):
        geom.page_unit_segments([N_LOGICAL])
    with pytest.raises(IndexError):
        geom.page_unit_segments([-1])


def test_units_too_few_for_the_image_raise():
    cache, _ = _pool()
    unit = LOGICAL_BS * ENTRY * 2 * ROWS
    geom = _FakeK3(cache, 2 * unit + 1)
    with pytest.raises(RuntimeError):
        geom.page_unit_segments([0, 1])


# ---------------------------------------------------------------------------
# StateByteCodec._put stores the same blob either way
# ---------------------------------------------------------------------------


class _Obj:
    def __init__(self, n):
        self.tensor = torch.zeros(n, dtype=torch.uint8)
        self.downs = 0

    def ref_count_down(self):
        self.downs += 1


class _Staged:
    def __init__(self):
        self.calls = []

    def pack(self, views, dst):
        self.calls.append("pack")
        dst.tensor.copy_(_pack_views(views))

    def pack_segments(self, ptrs, sizes, dst):
        self.calls.append("pack_segments")
        dst.tensor.copy_(_pack_segments(ptrs, sizes))

    def pack_units(self, backend, unit_ids, dst):
        # Upstream's dispatch (`pack_units` of the K3 state staging).
        segments = getattr(backend, "page_unit_segments", None)
        if callable(segments):
            self.pack_segments(*segments(unit_ids), dst)
        else:
            self.pack(backend.page_unit_views(unit_ids), dst)


class _Storage:
    def __init__(self):
        self.stored = {}

    def batched_put(self, keys, objs):
        for k, o in zip(keys, objs):
            self.stored[k] = o


class _ViewsOnly:
    """A backend without `page_unit_segments`: what K3 was before this."""

    def __init__(self, geom):
        self.page_unit_views = geom.page_unit_views


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_put_takes_the_segment_gather_and_stores_the_same_blob(version, monkeypatch):
    from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import StateByteCodec

    cache, _ = _pool()
    planes = _slot_planes(with_tail=version == "v2")
    image_bytes = sum(_nbytes(t) for t in _slot_segments(planes, 0))
    geom = _FakeK3(cache, image_bytes)
    unit_ids = _pick_units("shuffled", _units_for(image_bytes, geom))
    want = _store_into_units(geom, planes, 0, unit_ids)

    blobs = {}
    for name, backend in (("segments", geom), ("views", _ViewsOnly(geom))):
        staged = _Staged()
        codec = StateByteCodec(
            backend,
            staged,
            image_bytes,
            model_name="k3",
            world_size=8,
            worker_id=0,
            layout_id=f"kda-paged-state-{version}",
        )
        storage = _Storage()
        codec._storage = storage
        monkeypatch.setattr(codec, "key", lambda h: h)
        monkeypatch.setattr(codec, "_allocate", lambda n: _Obj(n))
        released = []
        assert codec._put(42, unit_ids, lambda r=released: r.append(1))
        assert released == [1]
        assert staged.calls == ["pack_segments" if name == "segments" else "pack"]
        blobs[name] = storage.stored[42].tensor
    assert torch.equal(blobs["segments"], blobs["views"])
    assert torch.equal(blobs["segments"], want)


def test_the_k3_builder_drops_segments_when_the_flag_is_off(monkeypatch):
    """ATOM_K3_STATE_SEGMENTS=0 shadows the method, so `_put` falls back."""
    mod = pytest.importorskip("atom.model_ops.attentions.kimi_mla_gdn_attn")
    from atom.model_ops.attentions.gdn_attn import GDNStateMixin

    monkeypatch.setattr(GDNStateMixin, "__init__", lambda self, **kw: None)
    monkeypatch.setenv("ATOM_K3_STATE_SEGMENTS", "0")
    off = mod._KimiMLAGDNCommon(model_runner=None)
    assert not callable(getattr(off, "page_unit_segments", None))
    monkeypatch.delenv("ATOM_K3_STATE_SEGMENTS")
    on = mod._KimiMLAGDNCommon(model_runner=None)
    assert callable(getattr(on, "page_unit_segments", None))


@pytest.mark.parametrize(
    "raw,want",
    [(None, False), ("1", True), ("0", False), ("", False), ("off", False)],
)
def test_segments_flag_parsing(raw, want, monkeypatch):
    from atom.utils import envs

    if raw is None:
        monkeypatch.delenv("ATOM_K3_STATE_SEGMENTS", raising=False)
    else:
        monkeypatch.setenv("ATOM_K3_STATE_SEGMENTS", raw)
    assert envs.ATOM_K3_STATE_SEGMENTS is want


# ---------------------------------------------------------------------------
# ATOM_GC_PAUSE_LOG_MS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,want",
    [
        (None, None),
        ("", None),
        ("  ", None),
        ("0", None),
        ("-5", None),
        ("nan", None),
        ("inf", None),
        ("abc", None),
        ("50", 50.0),
        ("0.5", 0.5),
        (" 20 ", 20.0),
    ],
)
def test_gc_pause_threshold_parsing(raw, want):
    from atom.utils.gc_utils import gc_pause_log_threshold_ms

    assert gc_pause_log_threshold_ms(raw) == want


@pytest.fixture
def _pause_logger_reset():
    from atom.utils import gc_utils

    before = list(gc.callbacks)
    gc_utils._pause_logger = None
    yield gc_utils
    gc.callbacks[:] = before
    gc_utils._pause_logger = None


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def test_gc_pause_logger_is_inert_when_unset(_pause_logger_reset, monkeypatch):
    monkeypatch.delenv("ATOM_GC_PAUSE_LOG_MS", raising=False)
    before = list(gc.callbacks)
    _pause_logger_reset.maybe_attach_gc_pause_logger("test")
    assert gc.callbacks == before


def test_gc_pause_logger_logs_generation_duration_and_thread(
    _pause_logger_reset, monkeypatch
):
    monkeypatch.setenv("ATOM_GC_PAUSE_LOG_MS", "0.000001")
    log = logging.getLogger("atom")
    cap = _Capture()
    log.addHandler(cap)
    old_level = log.level
    log.setLevel(logging.DEBUG)
    try:
        _pause_logger_reset.maybe_attach_gc_pause_logger("test")
        _pause_logger_reset.maybe_attach_gc_pause_logger("test")  # idempotent
        assert gc.callbacks.count(_pause_logger_reset._pause_logger) == 1
        gc.collect(2)
    finally:
        log.removeHandler(cap)
        log.setLevel(old_level)
    pauses = [m for m in cap.messages if "pause" in m and "gen-2" in m]
    assert pauses, cap.messages
    assert "MainThread" in pauses[0] and "tid" in pauses[0]


def test_gc_pause_logger_stays_quiet_under_the_threshold(
    _pause_logger_reset, monkeypatch
):
    monkeypatch.setenv("ATOM_GC_PAUSE_LOG_MS", "1e9")
    log = logging.getLogger("atom")
    cap = _Capture()
    log.addHandler(cap)
    try:
        _pause_logger_reset.maybe_attach_gc_pause_logger("test")
        gc.collect(2)
    finally:
        log.removeHandler(cap)
    assert not [m for m in cap.messages if "pause " in m and "gen-" in m]

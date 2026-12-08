# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MLA_PREFILL_DEVICE_PLAN: the dcp=1 sparse prefill's device whole-row plan.

CPU: the deal (lanes, per-workgroup counts). GPU (gfx950, aiter): every row is
one unsplit item with aiter's KV range, and the persistent MLA kernels (asm and
Opus) give the same bytes under the device plan as under aiter's plan.
"""

import os
import subprocess
import sys

import pytest
import torch

from atom.model_ops.sparse_mla_work_plan import (
    NUM_XCD,
    WholeRowPlanner,
    whole_row_lanes,
    whole_row_work_indptr,
)


@pytest.mark.parametrize("w", [8, 64, 256])
def test_lanes_are_a_permutation_and_xcd_major(w):
    lanes = whole_row_lanes(w, xcd_order=True)
    assert sorted(lanes) == list(range(w))
    per = w // NUM_XCD
    for x in range(NUM_XCD):
        # The workgroups dispatched to XCD x (g % 8 == x) take one consecutive run.
        mine = sorted(lanes[g] for g in range(w) if g % NUM_XCD == x)
        assert mine == list(range(x * per, (x + 1) * per))


def test_lanes_fall_back_to_identity():
    assert whole_row_lanes(12, xcd_order=True) == list(range(12))
    assert whole_row_lanes(256, xcd_order=False) == list(range(256))


@pytest.mark.parametrize("rows", [0, 1, 100, 255, 256, 257, 8192, 8191, 16383])
@pytest.mark.parametrize("xcd", [True, False])
def test_work_indptr_counts(rows, xcd):
    w = 256
    lanes = whole_row_lanes(w, xcd)
    indptr = whole_row_work_indptr(rows, lanes)
    assert indptr[0] == 0 and indptr[-1] == rows and len(indptr) == w + 1
    for g, lane in enumerate(lanes):
        want = len(range(lane, rows, w))
        assert indptr[g + 1] - indptr[g] == want


def _python_items(rows, kv_indptr, lanes):
    """Reference deal: workgroup g's items in order."""
    w = len(lanes)
    out = []
    for g in range(w):
        for r in range(lanes[g], rows, w):
            out.append((r, -1, r, r + 1, kv_indptr[r] - kv_indptr[0], kv_indptr[r + 1] - kv_indptr[0]))
    return out


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@gpu
def test_plan_under_cuda_default_device():
    # The model runner can run under a CUDA default-device context; the planner's
    # pinned host table must still be built on the CPU.
    dev = torch.device("cuda")
    rows, w = 64, 256
    kv_indptr = torch.arange(0, rows + 1, dtype=torch.int32, device=dev) * 16
    work = {
        "work_meta_data": torch.zeros(2, dtype=torch.int64, device=dev),
        "work_indptr": torch.zeros(w + 1, dtype=torch.int32, device=dev),
        "work_info_set": torch.zeros((rows, 8), dtype=torch.int32, device=dev),
        "reduce_indptr": torch.ones(w + 1, dtype=torch.int32, device=dev),
    }
    with torch.device("cuda"):
        WholeRowPlanner(xcd_order=True).plan(kv_indptr, rows, work)
    torch.cuda.synchronize()
    assert work["work_indptr"].tolist() == whole_row_work_indptr(rows, whole_row_lanes(w, True))

@gpu
@pytest.mark.parametrize("xcd", [True, False])
def test_device_items_match_reference(xcd):
    dev = torch.device("cuda")
    rows, w = 1000, 256
    lens = torch.randint(1, 2049, (rows,))
    lens[:300] = torch.arange(1, 301)  # a new request's ramp
    kv_indptr = torch.zeros(rows + 1, dtype=torch.int32)
    kv_indptr[1:] = torch.cumsum(lens, 0)
    work = {
        "work_meta_data": torch.zeros(2, dtype=torch.int64, device=dev),
        "work_indptr": torch.zeros(w + 1, dtype=torch.int32, device=dev),
        "work_info_set": torch.full((rows + 7, 8), 7, dtype=torch.int32, device=dev),
        "reduce_indptr": torch.ones(w + 1, dtype=torch.int32, device=dev),
        "reduce_final_map": torch.zeros(4, dtype=torch.int32, device=dev),
        "reduce_partial_map": torch.zeros(4, dtype=torch.int32, device=dev),
    }
    WholeRowPlanner(xcd_order=xcd).plan(kv_indptr.to(dev), rows, work)
    torch.cuda.synchronize()
    lanes = whole_row_lanes(w, xcd)
    assert work["work_indptr"].tolist() == whole_row_work_indptr(rows, lanes)
    got = [tuple(x[:6]) for x in work["work_info_set"][:rows].tolist()]
    assert got == _python_items(rows, kv_indptr.tolist(), lanes)
    assert work["work_info_set"][:rows, 6:].abs().sum().item() == 0
    assert work["reduce_indptr"].abs().sum().item() == 0
    meta = work["work_meta_data"].tolist()
    assert meta == [work["work_indptr"].data_ptr(), work["work_info_set"].data_ptr()]


_KERNEL_SCRIPT = r"""
import sys, torch, aiter
from aiter import dtypes
from aiter.mla import mla_decode_fwd
from atom.model_ops.sparse_mla_work_plan import WholeRowPlanner
torch.manual_seed(0)
dev = torch.device("cuda"); FP8 = dtypes.fp8; R, DV, H = 576, 512, 96
rows = int(sys.argv[1]); pool = 300_000
lens = torch.full((rows,), 2048); lens[: min(rows, 400)] = torch.arange(1, min(rows, 400) + 1)
kv_indptr = torch.zeros(rows + 1, dtype=torch.int32); kv_indptr[1:] = torch.cumsum(lens, 0)
kv_indptr = kv_indptr.to(dev)
idx = torch.randint(0, pool, (int(kv_indptr[-1]),), dtype=torch.int32, device=dev)
qo = torch.arange(rows + 1, dtype=torch.int32, device=dev)
last = torch.ones(rows, dtype=torch.int32, device=dev)
kv = (torch.randn(pool, R, device=dev) * 0.5).to(FP8).view(-1, 1, 1, R)
q = (torch.randn(rows, H, R, device=dev) * 0.5).to(FP8)
one = torch.ones(1, dtype=torch.float32, device=dev)
names = ["work_meta_data", "work_indptr", "work_info_set", "reduce_indptr", "reduce_final_map", "reduce_partial_map"]
def bufs():
    info = aiter.get_mla_metadata_info_v1(rows, 1, H, FP8, FP8, is_sparse=True, fast_mode=True)
    return dict(zip(names, [torch.empty(s, dtype=d, device=dev) for s, d in info]))
def run(w):
    o = torch.empty(rows, H, DV, dtype=torch.bfloat16, device=dev)
    mla_decode_fwd(q, kv, o, qo, kv_indptr, idx, last, 1, page_size=1, num_kv_splits=16, sm_scale=0.072,
                   q_scale=one, kv_scale=one, **w)
    return o
a = bufs()
aiter.get_mla_metadata_v1(qo, kv_indptr, last, H, 1, True, a["work_meta_data"], a["work_info_set"],
    a["work_indptr"], a["reduce_indptr"], a["reduce_final_map"], a["reduce_partial_map"], page_size=1,
    kv_granularity=16, max_seqlen_qo=1, uni_seqlen_qo=1, fast_mode=True, max_split_per_batch=-1,
    dtype_q=FP8, dtype_kv=FP8)
n_items = int(a["work_indptr"][-1])
split = n_items != rows
ref = run(a)
for xcd in (True, False):
    d = bufs(); WholeRowPlanner(xcd_order=xcd).plan(kv_indptr, rows, d)
    out = run(d)
    same = torch.equal(out.view(torch.int16), ref.view(torch.int16))
    diff = (out.float() - ref.float()).abs().max().item()
    print(f"rows={rows} xcd={xcd} aiter_items={n_items} bitwise={same} maxdiff={diff:.3e}")
    assert same or (split and diff < 2e-2), "device plan changed the output"
print("OK")
"""


@gpu
@pytest.mark.parametrize("backend", ["asm", "opus"])
@pytest.mark.parametrize("rows", [1000, 8192])
def test_kernel_output_matches_aiter_plan(backend, rows):
    env = dict(os.environ)
    env.pop("AITER_MLA_USE_OPUS", None)
    if backend == "opus":
        env["AITER_MLA_USE_OPUS"] = "1"
    r = subprocess.run(
        [sys.executable, "-c", _KERNEL_SCRIPT, str(rows)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    print(r.stdout[-2000:])
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]


@pytest.mark.parametrize(
    "mode,dcp,sparse,want",
    [(0, 1, True, None), (1, 1, True, True), (2, 1, True, False), (1, 8, True, None), (1, 1, False, None)],
)
def test_builder_gate(monkeypatch, mode, dcp, sparse, want):
    from types import SimpleNamespace

    from atom.model_ops.attentions.aiter_mla import device_whole_row_planner
    from atom.utils import envs

    monkeypatch.setattr(envs, "ATOM_MLA_PREFILL_DEVICE_PLAN", mode, raising=False)
    fake = SimpleNamespace(is_sparse=sparse, dcp_world_size=dcp)
    planner = device_whole_row_planner(fake)
    if want is None:
        assert planner is None
    else:
        assert isinstance(planner, WholeRowPlanner) and planner.xcd_order is want
    # cached on the builder
    assert device_whole_row_planner(fake) is planner

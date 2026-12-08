# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Point a DCP sparse prefill's per-forward MLA work plan at one layer's keys.

The metadata builder plans the forward's query rows once, one whole row a work
item (`AiterMLAMetadataBuilder._sparse_prefill_work_plan`). Only each row's
rank-owned key range changes from one DSA layer to the next, so a layer rewrites
the items' KV start and end instead of planning again.
"""

import torch
import triton
import triton.language as tl

BLOCK = 256


@triton.jit
def _patch_work_kv_ranges(work_info, items, kv_indptr, BLOCK: tl.constexpr):
    # aiter's MlaWorkInfo (csrc/include/mla.h) is eight int32: batch_idx (the
    # row) at 0, kv_start and kv_end at 4, 5.
    item = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = item < tl.load(items)
    info = work_info + item * 8
    row = tl.load(info, mask=live, other=0)
    # The planner counts KV from the indptr's first entry.
    first = tl.load(kv_indptr)
    tl.store(info + 4, tl.load(kv_indptr + row, mask=live) - first, mask=live)
    tl.store(info + 5, tl.load(kv_indptr + row + 1, mask=live) - first, mask=live)


def patch_work_kv_ranges(
    work_info_set: torch.Tensor,
    work_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    rows: int,
) -> None:
    """Give each work item of a whole-row plan over ``rows`` query rows its
    row's range in ``kv_indptr``.

    The plan must hold at most one unsplit work item a row, as a plan at a KV
    granularity no row exceeds does. A row with no keys can get no item, so
    the plan's own item count (``work_indptr[-1]``) bounds the patch. aiter's
    persistent MLA kernel takes a row's keys from its work item alone, not
    from the indptr it is passed.
    """
    assert work_info_set.dtype == torch.int32 and work_info_set.shape[-1] == 8, (
        "aiter's MlaWorkInfo layout changed: work_info_set is "
        f"{tuple(work_info_set.shape)} {work_info_set.dtype}, the patch writes [*, 8] int32"
    )
    _patch_work_kv_ranges[(-(-rows // BLOCK),)](
        work_info_set, work_indptr[-1:], kv_indptr, BLOCK=BLOCK
    )


# ---------------------------------------------------------------------------
# Device whole-row plan for the dcp=1 sparse prefill (ATOM_MLA_PREFILL_DEVICE_PLAN)
# ---------------------------------------------------------------------------
# aiter's get_mla_metadata_v1 plans a dcp=1 sparse prefill (one query row per
# token, at most index_topk keys a row) as one unsplit work item a row, dealt in
# consecutive runs to the persistent workgroups -- and spends ~1.4 ms of GPU
# time a step doing it at 8K rows. Here the same items (one whole row each, no
# partials, nothing to reduce) are written by one small kernel. With the XCD
# order, workgroup g (dispatched to XCD g % NUM_XCD) takes rows
# k * W + lane(g), lane(g) = (g % NUM_XCD) * (W / NUM_XCD) + g // NUM_XCD, so
# the W / NUM_XCD workgroups sharing an XCD's L2 run consecutive tokens at the
# same time, and those tokens share most of their selected keys. Every row is
# still attended in one pass by one workgroup, so the output does not depend on
# the order.

NUM_XCD = 8  # gfx950 (MI355X)


def whole_row_lanes(num_workers: int, xcd_order: bool) -> list[int]:
    """lane[g]: the row offset workgroup ``g`` takes in each round of
    ``num_workers`` rows."""
    if not xcd_order or num_workers % NUM_XCD:
        return list(range(num_workers))
    per = num_workers // NUM_XCD
    return [(g % NUM_XCD) * per + g // NUM_XCD for g in range(num_workers)]


def whole_row_work_indptr(rows: int, lanes: list[int]) -> list[int]:
    """work_indptr of the whole-row plan: workgroup g holds the rows
    ``lane[g] + k * W`` below ``rows``."""
    w = len(lanes)
    q, r = divmod(rows, w)
    indptr = [0]
    for lane in lanes:
        indptr.append(indptr[-1] + q + (1 if lane < r else 0))
    return indptr


@triton.jit
def _plan_whole_rows_dealt(
    work_info,
    work_indptr,
    lane_to_wg,
    kv_indptr,
    rows,
    W,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = r < rows
    k = r // W
    g = tl.load(lane_to_wg + (r % W), mask=live, other=0)
    pos = tl.load(work_indptr + g, mask=live, other=0) + k
    first = tl.load(kv_indptr)
    kv_start = tl.load(kv_indptr + r, mask=live, other=0) - first
    kv_end = tl.load(kv_indptr + r + 1, mask=live, other=0) - first
    # MlaWorkInfo (csrc/include/mla.h): batch_idx, partial_qo_loc, qo_start,
    # qo_end, kv_start, kv_end, kv_offset, padding.
    f = tl.arange(0, 8)[None, :]
    rr = r[:, None]
    info = tl.where(f == 0, rr, 0)
    info = tl.where(f == 1, -1, info)
    info = tl.where(f == 2, rr, info)
    info = tl.where(f == 3, rr + 1, info)
    info = tl.where(f == 4, kv_start[:, None], info)
    info = tl.where(f == 5, kv_end[:, None], info)
    tl.store(work_info + pos[:, None] * 8 + f, info, mask=live[:, None])


class WholeRowPlanner:
    """Writes the whole-row plan into aiter's six persistent work buffers.

    Host work per step is a ``W + 1`` int32 upload (work_indptr) that depends
    only on the row count; the per-row items are written on the device from
    ``kv_indptr``, so the planner never reads the row lengths back."""

    def __init__(self, xcd_order: bool = True):
        self.xcd_order = xcd_order
        self._lane_to_wg: dict[tuple, torch.Tensor] = {}
        self._indptr: dict[tuple, torch.Tensor] = {}
        self._meta: dict[tuple, torch.Tensor] = {}

    def _tables(self, rows: int, num_workers: int, device) -> tuple:
        key = (num_workers, str(device))
        inv = self._lane_to_wg.get(key)
        lanes = whole_row_lanes(num_workers, self.xcd_order)
        if inv is None:
            table = [0] * num_workers
            for g, lane in enumerate(lanes):
                table[lane] = g
            inv = torch.tensor(table, dtype=torch.int32, device=device)
            self._lane_to_wg[key] = inv
        ikey = (rows, num_workers, str(device))
        indptr = self._indptr.get(ikey)
        if indptr is None:
            # Explicitly on the host: the model runner may run under a CUDA
            # default-device context, where a device-less torch.tensor() would
            # land on the GPU and cannot be pinned.
            indptr = torch.tensor(
                whole_row_work_indptr(rows, lanes), dtype=torch.int32, device="cpu"
            ).pin_memory()
            if len(self._indptr) > 64:
                self._indptr.clear()
            self._indptr[ikey] = indptr
        return inv, indptr

    def plan(self, kv_indptr: torch.Tensor, rows: int, work: dict) -> None:
        work_indptr = work["work_indptr"]
        info = work["work_info_set"]
        assert info.dtype == torch.int32 and info.shape[-1] == 8, (
            "aiter's MlaWorkInfo layout changed: work_info_set is "
            f"{tuple(info.shape)} {info.dtype}, the planner writes [*, 8] int32"
        )
        num_workers = work_indptr.numel() - 1
        assert info.shape[0] >= rows, (info.shape, rows)
        inv, host_indptr = self._tables(rows, num_workers, work_indptr.device)
        work_indptr.copy_(host_indptr, non_blocking=True)
        work["reduce_indptr"].zero_()
        # work_meta_data holds the two buffers' addresses (as aiter writes it).
        meta = work["work_meta_data"].view(torch.int64)
        mkey = (work_indptr.data_ptr(), info.data_ptr(), meta.data_ptr())
        ptrs = self._meta.get(mkey)
        if ptrs is None:
            ptrs = torch.tensor(mkey[:2], dtype=torch.int64, device=meta.device)
            self._meta[mkey] = ptrs
        meta[:2].copy_(ptrs)
        if rows > 0:
            _plan_whole_rows_dealt[(-(-rows // BLOCK),)](
                info, work_indptr, inv, kv_indptr, rows, num_workers, BLOCK=BLOCK
            )

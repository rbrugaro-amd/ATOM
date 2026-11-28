# SPDX-License-Identifier: MIT
"""Page-table reads for the GQA DFlash/DSpark draft block.

The block pass writes its own T rows into the draft pool first
(`KimiK3DSparkGQAAttention._write_kv`), so request ``b``'s pool rows are
keys ``[0, kv_lens[b])``, ``kv_lens = context_lens = anchor + 1 + T``, with
one mask for every block row. Key ``t`` sits at slot
``block_tables[b, t // E] * E + t % E``, where ``E`` is the pool's entry span
(``block_size * dcp_size`` for this draft, which is not in the dcp group).
Every reader below takes exactly that, so none needs the proposer's
``kv_indptr``/``kv_indices`` stream.

``split_kv`` (`DSparkDraftSplitKV`): `verify_shared_kv_fwd`, the read it
replaces, bit for bit. Its two triton stages with the verify read's split
partition, tiles and per-tile arithmetic, so every rounding happens on the
same values in the same order; only the addressing, the work order and the
launch differ. The prefix ``[0, kv_lens - T)`` comes from the pool with q and
p cast to the pool dtype for both dots, the block's own T keys from the bf16
``k_ext``/``v_ext`` the layer just wrote, attended in fp32 and merged by
log-sum-exp.

``split_kv_fast`` (`DSparkDraftSplitKVFast`): a split-KV kernel with the same
dtypes as ``split_kv`` but its own partition (work items spread over the
requests in proportion to their KV length, 128-key tiles), exp2 softmax and
fp32 partials. Faster than ``split_kv`` at small batch, NOT bit-compatible
with the verify read: about 2-3% relative L2 from it at flat attention (as
far as the two each are from an fp64 reference), about 0.5% at sharp.

``split_kv_bf16``: ``split_kv_fast`` with both prefix dots in bf16 (the pool
upcast instead of q and p downcast).

``aiter_ua`` (`DSparkDraftUnifiedAttention`): aiter's ``unified_attention``
on the folded query ``[bs, HKV * T * G, D]`` with ``max_seqlen_q = 1``. With
one query row per sequence the causal mask admits every key, which is the
block's bidirectional mask. Reads ``block_tables`` as its own block table,
the T block rows included, so those come back out of the pool quantized.
A reference only: the read the draft runs when ``ATOM_K3_DRAFT_ATTN`` is unset
is upstream's `DSparkGQABlockAttention` (`dspark_block_attn`).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_BLOCK_N = 128
_MAX_SPLITS = 128


# --------------------------------------------------------------------------
# split_kv: the verify read
# --------------------------------------------------------------------------
@triton.jit
def _active_splits(seqlen, num_splits, BLOCK_N: tl.constexpr):
    return tl.maximum(1, tl.minimum(num_splits, seqlen // BLOCK_N))


@triton.jit
def _kv_slot(bt_row, offs_n, n_mask, ENTRY: tl.constexpr, OTHER: tl.constexpr):
    """Pool slot of prefix key ``offs_n``. The K and V loads gather their own
    copy (``OTHER`` only keeps the two apart; masked lanes are never read),
    so each is laid out for its load instead of being shuffled from one to
    the other through LDS every tile."""
    entry = tl.load(bt_row + offs_n // ENTRY, mask=n_mask, other=OTHER).to(tl.int64)
    return entry * ENTRY + offs_n % ENTRY


@triton.jit
def _longest_first(idx, kv_lens, bs, num_splits, BS_PAD: tl.constexpr):
    """(request, split) of work item ``idx``: requests by decreasing length,
    so the longest splits start first, equal lengths interleaved split by
    split."""
    offs_b = tl.arange(0, BS_PAD)
    lens = tl.load(kv_lens + offs_b, mask=offs_b < bs, other=-1)
    ahead = (lens[None, :] > lens[:, None]) | (
        (lens[None, :] == lens[:, None]) & (offs_b[None, :] < offs_b[:, None])
    )
    rank = tl.sum(ahead.to(tl.int32), 1)
    n = tl.sum(tl.where(rank == idx // num_splits, lens, 0), 0)
    r0 = tl.sum((lens > n).to(tl.int32), 0)
    g = tl.sum((lens == n).to(tl.int32), 0)
    p = idx - r0 * num_splits
    b = tl.sum(tl.where(rank == r0 + p % g, offs_b, 0), 0)
    return b, p // g


@triton.jit
def _verify_prefix_stage1(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale,
    k_scale,
    v_scale,
    block_tables,
    kv_lens,
    Att_Out,
    Att_Lse,
    bs,
    num_splits,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_vbs,
    stride_buf_kh,
    stride_buf_vh,
    stride_bt,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    H_Q: tl.constexpr,
    L_EXT: tl.constexpr,
    T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ENTRY: tl.constexpr,
    N_HEAD_BLOCKS: tl.constexpr,
    XCDS: tl.constexpr,
    BS_PAD: tl.constexpr,
    K_ROWS: tl.constexpr,
):
    """`_verify_mla_prefix_stage1` (sglang_port/verify_mla.py) at PE_DIM 0.

    One (request, head block, split) per program with the verify kernel's
    split bounds, BLOCK_N tiles and per-tile ops, so its partials are
    bit-identical. What differs is data movement only: prefix key ``n`` is
    read at ``block_tables[b, n // ENTRY] * ENTRY + n % ENTRY`` and the prefix
    is ``max(kv_lens[b] - T, 1)`` long (the slots and length the proposer's
    CSR would have held); work items run longest request first (with
    ``BS_PAD``); the head blocks of one item are XCDS ids apart, on one XCD,
    since they read the two halves of the same K/V rows; with K_ROWS, K is
    loaded key-major and transposed in registers."""
    x = tl.program_id(0)
    head_block = (x // XCDS) % N_HEAD_BLOCKS
    idx = (x // (XCDS * N_HEAD_BLOCKS)) * XCDS + x % XCDS
    if idx >= bs * num_splits:
        return
    if BS_PAD > 0:
        cur_batch, split_kv_id = _longest_first(idx, kv_lens, bs, num_splits, BS_PAD)
    else:
        cur_batch = idx % bs
        split_kv_id = idx // bs

    R: tl.constexpr = BLOCK_H * L_EXT

    cur_batch_seq_len = tl.maximum(tl.load(kv_lens + cur_batch) - T, 1)
    active = _active_splits(cur_batch_seq_len, num_splits, BLOCK_N)

    if split_kv_id < active:
        head_start = head_block * BLOCK_H
        offs_h = head_start + tl.arange(0, BLOCK_H)
        kv_head_off_k = (head_start // KV_GROUP_NUM) * stride_buf_kh
        kv_head_off_v = (head_start // KV_GROUP_NUM) * stride_buf_vh
        offs_l = tl.arange(0, L_EXT)
        offs_d = tl.arange(0, BLOCK_D)

        cur_q_start = cur_batch * T
        row_mask = tl.reshape((offs_h[:, None] < H_Q) & (offs_l[None, :] < T), (R,))

        kv_len_per_split = cur_batch_seq_len // active
        split_start = kv_len_per_split * split_kv_id
        split_end = tl.where(
            split_kv_id == active - 1, cur_batch_seq_len, split_start + kv_len_per_split
        )

        q_row = tl.reshape(
            (cur_q_start + offs_l)[None, :] * stride_qbs + offs_h[:, None] * stride_qh,
            (R,),
        )
        q_nope = tl.load(
            Q + q_row[:, None] + offs_d[None, :],
            mask=row_mask[:, None] & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(K_Buffer.dtype.element_ty)

        e_max = tl.zeros([R], dtype=tl.float32) - float("inf")
        e_sum = tl.zeros([R], dtype=tl.float32)
        acc = tl.zeros([R, BLOCK_D], dtype=tl.float32)

        bt_row = block_tables + cur_batch.to(tl.int64) * stride_bt
        for start_n in tl.range(split_start, split_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < split_end
            kv_loc = _kv_slot(bt_row, offs_n, n_mask, ENTRY, 0)
            kv_loc_v = _kv_slot(bt_row, offs_n, n_mask, ENTRY, 1)
            if K_ROWS:
                k_rows = tl.load(
                    K_Buffer
                    + kv_loc[:, None] * stride_buf_kbs
                    + kv_head_off_k
                    + offs_d[None, :],
                    mask=n_mask[:, None] & (offs_d[None, :] < HEAD_DIM),
                    other=0.0,
                )
                qk = tl.dot(q_nope, tl.trans(k_rows))
            else:
                k_nope = tl.load(
                    K_Buffer
                    + kv_loc[None, :] * stride_buf_kbs
                    + kv_head_off_k
                    + offs_d[:, None],
                    mask=(offs_d[:, None] < HEAD_DIM) & n_mask[None, :],
                    other=0.0,
                )
                qk = tl.dot(q_nope, k_nope)
            qk *= sm_scale * k_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))

            v = tl.load(
                V_Buffer
                + kv_loc_v[:, None] * stride_buf_vbs
                + kv_head_off_v
                + offs_d[None, :],
                mask=n_mask[:, None] & (offs_d[None, :] < HEAD_DIM),
                other=0.0,
            )
            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            acc *= re_scale[:, None]
            acc += tl.dot(p.to(v.dtype), v)
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

        acc *= v_scale
        o_row = tl.reshape(
            cur_batch * stride_ob
            + offs_h[:, None] * stride_oh
            + split_kv_id * stride_os
            + offs_l[None, :] * stride_ol,
            (R,),
        )
        tl.store(
            Att_Out + o_row[:, None] + offs_d[None, :],
            (acc / e_sum[:, None]).to(Att_Out.dtype.element_ty),
            mask=row_mask[:, None] & (offs_d[None, :] < HEAD_DIM),
        )
        lse_row = tl.reshape(
            cur_batch * stride_lb
            + offs_h[:, None] * stride_lh
            + split_kv_id * stride_ls
            + offs_l[None, :],
            (R,),
        )
        tl.store(Att_Lse + lse_row, e_max + tl.log(e_sum), mask=row_mask)


@triton.jit
def _verify_combine_stage2(
    Att_Out,
    Att_Lse,
    Q,
    K_Extend,
    V_Extend,
    O_Out,
    sm_scale,
    kv_lens,
    num_splits,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_qbs,
    stride_qh,
    stride_kebs,
    stride_vebs,
    stride_keh,
    stride_veh,
    stride_oobs,
    stride_ooh,
    L_EXT: tl.constexpr,
    T: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """`_verify_mla_combine_stage2` at IS_CAUSAL False, prefix length as in
    `_verify_prefix_stage1`. The splits are merged CHUNK per loop trip, so
    their partials load together; the merge itself is the verify kernel's,
    its fused multiply-adds written out (an unrolled ``a * b + c * d`` is
    contracted either way round)."""
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    kv_head_off_ke = (cur_head // KV_GROUP_NUM) * stride_keh
    kv_head_off_ve = (cur_head // KV_GROUP_NUM) * stride_veh

    offs_d = tl.arange(0, BLOCK_D)
    offs_l = tl.arange(0, L_EXT)

    cur_q_start = cur_batch * T
    mask_l = offs_l < T

    seqlen = tl.maximum(tl.load(kv_lens + cur_batch) - T, 1)
    active = _active_splits(seqlen, num_splits, BLOCK_N)

    lse_ptr = Att_Lse + cur_batch * stride_lb + cur_head * stride_lh + offs_l
    o_ptr = (
        Att_Out
        + cur_batch * stride_ob
        + cur_head * stride_oh
        + offs_l[:, None] * stride_ol
        + offs_d[None, :]
    )
    o_mask = mask_l[:, None] & (offs_d[None, :] < HEAD_DIM)

    m = tl.zeros([L_EXT], dtype=tl.float32) - float("inf")
    l_acc = tl.zeros([L_EXT], dtype=tl.float32)
    acc = tl.zeros([L_EXT, BLOCK_D], dtype=tl.float32)
    # A rolled loop, not one static unroll over all splits: without the
    # loop-carried values triton lays the block's own T keys out differently
    # below and sums them in another order.
    for c in range(tl.cdiv(active, CHUNK)):
        for u in tl.static_range(CHUNK):
            s = c * CHUNK + u
            valid = s < active
            lse_s = tl.load(
                lse_ptr + s * stride_ls, mask=mask_l & valid, other=float("-inf")
            )
            o_s = tl.load(o_ptr + s * stride_os, mask=o_mask & valid, other=0.0).to(
                tl.float32
            )
            new_m = tl.maximum(m, lse_s)
            alpha = tl.exp(m - new_m)
            beta = tl.exp(lse_s - new_m)
            acc_n = tl.fma(acc, alpha[:, None], o_s * beta[:, None])
            l_n = tl.fma(l_acc, alpha, beta)
            acc = tl.where(valid, acc_n, acc)
            l_acc = tl.where(valid, l_n, l_acc)
            m = tl.where(valid, new_m, m)
    o_prefix = acc / l_acc[:, None]
    lse_prefix = m + tl.log(l_acc)

    offs_q = (
        (cur_q_start + offs_l)[:, None] * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(
        Q + offs_q, mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0
    ).to(tl.float32)
    offs_ke = (
        (cur_q_start + offs_l)[:, None] * stride_kebs + kv_head_off_ke + offs_d[None, :]
    )
    ke = tl.load(
        K_Extend + offs_ke,
        mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)
    offs_ve = (
        (cur_q_start + offs_l)[:, None] * stride_vebs + kv_head_off_ve + offs_d[None, :]
    )
    ve = tl.load(
        V_Extend + offs_ve,
        mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    qk = tl.sum(q[:, None, :] * ke[None, :, :], 2) * sm_scale
    vis = mask_l[None, :] & mask_l[:, None]
    qk = tl.where(vis, qk, float("-inf"))
    m_d = tl.max(qk, 1)
    pd = tl.exp(qk - m_d[:, None])
    denom_d = tl.sum(pd, 1)
    o_draft = tl.sum(pd[:, :, None] * ve[None, :, :], 1) / denom_d[:, None]
    lse_draft = m_d + tl.log(denom_d)

    mm = tl.maximum(lse_prefix, lse_draft)
    wp = tl.exp(lse_prefix - mm)
    wd = tl.exp(lse_draft - mm)
    o = (o_prefix * wp[:, None] + o_draft * wd[:, None]) / (wp + wd)[:, None]

    offs_oo = (
        (cur_q_start + offs_l)[:, None] * stride_oobs
        + cur_head * stride_ooh
        + offs_d[None, :]
    )
    tl.store(
        O_Out + offs_oo,
        o.to(O_Out.dtype.element_ty),
        mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM),
    )


# --------------------------------------------------------------------------
# split_kv_fast / split_kv_bf16
# --------------------------------------------------------------------------
@triton.jit
def _split_plan(
    kv_lens,
    bs,
    b_or_pid,
    P,
    KV_SUB: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    BS_BLOCK: tl.constexpr,
    BY_PID: tl.constexpr,
):
    """Split counts proportional to each request's prefix tiles (sum <= P + bs).

    The prefix is ``kv_lens - KV_SUB`` keys. Returns (b, first partial of b,
    splits of b, tiles per split, tiles of b, total partials). With BY_PID, b
    is the request owning partial b_or_pid.
    """
    offs_b = tl.arange(0, BS_BLOCK)
    bmask = offs_b < bs
    kl = tl.load(kv_lens + offs_b, mask=bmask, other=0).to(tl.int32)
    kl = tl.maximum(kl - KV_SUB, 0)
    nt = tl.where(bmask, (kl + BLOCK_N - 1) // BLOCK_N, 0)
    total = tl.maximum(tl.sum(nt, 0), 1)
    s = (nt * P) // total
    s = tl.minimum(tl.maximum(s, 1), MAX_SPLITS)
    tps = tl.maximum((nt + s - 1) // s, 1)
    s = tl.where(bmask, (nt + tps - 1) // tps, 0)
    cum = tl.cumsum(s, 0)
    if BY_PID:
        b = tl.sum(tl.where(cum <= b_or_pid, 1, 0), 0)
    else:
        b = b_or_pid
    sel = offs_b == b
    start = tl.sum(tl.where(sel, cum - s, 0), 0)
    s_b = tl.sum(tl.where(sel, s, 0), 0)
    tps_b = tl.sum(tl.where(sel, tps, 0), 0)
    nt_b = tl.sum(tl.where(sel, nt, 0), 0)
    n_total = tl.sum(s, 0)
    return b, start, s_b, tps_b, nt_b, n_total


@triton.jit
def _dspark_draft_attn_fwd(
    Q,  # [bs * T, HQ, D]
    K_Buf,  # [num_slots, HKV, D]
    V_Buf,
    block_tables,  # [bs, W] int32 entry ids
    kv_lens,  # [bs] keys per request, block rows included
    Part_O,  # [>= P + bs, HKV * T * G, D] fp32
    Part_ML,  # [>= P + bs, 2, HKV * T * G] fp32 (max, sum), base 2
    qk_scale,  # sm_scale * log2(e) * k_scale
    bs,
    P,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_vt,
    stride_bt,
    T: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    RH_PAD: tl.constexpr,
    ENTRY: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    BS_BLOCK: tl.constexpr,
    CU_BLOCK: tl.constexpr,
    KV_SUB: tl.constexpr,
    POOL_DOT: tl.constexpr,
):
    # The HKV programs of one work item read the two halves of the same K/V
    # rows; placing them CU_BLOCK (= CU count) ids apart puts them on the same
    # CU so the second half is a cache hit.
    x = tl.program_id(0)
    grp = x // (CU_BLOCK * HKV)
    rem = x % (CU_BLOCK * HKV)
    h = rem // CU_BLOCK
    pid = grp * CU_BLOCK + rem % CU_BLOCK
    RH: tl.constexpr = T * G
    ROWS: tl.constexpr = HKV * RH

    b, start, _, tps, nt, n_total = _split_plan(
        kv_lens, bs, pid, P, KV_SUB, BLOCK_N, MAX_SPLITS, BS_BLOCK, True
    )
    if pid >= n_total:
        return
    split = pid - start
    kv_len = tl.load(kv_lens + b).to(tl.int32) - KV_SUB
    t_begin = split * tps
    t_end = tl.minimum(t_begin + tps, nt)

    offs_rh = tl.arange(0, RH_PAD)
    rh_mask = offs_rh < RH
    offs_d = tl.arange(0, D)
    q = tl.load(
        Q
        + (b * T + offs_rh // G)[:, None].to(tl.int64) * stride_qt
        + (h * G + offs_rh % G)[:, None] * stride_qh
        + offs_d[None, :],
        mask=rh_mask[:, None],
        other=0.0,
    )
    # POOL_DOT: q and p take the pool's dtype, as `_verify_mla_prefix_stage1`
    # does (`.to(K_Buffer.dtype.element_ty)`, `p.to(v.dtype)`).
    if POOL_DOT:
        q = q.to(K_Buf.dtype.element_ty)
    else:
        q = q.to(tl.bfloat16)

    m_i = tl.full([RH_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([RH_PAD], dtype=tl.float32)
    acc = tl.zeros([RH_PAD, D], dtype=tl.float32)

    row = block_tables + b.to(tl.int64) * stride_bt
    for t in range(t_begin, t_end):
        offs_n = t * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < kv_len
        entry = tl.load(row + offs_n // ENTRY, mask=n_mask, other=0).to(tl.int64)
        slot = entry * ENTRY + offs_n % ENTRY
        k = tl.load(
            K_Buf + slot[None, :] * stride_kt + h * D + offs_d[:, None],
            mask=n_mask[None, :],
            other=0.0,
        )
        v = tl.load(
            V_Buf + slot[:, None] * stride_vt + h * D + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        if POOL_DOT:
            s = tl.dot(q, k) * qk_scale
        else:
            s = tl.dot(q, k.to(tl.bfloat16)) * qk_scale
        s = tl.where(n_mask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if POOL_DOT:
            pv = tl.dot(p.to(V_Buf.dtype.element_ty), v)
        else:
            pv = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        acc = acc * alpha[:, None] + pv
        m_i = m_new

    r = h * RH + offs_rh
    tl.store(
        Part_O + pid.to(tl.int64) * ROWS * D + r[:, None] * D + offs_d[None, :],
        acc,
        mask=rh_mask[:, None],
    )
    ml = Part_ML + pid.to(tl.int64) * 2 * ROWS
    tl.store(ml + r, m_i, mask=rh_mask)
    tl.store(ml + ROWS + r, l_i, mask=rh_mask)


@triton.jit
def _dspark_draft_attn_merge(
    Part_O,
    Part_ML,
    O,  # [bs * T, HQ, D]
    kv_lens,
    Q,  # [bs * T, HQ, D], read when HAS_EXT
    K_Ext,  # [bs * T, HKV, D] bf16 block keys, read when HAS_EXT
    V_Ext,
    v_scale,
    ext_scale,  # sm_scale * log2(e)
    bs,
    P,
    stride_ot,
    stride_oh,
    stride_qt,
    stride_qh,
    stride_ket,
    stride_keh,
    stride_vet,
    stride_veh,
    T: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    BS_BLOCK: tl.constexpr,
    KV_SUB: tl.constexpr,
    HAS_EXT: tl.constexpr,
    T_PAD: tl.constexpr,
):
    """Grid (bs, HKV * T * G): one program merges one output row.

    With HAS_EXT the row also attends the T block keys in fp32 and joins
    them to the prefix partials by log-sum-exp, which is
    `_verify_mla_combine_stage2` at ``is_causal=False``."""
    b = tl.program_id(0)
    r = tl.program_id(1)
    ROWS: tl.constexpr = HKV * T * G

    _, start, s_b, _, _, _ = _split_plan(
        kv_lens, bs, b, P, KV_SUB, BLOCK_N, MAX_SPLITS, BS_BLOCK, False
    )
    offs_s = tl.arange(0, MAX_SPLITS)
    s_mask = offs_s < s_b
    part = (start + offs_s).to(tl.int64)
    offs_d = tl.arange(0, D)

    m_s = tl.load(Part_ML + part * 2 * ROWS + r, mask=s_mask, other=float("-inf"))
    l_s = tl.load(Part_ML + part * 2 * ROWS + ROWS + r, mask=s_mask, other=0.0)
    o_s = tl.load(
        Part_O + part[:, None] * ROWS * D + r * D + offs_d[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    m = tl.max(m_s, 0)
    h = r // (T * G)
    t_r = (r // G) % T
    g_r = r % G

    if HAS_EXT:
        offs_t = tl.arange(0, T_PAD)
        t_mask = offs_t < T
        ext_rows = (b * T + offs_t).to(tl.int64)
        qv = tl.load(
            Q
            + (b * T + t_r).to(tl.int64) * stride_qt
            + (h * G + g_r) * stride_qh
            + offs_d
        ).to(tl.float32)
        ke = tl.load(
            K_Ext + ext_rows[:, None] * stride_ket + h * stride_keh + offs_d[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        ve = tl.load(
            V_Ext + ext_rows[:, None] * stride_vet + h * stride_veh + offs_d[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        s_d = tl.sum(qv[None, :] * ke, 1) * ext_scale
        s_d = tl.where(t_mask, s_d, float("-inf"))
        m_d = tl.max(s_d, 0)
        p_d = tl.math.exp2(s_d - m_d)
        # m_d is finite, so a request with no prefix (s_b == 0) is all block.
        m_all = tl.maximum(m, m_d)
        w = tl.where(s_mask, tl.math.exp2(m_s - m_all), 0.0)
        w_d = tl.math.exp2(m_d - m_all)
        num = tl.sum(o_s * w[:, None], 0) * v_scale + tl.sum(p_d[:, None] * ve, 0) * w_d
        out = num / (tl.sum(l_s * w, 0) + tl.sum(p_d, 0) * w_d)
    else:
        w = tl.where(s_mask, tl.math.exp2(m_s - m), 0.0)
        out = tl.sum(o_s * w[:, None], 0) * (v_scale / tl.sum(l_s * w, 0))

    tl.store(
        O + (b * T + t_r).to(tl.int64) * stride_ot + (h * G + g_r) * stride_oh + offs_d,
        out.to(O.dtype.element_ty),
    )


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


#: `verify_mla.MAX_N_SPLITS`, `TARGET_PROGRAMS` and `block_config(64)`'s
#: BLOCK_H / BLOCK_N / num_warps: they fix the verify read's split partition
#: and tiles, and so its rounding.
_VERIFY_MAX_N_SPLITS = 32
_VERIFY_TARGET_PROGRAMS = 2048
_VERIFY_BLOCK_H, _VERIFY_BLOCK_N, _VERIFY_WARPS = 4, 256, 4
#: Stage-1 program ids between the head blocks of one work item: the XCD
#: count of MI300/MI355, so both land on one XCD and share its L2.
_XCDS = 8
#: Longest-first ordering ranks the batch in every program; past this the
#: ranking costs more than the tail it saves.
_LONGEST_FIRST_MAX_BS = 64
#: Splits merged per stage-2 loop trip. 16 costs more than it hides.
_STAGE2_CHUNK = 8


class DSparkDraftSplitKV:
    """`verify_shared_kv_fwd`, bit for bit, reading ``block_tables``.

    The verify read's two stages with its split partition, BLOCK_N tiles and
    per-tile ops, so the output is bit-identical to it. The time goes to the
    same arithmetic moved differently:

    * no per-step prefix CSR build and no ``k``/``v`` ``.contiguous()``
      copies (keys are addressed through ``block_tables``);
    * stage 1 runs one warp per 16-row MFMA tile. Verify launches four warps
      on the 32-row (T 5) or 16-row (T 3) query tile, and its chained-dot
      layout stacks all of them along M, so half (three quarters) of them
      redo rows another warp already holds; a row and its reductions sit in
      one warp either way, so the bits do not move. It also leaves out
      verify's ``waves_per_eu=4``, which caps stage 1 at 128 VGPRs, where it
      spills;
    * stage 1 runs the longest requests' splits first, so a mixed batch does
      not end on one long split. Past 16 (request, head block) pairs (8
      requests at TP8) K is loaded key-major and occupancy held at 2 waves;
      at or below, the K/V loads are software-pipelined instead;
    * stage 2 loads each split's partial while merging the previous one.

    Scratch is the verify read's, sized for ``max_bs`` at the first call;
    captured graphs keep the buffer they were captured with.
    """

    name = "split_kv"

    def __init__(self, device, max_bs: int = 0):
        self.device = device
        self.max_bs = max_bs
        self._att_out: torch.Tensor | None = None
        self._att_lse: torch.Tensor | None = None
        self._retired = []

    @staticmethod
    def supports(
        num_q_heads: int, num_kv_heads: int, head_dim: int, block_len: int
    ) -> bool:
        if num_kv_heads <= 0 or num_q_heads % num_kv_heads:
            return False
        g = num_q_heads // num_kv_heads
        return _is_pow2(g) and _is_pow2(head_dim) and 16 <= head_dim <= 128

    def _scratch(self, bs: int, hq: int, l_pad: int, d: int):
        if (
            self._att_out is None
            or self._att_out.shape[0] < bs
            or (self._att_out.shape[1:] != (hq, _VERIFY_MAX_N_SPLITS, l_pad, d))
        ):
            if self._att_out is not None:
                self._retired.append((self._att_out, self._att_lse))
            n = max(bs, self.max_bs)
            self._att_out = torch.empty(
                (n, hq, _VERIFY_MAX_N_SPLITS, l_pad, d),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._att_lse = torch.empty(
                (n, hq, _VERIFY_MAX_N_SPLITS, l_pad),
                dtype=torch.float32,
                device=self.device,
            )
        return self._att_out, self._att_lse

    def __call__(
        self,
        q: torch.Tensor,  # [bs * T, HQ, D], rows may be strided
        k_cache: torch.Tensor,  # [entries, E, HKV, D] contiguous
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,  # [bs, W] int32
        kv_lens: torch.Tensor,  # [bs] int32, block rows included
        o: torch.Tensor,  # [bs * T, HQ, D]
        sm_scale: float,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
        k_ext: torch.Tensor | None = None,  # [bs * T, HKV, D] block keys
        v_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The pool supplies ``[0, kv_lens - T)`` and ``k_ext``/``v_ext`` the
        block's T keys, as for `verify_shared_kv_fwd`."""
        if k_ext is None or v_ext is None:
            raise ValueError("split_kv reads the block's own keys from k_ext/v_ext")
        bs = kv_lens.shape[0]
        hq, d = q.shape[1], q.shape[2]
        entry, hkv = k_cache.shape[1], k_cache.shape[2]
        k_buf = k_cache.view(-1, hkv, d)
        v_buf = v_cache.view(-1, hkv, d)
        T = q.shape[0] // bs
        g = hq // hkv
        # `_VerifyMLA.__init__` / `_num_splits`, for PE_DIM 0.
        block_h = _VERIFY_BLOCK_H
        if g < hq and g % block_h != 0:
            block_h = g
        n_head_blocks = triton.cdiv(hq, block_h)
        l_pad = max(
            triton.next_power_of_2(triton.cdiv(16, block_h)), triton.next_power_of_2(T)
        )
        num_splits = max(
            1,
            min(
                _VERIFY_MAX_N_SPLITS,
                _VERIFY_TARGET_PROGRAMS // max(1, bs * n_head_blocks),
            ),
        )
        att_out, att_lse = self._scratch(bs, hq, l_pad, d)
        block_d = triton.next_power_of_2(d)

        small = bs * n_head_blocks <= 16
        _verify_prefix_stage1[
            (triton.cdiv(bs * num_splits, _XCDS) * _XCDS * n_head_blocks,)
        ](
            q,
            k_buf,
            v_buf,
            float(sm_scale),
            float(k_scale),
            float(v_scale),
            block_tables,
            kv_lens,
            att_out,
            att_lse,
            bs,
            num_splits,
            q.stride(0),
            q.stride(1),
            k_buf.stride(0),
            v_buf.stride(0),
            k_buf.stride(1),
            v_buf.stride(1),
            block_tables.stride(0),
            att_out.stride(0),
            att_out.stride(1),
            att_out.stride(2),
            att_out.stride(3),
            att_lse.stride(0),
            att_lse.stride(1),
            att_lse.stride(2),
            H_Q=hq,
            L_EXT=l_pad,
            T=T,
            BLOCK_H=block_h,
            KV_GROUP_NUM=g,
            HEAD_DIM=d,
            BLOCK_D=block_d,
            BLOCK_N=_VERIFY_BLOCK_N,
            ENTRY=entry,
            N_HEAD_BLOCKS=n_head_blocks,
            XCDS=_XCDS,
            BS_PAD=triton.next_power_of_2(bs) if bs <= _LONGEST_FIRST_MAX_BS else 0,
            K_ROWS=not small,
            num_warps=min(_VERIFY_WARPS, max(1, block_h * l_pad // 16)),
            num_stages=2 if small else 1,
            waves_per_eu=0 if small else 2,
            matrix_instr_nonkdim=16,
        )
        _verify_combine_stage2[(bs, hq)](
            att_out,
            att_lse,
            q,
            k_ext,
            v_ext,
            o,
            float(sm_scale),
            kv_lens,
            num_splits,
            att_out.stride(0),
            att_out.stride(1),
            att_out.stride(2),
            att_out.stride(3),
            att_lse.stride(0),
            att_lse.stride(1),
            att_lse.stride(2),
            q.stride(0),
            q.stride(1),
            k_ext.stride(0),
            v_ext.stride(0),
            k_ext.stride(1),
            v_ext.stride(1),
            o.stride(0),
            o.stride(1),
            L_EXT=l_pad,
            T=T,
            HEAD_DIM=d,
            BLOCK_D=block_d,
            BLOCK_N=_VERIFY_BLOCK_N,
            KV_GROUP_NUM=g,
            CHUNK=_STAGE2_CHUNK,
            num_warps=4,
            num_stages=1,
        )
        return o


class DSparkDraftSplitKVFast:
    """Split-KV draft-block attention with its own partition (see module doc).

    ``pool_dot`` picks the prefix dots' dtype: the pool's or bf16. The fp32
    split scratch is ``(P + bs) * HQ * T * D`` floats (about 6 MB for Kimi-K3
    at TP8, T 5, bs 64), sized for ``max_bs`` at the first call. Captured
    graphs keep writing to the buffer they were captured with, so a larger
    (eager) batch allocates a new one and the old one is never freed.
    """

    name = "split_kv_fast"
    pool_dot = True
    #: (BLOCK_N, num_warps, num_stages, work items per CU and KV head)
    config = (_BLOCK_N, 1, 3, 4)

    def __init__(self, device, max_bs: int = 0):
        self.device = device
        self.cus = torch.cuda.get_device_properties(device).multi_processor_count
        self.max_bs = max_bs
        self._part_o: torch.Tensor | None = None
        self._part_ml: torch.Tensor | None = None
        self._retired = []

    @staticmethod
    def supports(
        num_q_heads: int, num_kv_heads: int, head_dim: int, block_len: int
    ) -> bool:
        if num_kv_heads <= 0 or num_q_heads % num_kv_heads:
            return False
        rh = block_len * (num_q_heads // num_kv_heads)
        return 1 <= rh <= 128 and _is_pow2(head_dim) and 16 <= head_dim <= 128

    def _scratch(self, P: int, bs: int, rows: int, d: int):
        need_o = (P + bs) * rows * d
        need_ml = (P + bs) * 2 * rows
        if (
            self._part_o is None
            or self._part_o.numel() < need_o
            or self._part_ml.numel() < need_ml
        ):
            if self._part_o is not None:
                self._retired.append((self._part_o, self._part_ml))
            n = P + max(bs, self.max_bs)
            self._part_o = torch.empty(
                n * rows * d, dtype=torch.float32, device=self.device
            )
            self._part_ml = torch.empty(
                n * 2 * rows, dtype=torch.float32, device=self.device
            )
        return self._part_o, self._part_ml

    def __call__(
        self,
        q: torch.Tensor,  # [bs * T, HQ, D], rows may be strided
        k_cache: torch.Tensor,  # [entries, E, HKV, D] contiguous
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,  # [bs, W] int32
        kv_lens: torch.Tensor,  # [bs] int32, block rows included
        o: torch.Tensor,  # [bs * T, HQ, D]
        sm_scale: float,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
        k_ext: torch.Tensor | None = None,  # [bs * T, HKV, D] block keys
        v_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """With ``k_ext``/``v_ext`` the block's T keys are read from them and
        the pool supplies ``[0, kv_lens - T)``; without, all ``kv_lens`` keys
        come from the pool."""
        bs = kv_lens.shape[0]
        hq, d = q.shape[1], q.shape[2]
        entry, hkv = k_cache.shape[1], k_cache.shape[2]
        k_buf = k_cache.view(-1, hkv, d)
        v_buf = v_cache.view(-1, hkv, d)
        T = q.shape[0] // bs
        g = hq // hkv
        block_n, warps, stages, per_cu = self.config
        P = max(1, per_cu * self.cus // hkv)
        part_o, part_ml = self._scratch(P, bs, hq * T, d)
        has_ext = k_ext is not None
        if not has_ext:
            k_ext = v_ext = q
        common = {
            "T": T,
            "HKV": hkv,
            "G": g,
            "D": d,
            "BLOCK_N": block_n,
            "MAX_SPLITS": _MAX_SPLITS,
            "BS_BLOCK": triton.next_power_of_2(bs),
            "KV_SUB": T if has_ext else 0,
        }
        _dspark_draft_attn_fwd[(triton.cdiv(P + bs, self.cus) * self.cus * hkv,)](
            q,
            k_buf,
            v_buf,
            block_tables,
            kv_lens,
            part_o,
            part_ml,
            float(sm_scale) * _LOG2E * float(k_scale),
            bs,
            P,
            q.stride(0),
            q.stride(1),
            k_buf.stride(0),
            v_buf.stride(0),
            block_tables.stride(0),
            RH_PAD=max(16, triton.next_power_of_2(T * g)),
            ENTRY=entry,
            CU_BLOCK=self.cus,
            POOL_DOT=self.pool_dot,
            num_warps=warps,
            num_stages=stages,
            **common,
        )
        _dspark_draft_attn_merge[(bs, hq * T)](
            part_o,
            part_ml,
            o,
            kv_lens,
            q,
            k_ext,
            v_ext,
            float(v_scale),
            float(sm_scale) * _LOG2E,
            bs,
            P,
            o.stride(0),
            o.stride(1),
            q.stride(0),
            q.stride(1),
            k_ext.stride(0),
            k_ext.stride(1),
            v_ext.stride(0),
            v_ext.stride(1),
            HAS_EXT=has_ext,
            T_PAD=max(2, triton.next_power_of_2(T)),
            num_warps=1,
            **common,
        )
        return o


class DSparkDraftSplitKVBf16(DSparkDraftSplitKVFast):
    """`DSparkDraftSplitKVFast` with bf16 prefix dots over any pool dtype."""

    name = "split_kv_bf16"
    pool_dot = False


class DSparkDraftUnifiedAttention:
    """aiter ``unified_attention`` (3D split-KV) on the folded draft block."""

    name = "aiter_ua"

    def __init__(self, device, max_bs: int = 0):
        from aiter.ops.triton.attention.unified_attention import unified_attention

        self.device = device
        self._ua = unified_attention
        self._scales = {}

    @staticmethod
    def supports(
        num_q_heads: int, num_kv_heads: int, head_dim: int, block_len: int
    ) -> bool:
        if num_kv_heads <= 0 or num_q_heads % num_kv_heads:
            return False
        return _is_pow2(head_dim) and head_dim <= 256

    def _scale(self, x: float) -> torch.Tensor:
        # Inside a capture this tensor would stay unwritten until that graph
        # replays, so callers that capture pass their own descales.
        t = self._scales.get(x)
        if t is None:
            t = torch.full((1,), float(x), dtype=torch.float32, device=self.device)
            self._scales[x] = t
        return t

    def __call__(
        self,
        q,
        k_cache,
        v_cache,
        block_tables,
        kv_lens,
        o,
        sm_scale,
        k_scale=1.0,
        v_scale=1.0,
        k_descale=None,
        v_descale=None,
        k_ext=None,
        v_ext=None,
    ):
        """``k_ext``/``v_ext`` are ignored: the block rows are read back out
        of the pool with the prefix."""
        bs = kv_lens.shape[0]
        hq, d = q.shape[1], q.shape[2]
        hkv = k_cache.shape[2]
        T = q.shape[0] // bs
        g = hq // hkv
        qf = q.view(bs, T, hkv, g, d).permute(0, 2, 1, 3, 4).reshape(bs, hkv * T * g, d)
        of = torch.empty_like(qf)
        self._ua(
            q=qf,
            k=k_cache,
            v=v_cache,
            out=of,
            cu_seqlens_q=torch.arange(bs + 1, dtype=torch.int32, device=q.device),
            max_seqlen_q=1,
            seqused_k=kv_lens,
            max_seqlen_k=block_tables.shape[1] * k_cache.shape[1],
            softmax_scale=sm_scale,
            causal=True,
            window_size=(-1, -1),
            block_table=block_tables,
            softcap=0,
            q_descale=None,
            k_descale=self._scale(k_scale) if k_descale is None else k_descale,
            v_descale=self._scale(v_scale) if v_descale is None else v_descale,
        )
        o.view(bs, T, hkv, g, d).copy_(of.view(bs, hkv, T, g, d).permute(0, 2, 1, 3, 4))
        return o


_IMPLS = {
    DSparkDraftSplitKV.name: DSparkDraftSplitKV,
    DSparkDraftSplitKVFast.name: DSparkDraftSplitKVFast,
    DSparkDraftSplitKVBf16.name: DSparkDraftSplitKVBf16,
    DSparkDraftUnifiedAttention.name: DSparkDraftUnifiedAttention,
}

MODES = tuple(_IMPLS)


def create_dspark_draft_attn(mode: str, device, max_bs: int = 0):
    """An implementation above by name. ``max_bs`` sizes buffers that must
    outlive CUDA-graph capture."""
    return _IMPLS[mode](device, max_bs=max_bs)

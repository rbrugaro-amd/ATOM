# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A draft's own-pool PAGE regions (Kimi-K3 GQA DSpark drafter) from a
PP x TP1 x DCP1 producer to a TP x DCP consumer: placement by role,
geometry checks, and the RDMA descriptors, against a brute-force model of
both pools' byte layouts."""

import numpy as np
import pytest

from atom.kv_transfer.disaggregation.draft_page_transfer import (
    ConsumerDraftSlice,
    DraftPageGeometry,
    consumer_draft_slice,
    draft_page_descriptors,
    is_draft_page_role,
    place_draft_pages_by_role,
    relayout_needed,
)
from atom.kv_transfer.disaggregation.types import (
    KVTransferRegion,
    KVTransferTensors,
    PageRegion,
)

# RadixArk/Kimi-K3-DSpark: 16 KV heads x 64, fp8 pool, scheduler block 128.
BLOCK, HEADS, HEAD_DIM, ITEM = 128, 16, 64, 1
HEAD_BYTES = HEAD_DIM * ITEM
PRODUCER_BPB = BLOCK * HEADS * HEAD_BYTES  # 131,072, as the PP8xTP1 prefill logs

MLA_ROLES = ["mla.kv"] * 24
DRAFT_ROLES = [f"draft.{f}.layer_{i}" for f in ("k", "v") for i in range(5)]
CONSUMER_ROLES = MLA_ROLES + DRAFT_ROLES  # 34 regions, the RadixArk decode's


def test_role_prefix():
    assert is_draft_page_role("draft.k.layer_0")
    assert is_draft_page_role("draft.v.layer_4")
    assert not is_draft_page_role("mla.kv")
    assert not is_draft_page_role("mla.draft.kv")
    assert not is_draft_page_role(None)


def test_geometry_from_page():
    geo = DraftPageGeometry.from_page(BLOCK, PRODUCER_BPB, (1, HEADS))
    assert (geo.block_size, geo.heads, geo.head_bytes) == (BLOCK, HEADS, HEAD_BYTES)
    assert geo.token_bytes == HEADS * HEAD_BYTES
    assert geo.block_bytes == PRODUCER_BPB
    with pytest.raises(ValueError, match="no head runs"):
        DraftPageGeometry.from_page(BLOCK, PRODUCER_BPB, None)
    with pytest.raises(ValueError, match="blocks an entry"):
        # A DCP-8 producer's entry: eight blocks, not one.
        DraftPageGeometry.from_page(BLOCK, PRODUCER_BPB, (8, 2))
    with pytest.raises(ValueError, match="not 128 tokens"):
        DraftPageGeometry.from_page(BLOCK, PRODUCER_BPB + 1, (1, HEADS))


@pytest.mark.parametrize(
    ("tp", "rank", "dcp", "first", "count"),
    [
        (1, 0, 1, 0, 16),  # same geometry: whole blocks
        (8, 0, 8, 0, 2),  # RadixArk decode, TP8 x DCP8
        (8, 3, 8, 6, 2),
        (8, 7, 8, 14, 2),
        (8, 5, 1, 10, 2),  # TP8 without DCP
        (1, 0, 8, 0, 16),  # DCP without TP
        (4, 1, 8, 4, 4),
    ],
)
def test_consumer_slice_geometry(tp, rank, dcp, first, count):
    geo = DraftPageGeometry(BLOCK, HEADS, HEAD_BYTES)
    bpb = BLOCK * dcp * count * HEAD_BYTES
    cut = consumer_draft_slice(
        geo, consumer_bpb=bpb, consumer_tp=tp, consumer_tp_rank=rank, consumer_dcp=dcp
    )
    assert cut == ConsumerDraftSlice(first, count, BLOCK * dcp, bpb)
    assert cut.token_bytes == count * HEAD_BYTES


def test_consumer_slice_tp8_dcp8_matches_logged_width():
    # The RadixArk TP8xDCP8 decode logs 131,072 B per draft row per block --
    # the same number as the TP1xDCP1 producer, in another shape (2 heads x
    # 1,024 tokens vs 16 heads x 128 tokens). Both must be accepted...
    geo = DraftPageGeometry.from_page(BLOCK, PRODUCER_BPB, (1, HEADS))
    cut = consumer_draft_slice(
        geo, consumer_bpb=131_072, consumer_tp=8, consumer_tp_rank=2, consumer_dcp=8
    )
    assert (cut.first_head, cut.heads, cut.entry_tokens) == (4, 2, 1024)
    # ...and the equal widths must not pass as a whole-block copy: at TP8 and
    # DCP1 the consumer's row is 16,384 B, so 131,072 is a mismatch there.
    with pytest.raises(ValueError, match="should hold 128 tokens x 2 heads"):
        consumer_draft_slice(
            geo, consumer_bpb=131_072, consumer_tp=8, consumer_tp_rank=2, consumer_dcp=1
        )


def test_consumer_slice_refusals():
    geo = DraftPageGeometry(BLOCK, HEADS, HEAD_BYTES)
    with pytest.raises(ValueError, match="not a valid geometry"):
        consumer_draft_slice(
            geo, consumer_bpb=1, consumer_tp=8, consumer_tp_rank=8, consumer_dcp=8
        )
    with pytest.raises(ValueError, match="cannot be re-cut"):
        consumer_draft_slice(
            geo,
            consumer_bpb=PRODUCER_BPB,
            consumer_tp=8,
            consumer_tp_rank=0,
            consumer_dcp=1,
            producer_tp=2,
        )
    # A TP-sharded producer at the consumer's TP: the shards coincide.
    cut = consumer_draft_slice(
        geo,
        consumer_bpb=PRODUCER_BPB * 8,
        consumer_tp=8,
        consumer_tp_rank=3,
        consumer_dcp=8,
        producer_tp=8,
        producer_tp_rank=3,
    )
    assert (cut.first_head, cut.heads) == (0, HEADS)


def test_consumer_slice_replicated_heads():
    # Fewer heads than ranks: `kv_heads_of_rank` replicates one head per rank.
    geo = DraftPageGeometry(BLOCK, 4, HEAD_BYTES)
    cut = consumer_draft_slice(
        geo,
        consumer_bpb=BLOCK * HEAD_BYTES,
        consumer_tp=8,
        consumer_tp_rank=5,
        consumer_dcp=1,
    )
    assert (cut.first_head, cut.heads) == (2, 1)


def _producer_pool(num_blocks: int) -> np.ndarray:
    """One draft row of a producer pool, one int64 per byte, every byte its
    own (block, token, head, byte) so a misplaced copy cannot pass."""
    return np.arange(num_blocks * PRODUCER_BPB, dtype=np.int64).reshape(
        num_blocks, BLOCK, HEADS, HEAD_BYTES
    )


def _apply(descriptors, src_flat: np.ndarray, dst_flat: np.ndarray, src_base, dst_base):
    srcs, dsts, lens = descriptors
    assert srcs.dtype == dsts.dtype == lens.dtype == np.int64
    assert srcs.shape == dsts.shape == lens.shape
    touched = np.zeros(dst_flat.size, dtype=bool)
    for s, d, n in zip(srcs.tolist(), dsts.tolist(), lens.tolist()):
        s -= src_base
        d -= dst_base
        assert 0 <= s and s + n <= src_flat.size, "source out of its region"
        assert 0 <= d and d + n <= dst_flat.size, "destination out of its region"
        assert not touched[d : d + n].any(), "destination byte written twice"
        touched[d : d + n] = True
        dst_flat[d : d + n] = src_flat[s : s + n]
    return touched


@pytest.mark.parametrize(
    ("tp", "rank", "dcp"),
    [(1, 0, 1), (8, 0, 8), (8, 3, 8), (8, 7, 8), (8, 5, 1), (1, 0, 8), (4, 1, 8)],
)
@pytest.mark.parametrize("num_src_blocks", [1, 7, 8, 11, 16])
def test_descriptors_against_brute_force(tp, rank, dcp, num_src_blocks):
    geo = DraftPageGeometry(BLOCK, HEADS, HEAD_BYTES)
    first, count = (0, HEADS) if tp == 1 else (rank * (HEADS // tp), HEADS // tp)
    entry_tokens = BLOCK * dcp
    consumer_bpb = entry_tokens * count * HEAD_BYTES
    cut = consumer_draft_slice(
        geo,
        consumer_bpb=consumer_bpb,
        consumer_tp=tp,
        consumer_tp_rank=rank,
        consumer_dcp=dcp,
    )

    rng = np.random.default_rng(num_src_blocks * 131 + tp * 7 + rank + dcp)
    src_ids = rng.permutation(40)[:num_src_blocks]
    num_dst = -(-num_src_blocks // dcp)
    dst_ids = rng.permutation(30)[:num_dst]
    src_base, dst_base = 0x1000_0000, 0x7000_0000

    producer = _producer_pool(40)
    consumer = np.full((30, entry_tokens, count, HEAD_BYTES), -1, dtype=np.int64)
    descriptors = draft_page_descriptors(
        geo, cut, src_ids, dst_ids, src_base=src_base, dst_base=dst_base
    )
    srcs, _dsts, lens = descriptors
    if count == HEADS:
        assert srcs.size == num_src_blocks and (lens == PRODUCER_BPB).all()
    else:
        assert srcs.size == num_src_blocks * BLOCK
        assert (lens == count * HEAD_BYTES).all()
    touched = _apply(
        descriptors, producer.ravel(), consumer.reshape(-1), src_base, dst_base
    )
    assert touched.sum() == num_src_blocks * BLOCK * count * HEAD_BYTES

    # The consumer's reader: token p of the request is at offset
    # p % entry_tokens of entry block_table[p // entry_tokens]
    # (`slot_mapping(positions, ..., entry_tokens)` in kimi_mla_gdn_attn.py),
    # holding this rank's heads [first, first + count).
    for p in range(num_src_blocks * BLOCK):
        src_block, src_token = divmod(p, BLOCK)
        entry, offset = divmod(p, entry_tokens)
        np.testing.assert_array_equal(
            consumer[dst_ids[entry], offset],
            producer[src_ids[src_block], src_token, first : first + count],
        )
    # Nothing past the source end was written.
    written = consumer != -1
    assert written.sum() == num_src_blocks * BLOCK * count * HEAD_BYTES


def test_descriptors_refuse_wrong_destination_count():
    geo = DraftPageGeometry(BLOCK, HEADS, HEAD_BYTES)
    cut = consumer_draft_slice(
        geo, consumer_bpb=131_072, consumer_tp=8, consumer_tp_rank=0, consumer_dcp=8
    )
    with pytest.raises(ValueError, match="need 2 consumer entries"):
        draft_page_descriptors(geo, cut, list(range(9)), [0])
    with pytest.raises(ValueError, match="need 1 consumer entries"):
        draft_page_descriptors(geo, cut, list(range(8)), [0, 1])


def test_descriptors_match_mla_skip_factor_contract():
    # `_execute_transfer` admits `len(dst) == ceil(len(src) / skip)` with skip
    # = consumer DCP; the draft's entries follow the same count.
    geo = DraftPageGeometry(BLOCK, HEADS, HEAD_BYTES)
    cut = consumer_draft_slice(
        geo, consumer_bpb=131_072, consumer_tp=8, consumer_tp_rank=1, consumer_dcp=8
    )
    for n in range(1, 25):
        dst = list(range(-(-n // 8)))
        srcs, _dsts, _lens = draft_page_descriptors(geo, cut, list(range(n)), dst)
        assert srcs.size == n * BLOCK


def test_place_by_role_resolves_unplaced_draft_rows():
    # The last PP stage: two MLA rows placed by layer, ten draft rows unplaced.
    local_roles = ["mla.kv", "mla.kv"] + DRAFT_ROLES
    indices = [20, 23] + [None] * 10
    placed = place_draft_pages_by_role(indices, local_roles, CONSUMER_ROLES)
    assert placed == [20, 23] + list(range(24, 34))
    # Already-complete maps pass through untouched, even without roles.
    assert place_draft_pages_by_role([3, 1], ["mla.kv", "mla.kv"], None) == [3, 1]


def test_place_by_role_refusals():
    local_roles = ["mla.kv", "draft.k.layer_0"]
    with pytest.raises(ValueError, match="names no region roles"):
        place_draft_pages_by_role([0, None], local_roles, None)
    with pytest.raises(ValueError, match="has no region for 'draft.k.layer_0'"):
        # An MLA-drafter consumer (29 regions, no own-pool rows).
        place_draft_pages_by_role([0, None], local_roles, MLA_ROLES + ["mla.kv"] * 5)
    with pytest.raises(ValueError, match="not a draft's own-pool region"):
        place_draft_pages_by_role([None, 24], local_roles, CONSUMER_ROLES)
    with pytest.raises(ValueError, match="publishes 'draft.k.layer_0' twice"):
        place_draft_pages_by_role(
            [0, None], local_roles, CONSUMER_ROLES + ["draft.k.layer_0"]
        )
    with pytest.raises(ValueError, match="already the target"):
        place_draft_pages_by_role([24, None], local_roles, CONSUMER_ROLES)
    with pytest.raises(ValueError, match="2 consumer indices for 1 regions"):
        place_draft_pages_by_role([0, None], ["mla.kv"], CONSUMER_ROLES)


def _page(base: int, unit: int, blocks: int, role: str, runs=None) -> PageRegion:
    return PageRegion(
        region=KVTransferRegion(
            base_addr=base,
            total_bytes=unit * blocks,
            unit_bytes=unit,
            semantic_role=role,
        ),
        head_major_runs=runs,
    )


def test_merge_pages_extends_placed_map():
    # What the last PP stage builds: the K3 backend's MLA rows, placed, then
    # `ModelRunner` merges the draft builder's pages.
    target = KVTransferTensors(
        pages=[_page(0x100, 73_728, 4, "mla.kv"), _page(0x200, 73_728, 4, "mla.kv")],
        block_region_consumer_indices=[20, 23],
    )
    draft = KVTransferTensors(
        pages=[
            _page(0x300 + i * 0x100, PRODUCER_BPB, 4, role, runs=(1, HEADS))
            for i, role in enumerate(DRAFT_ROLES)
        ],
        tp_replication_factor=1,
    )
    target.merge_pages(draft)
    assert len(target.pages) == 12
    assert target.block_region_consumer_indices == [20, 23] + [None] * 10
    # Nothing to resolve by role here if the draft placed its own.
    target = KVTransferTensors(
        pages=[_page(0x100, 73_728, 4, "mla.kv")],
        block_region_consumer_indices=[20],
    )
    placed = KVTransferTensors(
        pages=[_page(0x300, PRODUCER_BPB, 4, "draft.k.layer_0", runs=(1, HEADS))],
        block_region_consumer_indices=[24],
    )
    target.merge_pages(placed)
    assert target.block_region_consumer_indices == [20, 24]


def test_merge_pages_without_placement_stays_unplaced():
    # PP=1: no map on either side, the connector's group-major inference.
    target = KVTransferTensors(pages=[_page(0x100, 73_728, 4, "mla.kv")])
    target.merge_pages(
        KVTransferTensors(pages=[_page(0x300, PRODUCER_BPB, 4, "draft.k.layer_0")])
    )
    assert target.block_region_consumer_indices is None
    assert len(target.pages) == 2


def test_merge_pages_refuses_short_draft_map():
    target = KVTransferTensors(
        pages=[_page(0x100, 73_728, 4, "mla.kv")], block_region_consumer_indices=[0]
    )
    bad = KVTransferTensors(
        pages=[
            _page(0x300, PRODUCER_BPB, 4, "draft.k.layer_0"),
            _page(0x400, PRODUCER_BPB, 4, "draft.v.layer_0"),
        ],
        block_region_consumer_indices=[24],
    )
    with pytest.raises(ValueError, match="must match the merged pages"):
        target.merge_pages(bad)


def test_end_to_end_last_stage_plan():
    """The connector's explicit-indices plan for one write request, as
    `_block_plan` + the Phase-1 loop compose these helpers: a PP8xTP1 last
    stage (2 MLA rows + 10 draft rows) serving consumer rank 3 of a TP8xDCP8
    decode with 34 regions."""
    local_roles = ["mla.kv", "mla.kv"] + DRAFT_ROLES
    local_bpb = [73_728] * 2 + [PRODUCER_BPB] * 10
    runs = [None] * 2 + [(1, HEADS)] * 10
    consumer_bpb = [73_728] * 24 + [131_072] * 10
    cmap = place_draft_pages_by_role(
        [20, 23] + [None] * 10, local_roles, CONSUMER_ROLES
    )
    assert all(CONSUMER_ROLES[c] == r for c, r in zip(cmap, local_roles))
    src_ids, dst_ids = list(range(100, 117)), [5, 9, 2]
    total = 0
    for i, c in enumerate(cmap):
        if not is_draft_page_role(local_roles[i]):
            assert consumer_bpb[c] == local_bpb[i]  # the existing check
            continue
        geo = DraftPageGeometry.from_page(BLOCK, local_bpb[i], runs[i])
        cut = consumer_draft_slice(
            geo,
            consumer_bpb=consumer_bpb[c],
            consumer_tp=8,
            consumer_tp_rank=3,
            consumer_dcp=8,
        )
        _srcs, _dsts, lens = draft_page_descriptors(geo, cut, src_ids, dst_ids)
        total += int(lens.sum())
    # Every token of every source block, this rank's 2 of 16 heads, 10 rows.
    assert total == 10 * 17 * BLOCK * 2 * HEAD_BYTES


# ---- review round (2026-11-21) ----


def test_try_from_page_tolerates_an_unrelayable_pool():
    # A TP8xDCP8 producer's draft pool (8 blocks an entry, 2 heads a rank)
    # must register: a consumer of the same TP and DCP takes it by whole-block
    # copy, as the symmetric 1P1D pairing does today. Only the relayout is
    # unavailable, and only a consumer of another geometry asks for it.
    geo, why = DraftPageGeometry.try_from_page(BLOCK, 131_072, (8, 2))
    assert geo is None and "8 blocks an entry" in why
    geo, why = DraftPageGeometry.try_from_page(BLOCK, PRODUCER_BPB, (1, HEADS))
    assert why is None and geo == DraftPageGeometry(BLOCK, HEADS, HEAD_BYTES)


@pytest.mark.parametrize(
    ("ptp", "pdcp", "ctp", "cdcp", "needed"),
    [
        (1, 1, 8, 8, True),  # the PP8xTP1 producer -> RadixArk decode
        (1, 1, 1, 1, False),  # PP x TP1 -> a TP1 decode: whole blocks
        (8, 8, 8, 8, False),  # symmetric 1P1D: whole blocks, as today
        (8, 1, 8, 8, True),  # TP8 producer without DCP -> DCP8 decode
        (1, 1, 8, 1, True),
    ],
)
def test_relayout_needed(ptp, pdcp, ctp, cdcp, needed):
    assert relayout_needed(ptp, pdcp, ctp, cdcp) is needed


def test_tp_sharded_producer_serves_only_its_own_consumer_rank():
    # Producer TP == consumer TP: the shards coincide rank for rank, so
    # producer rank 3 must not answer consumer rank 5's write request.
    geo = DraftPageGeometry(BLOCK, 2, HEAD_BYTES)  # this rank's 2 of 16 heads
    cut = consumer_draft_slice(
        geo,
        consumer_bpb=BLOCK * 8 * 2 * HEAD_BYTES,
        consumer_tp=8,
        consumer_tp_rank=3,
        consumer_dcp=8,
        producer_tp=8,
        producer_tp_rank=3,
    )
    assert (cut.first_head, cut.heads, cut.entry_tokens) == (0, 2, 1024)
    with pytest.raises(ValueError, match="not of rank 5"):
        consumer_draft_slice(
            geo,
            consumer_bpb=BLOCK * 8 * 2 * HEAD_BYTES,
            consumer_tp=8,
            consumer_tp_rank=5,
            consumer_dcp=8,
            producer_tp=8,
            producer_tp_rank=3,
        )


def test_chunked_slices_compose_to_the_whole_transfer():
    # `_execute_chunked_transfer` sends `wait_chunk` slices of the source
    # table whose boundaries are multiples of the skip factor (= dcp) except
    # the tail, with the matching slice of the destination entries. The
    # descriptors of the chunks must be exactly those of the whole request.
    geo = DraftPageGeometry(BLOCK, HEADS, HEAD_BYTES)
    cut = consumer_draft_slice(
        geo, consumer_bpb=131_072, consumer_tp=8, consumer_tp_rank=6, consumer_dcp=8
    )
    src = list(range(200, 200 + 21))  # 21 blocks: 2 full entries + 5
    dst = [7, 3, 11]
    whole = draft_page_descriptors(geo, cut, src, dst)
    pieces = []
    for lo, hi in [(0, 8), (8, 16), (16, 21)]:
        pieces.append(
            draft_page_descriptors(geo, cut, src[lo:hi], dst[lo // 8 : -(-hi // 8)])
        )
    for w, parts in zip(whole, zip(*pieces)):
        np.testing.assert_array_equal(w, np.concatenate(parts))
    # A chunk that is not entry-aligned (what `wait_chunk` never yields) is
    # refused by the entry count rather than written at the wrong offset...
    with pytest.raises(ValueError, match="need 2 consumer entries"):
        draft_page_descriptors(geo, cut, src[3:16], dst[0:1])
    # ...except when its length happens to fit: the caller's alignment
    # contract (`off * dcp` prefix skip, `wait_chunk` boundaries) is what
    # keeps `j % dcp` the entry sub-offset. Documented, not detectable here.
    misaligned = draft_page_descriptors(geo, cut, src[3:11], dst[0:1])
    assert misaligned[0].size == 8 * BLOCK


def test_mla_drafter_rows_are_not_draft_pages():
    # Inferact's MLA drafter shares the target pool: its 5 rows are `mla.kv`
    # (aiter_mla.py collapses every `kv.*` row onto MLA_KV_ROLE) and placed
    # by `_pp_consumer_region_indices` at 24..28, so nothing here engages:
    # no draft regions, a complete map, and the existing role/width checks.
    last_stage_roles = ["mla.kv"] * 7
    assert not any(is_draft_page_role(r) for r in last_stage_roles)
    cmap = [20, 23, 24, 25, 26, 27, 28]
    assert place_draft_pages_by_role(cmap, last_stage_roles, None) == cmap
    # Crossed drafters fail closed per transfer: an MLA-drafter producer onto
    # a GQA-drafter consumer trips the role check at 24..28 (`mla.kv` vs
    # `draft.k.layer_0`), a GQA-drafter producer onto an MLA-drafter consumer
    # finds no `draft.*` role to place by.
    assert CONSUMER_ROLES[24] != "mla.kv"
    with pytest.raises(ValueError, match="has no region for 'draft.k.layer_0'"):
        place_draft_pages_by_role(
            [20, 23] + [None] * 10,
            ["mla.kv", "mla.kv"] + DRAFT_ROLES,
            MLA_ROLES * 1 + ["mla.kv"] * 5,
        )


def test_same_geometry_consumer_keeps_the_width_equality():
    # A consumer at the producer's own TP and DCP holds each draft block in
    # the producer's shape: no relayout, and the plain byte-width equality
    # (`_block_plan`'s existing check) is the right test. The geometry check
    # agrees with it when asked.
    geo = DraftPageGeometry(BLOCK, HEADS, HEAD_BYTES)
    assert not relayout_needed(1, 1, 1, 1)
    cut = consumer_draft_slice(
        geo,
        consumer_bpb=PRODUCER_BPB,
        consumer_tp=1,
        consumer_tp_rank=0,
        consumer_dcp=1,
    )
    srcs, dsts, lens = draft_page_descriptors(geo, cut, [4, 9], [1, 2], 0, 0)
    np.testing.assert_array_equal(srcs, np.array([4, 9]) * PRODUCER_BPB)
    np.testing.assert_array_equal(dsts, np.array([1, 2]) * PRODUCER_BPB)
    assert (lens == PRODUCER_BPB).all()

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Where a draft model's own-pool PAGE regions land on a P/D consumer.

A draft that declares a `DraftKvPoolSpec` (Kimi-K3's GQA DSpark drafter)
caches into an `MhaKvPool` of its own, appended after the target's regions by
`KVTransferTensors.merge_pages`. That pool is built per rank at the rank's
share of the draft's KV heads (`MhaKvPool.from_hf_config`, `world_size` = TP)
and, outside the DCP group, at `blocks_per_entry = dcp`: one entry per
scheduler block id holding every position the id covers, in FLASH order
`[entry_tokens, heads, head_dim]`, written through `slot_mapping(positions,
..., entry_tokens)` so token `p` of a request sits at offset `p %
entry_tokens` of entry `block_table[p // entry_tokens]`.

So a PP8xTP1 producer (16 heads, 128 tokens an entry) and a TP8xDCP8 consumer
(2 heads a rank, 1,024 tokens an entry) hold the same bytes per block --
131,072 -- in different shapes, and neither the whole-block copy nor the MLA
token relayout (`_dcp_token_descriptors`, DCP-filtered, one head run) moves
them right. This module computes the descriptors that do, and the placement
of such regions in the consumer's region list, with no torch so it can be
checked on a CPU.

Consumer entry for the producer's `j`-th source block of a request: entry
`dst_block_ids[j // dcp]`, tokens `(j % dcp) * block_size ...`; the consumer
rank's heads are `kv_heads_of_rank(tp_rank, tp, heads)` of each token's run.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from atom.kv_transfer.disaggregation.sharded_transfer import kv_heads_of_rank

#: `MhaKvPool.transfer_pages(namespace="draft", role_prefix="draft", ...)`
#: names a draft's own-pool regions `draft.<k|v>.layer_<row>`.
DRAFT_PAGE_ROLE_PREFIX = "draft."


def is_draft_page_role(role: str | None) -> bool:
    """Whether a PAGE region is a draft's own-pool K or V row."""
    return role is not None and role.startswith(DRAFT_PAGE_ROLE_PREFIX)


@dataclass(frozen=True)
class DraftPageGeometry:
    """One producer draft PAGE region: `block_size` tokens an entry, each
    token `heads` runs of `head_bytes`, FLASH (token-major) order."""

    block_size: int
    heads: int
    head_bytes: int

    @property
    def token_bytes(self) -> int:
        return self.heads * self.head_bytes

    @property
    def block_bytes(self) -> int:
        return self.block_size * self.token_bytes

    @classmethod
    def from_page(
        cls, block_size: int, bpb: int, head_major_runs: tuple[int, int] | None
    ) -> DraftPageGeometry:
        """From what `transfer_pages` publishes: `head_major_runs` is
        `(entry_tokens // page, heads)`, one run per page (the pool's block)
        of `heads` heads. A producer entry wider than its block (a DCP
        producer) is refused: its tokens would not be a block's."""
        if head_major_runs is None:
            raise ValueError("a draft PAGE region publishes no head runs")
        runs, heads = head_major_runs
        if runs != 1:
            raise ValueError(
                f"a draft PAGE region holds {runs} blocks an entry; only a "
                "producer at one block an entry (DCP 1) can be relayed"
            )
        if heads <= 0 or block_size <= 0 or bpb % (block_size * heads):
            raise ValueError(
                f"{bpb} B a block is not {block_size} tokens of {heads} heads"
            )
        return cls(block_size, heads, bpb // (block_size * heads))

    @classmethod
    def try_from_page(
        cls, block_size: int, bpb: int, head_major_runs: tuple[int, int] | None
    ) -> tuple[DraftPageGeometry | None, str | None]:
        """`from_page`, or `(None, why)` for a region that can only be copied
        whole to a consumer of this producer's own geometry (a DCP producer's
        pool, say). Registration must not refuse such a pool: a symmetric
        TP8xDCP8 pair serves it today by whole-block copy, and the relayout is
        only needed -- and only then checked -- when the two geometries differ
        (`relayout_needed`)."""
        try:
            return cls.from_page(block_size, bpb, head_major_runs), None
        except ValueError as e:
            return None, str(e)


def relayout_needed(
    producer_tp: int, producer_dcp: int, consumer_tp: int, consumer_dcp: int
) -> bool:
    """Whether a draft own-pool region needs `draft_page_descriptors` rather
    than the whole-block copy: the pool is sharded by head over TP and spans
    `block_size * dcp` tokens an entry, so a consumer at the producer's own TP
    and DCP holds each block in the producer's shape (and the existing
    byte-width equality check is then the right one), any other does not."""
    return (consumer_tp, consumer_dcp) != (producer_tp, producer_dcp)


@dataclass(frozen=True)
class ConsumerDraftSlice:
    """What one consumer rank holds of a producer draft PAGE region."""

    first_head: int
    heads: int
    entry_tokens: int
    entry_bytes: int

    @property
    def token_bytes(self) -> int:
        return self.entry_bytes // self.entry_tokens


def consumer_draft_slice(
    geo: DraftPageGeometry,
    *,
    consumer_bpb: int,
    consumer_tp: int,
    consumer_tp_rank: int,
    consumer_dcp: int,
    producer_tp: int = 1,
    producer_tp_rank: int = 0,
    label: str = "draft page",
) -> ConsumerDraftSlice:
    """The consumer rank's heads and entry of a producer draft region, checked
    against the width the consumer published for it.

    The draft is sharded by KV head over TP (`MhaKvPool.from_hf_config`, the
    contiguous head blocks `QKVParallelLinear` loads: rank `r` holds heads
    `[r * heads / tp, (r + 1) * heads / tp)`) and an entry spans `block_size *
    dcp` tokens (`DraftKvPoolSpec.pool_kwargs`), so consumer rank `r` of `tp`
    holds `kv_heads_of_rank(r, tp, heads)` of every token, `block_size * dcp`
    tokens an entry. A TP-sharded producer is taken only at the consumer's TP
    and only by the consumer rank of the same index, where the two shards
    coincide.
    """
    if consumer_tp < 1 or consumer_dcp < 1 or not 0 <= consumer_tp_rank < consumer_tp:
        raise ValueError(
            f"{label}: consumer TP {consumer_tp} rank {consumer_tp_rank} "
            f"DCP {consumer_dcp} is not a valid geometry"
        )
    if producer_tp == 1:
        first, count = kv_heads_of_rank(consumer_tp_rank, consumer_tp, geo.heads)
    elif consumer_tp == producer_tp:
        if consumer_tp_rank != producer_tp_rank:
            raise ValueError(
                f"{label}: producer rank {producer_tp_rank} holds the heads of "
                f"consumer rank {producer_tp_rank}, not of rank {consumer_tp_rank}"
            )
        first, count = 0, geo.heads
    else:
        raise ValueError(
            f"{label}: a TP {producer_tp} producer holds a head shard of its "
            f"draft, which cannot be re-cut for a TP {consumer_tp} consumer"
        )
    entry_tokens = geo.block_size * consumer_dcp
    expected = entry_tokens * count * geo.head_bytes
    if consumer_bpb != expected:
        raise ValueError(
            f"{label}: consumer rank {consumer_tp_rank}/{consumer_tp} at DCP "
            f"{consumer_dcp} should hold {entry_tokens} tokens x {count} heads "
            f"x {geo.head_bytes} B = {expected} B a block, but publishes "
            f"{consumer_bpb} B"
        )
    return ConsumerDraftSlice(first, count, entry_tokens, expected)


def draft_page_descriptors(
    geo: DraftPageGeometry,
    cut: ConsumerDraftSlice,
    src_block_ids: Sequence[int],
    dst_block_ids: Sequence[int],
    src_base: int = 0,
    dst_base: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RDMA `(src, dst, len)` descriptors moving one draft PAGE region.

    Source block `j` of the request fills tokens `[(j % dcp) * block_size,
    +block_size)` of consumer entry `dst_block_ids[j // dcp]`, the natural
    position order the consumer's `slot_mapping(..., entry_tokens)` writes.
    With every head on both ends a block is one contiguous run at each; a
    head cut is one descriptor per token, as the strides differ.
    """
    src_ids = np.asarray(src_block_ids, dtype=np.int64)
    dst_ids = np.asarray(dst_block_ids, dtype=np.int64)
    if src_ids.ndim != 1 or dst_ids.ndim != 1:
        raise ValueError("block ids must be one-dimensional")
    dcp = cut.entry_tokens // geo.block_size
    if dcp * geo.block_size != cut.entry_tokens:
        raise ValueError(
            f"consumer entry of {cut.entry_tokens} tokens is not whole "
            f"{geo.block_size}-token blocks"
        )
    if dst_ids.size != -(-src_ids.size // dcp):
        raise ValueError(
            f"{src_ids.size} source blocks need {-(-src_ids.size // dcp)} "
            f"consumer entries of {dcp} blocks, got {dst_ids.size}"
        )
    ordinal = np.arange(src_ids.size, dtype=np.int64)
    entry = dst_ids[ordinal // dcp]
    sub = ordinal % dcp
    width = cut.heads * geo.head_bytes
    if cut.heads == geo.heads:
        srcs = src_base + src_ids * geo.block_bytes
        dsts = dst_base + entry * cut.entry_bytes + sub * geo.block_bytes
        lens = np.full(src_ids.size, geo.block_bytes, dtype=np.int64)
        return srcs, dsts, lens
    token = np.arange(geo.block_size, dtype=np.int64)
    srcs = (
        src_base
        + (src_ids * geo.block_bytes)[:, None]
        + token[None, :] * geo.token_bytes
        + cut.first_head * geo.head_bytes
    )
    dsts = (
        dst_base
        + (entry * cut.entry_bytes)[:, None]
        + (sub[:, None] * geo.block_size + token[None, :]) * width
    )
    lens = np.full(srcs.size, width, dtype=np.int64)
    return srcs.ravel(), dsts.ravel(), lens


def place_draft_pages_by_role(
    indices: Sequence[int | None],
    local_roles: Sequence[str | None],
    consumer_roles: Sequence[str | None] | None,
) -> list[int]:
    """Resolve the `None` entries of a consumer region map by role.

    A PP stage's backend places its own rows (`block_region_consumer_indices`)
    before a draft's pool is merged after them; `merge_pages` pads the map
    with `None` for those. Each is placed at the consumer region of the same
    `draft.*` role, which the consumer sends with every write request.
    """
    if len(indices) != len(local_roles):
        raise ValueError(
            f"{len(indices)} consumer indices for {len(local_roles)} regions"
        )
    if all(c is not None for c in indices):
        return list(indices)
    if consumer_roles is None:
        raise ValueError(
            "the consumer names no region roles, which placing a draft's "
            "own-pool regions needs"
        )
    where: dict[str, int] = {}
    for c, role in enumerate(consumer_roles):
        if is_draft_page_role(role):
            if role in where:
                raise ValueError(f"the consumer publishes {role!r} twice")
            where[role] = c
    taken = {c for c in indices if c is not None}
    placed: list[int] = []
    for i, (c, role) in enumerate(zip(indices, local_roles)):
        if c is None:
            if not is_draft_page_role(role):
                raise ValueError(
                    f"local region {i} ({role!r}) has no consumer index and is "
                    "not a draft's own-pool region"
                )
            c = where.get(role)
            if c is None:
                raise ValueError(
                    f"the consumer has no region for {role!r}; its drafter has "
                    "no pool of its own, or a different one"
                )
            if c in taken:
                raise ValueError(
                    f"consumer region {c} ({role!r}) is already the target of "
                    "another local region"
                )
            taken.add(c)
        placed.append(c)
    return placed

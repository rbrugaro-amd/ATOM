# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TP row sharding shared by residual and model-tail paths."""

import torch
from aiter.dist.parallel_state import get_tp_group

from atom.distributed.tp_row_comm import (
    SITE_RESIDUAL,
    as_words,
    from_words,
    pad_rows,
    row_tail_comm,
)

# Kept under its old name for the callers that import it from here.
_pad_rows = pad_rows


class TpRowShard:
    """Shard rows across TP ranks, gather rows, or scatter partial sums.

    Pad to a multiple of the TP size and drop padded rows on gather.
    Per-token work runs locally; consumers needing every row gather first.

    With `row_tail`, the gathers and scatters take the backend
    `ATOM_K3_ROW_TAIL_COMM` picks (`tp_row_comm.RowComm`, aiter's intranode
    collectives); otherwise, or with that unset, the group's direct NCCL path.
    """

    def __init__(
        self, num_tokens: int, tp_size: int, tp_rank: int, row_tail: bool = False
    ) -> None:
        self.num_tokens = num_tokens
        self.chunk = -(-num_tokens // tp_size)
        self.pad = self.chunk * tp_size - num_tokens
        self.start = tp_rank * self.chunk
        self.group = get_tp_group()
        self.comm = row_tail_comm(self.group) if row_tail else None

    def shard(self, x: torch.Tensor) -> torch.Tensor:
        """Replicated `[T, ...]` -> this rank's rows (a view unless padded).

        Only the local rows are padded, never the whole replicated tensor."""
        rows = x[self.start : self.start + self.chunk]
        return pad_rows(rows, self.chunk - rows.shape[0])

    @property
    def real_rows(self) -> int:
        """How many of this rank's `chunk` rows are real tokens, not padding."""
        return max(0, min(self.chunk, self.num_tokens - self.start))

    def place(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's `[chunk, ...]` rows -> a `[T, ...]` tensor holding them
        at their own rows, without a collective: the other ranks' rows are
        left unwritten, so only this rank's rows may be read back."""
        out = x.new_empty((self.num_tokens,) + tuple(x.shape[1:]))
        real = self.real_rows
        out[self.start : self.start + real].copy_(x[:real])
        return out

    def gather(self, x: torch.Tensor, site: str = SITE_RESIDUAL) -> torch.Tensor:
        """This rank's rows -> all `[T, ...]` rows. `site` names what is
        gathered, for a backend that may quantize some gathers."""
        if self.comm is not None:
            out = self.comm.all_gather(x, site)
        else:
            out = self.group.all_gather(x.contiguous(), use_custom=False, dim=0)
        return out[: self.num_tokens] if self.pad else out

    def gather_parts(self, parts: list[torch.Tensor]) -> list[torch.Tensor]:
        """This rank's `[chunk, ...]` rows of several tensors (fp8 data and
        its scales, a routed wire) -> each one's `[T, ...]` rows, bytes
        unchanged: never quantized, on any backend."""
        if self.comm is not None:
            outs = self.comm.all_gather_parts(parts)
        else:
            outs = [
                from_words(
                    self.group.all_gather(
                        as_words(p.contiguous()), use_custom=False, dim=0
                    ),
                    p,
                )
                for p in parts
            ]
        return [o[: self.num_tokens] for o in outs] if self.pad else outs

    def scatter(self, x: torch.Tensor) -> torch.Tensor:
        """Per-rank partial sums over all `[T, ...]` rows -> summed local rows."""
        if self.comm is not None:
            return self.comm.reduce_scatter(x, self.chunk)
        return self.group.reduce_scatter_tensor(
            pad_rows(x.contiguous(), self.pad), use_custom=False, dim=0
        )

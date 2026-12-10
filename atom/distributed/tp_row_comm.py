# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Reduce-scatter / all-gather backends for the TP row-sharded tail.

`TpRowShard` moves whole row blocks: a reduce-scatter of per-rank partial sums
(`[T, ...] -> [T/W, ...]`) and an all-gather of local rows
(`[T/W, ...] -> [T, ...]`). By default both go through the TP group's direct
NCCL path. `RowComm` routes them to aiter's intranode collectives instead,
picked by `ATOM_K3_ROW_TAIL_COMM`:

* ``ca``  -- the custom all-reduce communicator's IPC reduce-scatter and
  all-gather (aiter `CustomAllreduce.custom_reduce_scatter` /
  `custom_all_gather`, gated by `should_custom_rs` / `should_custom_ag`).
  bf16 on the wire, no quantization.
* ``qr``  -- QuickReduce INT4 reduce-scatter (`aiter.ops.quick_reduce_scatter.
  qr_reduce_scatter` on the group's QuickAllReduce handle; 8 ranks need
  ROCm/aiter#8968 on gfx950). Ragged inputs need no padded copy. Gathers take
  the ``ca`` path. INT4 on the wire: lossy.
* ``fly`` -- FlyDSL Lamport reduce-scatter / all-gather (`QuickRsAg`,
  ROCm/aiter#9522 on #8509): reduce-scatter at `ATOM_K3_ROW_TAIL_FLY_LEVEL`
  (``fp`` exact, ``int8`` / ``int6`` / ``int4`` lossy), gathers exact (RAW)
  unless `ATOM_K3_ROW_TAIL_FLY_AG_QUANT` quantizes the MoE-input gather
  (`ATOM_K3_ROW_TAIL_FLY_AG_CA` sends the exact gathers to ``ca``). This
  instance is private to the row tail: `AITER_FLY_RS_AG` (which would reroute
  every TP reduce-scatter / all-gather of the process) stays unset.

Every call falls back, per call, along ``preferred -> ca -> nccl``. The gates
read only shapes, dtypes, sizes and state built identically on every rank, so
every rank takes the same path. Backend state is built on the first call (a
CPU-group collective: the warmup forward reaches it on every rank together)
and agreed by a vote, so a backend a rank cannot build is off on all of them.
No backend is built inside a graph capture or a dynamo trace; those calls use
NCCL until it is.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

logger = logging.getLogger("atom")

BACKENDS = ("nccl", "ca", "qr", "fly")
FLY_LEVELS = ("fp", "int8", "int6", "int4")
# Gather sites: the normalized MoE input feeds the router and the experts;
# the residual is the layer's output stream and is never quantized; the MoE
# front (latent MoE input and router logits computed on the owning rank,
# `ATOM_K3_ROW_TAIL_LOCAL_FRONT`) is never quantized either.
SITE_MOE_INPUT = "moe_input"
SITE_RESIDUAL = "residual"
SITE_MOE_FRONT = "moe_front"
# Exact by contract: what `all_gather_parts` gathers (bytes of fp8 / fp4
# data, their scales, top-k ids) must arrive unchanged on every backend.
SITE_EXACT = "exact"


def pad_rows(x: torch.Tensor, missing: int) -> torch.Tensor:
    """`x` with `missing` zero rows appended on dim 0, for any rank. A tensor
    torch cannot pad in its own dtype (fp8, fp4x2, e8m0) is padded as bytes."""
    if not missing:
        return x
    if x.is_floating_point() and x.element_size() >= 2:
        return nn.functional.pad(x, (0, 0) * (x.dim() - 1) + (0, missing))
    raw = nn.functional.pad(
        _as_2d(x.contiguous()).view(torch.uint8), (0, 0, 0, missing)
    )
    return raw.view(x.dtype).view((x.shape[0] + missing,) + tuple(x.shape[1:]))


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _as_2d(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(t.shape[0], -1)


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    """`t`'s rows as their uint8 bytes, `[S, row_bytes]` (a view)."""
    return _as_2d(t).view(torch.uint8)


def as_words(t: torch.Tensor) -> torch.Tensor:
    """`t` as a tensor every gather backend copies verbatim: 2-byte dtypes as
    they are; a 1- or 4-byte tensor (fp8 / fp4 data, e8m0 or fp32 scales,
    int32 ids) as bf16 words when its rows have an even byte count, else as
    uint8. A view; `from_words` undoes it on the gathered rows."""
    if t.element_size() == 2:
        return t
    raw = _as_bytes(t)
    return raw.view(torch.bfloat16) if raw.shape[1] % 2 == 0 else raw


def from_words(gathered: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """`as_words`'s gathered rows back in `like`'s dtype and row shape."""
    if like.element_size() == 2:
        return gathered
    return (
        gathered.view(torch.uint8).view(like.dtype).view((-1,) + tuple(like.shape[1:]))
    )


def _cpu_vote(group, ok: bool) -> bool:
    """True iff every rank of `group` (a GroupCoordinator) says ok."""
    import torch.distributed as dist

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return bool(flag.item())


def _load_qr_reduce_scatter():
    """aiter's QuickReduce INT4 reduce-scatter op (raises if absent)."""
    from aiter.ops.quick_reduce_scatter import qr_reduce_scatter

    return qr_reduce_scatter


def _load_quick_rs_ag():
    """aiter's `QuickRsAg` module (ROCm/aiter#9522; raises if absent)."""
    from aiter.dist.device_communicators import quick_rs_ag

    return quick_rs_ag


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _gfx() -> str | None:
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        return get_gfx_runtime()
    except Exception:  # noqa: BLE001
        return None


class RowComm:
    """Row-block reduce-scatter / all-gather of one TP group on one backend.

    The backend state is built by `ensure_built` on the first call. `vote`
    (every rank's agreement, over the CPU group) is injectable for tests, and
    so are the module-level aiter loaders.
    """

    def __init__(
        self,
        group,
        backend: str,
        *,
        fly_level: str = "fp",
        fly_ag_quant: bool = False,
        fly_ag_ca: bool = False,
        grouped: bool = False,
        max_bytes: int = 256 << 20,
        vote: Callable[[Any, bool], bool] = _cpu_vote,
    ) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"row-tail backend must be one of {BACKENDS}")
        if fly_level not in FLY_LEVELS:
            raise ValueError(f"row-tail FlyDSL level must be one of {FLY_LEVELS}")
        self.group = group
        self.backend = backend
        self.world_size = group.world_size
        self.fly_level = fly_level
        self.fly_ag_quant = fly_ag_quant and fly_level != "fp"
        # fly: exact (RAW) gathers take ca where it accepts them.
        self.fly_ag_ca = fly_ag_ca
        # `all_gather_parts`: several tensors in one ca `all_gatherv` launch.
        self.grouped = grouped
        self.max_bytes = int(max_bytes)
        self._vote = vote
        self.built = backend == "nccl"
        self.ca = None  # aiter CustomAllreduce, or None
        self.qr = None  # aiter QuickAllReduce (its handle serves qr RS), or None
        self.qr_rs = None  # aiter.ops.quick_reduce_scatter.qr_reduce_scatter
        self.fly = None  # aiter QuickRsAg, or None
        self._fly_raw = None  # QuickRsAg's RAW level constant
        # (op, path) -> calls, for logs and tests.
        self.calls: Counter = Counter()
        self._logged: set = set()

    # ---- build -------------------------------------------------------------

    def _deferred(self) -> bool:
        """Whether the build must wait: inside a capture or a dynamo trace."""
        try:
            if torch.compiler.is_compiling():
                return True
        except AttributeError:
            pass
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    def ensure_built(self) -> None:
        if self.built or self._deferred():
            return
        self.built = True
        dc = getattr(self.group, "device_communicator", None)
        ca = getattr(dc, "ca_comm", None) if dc is not None else None
        ca_ok = ca is not None and not ca.disabled and ca._has_gather_scatter_kernel()
        # Every backend falls back through ca, so ca is voted on in all of them.
        self.ca = ca if self._vote(self.group, ca_ok) else None
        if self.backend == "qr":
            self._build_qr(dc)
        elif self.backend == "fly":
            self._build_fly()
        logger.info(
            "Kimi-K3 row tail comm (%s): ca=%s qr=%s fly=%s",
            self.backend,
            self.ca is not None,
            self.qr is not None,
            None if self.fly is None else self.fly_level,
        )

    def _build_qr(self, dc) -> None:
        qr = getattr(dc, "qr_comm", None) if dc is not None else None
        ok = qr is not None and not qr.disabled and self.world_size in (4, 8)
        if ok and self.world_size == 8 and _gfx() != "gfx950":
            ok = False  # aiter#8968 serves 8 ranks on gfx950 only
        fn = None
        if ok:
            try:
                fn = _load_qr_reduce_scatter()
            except Exception:
                logger.warning("row tail qr: no aiter qr_reduce_scatter", exc_info=True)
                ok = False
        if not self._vote(self.group, ok):
            return
        # Probe on a tiny ragged tensor: an aiter build without #8968 refuses
        # 8 ranks and ragged inputs on the host, before it launches, the same
        # way on every rank. A build that passes takes both.
        try:
            dev = _device()
            rows = self.world_size * 8 - 1
            x = torch.zeros(rows, 64, dtype=torch.bfloat16, device=dev)
            out = torch.empty(8, 64, dtype=torch.bfloat16, device=dev)
            fn(qr._ptr, x, out, bool(getattr(qr, "use_fp16_kernels", True)))
            ok = True
        except Exception as e:  # noqa: BLE001
            logger.warning("row tail qr: qr_reduce_scatter probe failed: %s", e)
            ok = False
        if self._vote(self.group, ok):
            self.qr, self.qr_rs = qr, fn

    def _build_fly(self) -> None:
        engine, raw, ok = None, None, False
        try:
            quick_rs_ag = _load_quick_rs_ag()
            ok = quick_rs_ag.supported(self.world_size)
            level = getattr(quick_rs_ag, self.fly_level.upper())
            raw = quick_rs_ag.RAW
        except Exception:
            logger.warning(
                "row tail fly: aiter has no QuickRsAg (ROCm/aiter#9522)", exc_info=True
            )
            ok = False
        if not self._vote(self.group, ok):
            return
        try:
            # Collective over the CPU group; QuickRsAg agrees the compile result
            # across ranks itself and raises on every rank if one failed.
            engine = quick_rs_ag.QuickRsAg(
                self.group.cpu_group, self.max_bytes, level=level
            )
            ok = True
        except Exception:
            logger.warning("row tail fly: QuickRsAg construction failed", exc_info=True)
            ok = False
        if self._vote(self.group, ok):
            self.fly, self._fly_raw = engine, raw
        elif engine is not None:
            engine.close()

    # ---- dispatch ----------------------------------------------------------

    def _took(self, op: str, path: str, x: torch.Tensor) -> None:
        self.calls[(op, path)] += 1
        key = (op, path, tuple(x.shape[1:]), x.dtype)
        if key not in self._logged:
            self._logged.add(key)
            logger.info(
                "Kimi-K3 row tail: %s of %s %s via %s",
                op,
                list(x.shape),
                x.dtype,
                path if path != "fly" else f"fly({self.fly_level})",
            )

    def _qr_fits(self, x: torch.Tensor, chunk: int) -> bool:
        if x.dtype not in (torch.bfloat16, torch.float16) or not x.is_contiguous():
            return False
        if x.dim() == 0 or x.shape[0] > chunk * self.world_size:
            return False
        out_bytes = chunk * (x.numel() // max(x.shape[0], 1)) * x.element_size()
        if _nbytes(x) % 16 or out_bytes % 16 or out_bytes == 0:
            return False
        return _nbytes(x) <= getattr(self.qr, "qr_max_size", 0)

    def _fly_rs_fits(self, xp: torch.Tensor) -> bool:
        if xp.dtype != torch.bfloat16 or not xp.is_contiguous() or xp.dim() == 0:
            return False
        rows = xp.shape[0]
        if rows == 0 or rows % self.world_size:
            return False
        block = _nbytes(xp) // self.world_size
        return block % 16 == 0 and _nbytes(xp) <= self.max_bytes

    def _fly_ag_fits(self, x: torch.Tensor) -> bool:
        if not x.is_contiguous() or x.dim() == 0 or x.numel() == 0:
            return False
        return _nbytes(x) % 16 == 0 and _nbytes(x) * self.world_size <= self.max_bytes

    def reduce_scatter(self, x: torch.Tensor, chunk: int) -> torch.Tensor:
        """Per-rank partial sums over `[T, ...]` -> this rank's `[chunk, ...]`
        rows of the sum (`T <= chunk * W`; missing rows read as zero)."""
        self.ensure_built()
        x = x.contiguous()
        pad = chunk * self.world_size - x.shape[0]
        if self.qr is not None and self._qr_fits(x, chunk):
            out = x.new_empty((chunk,) + tuple(x.shape[1:]))
            self.qr_rs(self.qr._ptr, x, out, bool(self.qr.use_fp16_kernels))
            self._took("reduce_scatter", "qr", x)
            return out
        xp = pad_rows(x, pad)
        if self.fly is not None and self._fly_rs_fits(xp):
            out = self.fly.reduce_scatter(_as_2d(xp))
            self._took("reduce_scatter", "fly", xp)
            return out.view((chunk,) + tuple(xp.shape[1:]))
        use_ca = self.ca is not None and self.ca.should_custom_rs(xp, 0)
        out = self.group.reduce_scatter_tensor(xp, use_custom=use_ca, dim=0)
        self._took("reduce_scatter", "ca" if use_ca else "nccl", xp)
        return out

    def all_gather(self, x: torch.Tensor, site: str = SITE_RESIDUAL) -> torch.Tensor:
        """This rank's `[S, ...]` rows -> every rank's, `[W*S, ...]` in rank order."""
        self.ensure_built()
        x = x.contiguous()
        if self.fly is not None and self._fly_ag_fits(x):
            quant = (
                self.fly_ag_quant
                and site == SITE_MOE_INPUT
                and x.dtype == torch.bfloat16
            )
            # A byte copy either way; ca's IPC gather is the faster one at TP8
            # on MI355X (281 against 324 us for [1024, 7168] bf16).
            if (
                not quant
                and self.fly_ag_ca
                and self.ca is not None
                and self.ca.should_custom_ag(x)
            ):
                out = self.group.all_gather(x, use_custom=True, dim=0)
                self._took("all_gather", "ca", x)
                return out
            out = self.fly.all_gather(_as_2d(x), level=None if quant else self._fly_raw)
            self._took("all_gather", "fly" if quant else "fly_raw", x)
            return out.view((-1,) + tuple(x.shape[1:]))
        use_ca = self.ca is not None and self.ca.should_custom_ag(x)
        out = self.group.all_gather(x, use_custom=use_ca, dim=0)
        self._took("all_gather", "ca" if use_ca else "nccl", x)
        return out

    def all_gather_parts(self, parts: list[torch.Tensor]) -> list[torch.Tensor]:
        """Several tensors of this rank's `[S, ...]` rows (fp8 data and its
        scales, a routed wire) -> each one's `[W*S, ...]`, bytes unchanged.

        With `grouped`, the custom all-reduce communicator's `all_gatherv`
        moves them in one launch where it takes them (it copies bytes
        whatever the dtype; a part goes as its uint8 bytes). Otherwise, or
        when it declines, each part takes `all_gather` at the exact site:
        these bytes are never quantized."""
        self.ensure_built()
        parts = [p.contiguous() for p in parts]
        if self.grouped and self.ca is not None and len(parts) > 1:
            gatherv = getattr(self.ca, "custom_all_gatherv", None)
            if gatherv is not None:
                outs = gatherv([_as_bytes(p) for p in parts])
                if outs is not None:
                    self._took("all_gather_parts", "ca_v", parts[0])
                    return [
                        o.view(p.dtype).view((-1,) + tuple(p.shape[1:]))
                        for o, p in zip(outs, parts)
                    ]
        return [from_words(self.all_gather(as_words(p), SITE_EXACT), p) for p in parts]

    def close(self) -> None:
        if self.fly is not None:
            self.fly.close()
            self.fly = None


def row_tail_comm(group) -> RowComm | None:
    """`group`'s `RowComm` for the K3 row tail, or None for plain NCCL
    (`ATOM_K3_ROW_TAIL_COMM` unset or ``nccl``). Cached on the group, per
    setting, so the build (a collective) runs once."""
    from atom.utils import envs

    backend = envs.ATOM_K3_ROW_TAIL_COMM
    if backend == "nccl":
        return None
    level = envs.ATOM_K3_ROW_TAIL_FLY_LEVEL
    ag_quant = envs.ATOM_K3_ROW_TAIL_FLY_AG_QUANT
    ag_ca = envs.ATOM_K3_ROW_TAIL_FLY_AG_CA
    max_bytes = envs.ATOM_K3_ROW_TAIL_MAX_BYTES
    grouped = envs.ATOM_K3_ROW_TAIL_AG_GROUPED
    key = (backend, level, ag_quant, ag_ca, max_bytes, grouped)
    cache = getattr(group, "_atom_row_tail_comms", None)
    if cache is None:
        cache = {}
        group._atom_row_tail_comms = cache
    comm = cache.get(key)
    if comm is None:
        comm = cache[key] = RowComm(
            group,
            backend,
            fly_level=level,
            fly_ag_quant=ag_quant,
            fly_ag_ca=ag_ca,
            grouped=grouped,
            max_bytes=max_bytes,
        )
    return comm

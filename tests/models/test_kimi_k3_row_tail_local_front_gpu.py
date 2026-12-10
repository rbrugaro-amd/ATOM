# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`row_local_front` (ATOM_K3_ROW_TAIL_LOCAL_FRONT) on 8 real GPUs.

Needs an 8-GPU node and aiter. Each spawn stands up the production TP group
(aiter's `init_distributed_environment` + `ensure_model_parallel_initialized`,
custom all-reduce on) and builds Kimi-K3.1's router gate (7168 -> 896) and
latent down-projection (7168 -> 3584) as BF16 `tgemm.mm` linears, which is
what `ReplicatedLinear` runs for them. For every row-tail backend it checks
the local-row front against the replicated one (both GEMMs on all rows):

* the gather itself is exact: the gathered rows equal what each owner
  computed, bit for bit;
* against the replicated GEMMs, logits and latent agree within one bf16
  rounding (relative L2 <= 2**-8); bitwise agreement is reported, since a
  smaller row count may select another GEMM kernel;
* the top-16 expert sets the logits pick (sigmoid + bias, as the model
  routes) are reported as the fraction of rows whose set changed.

It also times both fronts per backend (CUDA events, median of 20), as a
per-layer estimate of what the flag saves. Shapes: 8192, 8197 and 16384
tokens.
"""

import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

WORLD = 8
HIDDEN, EXPERTS, LATENT, TOPK = 7168, 896, 3584, 16
TOKENS = [8192, 8197, 16384]
BACKENDS = ["nccl", "ca", "fly"]


def _missing() -> str | None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD:
        return f"needs {WORLD} GPUs"
    try:
        from aiter.dist.parallel_state import init_distributed_environment  # noqa
        from aiter.tuned_gemm import tgemm  # noqa
    except ImportError as e:
        return f"needs aiter: {e}"
    return None


class _Linear(torch.nn.Module):
    """`ReplicatedLinear`'s BF16 path: `tgemm.mm(x, weight, None, otype)`."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, x):
        from aiter.tuned_gemm import tgemm

        return tgemm.mm(x, self.weight, None, otype=torch.bfloat16)


def _time(fn, reps=20):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for _ in range(3):
        fn()
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) * 1000 for s, e in zip(starts, ends))[reps // 2]


def _topk_sets(logits, bias):
    scores = logits.float().sigmoid() + bias
    return scores.topk(TOPK, dim=-1).indices.sort(dim=-1).values


def _rank(rank, port, failures, notes):
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(WORLD),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    os.environ.pop("AITER_FLY_RS_AG", None)
    torch.cuda.set_device(rank)
    from aiter.dist.parallel_state import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    set_custom_all_reduce(True)
    init_distributed_environment(WORLD, rank, "env://", rank)
    ensure_model_parallel_initialized(WORLD, 1)
    from atom.distributed import tp_rows
    from atom.models.kimi_k3.model import row_local_front

    dev = torch.device("cuda", rank)
    g = torch.Generator(device=dev).manual_seed(0)
    gate = _Linear(
        (torch.randn(EXPERTS, HIDDEN, generator=g, device=dev) / HIDDEN**0.5).bfloat16()
    )
    down = _Linear(
        (torch.randn(LATENT, HIDDEN, generator=g, device=dev) / HIDDEN**0.5).bfloat16()
    )
    bias = 0.1 * torch.randn(EXPERTS, generator=g, device=dev)
    errors, log = [], []
    for backend in BACKENDS:
        os.environ["ATOM_K3_ROW_TAIL_COMM"] = backend
        for tokens in TOKENS:
            gx = torch.Generator(device=dev).manual_seed(tokens)
            x = torch.randn(tokens, HIDDEN, generator=gx, device=dev).bfloat16()
            rows = tp_rows.TpRowShard(tokens, WORLD, rank, row_tail=True)
            mine = rows.shard(x).contiguous()
            if rows.comm is not None:
                rows.comm.calls.clear()
            ref_logits, ref_latent = gate(x), down(x)
            logits, latent = row_local_front(gate, down, mine, rows)
            path = (
                "nccl"
                if rows.comm is None
                else ",".join(sorted({p for (op, p) in rows.comm.calls}))
            )
            # Exact gather: every row as its owner computed it.
            own_logits, own_latent = gate(mine), down(mine)
            lo = rank * rows.chunk
            n = min(rows.chunk, tokens - lo)
            if not (
                torch.equal(logits[lo : lo + n], own_logits[:n])
                and torch.equal(latent[lo : lo + n], own_latent[:n])
            ):
                errors.append(f"{backend} {tokens}: gathered rows differ")
            stats = {}
            for name, got, want in (
                ("logits", logits, ref_logits),
                ("latent", latent, ref_latent),
            ):
                rel = float((got.float() - want.float()).norm() / want.float().norm())
                stats[name] = (torch.equal(got, want), rel)
                if rel > 2**-8 or not got.is_contiguous():
                    errors.append(f"{backend} {tokens} {name}: rel L2 {rel:.3g}")
            flips = float(
                (_topk_sets(logits, bias) != _topk_sets(ref_logits, bias))
                .any(-1)
                .float()
                .mean()
            )
            t_rep = _time(lambda x=x: (gate(x), down(x)))
            t_loc = _time(lambda m=mine, r=rows: row_local_front(gate, down, m, r))
            log.append((backend, path, tokens, stats, flips, t_rep, t_loc))
    torch.cuda.synchronize()
    notes[rank] = log
    failures[rank] = errors


def test_row_local_front_on_8_gpus():
    missing = _missing()
    if missing:
        pytest.skip(missing)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    manager = mp.Manager()
    failures, notes = manager.dict(), manager.dict()
    ctx = mp.spawn(_rank, args=(port, failures, notes), nprocs=WORLD, join=False)
    for _ in range(1800):
        if ctx.join(timeout=1):
            break
    else:
        for p in ctx.processes:
            p.kill()
        pytest.fail("a rank is stuck in the front gather")
    for backend, path, tokens, stats, flips, t_rep, t_loc in notes[0]:
        print(
            f"{backend:4s} via {path:8s} T={tokens:5d} "
            f"logits bitwise={stats['logits'][0]} rel={stats['logits'][1]:.2e} "
            f"latent bitwise={stats['latent'][0]} rel={stats['latent'][1]:.2e} "
            f"top{TOPK} sets changed={flips:.4%} "
            f"replicated {t_rep:.1f} us, local+gather {t_loc:.1f} us "
            f"(saves {t_rep - t_loc:.1f} us/layer)"
        )
    errors = {r: e for r, e in failures.items() if e}
    assert errors == {}

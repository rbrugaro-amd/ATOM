# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The row-tail backends (`tp_row_comm.RowComm`) on 8 real GPUs.

Needs an 8-GPU gfx950 node and aiter; `qr` at 8 ranks needs ROCm/aiter#8968
and `fly` needs ROCm/aiter#9522 (on #8509) in the aiter it imports. A backend
the aiter here cannot build is reported, not failed, unless
`ATOM_ROW_TAIL_GPU_REQUIRE` lists it (e.g. `ca,qr,fly`).

Each spawn stands up the production TP group (aiter's
`init_distributed_environment` + `ensure_model_parallel_initialized`, custom
all-reduce on, `AITER_QUICK_REDUCE_QUANTIZATION=INT4`). Every rank builds all
ranks' inputs from one seed and grades its own output against the fp32 sum in
rank order rounded once (`rs`) or `torch.cat` (`ag`):

* exact paths (`ca`, `fly:fp`, every gather but a quantized MoE-input one):
  the reduce-scatter within one bf16 rounding of the reference (`fly:fp`
  bit for bit), gathers bit for bit;
* quantized paths: relative L2 within sglang QuickRsAg's bounds
  (INT8 0.03, INT6 0.08, INT4 0.3).

The shapes are the row tail's at 8192 and 8197 tokens (7168 and 3584 wide).
"""

import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

WORLD = 8
SHAPES = [(8192, 7168), (8192, 3584), (8197, 7168), (4096, 7168)]
CASES = ["ca", "qr", "fly:fp", "fly:int8", "fly:int4"]
TOL = {"int8": 0.03, "int6": 0.08, "int4": 0.3}


def _missing() -> str | None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD:
        return f"needs {WORLD} GPUs"
    try:
        from aiter.dist.parallel_state import init_distributed_environment  # noqa
    except ImportError as e:
        return f"needs aiter: {e}"
    return None


def _rank(rank, port, failures, notes):
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(WORLD),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        AITER_QUICK_REDUCE_QUANTIZATION="INT4",
    )
    os.environ.pop("AITER_FLY_RS_AG", None)
    torch.cuda.set_device(rank)
    from aiter.dist.parallel_state import (
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    from atom.distributed.tp_row_comm import SITE_MOE_INPUT, RowComm

    set_custom_all_reduce(True)
    init_distributed_environment(WORLD, rank, "env://", rank)
    ensure_model_parallel_initialized(WORLD, 1)
    group = get_tp_group()
    dev = torch.device("cuda", rank)
    errors, built, log = [], {}, []
    for case in CASES:
        backend, _, level = case.partition(":")
        comm = RowComm(group, backend, fly_level=level or "fp")
        comm.ensure_built()
        built[case] = {
            "ca": comm.ca is not None,
            "qr": comm.qr is not None,
            "fly": comm.fly is not None,
        }[backend]
        for i, (tokens, cols) in enumerate(SHAPES):
            chunk = -(-tokens // WORLD)
            xs = []
            for r in range(WORLD):
                g = torch.Generator(device=dev).manual_seed(i * 101 + r)
                xs.append(torch.randn(tokens, cols, generator=g, device=dev).bfloat16())
            full = torch.zeros(chunk * WORLD, cols, device=dev)
            for x in xs:
                full[:tokens] += x.float()
            ref = full[rank * chunk : (rank + 1) * chunk].bfloat16()
            comm.calls.clear()
            out = comm.reduce_scatter(xs[rank], chunk)
            rs_path = next(iter(comm.calls))[1]
            err = float((out.float() - ref.float()).norm() / ref.float().norm())
            if rs_path == "fly":
                ok = torch.equal(out, ref) if level in ("", "fp") else err <= TOL[level]
            elif rs_path == "qr":
                ok = err <= TOL["int4"]
            else:  # ca / nccl: bf16 partial sums in another order
                ok = err <= 2**-8
            if not ok or not torch.isfinite(out).all():
                errors.append(f"{case} rs {tokens}x{cols} via {rs_path}: rel {err:.3g}")
            shard = xs[rank][:chunk].contiguous()
            want = torch.cat([x[:chunk] for x in xs])
            for site in (SITE_MOE_INPUT, "residual"):
                comm.calls.clear()
                got = comm.all_gather(shard, site)
                path = next(iter(comm.calls))[1]
                if not torch.equal(got, want):
                    errors.append(f"{case} ag {site} {chunk}x{cols} via {path}")
            log.append((case, tokens, cols, rs_path, err))
        comm.close()
    torch.cuda.synchronize()
    notes[rank] = log
    failures[rank] = (errors, built)


def test_row_tail_backends_on_8_gpus():
    missing = _missing()
    if missing:
        pytest.skip(missing)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    manager = mp.Manager()
    failures, notes = manager.dict(), manager.dict()
    ctx = mp.spawn(_rank, args=(port, failures, notes), nprocs=WORLD, join=False)
    for _ in range(1200):
        if ctx.join(timeout=1):
            break
    else:
        for p in ctx.processes:
            p.kill()
        pytest.fail("a rank is stuck in a row-tail collective")
    required = {
        c for c in os.environ.get("ATOM_ROW_TAIL_GPU_REQUIRE", "").split(",") if c
    }
    for case, tokens, cols, path, err in notes[0]:
        print(f"{case:9s} rs {tokens}x{cols}: via {path}, rel L2 {err:.3g}")
    errors = {r: e for r, (e, _) in failures.items() if e}
    built = failures[0][1]
    assert errors == {}
    missing_required = [
        c for c in CASES if c.split(":")[0] in required and not built[c]
    ]
    assert not missing_required, f"not built here: {missing_required}"

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3 TP8 row-tail collectives: NCCL against aiter's backends, at the
shapes one prefill step issues, with a numerics check.

Per MoE layer the row tail (`KimiDecoderLayer.post_attention_forward`, steps
of >= 4096 tokens) issues, in this order:

  1. reduce-scatter of the o_proj partial       [T, 7168] -> [T/8, 7168]
  2. all-gather of the normalized MoE input      [T/8, 7168] -> [T, 7168]
  3. reduce-scatter of the routed latent partial [T, 3584] -> [T/8, 3584]
  4. reduce-scatter of the shared-expert partial [T, 7168] -> [T/8, 7168]
  5. all-gather of the residual                  [T/8, 7168] -> [T, 7168]

92 MoE layers per step. Each backend goes through `atom.distributed.
tp_row_comm.RowComm` (the production dispatch, fallbacks included; the table
reports which path served each op), so a backend that declines a shape shows
up as its fallback.

Run on one 8-GPU node, inside the serving image (aiter overlay mounted for
`qr` at TP8 and for `fly`):

  AITER_QUICK_REDUCE_QUANTIZATION=INT4 torchrun --nproc-per-node 8 \\
      tools/k3_row_tail_comm_bench.py --tokens 4096 8192 8197 16384 \\
      --backends nccl ca qr fly:fp fly:int8 fly:int6 fly:int4 \\
      --dist randn heavy --json /tmp/row_tail_comm.json

Numerics, per op and backend, against the exact reference (the fp32 sum of
every rank's input in rank order, rounded once to bf16; `torch.cat` for a
gather): `bitwise` (equal to the reference), `rel_l2`, `max_abs` and
`vs_nccl` (equal to NCCL's own output). NCCL itself is not bitwise to the
reference (its sum order differs), so its row is the noise floor.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist

HIDDEN, LATENT, TP, MOE_LAYERS = 7168, 3584, 8, 92
SEQ = (
    ("rs_attn", "rs", HIDDEN),
    ("ag_moe_in", "ag", HIDDEN),
    ("rs_latent", "rs", LATENT),
    ("rs_shared", "rs", HIDDEN),
    ("ag_resid", "ag", HIDDEN),
)


def _init():
    from aiter.dist.parallel_state import (
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    if os.environ.get("AITER_FLY_RS_AG"):
        raise SystemExit(
            "unset AITER_FLY_RS_AG: it reroutes every TP RS/AG (the NCCL baseline too)"
        )
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=world, rank=rank, distributed_init_method="env://", local_rank=local
    )
    ensure_model_parallel_initialized(world, 1)
    return get_tp_group(), rank, world


def _make(backend: str, group, max_bytes: int):
    from atom.distributed.tp_row_comm import RowComm

    name, _, level = backend.partition(":")
    if name == "nccl":
        return None
    comm = RowComm(
        group,
        name,
        fly_level=level or "fp",
        fly_ag_quant=os.environ.get("BENCH_FLY_AG_QUANT", "0") == "1",
        max_bytes=max_bytes,
    )
    comm.ensure_built()
    return comm


def _inputs(shape, seed, world, dist_kind, device):
    """Every rank's input, the same on every rank (each rank builds all)."""
    out = []
    for r in range(world):
        g = torch.Generator(device=device).manual_seed(seed * 1009 + r)
        x = torch.randn(shape, generator=g, device=device)
        if dist_kind == "heavy":
            # Heavy-tailed rows and columns, closer to real MoE partials.
            x = x * torch.exp(torch.randn(shape, generator=g, device=device))
        out.append(x.to(torch.bfloat16))
    return out


def _call(comm, group, op, x, chunk):
    from atom.distributed.tp_row_comm import SITE_MOE_INPUT

    if comm is None:
        if op == "rs":
            return group.reduce_scatter_tensor(x, use_custom=False, dim=0)
        return group.all_gather(x, use_custom=False, dim=0)
    if op == "rs":
        return comm.reduce_scatter(x, chunk)
    return comm.all_gather(x, SITE_MOE_INPUT)


def _time(fn, iters, batches, group):
    times = []
    for _ in range(batches):
        dist.barrier(group=group.cpu_group)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / iters)
    return statistics.median(times)


def _grade(out, ref, nccl_out):
    d = out.float() - ref.float()
    return {
        "bitwise": bool(torch.equal(out, ref)),
        "vs_nccl": None if nccl_out is None else bool(torch.equal(out, nccl_out)),
        "rel_l2": float(d.norm() / ref.float().norm().clamp_min(1e-30)),
        "max_abs": float(d.abs().max()),
        "ref_max": float(ref.float().abs().max()),
        "finite": bool(torch.isfinite(out).all()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192, 8197, 16384])
    ap.add_argument(
        "--backends", nargs="+", default=["nccl", "ca", "qr", "fly:fp", "fly:int8"]
    )
    ap.add_argument("--dist", nargs="+", default=["randn", "heavy"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--batches", type=int, default=7)
    ap.add_argument("--max-bytes", type=int, default=256 << 20)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    group, rank, world = _init()
    device = torch.device("cuda", torch.cuda.current_device())
    comms = {}
    for b in args.backends:
        try:
            comms[b] = _make(b, group, args.max_bytes)
        except Exception as e:  # noqa: BLE001
            if rank == 0:
                print(f"[skip] {b}: {type(e).__name__}: {e}")
    results = []
    for tokens in args.tokens:
        chunk = -(-tokens // world)
        for dist_kind in args.dist:
            nccl_outs = {}
            for b, comm in comms.items():
                row = {"tokens": tokens, "dist": dist_kind, "backend": b, "ops": {}}
                layer_us = 0.0
                for i, (site, op, cols) in enumerate(SEQ):
                    if op == "rs":
                        xs = _inputs((tokens, cols), i, world, dist_kind, device)
                        x = xs[rank]
                        full = torch.zeros(chunk * world, cols, device=device)
                        for t in xs:  # rank order, fp32
                            full[:tokens] += t.float()
                        ref = full[rank * chunk : (rank + 1) * chunk].bfloat16()
                        del xs
                    else:
                        xs = _inputs((chunk, cols), i, world, dist_kind, device)
                        x = xs[rank]
                        ref = torch.cat(xs)
                        del xs
                    if comm is not None:
                        comm.calls.clear()
                    out = _call(comm, group, op, x, chunk)
                    torch.cuda.synchronize()
                    path = (
                        "nccl"
                        if comm is None
                        else "+".join(sorted(p for _, p in comm.calls))
                    )
                    grade = _grade(out, ref, nccl_outs.get(site))
                    if b == "nccl":
                        nccl_outs[site] = out
                    us = _time(
                        lambda c=comm, o=op, t=x, n=chunk: _call(c, group, o, t, n),
                        args.iters,
                        args.batches,
                        group,
                    )
                    layer_us += us
                    nbytes = (tokens if op == "rs" else chunk * world) * cols * 2
                    row["ops"][site] = {
                        "path": path,
                        "us": us,
                        "busbw_GBps": nbytes * (world - 1) / world / us / 1e3,
                        **grade,
                    }
                row["layer_us"] = layer_us
                row["step_ms"] = layer_us * MOE_LAYERS / 1e3
                results.append(row)
                if rank == 0:
                    ops = " ".join(
                        f"{k}={v['us']:.0f}us[{v['path']}"
                        + ("" if v["bitwise"] else f" e{v['rel_l2']:.1e}")
                        + "]"
                        for k, v in row["ops"].items()
                    )
                    print(
                        f"T={tokens:6d} {dist_kind:5s} {b:9s} layer={layer_us:7.1f}us "
                        f"step={row['step_ms']:6.1f}ms  {ops}",
                        flush=True,
                    )
    if rank == 0:
        base = {
            (r["tokens"], r["dist"]): r["layer_us"]
            for r in results
            if r["backend"] == "nccl"
        }
        for r in results:
            b = base.get((r["tokens"], r["dist"]))
            r["speedup_vs_nccl"] = None if not b else b / r["layer_us"]
        if args.json:
            with open(args.json, "w") as f:
                json.dump(results, f, indent=1)
            print(f"wrote {args.json}")
    for comm in comms.values():
        if comm is not None:
            comm.close()
    torch.cuda.synchronize()
    dist.barrier(group=group.cpu_group)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The quantized row-tail gathers (ATOM_K3_ROW_TAIL_MOE_INPUT_FP8,
ATOM_K3_ROW_TAIL_ROUTED_WIRE, ATOM_K3_ROW_TAIL_AG_GROUPED) on 8 real GPUs.

Needs an 8-GPU node and aiter. Each spawn stands up the production TP group
(custom all-reduce on) and, for every row-tail backend (nccl, ca, fly with
its exact gathers on ca) with and without the grouped gather, at 8192, 8197
and 16384 tokens, checks that what the owner quantizes or routes on its own
rows and gathers is, byte for byte, what the whole-step kernels give:

* MoE input: per-token FP8 of the normalized hidden rows (the shared
  gate_up's own quant, `get_hip_quant(per_Token)`), data and scales;
* routed wire: aiter's biased grouped top-16 of the router logits
  (sigmoid + correction bias, renormalized: K3.1's routing) -- ids and
  weights -- and the latent's per-1x32 MXFP4 quant (`get_hip_quant(
  per_1x32)`, fp4 data + e8m0 scales: the split path fused_moe runs on a
  prefill step before it sorts the scales).

Bitwise is required for the quantizers and the gathers (per-row kernels,
byte copies); for the top-k weights it is required too and the id sets
are reported. It also times, per layer (CUDA events, median of 20):
bf16 MoE-input gather against quant + FP8 gather, and the bf16 front
gathers (logits + latent) against route + quant + routed-wire gather.
The fused MoE on pre-quantized rows is checked against the plain one in
the server (ATOM_K3_ROW_TAIL_WIRE_CHECK) on the real experts.
"""

import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

WORLD = 8
HIDDEN, EXPERTS, LATENT, TOPK = 7168, 896, 3584, 16
TOKENS = [8192, 8197, 16384]
ARMS = [("nccl", "0"), ("ca", "0"), ("ca", "1"), ("fly", "0"), ("fly", "1")]


def _missing() -> str | None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD:
        return f"needs {WORLD} GPUs"
    try:
        from aiter.dist.parallel_state import init_distributed_environment  # noqa
    except ImportError as e:
        return f"needs aiter: {e}"
    return None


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


def _bytes_equal(a, b):
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _rank(rank, port, failures, notes):
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(WORLD),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        ATOM_K3_ROW_TAIL_FLY_AG_CA="1",
    )
    os.environ.pop("AITER_FLY_RS_AG", None)
    torch.cuda.set_device(rank)
    from aiter import QuantType, dtypes, get_hip_quant
    from aiter.dist.parallel_state import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    set_custom_all_reduce(True)
    init_distributed_environment(WORLD, rank, "env://", rank)
    ensure_model_parallel_initialized(WORLD, 1)
    import atom.model_ops.topK  # noqa: F401 - registers the aiter top-k ops
    from atom.distributed import tp_rows
    from atom.distributed.tp_row_comm import SITE_MOE_FRONT, SITE_MOE_INPUT

    fp8_quant = get_hip_quant(QuantType.per_Token)
    fp4_quant = get_hip_quant(QuantType.per_1x32)

    def q8(x):
        return fp8_quant(x, quant_dtype=dtypes.fp8, scale=None)

    def q4(x):
        return fp4_quant(x, quant_dtype=dtypes.fp4x2, shuffle=False)

    def route(logits, bias):
        return torch.ops.aiter.rocm_aiter_biased_grouped_topk_impl(
            logits, bias, 1, 1, True, TOPK, 1.0, 0, None
        )

    dev = torch.device("cuda", rank)
    g = torch.Generator(device=dev).manual_seed(0)
    bias = 0.1 * torch.randn(EXPERTS, generator=g, device=dev)
    errors, log = [], []
    for backend, grouped in ARMS:
        os.environ["ATOM_K3_ROW_TAIL_COMM"] = backend
        os.environ["ATOM_K3_ROW_TAIL_AG_GROUPED"] = grouped
        for tokens in TOKENS:
            gx = torch.Generator(device=dev).manual_seed(tokens)
            x = torch.randn(tokens, HIDDEN, generator=gx, device=dev).bfloat16()
            logits = torch.randn(tokens, EXPERTS, generator=gx, device=dev).bfloat16()
            latent = torch.randn(tokens, LATENT, generator=gx, device=dev).bfloat16()
            rows = tp_rows.TpRowShard(tokens, WORLD, rank, row_tail=True)
            mine_x = rows.shard(x).contiguous()
            mine_logits = rows.shard(logits).contiguous()
            mine_latent = rows.shard(latent).contiguous()
            if rows.comm is not None:
                rows.comm.calls.clear()
            tag = f"{backend} grouped={grouped} T={tokens}"

            # MoE input: per-token FP8 on the owner, gathered.
            ref_q, ref_s = q8(x)
            got_q, got_s = rows.gather_parts(list(q8(mine_x)))
            if not (_bytes_equal(got_q, ref_q) and _bytes_equal(got_s, ref_s)):
                errors.append(f"{tag}: gathered FP8 MoE input differs")

            # Routed wire: top-k + MXFP4 latent on the owner, gathered.
            ref_w, ref_ids = route(logits, bias)
            ref_x4, ref_s4 = q4(latent)
            w, ids = route(mine_logits, bias)
            x4, s4 = q4(mine_latent)
            got = rows.gather_parts([x4, w, ids, s4])
            ids_same = _bytes_equal(got[2], ref_ids)
            set_flips = float(
                (got[2].sort(-1).values != ref_ids.sort(-1).values)
                .any(-1)
                .float()
                .mean()
            )
            w_same = _bytes_equal(got[1], ref_w)
            if not (_bytes_equal(got[0], ref_x4) and _bytes_equal(got[3], ref_s4)):
                errors.append(f"{tag}: gathered MXFP4 latent differs")
            if not (ids_same and w_same):
                errors.append(
                    f"{tag}: owner top-k differs (ids {ids_same}, weights "
                    f"{w_same}, sets changed {set_flips:.4%})"
                )
            path = (
                "nccl"
                if rows.comm is None
                else ",".join(sorted({p for (op, p) in rows.comm.calls}))
            )

            # Per-layer time of each gather site, old against new.
            t_in_bf16 = _time(lambda m=mine_x, r=rows: r.gather(m, SITE_MOE_INPUT))
            t_in_fp8 = _time(lambda m=mine_x, r=rows: r.gather_parts(list(q8(m))))
            t_front_bf16 = _time(
                lambda a=mine_logits, b=mine_latent, r=rows: (
                    r.gather(a, SITE_MOE_FRONT),
                    r.gather(b, SITE_MOE_FRONT),
                )
            )

            def wire(a=mine_logits, b=mine_latent, r=rows):
                w_, i_ = route(a, bias)
                x_, s_ = q4(b)
                return r.gather_parts([x_, w_, i_, s_])

            t_front_wire = _time(wire)
            # The wire's parts: owner top-k, owner MXFP4 quant, the gather.
            parts = [x4, w, ids, s4]
            t_parts = (
                _time(lambda a=mine_logits: route(a, bias)),
                _time(lambda b=mine_latent: q4(b)),
                _time(lambda r=rows, p=parts: r.gather_parts(p)),
                _time(lambda m=mine_x: q8(m)),
            )
            log.append(
                (
                    tag,
                    path,
                    set_flips,
                    t_in_bf16,
                    t_in_fp8,
                    t_front_bf16,
                    t_front_wire,
                    t_parts,
                )
            )
    torch.cuda.synchronize()
    notes[rank] = log
    failures[rank] = errors


def test_row_tail_quantized_gathers_on_8_gpus():
    missing = _missing()
    if missing:
        pytest.skip(missing)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    manager = mp.Manager()
    failures, notes = manager.dict(), manager.dict()
    ctx = mp.spawn(_rank, args=(port, failures, notes), nprocs=WORLD, join=False)
    for _ in range(2400):
        if ctx.join(timeout=1):
            break
    else:
        for p in ctx.processes:
            p.kill()
        pytest.fail("a rank is stuck in a row-tail gather")
    for tag, path, flips, t_ib, t_if, t_fb, t_fw, t_parts in notes.get(0, []):
        print(
            f"{tag:28s} via {path:22s} moe_input bf16 {t_ib:6.1f} -> fp8 {t_if:6.1f} us "
            f"(saves {t_ib - t_if:6.1f}); front bf16 {t_fb:6.1f} -> wire {t_fw:6.1f} us "
            f"(saves {t_fb - t_fw:6.1f}); top-k sets changed {flips:.4%}; "
            + "wire parts: top-k {:.1f}, mxfp4 quant {:.1f}, gather {:.1f} us; "
            "fp8 quant {:.1f} us".format(*t_parts)
        )
    errors = {r: e for r, e in failures.items() if e}
    assert errors == {}

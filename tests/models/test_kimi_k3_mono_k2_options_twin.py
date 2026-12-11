# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2's build options past r2c (``build_plan.k2_options``, the
``ATOM_K3_MONO_K2_*`` switches) change where and when K2 does its work, never
the arithmetic: a step built with an option writes exactly the bits the
default build writes (the layer output, the in-place prefix), on every rank.

K2 all-reduces over the peer buffer, so the twin runs TP8 on 8 GPUs, a
process each, with the deployment's FP8 o_proj / shared experts and random
MXFP4 experts (routing near uniform: hundreds of experts a step). Each case
launches the default build and the option's build on the same operands,
several layers in a step as the runner does (a mailbox tag a launch).
"""

import os
import tempfile
import time

import pytest
import torch

pytest.importorskip("flydsl", reason="K2 is a FlyDSL kernel")
pytest.importorskip("aiter", reason="K2 launches through aiter's FlyDSL shim")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("K2 is gfx950 code", allow_module_level=True)

TP = 8
NB = 2
K2_TAG0 = 128
LAUNCHES = 3  # a step's launches (tags K2_TAG0 + 1 ..), alternating two layers
DEADLINE_S = int(os.environ.get("K3_TWIN_DEADLINE", "900"))
CUDA = {"device": "cuda"}
FP8 = torch.float8_e4m3fn

# (rows, options): each against the default build at the same rows
CASES = [
    (80, {"peer_batch": 14}),
    (80, {"peer_batch": 4}),
    (65, {"peer_batch": 14}),
    (60, {"peer_batch": 14}),  # no peer tiles: the same code
    (20, {"ug_early": True}),
    (80, {"ug_early": True}),
    (80, {"peer_batch": 14, "ug_early": True}),
    (80, {"latq_batch": 2}),
    (20, {"latq_batch": 4}),
    (80, {"peer_batch": 14, "ug_early": True, "latq_batch": 3}),
    (80, {"mixed_tile": True}),
    (80, {"mixed_tile": True, "peer_batch": 4}),
    (70, {"mixed_tile": True, "peer_batch": 7, "ug_early": True}),
    (80, {"early_bufs": 3}),
    (40, {"early_bufs": 3}),
    (20, {"early_bufs": 3}),
    (80, {"up_wide": True}),
    (65, {"up_wide": True}),
    (60, {"up_wide": True}),  # four groups: the same build
]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _weights(rank, seed):
    from atom.models.kimi_k3.mono.kernels.attention import kda as k1
    from atom.models.kimi_k3.mono.kernels.stages import moe as k2b
    from atom.models.kimi_k3.mono.layouts import SCALE_GROUP_ALIGN, SCALE_ROW_ALIGN
    from atom.mono.weights.packing import pack_ptpc_fp8

    H, LAT, E = k2b.HIDDEN, k2b.LAT, k2b.E
    same = torch.Generator(**CUDA).manual_seed(seed)
    own = torch.Generator(**CUDA).manual_seed(seed * 100 + rank)

    def randn(g, *shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, **CUDA) * scale).to(dtype)

    def e8m0(g, rows, groups):
        rows = -(-rows // SCALE_ROW_ALIGN) * SCALE_ROW_ALIGN
        groups = -(-groups // SCALE_GROUP_ALIGN) * SCALE_GROUP_ALIGN
        return torch.randint(
            119, 124, (rows * groups,), generator=g, dtype=torch.uint8, **CUDA
        )

    def fp4(g, nbytes):
        return torch.randint(0, 256, (nbytes,), generator=g, dtype=torch.uint8, **CUDA)

    def fp8(g, n, k):
        return pack_ptpc_fp8(randn(g, n, k, scale=2.0, dtype=FP8))

    return {
        "ares_nw": 1 + randn(same, H, scale=0.1),
        "ares_qk": randn(same, H, scale=0.05),
        "in_nw": 1 + randn(same, H, scale=0.1),
        "w_gate": randn(same, E, H, scale=0.02),
        "bias": randn(same, E, scale=0.01, dtype=torch.float32),
        "w_ld": randn(same, LAT, H, scale=0.02),
        "ln_w": 1 + randn(same, LAT, scale=0.1),
        "w_up": randn(own, k2b.UP_N, LAT, scale=0.02),
        "w_o": fp8(own, H, k1.PROJ),
        "w_o_s": torch.rand(H, generator=own, **CUDA) * 0.002 + 0.001,
        "w_sgu": fp8(own, 2 * k2b.SI, H),
        "w_sgu_s": torch.rand(2 * k2b.SI, generator=own, **CUDA) * 0.002 + 0.001,
        "w_sd": fp8(own, H, k2b.SI),
        "w_sd_s": torch.rand(H, generator=own, **CUDA) * 0.002 + 0.001,
        "w13": fp4(own, E * 2 * k2b.RI * LAT // 2),
        "w13s": e8m0(own, E * 2 * k2b.RI, LAT // 32),
        "w2": fp4(own, E * LAT * k2b.RI // 2),
        "w2s": e8m0(own, E * LAT, k2b.RI // 32),
    }


def _worker(rank, init, out_dir):
    torch.cuda.set_device(rank)
    import torch.distributed as dist
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    from atom.models.kimi_k3.mono.kernels import layer as k2
    from atom.models.kimi_k3.mono.kernels.attention import kda as k1
    from atom.models.kimi_k3.mono.kernels.stages import moe as k2b
    from atom.mono.runtime.mailboxes import StepMailboxes
    from atom.mono.runtime.peer_memory import PeerBuffer
    from atom.mono.runtime.uncached import uncached_bytes

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=TP)
    dev = torch.device("cuda", rank)
    builds = []
    for rows, opts in CASES:
        builds.append(
            (
                k2.K2Build(tokens=rows, nblocks=NB, w8=True),
                k2.K2Build(tokens=rows, nblocks=NB, w8=True, **opts),
            )
        )
    every = [k for pair in builds for k in pair]
    peers = PeerBuffer(
        max(k2.peer_bytes(k.tokens) for k in every),
        dist.group.WORLD,
        rank,
        TP,
        dev,
        plain_bytes=max(k2.plain_bytes(k) for k in every),
    )
    scratch = uncached_bytes(max(k2.scratch_bytes(k) for k in every) + 16, dev)
    queue = uncached_bytes(k2b.QUEUE_BYTES, dev)
    mailboxes = StepMailboxes(peers, scratch, queue)
    layers = [_weights(rank, 1), _weights(rank, 2)]
    maxr = max(k.tokens for k in every)
    g = torch.Generator(**CUDA).manual_seed(3 * 100 + rank)
    same = torch.Generator(**CUDA).manual_seed(3)
    x = {
        "core": torch.randn(maxr, k1.PROJ, generator=g, **CUDA).to(torch.bfloat16),
        "prefix": torch.randn(maxr, k1.HIDDEN, generator=same, **CUDA).to(
            torch.bfloat16
        ),
        "blocks": torch.randn(maxr, NB, k1.HIDDEN, generator=same, **CUDA).to(
            torch.bfloat16
        ),
    }
    p = torch.Tensor.data_ptr

    def step(key):
        """A step of LAUNCHES K2 launches at key's rows: each layer's output and
        in-place prefix."""
        n = key.tokens
        launcher = k2.build(key)
        mailboxes.begin_step()
        outs = []
        for i in range(LAUNCHES):
            w = layers[i % len(layers)]
            core, blocks = x["core"][:n], x["blocks"][:n]
            prefix = x["prefix"][:n].clone()
            out = torch.empty_like(prefix)
            tag = K2_TAG0 + 1 + i
            args = k2.ABI.pack({
                "core": p(core), "w_o": p(w["w_o"]), "prefix": p(prefix),
                "blocks": p(blocks), "blk_sm": blocks.stride(0),
                "blk_sr": blocks.stride(1), "ares_nw": p(w["ares_nw"]),
                "ares_qk": p(w["ares_qk"]), "in_nw": p(w["in_nw"]),
                "w_gate": p(w["w_gate"]), "bias": p(w["bias"]), "w_ld": p(w["w_ld"]),
                "w_sgu": p(w["w_sgu"]), "w_sd": p(w["w_sd"]), "w_o_s": p(w["w_o_s"]),
                "w_sgu_s": p(w["w_sgu_s"]), "w_sd_s": p(w["w_sd_s"]),
                "w13": p(w["w13"]), "w13s": p(w["w13s"]), "w2": p(w["w2"]),
                "w2s": p(w["w2s"]), "ln_w": p(w["ln_w"]), "w_up": p(w["w_up"]),
                "out": p(out), "scratch": p(scratch), "plain": p(peers.plain),
                "queue": p(queue) + k2b.queue_offset(tag),
                "peers": peers.addresses.data_ptr(), "rank": rank, "layer": tag,
                "reset": 0, "diag": 0, "tl": 0,
            })  # fmt: skip
            _run_compiled(launcher, *args, torch.cuda.current_stream())
            outs.append((out, prefix))
        torch.cuda.synchronize()
        return [(o.cpu(), pr.cpu()) for o, pr in outs]

    got = []
    for base, opt in builds:
        got.append({"base": step(base), "opt": step(opt)})
    torch.save(got, os.path.join(out_dir, f"rank{rank}.pt"))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < TP, reason="K2 is a TP8 kernel")
def test_k2_options_are_bit_equal_to_the_default_build():
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as d:
        ctx = mp.spawn(_worker, args=(f"file://{d}/store", d), nprocs=TP, join=False)
        deadline = time.time() + DEADLINE_S
        while not ctx.join(timeout=5):
            if time.time() > deadline:
                for proc in ctx.processes:
                    proc.kill()
                pytest.fail(f"K2 option twin did not finish in {DEADLINE_S} s")
        got = [torch.load(os.path.join(d, f"rank{r}.pt")) for r in range(TP)]
    for c, (rows, opts) in enumerate(CASES):
        for rank in range(TP):
            res = got[rank][c]
            for i, ((bo, bp), (oo, op)) in enumerate(zip(res["base"], res["opt"])):
                where = f"rows {rows} {opts} rank {rank} launch {i}"
                assert torch.equal(_bits(bo), _bits(oo)), where
                assert torch.equal(_bits(bp), _bits(op)), where
                # the layer ran, and every rank has the same output
                assert (bo.float().abs().sum(1) > 0).all(), where
                assert torch.equal(_bits(oo), _bits(got[0][c]["opt"][i][0])), where

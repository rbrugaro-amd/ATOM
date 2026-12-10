# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A Kimi-K3 mono step past 64 rows is its two halves run alone.

Past 64 rows (``config.WIDE_MAX_ROWS``, ``ATOM_K3_MONO_MAX_ROWS``) a step has
a fifth token group, whose AttnRes seam (K1, K2) and up-projection (K2) run
on the first group's CTAs after that group's (``kda.ares_span``,
``moe.UP_SPANS``), K2's down fold takes a second pass of the block, and K2's
ug stage reads the latent of rows ``LDS_LATENT_ROWS`` .. from the peer buffer
(``moe.ug_tile``'s ``peer`` tiles) instead of LDS. Every token's arithmetic is
still the one its 16-row group would do alone, and the requests are
independent, so a wide step must write exactly the bits its two halves write
when each is launched alone -- builds of 40 rows or fewer, one token group
per AttnRes block and the whole latent in LDS, which are the builds served
up to 64 rows today.

K1 runs on one GPU. K2 all-reduces in-kernel over the peer buffer, so its
twin runs on 8 GPUs, a process each (TP8, the width the kernels are built
for), with the deployment's FP8 o_proj / shared experts.
"""

import os
import tempfile
import time
from dataclasses import replace

import pytest
import torch

pytest.importorskip("flydsl", reason="K1 and K2 are FlyDSL kernels")
pytest.importorskip("aiter", reason="K1 and K2 launch through aiter's FlyDSL shim")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("K1 and K2 are gfx950 code", allow_module_level=True)

from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.uncached import uncached_bytes
from atom.mono.weights.packing import pack_ptpc_fp8

NB = 2  # AttnRes block sources
SL = k1.CONV_W - 1 + 4  # the conv window of a 4-draft DSpark deployment
CUDA = {"device": "cuda"}
FP8 = torch.float8_e4m3fn


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


# ---------------------------------------------------------------- K1
def _k1_case(requests, qlen, cap, seed=0):
    """A step as the TP8/DCP8 decode runs it: FP8 in_proj next to a bf16 f_b,
    an fp16 state pool, ReplaySSM records (``cap``) or a slot a token."""
    g = torch.Generator(**CUDA).manual_seed(seed)

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, **CUDA) * scale).to(dtype)

    s = requests * qlen
    slots = s + requests + 2
    perm = torch.randperm(slots, generator=g, **CUDA).int()
    table = perm[:s].view(requests, qlen).clone()
    accepted = torch.randint(1, qlen + 1, (requests,), generator=g, **CUDA).int()
    reads = {"table": table, "accepted": accepted}
    written = {
        "prefix": randn(s, k1.HIDDEN),
        "delta": randn(s, k1.HIDDEN, scale=0.5),
        "blocks": randn(s, NB, k1.HIDDEN),
        "conv_st": randn(slots, SL, k1.QKV, scale=0.5).transpose(1, 2),
        "core": torch.zeros(s, k1.PROJ, dtype=torch.bfloat16, **CUDA),
        "rstate": randn(slots, k1.NH, k1.HD, k1.HD, scale=0.5, dtype=torch.float16),
    }
    if cap:
        checkpoints = perm[s : s + requests].clone()
        table[:, 0], table[:, 1:] = checkpoints, 0
        # none committed, some replayed, some flushed (cap 16, window 5:
        # a flush past 6 committed records)
        h_rec = [(-1, 0, 3, 6, 9, 11)[r % 6] for r in range(requests)]
        write_pos = torch.full((slots,), -1, dtype=torch.int32, **CUDA)
        write_pos[checkpoints.long()] = torch.tensor(h_rec, dtype=torch.int32, **CUDA)
        reads |= {"slot_idx": checkpoints, "write_pos": write_pos}
        records = (slots, k1.NH, cap, k1.HD)
        written |= {
            "rbuf_k": randn(*records, scale=0.1),
            "rbuf_u": randn(*records, scale=0.1),
            "rbuf_g": -randn(*records, scale=0.1, dtype=torch.float32).abs(),
        }
    w_in = torch.zeros(k1.NPROJ, k1.HIDDEN, dtype=FP8, **CUDA)
    w_in[: k1.FUSED] = (torch.randn(k1.FUSED, k1.HIDDEN, generator=g, **CUDA) * 2).to(
        FP8
    )
    weights = {
        "ares_nw": 1 + randn(k1.HIDDEN, scale=0.1),
        "ares_qk": randn(k1.HIDDEN, scale=0.05),
        "in_nw": 1 + randn(k1.HIDDEN, scale=0.1),
        "w_in": pack_ptpc_fp8(w_in),
        "w_in_s": torch.rand(k1.NPROJ, generator=g, **CUDA) * 0.01 + 0.002,
        "w_fb": randn(k1.PROJ, k1.HD, scale=0.05),
        "conv_w": randn(k1.QKV, k1.CONV_W, scale=0.3, dtype=torch.float32),
        "a_log": torch.empty(k1.NH, **CUDA).uniform_(0.0, 2.7, generator=g),
        "dt_bias": randn(k1.PROJ, scale=0.5, dtype=torch.float32),
        "on_w": 1 + randn(k1.HD, scale=0.1, dtype=torch.float32),
    }
    key = k1.KdaPreBuild(
        tokens=s,
        qlen=qlen,
        nblocks=NB,
        delta=True,
        state_len=SL,
        state16=True,
        w8=True,
        fb_bf16=True,
        replay_cap=cap,
        replay_window=qlen if cap else 0,
        **k1.gemv_staging(s),
    )
    return key, weights, written, reads


def _k1_launch(key, weights, out, reads, req0, req1):
    """Requests req0 .. req1 of the case, on their rows of ``out`` (the pools
    whole: a request writes its own slots)."""
    qlen = key.qlen
    r0, r1 = req0 * qlen, req1 * qlen
    key = replace(key, tokens=r1 - r0, **k1.gemv_staging(r1 - r0))
    assert not k1.lds_refusal(key)
    rows = {n: out[n][r0:r1] for n in ("prefix", "delta", "blocks", "core")}
    rd = {
        n: reads[n][req0:req1] for n in ("table", "accepted", "slot_idx") if n in reads
    }
    p = torch.Tensor.data_ptr
    replay, keep = 0, None
    if key.replay_cap:
        bufs = {**rd, "write_pos": reads["write_pos"], **out}
        keep = torch.tensor([p(bufs[n]) for n in k1.REPLAY_TABLE], **CUDA)
        replay = p(keep)
    scratch = uncached_bytes(-(-k1.scratch_bytes(key) // 16) * 16, out["core"].device)
    plain = uncached_bytes(k1.plain_bytes(key), out["core"].device)
    w, blocks = weights, rows["blocks"]
    conv, rstate = out["conv_st"], out["rstate"]
    args = k1.ABI.pack({
        "prefix": p(rows["prefix"]), "delta": p(rows["delta"]), "blocks": p(blocks),
        "blk_sm": blocks.stride(0), "blk_sr": blocks.stride(1),
        "ares_nw": p(w["ares_nw"]), "ares_qk": p(w["ares_qk"]),
        "in_nw": p(w["in_nw"]), "w_in": p(w["w_in"]), "w_fb": p(w["w_fb"]),
        "w_in_s": p(w["w_in_s"]), "w_fb_s": 0,
        "conv_w": p(w["conv_w"]), "conv_st": p(conv),
        "cs_seq": conv.stride(0), "cs_dim": conv.stride(1), "cs_tok": conv.stride(2),
        "a_log": p(w["a_log"]), "dt_bias": p(w["dt_bias"]), "on_w": p(w["on_w"]),
        "rstate": p(rstate), "rs_seq": rstate.stride(0),
        "st_idx": p(rd["table"]), "st_stride": rd["table"].stride(0),
        "num_acc": p(rd["accepted"]), "replay": replay,
        "core_out": p(rows["core"]), "x_dbg": 0, "proj_dbg": 0,
        "scratch": p(scratch), "plain": p(plain), "layer": 1, "tl": 0,
    })  # fmt: skip
    _run_compiled(k1.build(key), *args, torch.cuda.current_stream())
    torch.cuda.synchronize()
    del keep


@pytest.mark.parametrize(
    ("requests", "qlen", "cap"),
    [(16, 5, 16), (16, 5, 0), (14, 5, 16), (13, 5, 16), (80, 1, 0)],
    ids=["80-replay", "80-slots", "70-replay", "65-replay", "80-decode"],
)
def test_k1_wide_step_is_its_halves(requests, qlen, cap):
    key, weights, written, reads = _k1_case(requests, qlen, cap)
    assert k1.groups(key.tokens) == 5 and k1.ares_span(4) == 0
    wide = {n: t.clone() for n, t in written.items()}
    _k1_launch(key, weights, wide, reads, 0, requests)
    halves = {n: t.clone() for n, t in written.items()}
    half = requests // 2
    _k1_launch(key, weights, halves, reads, 0, half)
    _k1_launch(key, weights, halves, reads, half, requests)
    for name in written:
        assert torch.equal(_bits(wide[name]), _bits(halves[name])), name
    # the step ran: every row's core, and the states moved
    assert (wide["core"].abs().sum(1) > 0).all()
    assert not torch.equal(wide["rstate"], written["rstate"])


# ---------------------------------------------------------------- K2 (TP8)
TP = 8
K2_LAYER = 129  # a K2 launch's mailbox tag (``runner.K2_TAG0`` + layer 1)
DEADLINE_S = int(os.environ.get("K3_TWIN_DEADLINE", "900"))


def _k2_weights(rank, seed=1):
    """One rank's K2 operands, random: the replicated ones (seam, router,
    latent down, its norm) alike on every rank, the TP shards its own."""
    from atom.models.kimi_k3.mono.kernels.stages import moe as k2b
    from atom.models.kimi_k3.mono.layouts import SCALE_GROUP_ALIGN, SCALE_ROW_ALIGN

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


def _k2_inputs(rank, rows, seed=2):
    """A step's K2 inputs: the attention core is the rank's own; the residual
    stream (prefix, blocks) is replicated."""
    same = torch.Generator(**CUDA).manual_seed(seed)
    own = torch.Generator(**CUDA).manual_seed(seed * 100 + rank)
    H = k1.HIDDEN
    return {
        "core": (torch.randn(rows, k1.PROJ, generator=own, **CUDA)).to(torch.bfloat16),
        "prefix": torch.randn(rows, H, generator=same, **CUDA).to(torch.bfloat16),
        "blocks": torch.randn(rows, NB, H, generator=same, **CUDA).to(torch.bfloat16),
    }


def _k2_worker(rank, init, rows, out_dir):
    """One TP rank: K2 at ``rows`` rows, then its two halves. With
    ``K3_TWIN_DIAG=1`` the builds' waits are bounded and the ones that gave
    up are logged (``K3_TWIN_LOG_DIR``, else ``out_dir``: rank<r>.log)."""
    from atom.models.kimi_k3.mono.kernels import layer as k2
    from atom.models.kimi_k3.mono.kernels.stages import moe as k2b
    from atom.mono.runtime.debug import DIAG_BYTES, given_up_waits, region_namer
    from atom.mono.runtime.mailboxes import StepMailboxes
    from atom.mono.runtime.peer_memory import PeerBuffer

    diag = os.environ.get("K3_TWIN_DIAG") == "1"
    log_path = os.path.join(
        os.environ.get("K3_TWIN_LOG_DIR", out_dir), f"rank{rank}.log"
    )
    t0 = time.time()

    def log(msg):
        with open(log_path, "a") as f:
            f.write(f"+{time.time() - t0:7.1f}s {msg}\n")

    torch.cuda.set_device(rank)
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=TP)
    group = dist.group.WORLD
    dev = torch.device("cuda", rank)
    keys = {
        n: k2.K2Build(tokens=n, nblocks=NB, w8=True, diag=diag)
        for n in sorted({rows, rows // 2, rows - rows // 2})
    }
    log(f"rows {rows} diag {diag}")
    peers = PeerBuffer(
        max(k2.peer_bytes(n) for n in keys),
        group,
        rank,
        TP,
        dev,
        plain_bytes=max(k2.plain_bytes(k) for k in keys.values()),
    )
    log("peer buffer mapped")
    # the debug records past every region, cleared with them at each step
    diag_off = -(-max(k2.scratch_bytes(k) for k in keys.values()) // 256) * 256
    scratch = uncached_bytes(diag_off + (DIAG_BYTES if diag else 16), dev)
    queue = uncached_bytes(k2b.QUEUE_BYTES, dev)
    mailboxes = StepMailboxes(peers, scratch, queue, debug=diag)
    w = _k2_weights(rank)
    x = _k2_inputs(rank, rows)
    p = torch.Tensor.data_ptr
    log("operands ready")

    def launch(r0, r1):
        core, prefix = x["core"][r0:r1], x["prefix"][r0:r1].clone()
        blocks = x["blocks"][r0:r1]
        out = torch.empty_like(prefix)
        mailboxes.begin_step()
        args = k2.ABI.pack({
            "core": p(core), "w_o": p(w["w_o"]), "prefix": p(prefix),
            "blocks": p(blocks), "blk_sm": blocks.stride(0),
            "blk_sr": blocks.stride(1), "ares_nw": p(w["ares_nw"]),
            "ares_qk": p(w["ares_qk"]), "in_nw": p(w["in_nw"]),
            "w_gate": p(w["w_gate"]), "bias": p(w["bias"]), "w_ld": p(w["w_ld"]),
            "w_sgu": p(w["w_sgu"]), "w_sd": p(w["w_sd"]), "w_o_s": p(w["w_o_s"]),
            "w_sgu_s": p(w["w_sgu_s"]), "w_sd_s": p(w["w_sd_s"]), "w13": p(w["w13"]),
            "w13s": p(w["w13s"]), "w2": p(w["w2"]), "w2s": p(w["w2s"]),
            "ln_w": p(w["ln_w"]), "w_up": p(w["w_up"]), "out": p(out),
            "scratch": p(scratch), "plain": p(peers.plain),
            "queue": p(queue) + k2b.queue_offset(K2_LAYER),
            "peers": peers.addresses.data_ptr(), "rank": rank,
            "layer": K2_LAYER, "reset": 0,
            "diag": p(scratch) + diag_off if diag else 0, "tl": 0,
        })  # fmt: skip
        launcher = k2.build(keys[r1 - r0])
        log(f"launch rows {r0}..{r1}")
        _run_compiled(launcher, *args, torch.cuda.current_stream())
        torch.cuda.synchronize()
        log(f"done rows {r0}..{r1}")
        if diag:
            waits = given_up_waits(
                scratch[diag_off : diag_off + DIAG_BYTES], region_namer(k2.REGIONS)
            )
            for line in waits:
                log(f"gave up: {line}")
            missing = mailboxes.missing_ranks()
            if missing:
                log(f"step fence: ranks {missing} never arrived")
        return out, prefix

    half = rows // 2
    wide, wide_prefix = launch(0, rows)
    lo, lo_prefix = launch(0, half)
    hi, hi_prefix = launch(half, rows)
    torch.save(
        {
            "wide": wide.cpu(),
            "halves": torch.cat([lo, hi]).cpu(),
            "wide_prefix": wide_prefix.cpu(),
            "halves_prefix": torch.cat([lo_prefix, hi_prefix]).cpu(),
        },
        os.path.join(out_dir, f"rank{rank}.pt"),
    )
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < TP, reason="K2 is a TP8 kernel")
@pytest.mark.parametrize("rows", [80, 70])
def test_k2_wide_step_is_its_halves(rows):
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as d:
        ctx = mp.spawn(
            _k2_worker,
            args=(f"file://{d}/store", rows, d),
            nprocs=TP,
            join=False,
        )
        deadline = time.time() + DEADLINE_S
        while not ctx.join(timeout=5):
            if time.time() > deadline:
                for proc in ctx.processes:
                    proc.kill()
                pytest.fail(f"K2 twin at {rows} rows did not finish in {DEADLINE_S} s")
        got = [torch.load(os.path.join(d, f"rank{r}.pt")) for r in range(TP)]
    for rank, res in enumerate(got):
        assert torch.equal(_bits(res["wide"]), _bits(res["halves"])), rank
        assert torch.equal(_bits(res["wide_prefix"]), _bits(res["halves_prefix"]))
        # the layer ran: every row has an output, the same on every rank
        assert (res["wide"].float().abs().sum(1) > 0).all()
        assert torch.equal(_bits(res["wide"]), _bits(got[0]["wide"])), rank

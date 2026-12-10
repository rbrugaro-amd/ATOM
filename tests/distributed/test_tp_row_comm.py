# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Row-tail collective backends (`atom.distributed.tp_row_comm`) on CPU fakes.

Each TP rank is a thread with its own fake group and communicators; the
collectives meet at a barrier. The fakes compute exact results, so these
tests check the dispatch, the fallbacks, the agreement votes, the padding and
the row layout, not the aiter kernels (see `test_tp_row_comm_gpu.py`)."""

import importlib
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

trc = importlib.import_module("atom.distributed.tp_row_comm")
envs = importlib.import_module("atom.utils.envs")

W = 8
H = 64  # 128 B bf16 rows


class _World:
    """Exchange of one value per rank, in rank order."""

    def __init__(self, world=W):
        self.world = world
        self.barrier = threading.Barrier(world, timeout=30)
        self.slots = [None] * world

    def exchange(self, rank, value):
        self.slots[rank] = value
        self.barrier.wait()
        out = list(self.slots)
        self.barrier.wait()
        return out

    def rs(self, rank, x, chunk):
        """Exact sum over ranks of `x` (ragged rows read as zero), rank's rows."""
        xs = self.exchange(rank, x)
        full = torch.zeros(
            (chunk * self.world,) + tuple(x.shape[1:]), dtype=torch.float64
        )
        for t in xs:
            full[: t.shape[0]] += t.double()
        return full[rank * chunk : (rank + 1) * chunk].to(x.dtype)

    def ag(self, rank, x):
        return torch.cat(self.exchange(rank, x))


class _CA:
    def __init__(self, rs_max=1 << 30, ag_max=1 << 30, ok=True):
        self.disabled = not ok
        self.rs_max, self.ag_max = rs_max, ag_max

    def _has_gather_scatter_kernel(self):
        return True

    def should_custom_rs(self, x, dim):
        return dim == 0 and x.numel() * x.element_size() <= self.rs_max

    def should_custom_ag(self, x):
        return x.numel() * x.element_size() <= self.ag_max


class _QR:
    def __init__(self, rank, max_size=1 << 30):
        self.disabled = False
        self._ptr = 1000 + rank
        self.use_fp16_kernels = 1
        self.qr_max_size = max_size


class _Group:
    def __init__(self, world, rank, ca=None, qr=None):
        self.world, self.rank = world, rank
        self.world_size = world.world
        self.cpu_group = ("cpu", rank)
        self.unique_name = "tp:0"
        self.device_communicator = SimpleNamespace(ca_comm=ca, qr_comm=qr)
        self.log = []

    def reduce_scatter_tensor(self, x, use_custom=True, dim=0):
        assert dim == 0 and x.shape[0] % self.world_size == 0
        self.log.append(("reduce_scatter", "ca" if use_custom else "nccl"))
        return self.world.rs(self.rank, x, x.shape[0] // self.world_size)

    def all_gather(self, x, use_custom=False, dim=-1):
        assert dim == 0
        self.log.append(("all_gather", "ca" if use_custom else "nccl"))
        return self.world.ag(self.rank, x)


def _vote_for(world):
    def vote(group, ok):
        return all(world.exchange(group.rank, bool(ok)))

    return vote


def _run(world, fn):
    with ThreadPoolExecutor(world.world) as pool:
        return list(pool.map(fn, range(world.world)))


def _partials(tokens, world=W, cols=H, seed=0, dtype=torch.bfloat16):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(tokens, cols, generator=gen).to(dtype) for _ in range(world)]


def _reference_rs(parts, chunk, rank):
    full = torch.zeros(chunk * len(parts), parts[0].shape[1], dtype=torch.float64)
    for p in parts:
        full[: p.shape[0]] += p.double()
    return full[rank * chunk : (rank + 1) * chunk].to(parts[0].dtype)


# ---- env ---------------------------------------------------------------------


def test_env_defaults_keep_nccl(monkeypatch):
    for name in (
        "ATOM_K3_ROW_TAIL_COMM",
        "ATOM_K3_ROW_TAIL_FLY_LEVEL",
        "ATOM_K3_ROW_TAIL_FLY_AG_QUANT",
        "ATOM_K3_ROW_TAIL_FLY_AG_CA",
        "ATOM_K3_ROW_TAIL_MAX_BYTES",
    ):
        monkeypatch.delenv(name, raising=False)
    assert envs.ATOM_K3_ROW_TAIL_COMM == "nccl"
    assert envs.ATOM_K3_ROW_TAIL_FLY_LEVEL == "fp"
    assert envs.ATOM_K3_ROW_TAIL_FLY_AG_QUANT is False
    assert envs.ATOM_K3_ROW_TAIL_FLY_AG_CA is False
    assert envs.ATOM_K3_ROW_TAIL_MAX_BYTES == 256 << 20
    assert trc.row_tail_comm(object()) is None


def test_env_rejects_unknown_backend(monkeypatch):
    monkeypatch.setenv("ATOM_K3_ROW_TAIL_COMM", "rccl")
    with pytest.raises(ValueError):
        _ = envs.ATOM_K3_ROW_TAIL_COMM
    monkeypatch.setenv("ATOM_K3_ROW_TAIL_COMM", "FLY")
    monkeypatch.setenv("ATOM_K3_ROW_TAIL_FLY_LEVEL", "INT8")
    assert envs.ATOM_K3_ROW_TAIL_COMM == "fly"
    assert envs.ATOM_K3_ROW_TAIL_FLY_LEVEL == "int8"


def test_row_tail_comm_is_cached_per_group_and_setting(monkeypatch):
    group = _Group(_World(1), 0)
    monkeypatch.setenv("ATOM_K3_ROW_TAIL_COMM", "ca")
    a = trc.row_tail_comm(group)
    assert a is trc.row_tail_comm(group) and a.backend == "ca" and not a.built
    monkeypatch.setenv("ATOM_K3_ROW_TAIL_COMM", "fly")
    b = trc.row_tail_comm(group)
    assert b is not a and b.backend == "fly"
    assert trc.row_tail_comm(_Group(_World(1), 0)) is not b
    monkeypatch.setenv("ATOM_K3_ROW_TAIL_FLY_AG_CA", "1")
    c = trc.row_tail_comm(group)
    assert c is not b and c.fly_ag_ca and not b.fly_ag_ca


# ---- ca ------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [8192, 8197, 4101])
def test_ca_backend_matches_reference_and_pads(tokens):
    world = _World()
    parts = _partials(tokens)
    chunk = -(-tokens // W)

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA())
        comm = trc.RowComm(group, "ca", vote=_vote_for(world))
        out = comm.reduce_scatter(parts[rank], chunk)
        gathered = comm.all_gather(out)
        return out, gathered, group.log, comm

    full = None
    for rank, (out, gathered, log, comm) in enumerate(_run(world, on_rank)):
        assert torch.equal(out, _reference_rs(parts, chunk, rank))
        if full is None:
            full = gathered
        assert torch.equal(gathered, full) and gathered.shape[0] == chunk * W
        assert log == [("reduce_scatter", "ca"), ("all_gather", "ca")]
        assert comm.calls == {("reduce_scatter", "ca"): 1, ("all_gather", "ca"): 1}


def test_ca_size_gate_falls_back_to_nccl_per_call():
    world = _World()
    tokens = 4096
    parts = _partials(tokens)
    chunk = tokens // W
    rs_bytes = tokens * H * 2

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA(rs_max=rs_bytes - 1, ag_max=1 << 30))
        comm = trc.RowComm(group, "ca", vote=_vote_for(world))
        out = comm.reduce_scatter(parts[rank], chunk)
        comm.all_gather(out)
        return out, group.log

    for rank, (out, log) in enumerate(_run(world, on_rank)):
        assert torch.equal(out, _reference_rs(parts, chunk, rank))
        assert log == [("reduce_scatter", "nccl"), ("all_gather", "ca")]


def test_ca_missing_on_one_rank_turns_it_off_on_every_rank():
    world = _World()
    parts = _partials(4096)

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA(ok=rank != 3))
        comm = trc.RowComm(group, "ca", vote=_vote_for(world))
        comm.reduce_scatter(parts[rank], 512)
        return comm.ca, group.log

    for ca, log in _run(world, on_rank):
        assert ca is None and log == [("reduce_scatter", "nccl")]


def test_group_without_device_communicator_uses_nccl():
    world = _World()
    parts = _partials(4096)

    def on_rank(rank):
        group = _Group(world, rank)
        del group.device_communicator
        comm = trc.RowComm(group, "fly", vote=_vote_for(world))
        out = comm.reduce_scatter(parts[rank], 512)
        return out, group.log

    for rank, (out, log) in enumerate(_run(world, on_rank)):
        assert torch.equal(out, _reference_rs(parts, 512, rank))
        assert log == [("reduce_scatter", "nccl")]


# ---- qr ------------------------------------------------------------------------


def _fake_qr_op(world, calls):
    def qr_reduce_scatter(handle, inp, out, cast_bf2half):
        rank = handle - 1000
        chunk = out.shape[0]
        if inp.shape[0] > chunk * world.world:
            raise ValueError("input longer than world_size output shards")
        calls.append((rank, tuple(inp.shape), cast_bf2half))
        out.copy_(world.rs(rank, inp, chunk))

    return qr_reduce_scatter


@pytest.fixture
def qr_env(monkeypatch):
    monkeypatch.setattr(trc, "_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(trc, "_gfx", lambda: "gfx950")


@pytest.mark.parametrize("tokens", [8192, 8197])
def test_qr_backend_ragged_rs_without_padding_and_ca_gathers(
    monkeypatch, qr_env, tokens
):
    world = _World()
    calls = []
    monkeypatch.setattr(
        trc, "_load_qr_reduce_scatter", lambda: _fake_qr_op(world, calls)
    )
    parts = _partials(tokens)
    chunk = -(-tokens // W)

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA(), qr=_QR(rank))
        comm = trc.RowComm(group, "qr", vote=_vote_for(world))
        out = comm.reduce_scatter(parts[rank], chunk)
        comm.all_gather(out)
        return out, group.log, comm

    for rank, (out, log, comm) in enumerate(_run(world, on_rank)):
        assert torch.equal(out, _reference_rs(parts, chunk, rank))
        assert log == [("all_gather", "ca")]
        assert comm.calls[("reduce_scatter", "qr")] == 1
    # The build probe (ragged, W*8-1 rows) then the real call, unpadded.
    shapes = sorted({shape for _, shape, _ in calls})
    assert shapes == sorted({(W * 8 - 1, 64), (tokens, H)})
    assert all(cast for _, _, cast in calls)


def test_qr_probe_failure_turns_qr_off(monkeypatch, qr_env):
    world = _World()

    def old_build(handle, inp, out, cast):
        raise ValueError("qr_reduce_scatter: requires four ranks")

    monkeypatch.setattr(trc, "_load_qr_reduce_scatter", lambda: old_build)
    parts = _partials(4096)

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA(), qr=_QR(rank))
        comm = trc.RowComm(group, "qr", vote=_vote_for(world))
        out = comm.reduce_scatter(parts[rank], 512)
        return out, comm.qr, group.log

    for rank, (out, qr, log) in enumerate(_run(world, on_rank)):
        assert qr is None and log == [("reduce_scatter", "ca")]
        assert torch.equal(out, _reference_rs(parts, 512, rank))


def test_qr_needs_gfx950_at_8_ranks(monkeypatch, qr_env):
    world = _World()
    monkeypatch.setattr(trc, "_gfx", lambda: "gfx942")
    monkeypatch.setattr(
        trc, "_load_qr_reduce_scatter", lambda: pytest.fail("must not load")
    )

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA(), qr=_QR(rank))
        comm = trc.RowComm(group, "qr", vote=_vote_for(world))
        comm.ensure_built()
        return comm.qr

    assert _run(world, on_rank) == [None] * W


@pytest.mark.parametrize(
    "dtype,max_size", [(torch.float32, 1 << 30), (torch.bfloat16, 1024)]
)
def test_qr_ineligible_calls_fall_back(monkeypatch, qr_env, dtype, max_size):
    world = _World()
    calls = []
    monkeypatch.setattr(
        trc, "_load_qr_reduce_scatter", lambda: _fake_qr_op(world, calls)
    )
    parts = _partials(4096, dtype=dtype)

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA(), qr=_QR(rank, max_size=max_size))
        comm = trc.RowComm(group, "qr", vote=_vote_for(world))
        out = comm.reduce_scatter(parts[rank], 512)
        return out, group.log

    for rank, (out, log) in enumerate(_run(world, on_rank)):
        assert torch.equal(out, _reference_rs(parts, 512, rank))
        assert log == [("reduce_scatter", "ca")]
    assert {shape for _, shape, _ in calls} == {(W * 8 - 1, 64)}  # the probe only


# ---- fly -----------------------------------------------------------------------


class _FakeQuickRsAgModule:
    FP, INT8, INT6, INT4, RAW = 0, 1, 2, 3, 4

    def __init__(self, world, supported=True, fail_ranks=()):
        self.world = world
        self._supported = supported
        self.fail_ranks = set(fail_ranks)
        self.engines = {}
        mod = self

        class QuickRsAg:
            def __init__(self, cpu_group, max_bytes, level=mod.INT4):
                rank = cpu_group[1]
                if rank in mod.fail_ranks:
                    raise RuntimeError("compile failed")
                self.rank, self.max_bytes, self.level = rank, max_bytes, level
                self.log = []
                self.closed = False
                mod.engines[rank] = self

            def reduce_scatter(self, full, out=None, halo_rows=0):
                assert full.dim() == 2 and full.shape[0] % mod.world.world == 0
                assert full.numel() * full.element_size() <= self.max_bytes
                self.log.append(("rs", self.level, tuple(full.shape)))
                return mod.world.rs(self.rank, full, full.shape[0] // mod.world.world)

            def all_gather(self, shard, out=None, level=None):
                assert shard.dim() == 2
                self.log.append(("ag", self.level if level is None else level))
                return mod.world.ag(self.rank, shard)

            def close(self):
                self.closed = True

        self.QuickRsAg = QuickRsAg

    def supported(self, world_size):
        return self._supported


@pytest.mark.parametrize("tokens", [8192, 8197])
@pytest.mark.parametrize(
    "level,ag_quant,moe_ag_level",
    [("fp", False, 4), ("fp", True, 4), ("int8", False, 4), ("int8", True, None)],
)
def test_fly_backend_levels_and_sites(
    monkeypatch, tokens, level, ag_quant, moe_ag_level
):
    world = _World()
    fake = _FakeQuickRsAgModule(world)
    monkeypatch.setattr(trc, "_load_quick_rs_ag", lambda: fake)
    parts = _partials(tokens, cols=7 * 16)
    chunk = -(-tokens // W)

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA())
        comm = trc.RowComm(
            group, "fly", fly_level=level, fly_ag_quant=ag_quant, vote=_vote_for(world)
        )
        out = comm.reduce_scatter(parts[rank], chunk)
        moe_in = comm.all_gather(out, trc.SITE_MOE_INPUT)
        resid = comm.all_gather(out, trc.SITE_RESIDUAL)
        front = comm.all_gather(out, trc.SITE_MOE_FRONT)
        return out, moe_in, resid, front, group.log

    results = _run(world, on_rank)
    want_level = getattr(fake, level.upper())
    for rank, (out, moe_in, resid, front, log) in enumerate(results):
        assert torch.equal(out, _reference_rs(parts, chunk, rank))
        assert out.shape == (chunk, 7 * 16)
        assert torch.equal(moe_in, resid) and moe_in.shape[0] == chunk * W
        assert torch.equal(front, resid)
        assert log == []  # nothing reached the group's own collectives
        eng = fake.engines[rank]
        assert eng.level == want_level
        assert eng.log == [
            ("rs", want_level, (chunk * W, 7 * 16)),
            ("ag", want_level if moe_ag_level is None else moe_ag_level),
            ("ag", fake.RAW),
            # The MoE front (ATOM_K3_ROW_TAIL_LOCAL_FRONT) is never quantized.
            ("ag", fake.RAW),
        ]


@pytest.mark.parametrize(
    "level,ag_quant,ag_max,moe_in_path",
    [
        ("fp", False, 1 << 30, "ca"),
        ("int8", True, 1 << 30, "fly"),
        ("fp", False, 16, "fly_raw"),
    ],
    ids=["exact", "quantized-moe-input", "ca-refuses"],
)
def test_fly_ag_ca_sends_exact_gathers_to_ca(
    monkeypatch, level, ag_quant, ag_max, moe_in_path
):
    """ATOM_K3_ROW_TAIL_FLY_AG_CA: every exact gather takes ca where it
    accepts it; a quantized MoE-input gather and the reduce-scatters stay on
    FlyDSL; same rows either way."""
    world = _World()
    fake = _FakeQuickRsAgModule(world)
    monkeypatch.setattr(trc, "_load_quick_rs_ag", lambda: fake)
    tokens = 8197
    parts = _partials(tokens, cols=7 * 16)
    chunk = -(-tokens // W)

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA(ag_max=ag_max))
        comm = trc.RowComm(
            group,
            "fly",
            fly_level=level,
            fly_ag_quant=ag_quant,
            fly_ag_ca=True,
            vote=_vote_for(world),
        )
        out = comm.reduce_scatter(parts[rank], chunk)
        gathers = [
            comm.all_gather(out, site)
            for site in (trc.SITE_MOE_FRONT, trc.SITE_MOE_INPUT, trc.SITE_RESIDUAL)
        ]
        return out, gathers, comm.calls

    exact_path = "fly_raw" if ag_max == 16 else "ca"
    results = _run(world, on_rank)
    want = torch.cat([out for out, _, _ in results])
    for rank, (out, (front, moe_in, resid), calls) in enumerate(results):
        assert torch.equal(out, _reference_rs(parts, chunk, rank))
        assert torch.equal(front, want) and torch.equal(resid, want)
        assert torch.equal(moe_in, want)  # the fake's quantized gather is exact
        paths = Counter({("reduce_scatter", "fly"): 1})
        paths[("all_gather", exact_path)] += 2
        paths[("all_gather", moe_in_path)] += 1
        assert calls == paths


def test_fly_flattens_trailing_dims():
    world = _World()
    fake = _FakeQuickRsAgModule(world)
    parts = [p.view(512, 4, 16) for p in _partials(512)]

    def on_rank(rank):
        group = _Group(world, rank)
        comm = trc.RowComm(group, "fly", vote=_vote_for(world))
        comm._fly_raw, comm.built = fake.RAW, True
        comm.fly = fake.QuickRsAg(group.cpu_group, 1 << 30, level=fake.FP)
        out = comm.reduce_scatter(parts[rank], 64)
        return out, comm.all_gather(out)

    for rank, (out, gathered) in enumerate(_run(world, on_rank)):
        assert out.shape == (64, 4, 16) and gathered.shape == (512, 4, 16)
        ref = _reference_rs([p.reshape(512, 64) for p in parts], 64, rank)
        assert torch.equal(out.reshape(64, 64), ref)


def test_fly_oversize_and_dtype_fall_back_to_ca(monkeypatch):
    world = _World()
    fake = _FakeQuickRsAgModule(world)
    monkeypatch.setattr(trc, "_load_quick_rs_ag", lambda: fake)
    tokens = 4096
    parts = _partials(tokens)
    f32 = _partials(tokens, dtype=torch.float32)
    max_bytes = tokens * H * 2 - 16  # just under the bf16 RS input

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA())
        comm = trc.RowComm(group, "fly", max_bytes=max_bytes, vote=_vote_for(world))
        a = comm.reduce_scatter(parts[rank], 512)
        b = comm.reduce_scatter(f32[rank], 512)
        g = comm.all_gather(a)  # 512 x 64 x 2 x 8 > max_bytes too
        return a, b, g, group.log

    for rank, (a, b, g, log) in enumerate(_run(world, on_rank)):
        assert torch.equal(a, _reference_rs(parts, 512, rank))
        assert torch.equal(b, _reference_rs(f32, 512, rank))
        assert log == [
            ("reduce_scatter", "ca"),
            ("reduce_scatter", "ca"),
            ("all_gather", "ca"),
        ]
        assert fake.engines[rank].log == []


@pytest.mark.parametrize(
    "case", ["no-module", "unsupported", "one-rank-fails-to-compile"]
)
def test_fly_unavailable_turns_it_off_on_every_rank(monkeypatch, case):
    world = _World()
    if case == "no-module":

        def load():
            raise ImportError("no QuickRsAg")

        monkeypatch.setattr(trc, "_load_quick_rs_ag", load)
        fake = None
    else:
        fake = _FakeQuickRsAgModule(
            world,
            supported=case != "unsupported",
            fail_ranks={5} if case == "one-rank-fails-to-compile" else (),
        )
        monkeypatch.setattr(trc, "_load_quick_rs_ag", lambda: fake)
    parts = _partials(4096)

    def on_rank(rank):
        group = _Group(world, rank, ca=_CA())
        comm = trc.RowComm(group, "fly", vote=_vote_for(world))
        out = comm.reduce_scatter(parts[rank], 512)
        return out, comm.fly, group.log

    for rank, (out, fly, log) in enumerate(_run(world, on_rank)):
        assert fly is None and log == [("reduce_scatter", "ca")]
        assert torch.equal(out, _reference_rs(parts, 512, rank))
    if case == "one-rank-fails-to-compile":
        assert all(e.closed for e in fake.engines.values())


def test_build_waits_outside_capture(monkeypatch):
    world = _World(1)
    group = _Group(world, 0, ca=_CA())
    comm = trc.RowComm(group, "ca", vote=lambda g, ok: ok)
    capturing = [True]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    x = torch.ones(8, H, dtype=torch.bfloat16)
    comm.reduce_scatter(x, 8)
    assert not comm.built and group.log == [("reduce_scatter", "nccl")]
    capturing[0] = False
    comm.reduce_scatter(x, 8)
    assert comm.built and group.log[-1] == ("reduce_scatter", "ca")


# ---- TpRowShard ----------------------------------------------------------------


def test_tp_row_shard_routes_through_the_row_tail_comm(monkeypatch):
    with atom_without_aiter() as load:
        tp_rows = load("atom.distributed.tp_rows")
    world = _World()
    tokens = 4101
    chunk = -(-tokens // W)
    parts = _partials(tokens)
    local = threading.local()
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: local.group)
    monkeypatch.setenv("ATOM_K3_ROW_TAIL_COMM", "ca")

    def on_rank(rank):
        local.group = _Group(world, rank, ca=_CA())
        local.group._atom_row_tail_comms = {
            ("ca", "fp", False, False, 256 << 20, False): trc.RowComm(
                local.group, "ca", vote=_vote_for(world)
            )
        }
        rows = tp_rows.TpRowShard(tokens, W, rank, row_tail=True)
        plain = tp_rows.TpRowShard(tokens, W, rank)
        assert rows.comm is not None and plain.comm is None
        out = rows.scatter(parts[rank])
        gathered = rows.gather(out, trc.SITE_MOE_INPUT)
        return out, gathered, local.group.log

    for rank, (out, gathered, log) in enumerate(_run(world, on_rank)):
        assert torch.equal(out, _reference_rs(parts, chunk, rank))
        assert gathered.shape[0] == tokens  # the padded rows are dropped
        assert log == [("reduce_scatter", "ca"), ("all_gather", "ca")]

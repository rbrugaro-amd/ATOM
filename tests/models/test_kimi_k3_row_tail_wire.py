# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The quantized row-tail gathers on CPU-simulated TP ranks:

* ATOM_K3_ROW_TAIL_MOE_INPUT_FP8: with the local front, the MoE-input gather
  moves the shared gate_up's per-token FP8 input (data + scales) quantized
  on the owner, instead of bf16;
* ATOM_K3_ROW_TAIL_ROUTED_WIRE: with the local front, the owner routes and
  quantizes the latent and the gather moves top-k weights / ids and the
  quantized latent + scales instead of the logits and the bf16 latent;
* ATOM_K3_ROW_TAIL_AG_GROUPED: a gather of several tensors takes one
  custom-all-reduce `all_gatherv` launch.

Each keeps the layer bit for bit: the quantizers and the routing are per
row, and every gather is a byte copy. The simulated group, the layer builder
and the stubs come from the row-tail test module (`test_kimi_k3_row_tail`)."""

# Its fixtures are imported by name, so tests taking them redefine the import.
# ruff: noqa: F811

import logging
import threading
from types import SimpleNamespace

import pytest
import test_kimi_k3_row_tail as rt
import torch
from test_kimi_k3_row_tail import (  # noqa: F401 - fixtures used by name
    EXPERTS,
    HIDDEN,
    LATENT,
    WORLD,
    _AlwaysCustom,
    _events,
    _inputs,
    _layers,
    imported_modules,
    logged,
    ranks,
    stub_block_parts,
)

FP8 = torch.float8_e4m3fn
TOPK = 2


def _rows_of(x):
    return x[0].shape[0] if isinstance(x, tuple) else x.shape[0]


def _logs(name, fn):
    """`rt._logs` for a callable whose first argument may be a tuple."""

    def run(x, *args, **kwargs):
        _events.log.append((name, _rows_of(x)))
        return fn(x, *args, **kwargs)

    return run


def _q8(x):
    """A per-token FP8 quant: each row's bytes depend on that row only."""
    scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
    return (x.float() / scale).to(FP8), scale


def _q_latent(x):
    """Stands in for the experts' MXFP4 quant: 1-byte data and 1-byte
    per-group scales, per row."""
    groups = x.float().abs().reshape(x.shape[0], -1, 4).amax(-1)
    return x.to(FP8), groups.clamp(0, 255).to(torch.uint8)


def _route(logits):
    w, ids = logits.float().topk(TOPK, dim=-1)
    return w, ids.to(torch.int32)


def _experts_of(xq, scale, w, ids, share):
    gain = scale.float().mean(-1, keepdim=True) * (w * ids).sum(-1, keepdim=True)
    return (share * torch.tanh(xq.float() * gain * 1e-3)).to(torch.bfloat16)


def _wire_layers(layer_num, *, routed_wire=False, moe_input_fp8=False):
    """`_layers` with the local front, experts that route and quantize as
    the routed wire does, and shared experts that quantize per token as
    the FP8 MoE input does, so the plain path and the wire paths compute
    the same function. The two flags turn the wire paths on."""
    w = rt._weights()
    layers = _layers(layer_num)
    for rank, layer in enumerate(layers):
        moe = layer.block_sparse_moe
        share = (rank + 1) / (WORLD * (WORLD + 1) / 2)
        moe.row_tail_local_front = True
        moe.row_tail_routed_wire = routed_wire
        moe.row_tail_moe_input_fp8 = moe_input_fp8

        def experts(latent, logits, share=share):
            return _experts_of(*_q_latent(latent), *_route(logits), share)

        def routed_rows(xq, tw, tids, scale, share=share):
            return _experts_of(xq, scale, tw, tids, share)

        moe.experts.fn = _logs("experts", experts)
        moe.experts.routed_wire_refusal = lambda rows: None
        moe.experts.route_rows = _logs("route_rows", lambda lat, lg: _route(lg))
        moe.experts.quantize_rows_for_experts = _logs("quantize_latent", _q_latent)
        moe.experts.forward_routed_rows = _logs("experts_routed", routed_rows)

        def shared(x, share=share):
            q, s = x if isinstance(x, tuple) else _q8(x)
            y = (q.float() * s) @ w["shared"].float()
            return (share * torch.tanh(y)).to(torch.bfloat16)

        moe.shared_experts.fn = _logs("shared_experts", shared)
        moe.shared_experts.gate_up_proj = SimpleNamespace(
            per_token_fp8_input=lambda: True,
            quantize_input=_logs("quantize_input", _q8),
        )
    return layers


@pytest.fixture
def widths(monkeypatch):
    """Logs the row bytes of every all-gather the simulated group runs."""
    log = threading.local()
    group = rt.tp_rows.get_tp_group()

    def all_gather(x, use_custom=False, dim=0):
        log.cols.append(x.shape[1] * x.element_size())
        return group.all_gather(x, use_custom=use_custom, dim=dim)

    monkeypatch.setattr(
        rt.tp_rows,
        "get_tp_group",
        lambda: SimpleNamespace(
            reduce_scatter_tensor=group.reduce_scatter_tensor, all_gather=all_gather
        ),
    )
    return log


def _run(logged, widths, layers, inputs):
    def forward(rank):
        widths.cols = []
        return layers[rank](None, *(x.clone() for x in inputs)), widths.cols

    return logged(forward)


# ---- the gather helpers -------------------------------------------------


@pytest.mark.parametrize(
    "dtype,cols",
    [
        (torch.float8_e4m3fn, 16),
        (torch.float32, 1),
        (torch.int32, 3),
        (torch.uint8, 3),
        (torch.bfloat16, 5),
    ],
)
def test_words_round_trip(dtype, cols):
    gen = torch.Generator().manual_seed(1)
    x = (100 * torch.randn(5, cols, generator=gen)).to(dtype)
    words = rt.tp_row_comm.as_words(x)
    assert words.element_size() == 2 or words.dtype == torch.uint8
    back = rt.tp_row_comm.from_words(torch.cat([words, words]), x)
    assert back.dtype == dtype and back.shape == (10, cols)
    assert torch.equal(back[5:].view(torch.uint8), x.view(torch.uint8))


@pytest.mark.parametrize("tokens", [4096, 4101])
def test_gather_parts_moves_bytes_and_drops_pad_rows(ranks, tokens):
    gen = torch.Generator().manual_seed(tokens)
    parts = [
        torch.randn(tokens, 16, generator=gen).to(FP8),
        torch.rand(tokens, 1, generator=gen),
        torch.randint(0, 900, (tokens, 3), generator=gen, dtype=torch.int32),
        torch.randint(0, 255, (tokens, 3), generator=gen).to(torch.uint8),
    ]

    def on_rank(rank):
        rows = rt.tp_rows.TpRowShard(tokens, WORLD, rank)
        return rows.gather_parts([rows.shard(p) for p in parts])

    for got in ranks(on_rank):
        for g, want in zip(got, parts):
            assert g.dtype == want.dtype and g.shape == want.shape
            assert torch.equal(g.view(torch.uint8), want.view(torch.uint8))


class _GatherV(_AlwaysCustom):
    """A custom all-reduce communicator with a grouped all-gather; it takes
    the call unless `declines`, and logs the dtypes it was handed."""

    def __init__(self, group, declines=False):
        self.group = group
        self.declines = declines
        self.launches = []

    def custom_all_gatherv(self, inps, sizes=None):
        self.launches.append([t.dtype for t in inps])
        if self.declines:
            return None
        return [self.group.all_gather(t, use_custom=True, dim=0) for t in inps]


def _parts_comm(ranks, backend="ca", grouped=True, declines=False, **kwargs):
    """A RowComm per rank over the simulated group, gathering 3 parts."""
    tokens = 4101
    gen = torch.Generator().manual_seed(5)
    # 16-byte rows: what the FlyDSL gather takes.
    parts = [
        torch.randn(tokens, 16, generator=gen).to(FP8),
        torch.rand(tokens, 4, generator=gen),
        torch.randint(0, 900, (tokens, 4), generator=gen, dtype=torch.int32),
    ]

    def on_rank(rank):
        group = rt.tp_rows.get_tp_group()
        ca = _GatherV(group, declines)
        backend_group = SimpleNamespace(
            world_size=WORLD,
            device_communicator=SimpleNamespace(ca_comm=ca),
            reduce_scatter_tensor=group.reduce_scatter_tensor,
            all_gather=group.all_gather,
        )
        comm = rt.tp_row_comm.RowComm(
            backend_group, backend, grouped=grouped, vote=lambda g, ok: ok, **kwargs
        )
        rows = rt.tp_rows.TpRowShard(tokens, WORLD, rank)
        rows.comm = comm
        return rows.gather_parts([rows.shard(p) for p in parts]), comm, ca

    out = ranks(on_rank)
    for got, _, _ in out:
        for g, want in zip(got, parts):
            assert torch.equal(g.view(torch.uint8), want.view(torch.uint8))
    return out


def test_grouped_parts_take_one_all_gatherv_launch(ranks):
    for _, comm, ca in _parts_comm(ranks):
        assert ca.launches == [[torch.uint8] * 3]
        assert comm.calls == {("all_gather_parts", "ca_v"): 1}


def test_grouped_parts_fall_back_when_all_gatherv_declines(ranks):
    for _, comm, ca in _parts_comm(ranks, declines=True):
        assert len(ca.launches) == 1
        assert comm.calls == {("all_gather", "ca"): 3}


def test_parts_without_grouping_gather_one_by_one(ranks):
    for _, comm, ca in _parts_comm(ranks, grouped=False):
        assert ca.launches == []
        assert comm.calls == {("all_gather", "ca"): 3}


def test_fly_never_quantizes_parts(ranks):
    """Under a quantized FlyDSL level with the MoE-input gather quantized,
    the parts still move as RAW bytes."""

    class _Fly:
        def __init__(self, group):
            self.group, self.levels = group, []

        def all_gather(self, x, level=None):
            self.levels.append(level)
            return self.group.all_gather(x, use_custom=False, dim=0)

    def build(comm):
        comm.built = True
        comm.fly = _Fly(comm.group)
        comm._fly_raw = "RAW"
        return comm

    orig = rt.tp_row_comm.RowComm.ensure_built
    try:
        rt.tp_row_comm.RowComm.ensure_built = lambda self: (
            None if self.built else build(self)
        )
        out = _parts_comm(
            ranks, backend="fly", grouped=False, fly_level="int8", fly_ag_quant=True
        )
    finally:
        rt.tp_row_comm.RowComm.ensure_built = orig
    for _, comm, _ in out:
        assert comm.fly.levels == ["RAW", "RAW", "RAW"]
        assert comm.calls == {("all_gather", "fly_raw"): 3}


# ---- the layer ----------------------------------------------------------


@pytest.mark.parametrize("layer_num", [4, 5], ids=["block-closes", "mid-block"])
@pytest.mark.parametrize("tokens", [4096, 4101])
def test_moe_input_fp8_keeps_the_layer_bit_for_bit(
    logged, widths, monkeypatch, tokens, layer_num
):
    """The owner quantizes its rows with gate_up's own per-token quant and
    the gather moves FP8 data + scales (half the bytes); the shared experts
    take them as their quantized input, so the layer is unchanged."""
    inputs = _inputs(tokens)
    plain = _run(logged, widths, _wire_layers(layer_num), inputs)
    fp8 = _run(logged, widths, _wire_layers(layer_num, moe_input_fp8=True), inputs)
    chunk = -(-tokens // WORLD)
    for ((want, want_cols), want_log), ((got, cols), log) in zip(plain, fp8):
        assert all(torch.equal(a, b) for a, b in zip(got, want))
        # logits, latent, MoE input (bf16), residual
        assert want_cols == [EXPERTS * 2, LATENT * 2, HIDDEN * 2, HIDDEN * 2]
        # logits, latent, MoE input as fp8 data + fp32 scales, residual
        assert cols == [EXPERTS * 2, LATENT * 2, HIDDEN, 4, HIDDEN * 2]
        assert ("quantize_input", chunk) in log
        assert ("quantize_input", chunk) not in want_log
        assert ("shared_experts", tokens) in log


@pytest.mark.parametrize("layer_num", [4, 5], ids=["block-closes", "mid-block"])
@pytest.mark.parametrize("tokens", [4096, 4101])
def test_routed_wire_keeps_the_layer_bit_for_bit(
    logged, widths, monkeypatch, tokens, layer_num
):
    """The owner routes its rows and quantizes their latent; the gather
    moves the quantized latent, top-k weights and ids and scales instead
    of the logits and the bf16 latent, and the experts run on them."""
    inputs = _inputs(tokens)
    plain = _run(logged, widths, _wire_layers(layer_num), inputs)
    wire = _run(logged, widths, _wire_layers(layer_num, routed_wire=True), inputs)
    chunk = -(-tokens // WORLD)
    padded = chunk * WORLD
    for ((want, _), _), ((got, cols), log) in zip(plain, wire):
        assert all(torch.equal(a, b) for a, b in zip(got, want))
        # latent (1 byte), top-k weights (fp32), ids (int32), scales (uint8)
        assert cols[:4] == [LATENT, TOPK * 4, TOPK * 4, LATENT // 4]
        assert cols[4:] == [HIDDEN * 2, HIDDEN * 2]
        tail = log[log.index(("attn_res", chunk)) + 1 :]
        assert tail == [
            ("gate", chunk),
            ("routed_expert_down_proj", chunk),
            ("route_rows", chunk),
            ("quantize_latent", chunk),
            ("all_gather", chunk),
            ("all_gather", chunk),
            ("all_gather", chunk),
            ("all_gather", chunk),
            ("all_gather", chunk),
            ("experts_routed", tokens),
            ("reduce_scatter", padded),
            ("routed_expert_norm", chunk),
            ("routed_expert_up_proj", chunk),
            ("shared_experts", tokens),
            ("reduce_scatter", padded),
            ("all_gather", chunk),
        ]


@pytest.mark.parametrize("tokens", [4096, 4101])
def test_both_wires_grouped_on_a_comm_backend(logged, monkeypatch, tokens):
    """Both wires on the ca backend with grouped gathers: the routed wire
    and the FP8 MoE input each take one `all_gatherv` launch; same layer."""
    inputs = _inputs(tokens)
    plain_layers = _wire_layers(5)
    plain = logged(lambda rank: plain_layers[rank](None, *(x.clone() for x in inputs)))
    layers = _wire_layers(5, routed_wire=True, moe_input_fp8=True)
    monkeypatch.setenv("ATOM_K3_ROW_TAIL_COMM", "ca")
    comms = {}

    def comm_for(group):
        rank = rt.kimi.get_tensor_model_parallel_rank()
        if rank not in comms:
            backend_group = SimpleNamespace(
                world_size=WORLD,
                device_communicator=SimpleNamespace(ca_comm=_GatherV(group)),
                reduce_scatter_tensor=group.reduce_scatter_tensor,
                all_gather=group.all_gather,
            )
            comms[rank] = rt.tp_row_comm.RowComm(
                backend_group, "ca", grouped=True, vote=lambda g, ok: ok
            )
        return comms[rank]

    monkeypatch.setattr(rt.tp_rows, "row_tail_comm", comm_for)
    both = logged(lambda rank: layers[rank](None, *(x.clone() for x in inputs)))
    for (want, _), (got, _) in zip(plain, both):
        assert all(torch.equal(a, b) for a, b in zip(got, want))
    for comm in comms.values():
        assert comm.calls == {
            ("reduce_scatter", "ca"): 3,
            ("all_gather_parts", "ca_v"): 2,
            ("all_gather", "ca"): 1,
        }
        ca = comm.group.device_communicator.ca_comm
        assert ca.launches == [[torch.uint8] * 4, [torch.uint8] * 2]


def test_routed_wire_refusal_runs_the_plain_front(logged, widths, monkeypatch, caplog):
    tokens = 4101
    inputs = _inputs(tokens)
    plain = _run(logged, widths, _wire_layers(5), inputs)
    layers = _wire_layers(5, routed_wire=True)
    for layer in layers:
        layer.block_sparse_moe.experts.routed_wire_refusal = lambda rows: "Triton"
    with caplog.at_level(logging.WARNING, logger="atom"):
        refused = _run(logged, widths, layers, inputs)
        refused_again = _run(logged, widths, layers, inputs)
    for ((want, want_cols), _), ((got, cols), _), ((again, _), _) in zip(
        plain, refused, refused_again
    ):
        assert all(torch.equal(a, b) for a, b in zip(got, want))
        assert all(torch.equal(a, b) for a, b in zip(again, want))
        assert cols == want_cols
    warned = [r for r in caplog.records if "ROUTED_WIRE declined" in r.getMessage()]
    assert len(warned) == WORLD  # once per layer (one layer per rank)
    assert all(
        layer.block_sparse_moe._routed_wire_by_rows == {tokens: False}
        for layer in layers
    )


def test_moe_input_fp8_refusal_gathers_bf16(logged, widths, monkeypatch):
    tokens = 4096
    inputs = _inputs(tokens)
    plain = _run(logged, widths, _wire_layers(5), inputs)
    layers = _wire_layers(5, moe_input_fp8=True)
    for layer in layers:
        gate_up = layer.block_sparse_moe.shared_experts.gate_up_proj
        gate_up.per_token_fp8_input = lambda: False
        gate_up.quant_type, gate_up.params_dtype = "per_1x128", "fp8"
    refused = _run(logged, widths, layers, inputs)
    for ((want, want_cols), _), ((got, cols), log) in zip(plain, refused):
        assert all(torch.equal(a, b) for a, b in zip(got, want))
        assert cols == want_cols
        assert not any(name == "quantize_input" for name, _ in log)


def test_wire_check_compares_against_the_plain_path(logged, monkeypatch, caplog):
    tokens = 4096
    inputs = _inputs(tokens)
    layers = _wire_layers(5, routed_wire=True, moe_input_fp8=True)
    for layer in layers:
        layer.block_sparse_moe._row_tail_wire_check = True
    with caplog.at_level(logging.INFO, logger="atom"):
        logged(lambda rank: layers[rank](None, *(x.clone() for x in inputs)))
    checks = [r.getMessage() for r in caplog.records if "wire check" in r.getMessage()]
    assert len(checks) == 2 * WORLD
    assert all("bitwise=True" in m and "(0 of 1 checks differ)" in m for m in checks)
    for layer in layers:
        assert layer.block_sparse_moe._wire_checks == {
            "routed": [1, 0],
            "shared": [1, 0],
        }


@pytest.mark.parametrize(
    "front,routed,fp8,check",
    [
        ("1", "1", "1", "1"),
        ("1", "0", "0", "1"),
        ("0", "1", "1", "1"),
        (None, None, None, None),
    ],
)
def test_wire_flags_at_construction(
    monkeypatch, stub_block_parts, front, routed, fp8, check
):
    """Default off; the wires need the local front; the check needs a wire."""
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    for name, value in (
        ("ATOM_K3_ROW_TAIL_LOCAL_FRONT", front),
        ("ATOM_K3_ROW_TAIL_ROUTED_WIRE", routed),
        ("ATOM_K3_ROW_TAIL_MOE_INPUT_FP8", fp8),
        ("ATOM_K3_ROW_TAIL_WIRE_CHECK", check),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    config = rt._block(rt._weights(), 0, []).config
    block = rt.kimi.KimiSparseMoeBlock(config, prefix="scope", alt_stream=object())
    on = front == "1"
    assert block.row_tail_routed_wire is (on and routed == "1")
    assert block.row_tail_moe_input_fp8 is (on and fp8 == "1")
    assert block._row_tail_wire_check is (
        check == "1" and on and (routed == "1" or fp8 == "1")
    )


def test_wire_env_defaults():
    from atom.utils import envs

    for name in (
        "ATOM_K3_ROW_TAIL_MOE_INPUT_FP8",
        "ATOM_K3_ROW_TAIL_ROUTED_WIRE",
        "ATOM_K3_ROW_TAIL_AG_GROUPED",
        "ATOM_K3_ROW_TAIL_WIRE_CHECK",
    ):
        assert getattr(envs, name) is False


@pytest.mark.parametrize("dtype", [FP8, torch.uint8, torch.int32, torch.bfloat16])
def test_pad_rows_pads_any_dtype_with_zero_bytes(dtype):
    x = (10 * torch.randn(3, 8)).to(dtype)
    out = rt.tp_row_comm.pad_rows(x, 2)
    assert out.dtype == dtype and out.shape == (5, 8)
    assert torch.equal(out[:3].view(torch.uint8), x.view(torch.uint8))
    assert not out[3:].view(torch.uint8).any()

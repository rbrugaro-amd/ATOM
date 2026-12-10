# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES on CPU-simulated TP ranks: a row tail that
hands its residual to the next layer on local rows, and that layer's
attention-input mix on those rows, leave a stack of layers bit for bit as the
gathered hand-off does.

The simulated group, the layer builder and the torch attention-residual
reference come from the row-tail test module (`test_kimi_k3_row_tail`)."""

# Its fixtures are imported by name, so tests taking them redefine the import.
# ruff: noqa: F811

import itertools

import pytest
import test_kimi_k3_row_tail as rt
import torch
from test_kimi_k3_row_tail import (  # noqa: F401 - fixtures used by name
    BLOCK,
    WORLD,
    _events,
    _layers,
    _logs,
    _torch_attn_res,
    imported_modules,
    logged,
    ranks,
    stub_block_parts,
)

FP8 = torch.float8_e4m3fn
CHAIN = (BLOCK + 1, BLOCK + 2, BLOCK + 3, 2 * BLOCK, 2 * BLOCK + 1)  # 5 6 7 8 9
# 7 -> 8 stays whole: layer 8 closes a block.
WIRED = {(5, 6), (6, 7), (8, 9)}


def _quantize(y):
    scale = y.float().abs().amax(-1, keepdim=True) / torch.finfo(FP8).max
    return (y.float() / scale).to(FP8), scale


def _reference(*args, **kwargs):
    """`apply_attn_res`'s contract on the FP32 torch reference, quantized
    per token when asked."""
    quant_dtype = kwargs.pop("quant_dtype", None)
    if len(args) > 8:
        args, quant_dtype = args[:8] + (None,) + args[9:], args[8]
    mixed, prefix = _torch_attn_res(*args, **kwargs)
    return (_quantize(mixed) if quant_dtype is not None else mixed), prefix


def _reference_rows(*args, config_tokens, prefix_buffer=None):
    _events.log.append(("config_tokens", config_tokens))
    mixed, prefix = _reference(*args)
    if prefix_buffer is not None:
        prefix_buffer.copy_(prefix)
        prefix = prefix_buffer
    return mixed, prefix


@pytest.fixture
def mixes(logged, monkeypatch):
    """The reference behind both attention-residual entry points, logged,
    and every placed residual poisoned off this rank's rows."""
    monkeypatch.setattr(rt.kimi_k3_ops, "apply_attn_res", _logs("attn_res", _reference))
    monkeypatch.setattr(
        rt.kimi_k3_ops, "apply_attn_res_rows", _logs("attn_res_rows", _reference_rows)
    )
    place = rt.tp_rows.TpRowShard.place

    def poisoned_place(self, x):
        out = place(self, x)
        own = torch.zeros(out.shape[0], dtype=torch.bool)
        own[self.start : self.start + self.real_rows] = True
        out[~own] = float("nan")
        _events.log.append(("place", x.shape[0]))
        return out

    monkeypatch.setattr(rt.tp_rows.TpRowShard, "place", poisoned_place)
    return logged


def _stacks():
    by_layer = {n: _layers(n) for n in CHAIN}
    return [[by_layer[n][rank] for n in CHAIN] for rank in range(WORLD)]


def _inputs(tokens):
    gen = torch.Generator().manual_seed(tokens + 1)
    x, add, add2 = torch.randn(3, tokens, rt.HIDDEN, generator=gen).bfloat16()
    bank = torch.randn(tokens, 3, rt.HIDDEN, generator=gen).bfloat16()
    bank[:, 2] = float("nan")  # layer 8 writes it before layer 9 reads it
    return x, bank, add, add2


def _run(stack, inputs):
    hidden, bank, add, add2 = (x.clone() for x in inputs)
    for layer in stack:
        hidden, add, add2, bank = layer(None, hidden, bank, add, add2)
    return hidden, add, add2, bank


def _wire(stacks):
    wired = {rt.kimi.wire_row_handoffs(stack) for stack in stacks}
    assert wired == {len(WIRED)}


def _same(got, want):
    assert all(
        torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(got, want)
    )


def test_wiring_skips_block_closing_receivers_and_the_last_layer():
    stack = _stacks()[0]
    assert rt.kimi.wire_row_handoffs(stack) == len(WIRED)
    for sender, receiver in itertools.pairwise(stack):
        pair = (sender.layer_idx, receiver.layer_idx)
        to = sender._rows_handoff_to
        assert (to is not None and to() is receiver) is (pair in WIRED)
        back = receiver._rows_handoff_from
        assert (back is not None and back() is sender) is (pair in WIRED)
        assert receiver.receives_rows is (pair in WIRED)
    assert stack[-1]._rows_handoff_to is None
    assert stack[0]._rows_handoff_from is None


@pytest.mark.parametrize("tokens", [4096, 4101])
def test_local_handoffs_keep_the_stack_bit_for_bit(mixes, monkeypatch, tokens):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    stacks = _stacks()
    inputs = _inputs(tokens)
    base = mixes(lambda rank: _run(stacks[rank], inputs))
    _wire(stacks)
    local = mixes(lambda rank: _run(stacks[rank], inputs))

    chunk = -(-tokens // WORLD)
    for (want, want_log), (got, log) in zip(base, local):
        _same(got, want)
        assert not any(torch.isnan(t).any() for t in got[:3])
        # Each wired pair trades the sender's residual gather for the
        # receiver's gather of its mix: as many gathers, three fewer
        # whole-step mixes.
        assert log.count(("all_gather", chunk)) == want_log.count(("all_gather", chunk))
        assert log.count(("place", chunk)) == len(WIRED)
        rows_calls = [e for e in log if e[0] == "attn_res_rows"]
        real = {min(chunk, tokens - r * chunk) for r in range(WORLD)}
        assert len(rows_calls) == len(WIRED) and {e[1] for e in rows_calls} <= real
        assert log.count(("config_tokens", tokens)) == len(WIRED)
        assert log.count(("attn_res", tokens)) == want_log.count(
            ("attn_res", tokens)
        ) - len(WIRED)


@pytest.mark.parametrize("tokens", [4096, 4101])
def test_local_front_with_local_handoffs_keeps_the_stack_bit_for_bit(
    mixes, monkeypatch, tokens
):
    """ATOM_K3_ROW_TAIL_LOCAL_FRONT on top of the local hand-offs: every row
    tail runs its router gate and latent down-projection on its own rows and
    gathers them (two more gathers each); the stack output is unchanged."""
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    stacks = _stacks()
    inputs = _inputs(tokens)
    base = mixes(lambda rank: _run(stacks[rank], inputs))
    _wire(stacks)
    for stack in stacks:
        for layer in stack:
            layer.block_sparse_moe.row_tail_local_front = True
    both = mixes(lambda rank: _run(stacks[rank], inputs))

    chunk = -(-tokens // WORLD)
    for (want, want_log), (got, log) in zip(base, both):
        _same(got, want)
        assert not any(torch.isnan(t).any() for t in got[:3])
        tails = want_log.count(("routed_expert_down_proj", tokens))
        assert tails == len(CHAIN)
        assert log.count(("routed_expert_down_proj", chunk)) == tails
        assert log.count(("gate", chunk)) == tails
        assert ("routed_expert_down_proj", tokens) not in log
        assert log.count(("place", chunk)) == len(WIRED)
        assert (
            log.count(("all_gather", chunk))
            == want_log.count(("all_gather", chunk)) + 2 * tails
        )


@pytest.mark.parametrize(
    "tokens,threshold,capturing",
    [(4095, "0", False), (4096, "4096", False), (4096, "0", True)],
    ids=["below-floor", "at-stream-threshold", "graph-capture"],
)
def test_steps_off_the_row_tail_keep_whole_handoffs(
    mixes, monkeypatch, tokens, threshold, capturing
):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    stacks = _stacks()
    for stack in stacks:
        for layer in stack:
            layer.block_sparse_moe._dual_stream_token_threshold = int(threshold)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    inputs = _inputs(tokens)
    base = mixes(lambda rank: _run(stacks[rank], inputs))
    _wire(stacks)
    local = mixes(lambda rank: _run(stacks[rank], inputs))
    for (want, want_log), (got, log) in zip(base, local):
        _same(got, want)
        assert log == want_log
        assert not any(e[0] in ("place", "attn_res_rows") for e in log)


@pytest.mark.parametrize("hook", ["sender-output", "receiver-input"])
def test_a_tapped_handoff_stays_whole(mixes, monkeypatch, hook):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    tokens = 4096
    stacks = _stacks()
    inputs = _inputs(tokens)
    base = mixes(lambda rank: _run(stacks[rank], inputs))
    _wire(stacks)
    seen = []
    for stack in stacks:
        # The DSpark taps: a forward hook reads a layer's output, a pre-hook
        # (capture "input") the next layer's input -- both the 6 -> 7 hand-off.
        if hook == "sender-output":
            stack[1].register_forward_hook(
                lambda m, a, out: seen.append(torch.isnan(out[0]).any().item())
            )
        else:
            stack[2].register_forward_pre_hook(
                lambda m, a: seen.append(torch.isnan(a[1]).any().item())
            )
    local = mixes(lambda rank: _run(stacks[rank], inputs))
    assert seen and not any(seen)
    for (want, _), (got, log) in zip(base, local):
        _same(got, want)
        assert log.count(("config_tokens", tokens)) == len(WIRED) - 1


def test_fp8_attention_input_travels_as_bytes_with_its_scales(mixes, monkeypatch):
    """A receiver whose attention input is per-token fp8: the quantized mix and
    its scales are gathered verbatim, and the attention gets what the
    whole-step mix gives it."""
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    tokens = 4101
    stacks = _stacks()
    seen = {}
    for rank, stack in enumerate(stacks):
        for layer in stack:
            site = layer.self_attention_attn_res
            site.__class__ = type("Fp8Site", (type(site),), {"out_quant_dtype": FP8})
            attention = layer.self_attn
            forward = type(attention).forward

            def dequant(x, attention=attention, forward=forward, rank=rank):
                if isinstance(x, tuple):
                    seen.setdefault(rank, []).append(
                        (x[0].view(torch.uint8).clone(), x[1].clone())
                    )
                    x = (x[0].float() * x[1]).bfloat16()
                return forward(attention, x)

            attention.forward = dequant
    inputs = _inputs(tokens)
    base = mixes(lambda rank: _run(stacks[rank], inputs))
    base_seen, seen = seen, {}
    _wire(stacks)
    local = mixes(lambda rank: _run(stacks[rank], inputs))
    for rank, ((want, _), (got, log)) in enumerate(zip(base, local)):
        _same(got, want)
        assert log.count(("config_tokens", tokens)) == len(WIRED)
        assert len(seen[rank]) == len(base_seen[rank]) == len(CHAIN)
        for (q, scale), (q_want, scale_want) in zip(seen[rank], base_seen[rank]):
            assert q.shape == (tokens, rt.HIDDEN) and scale.shape == (tokens, 1)
            assert torch.equal(q, q_want) and torch.equal(scale, scale_want)


def test_fake_dispatch_keeps_shapes_and_the_quant_dtype(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    def no_owner_lookup():
        pytest.fail("fake dispatch must not inspect a production module")

    monkeypatch.setattr(rt.kimi, "get_current_atom_config", no_owner_lookup)
    with FakeTensorMode():
        x = torch.empty(5, rt.HIDDEN, dtype=torch.bfloat16)
        bank = torch.empty(5, 2, rt.HIDDEN, dtype=torch.bfloat16)
        for quant, scale_shape in ((None, (1,)), (FP8, (5, 1))):
            mixed, scale, prefix = rt.kimi.kimi_k3_attn_res_rows_forward_op(
                x, bank, x, x, "unbound.fake.layer", quant
            )
            assert mixed.shape == x.shape and mixed.dtype == (quant or x.dtype)
            assert scale.shape == scale_shape and scale.dtype == torch.float32
            assert prefix.shape == x.shape and prefix.dtype == x.dtype


@pytest.mark.parametrize("tokens", [16, 13, 9])
def test_place_writes_only_this_ranks_real_rows(ranks, tokens):
    def on_rank(rank):
        rows = rt.tp_rows.TpRowShard(tokens, WORLD, rank)
        full = torch.arange(tokens * 3, dtype=torch.float32).view(tokens, 3)
        placed = rows.place(rt.tp_rows.TpRowShard.shard(rows, full))
        own = slice(rows.start, rows.start + rows.real_rows)
        assert placed.shape == full.shape
        assert torch.equal(placed[own], full[own])
        assert rows.real_rows == max(0, min(rows.chunk, tokens - rows.start))
        return rows.real_rows

    assert sum(ranks(on_rank)) == tokens


def test_flag_is_off_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES", raising=False)
    assert envs.ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES is False
    monkeypatch.setenv("ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES", "1")
    assert envs.ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES is True

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark varlen verify (`--dspark-config {"varlen_verify": true}`): the host
planner in `atom.spec_decode.mtp_varlen`, the ragged position layout the MLA
builder derives from a shifted context, `_varlen_step`, `_decide_varlen`, and
what `Config` refuses it with. CPU only."""

from types import SimpleNamespace

import numpy as np
import pytest

from atom.config import Config, DSparkConfig
from atom.model_ops.attentions.token_layout.decode import (
    decode_positions,
    query_is_uniform,
)
from atom.spec_decode import mtp_varlen as mv

# ---------------------------------------------------------------------------
# Graph grid
# ---------------------------------------------------------------------------


def test_build_graph_batch_sizes():
    assert mv.build_graph_batch_sizes(40, 8) == [1, 2, 4, 8, 16, 24, 32, 40]
    assert mv.build_graph_batch_sizes(3, 8) == [1, 2, 3]
    assert mv.build_graph_batch_sizes(37, 8)[-2:] == [32, 37]


def test_select_graph_size():
    sizes = [1, 2, 4, 8, 16]
    assert mv.select_graph_size(sizes, 3) == 4
    assert mv.select_graph_size(sizes, 8) == 8
    assert mv.select_graph_size(sizes, 17) is None


def test_graph_num_seqs_and_capture_layout():
    assert mv.graph_num_seqs(24, 16) == 16
    assert mv.graph_num_seqs(4, 16) == 4
    lens = mv.capture_seqlens_q(10, 4, 4)
    assert lens.tolist() == [3, 3, 2, 2] and lens.sum() == 10
    with pytest.raises(AssertionError):
        mv.capture_seqlens_q(17, 4, 4)


# ---------------------------------------------------------------------------
# Host repack and planner
# ---------------------------------------------------------------------------


def _decode_batch(num_scheduled_tokens):
    nst = np.asarray(num_scheduled_tokens, dtype=np.int32)
    total = int(nst.sum())
    return SimpleNamespace(
        total_seqs_num_decode=len(nst),
        total_seqs_num=len(nst),
        total_tokens_num_prefill=0,
        num_scheduled_tokens=nst,
        scheduled_tokens=np.arange(100, 100 + total),
        total_tokens_num_decode=total,
        total_tokens_num=total,
    )


def test_repack_keeps_the_head_of_each_span():
    batch = _decode_batch([4, 4, 4])
    mv.repack_decode_batch(batch, np.array([1, 4, 2]))
    assert batch.scheduled_tokens.tolist() == [100, 104, 105, 106, 107, 108, 109]
    assert batch.num_scheduled_tokens.tolist() == [1, 4, 2]
    assert batch.total_tokens_num == batch.total_tokens_num_decode == 7


def test_repack_refuses_growing_a_span():
    with pytest.raises(AssertionError):
        mv.repack_decode_batch(_decode_batch([2, 2]), np.array([3, 1]))


def test_cumulative_rates():
    np.testing.assert_allclose(
        mv.cumulative_rates(np.array([[0.5, 0.5, 1.0]])), [[0.5, 0.25, 0.25]]
    )


def test_gpu_split_reference_on_cpu():
    torch = pytest.importorskip("torch")
    remap = torch.tensor([0, 1, -1])
    prev = torch.tensor([[0.9, 0.9, 0.9], [0.1, 0.1, 0.1]])
    out = torch.empty(3, dtype=torch.int32)
    # 3 anchors + 3 drafts: the three most likely drafts all belong to row 0.
    mv.compute_seqlens_q_by_confidence_rates_ref(6, remap, prev, out)
    assert out.tolist() == [4, 1, 1]


def test_planner_without_a_curve_verifies_every_draft():
    planner = mv.MTPVarlen()
    seqs = [mv.SeqDraftRates(num_drafts=3, rates=np.array([0.9, 0.8, 0.7]))] * 2
    assert planner.schedule(seqs).tolist() == [4, 4]


def test_planner_spends_tokens_on_the_likeliest_drafts():
    planner = mv.MTPVarlen()
    # Flat up to 4 tokens, then far more expensive: the plan stops at 4.
    planner.set_decode_perf_curve([(1, 1.0), (2, 1.0), (4, 1.0), (8, 100.0)])
    seqs = [
        mv.SeqDraftRates(num_drafts=3, rates=np.array([0.9, 0.8, 0.7])),
        mv.SeqDraftRates(num_drafts=3, rates=np.array([0.1, 0.05, 0.01])),
    ]
    lens = planner.schedule(seqs)
    assert lens.tolist() == [3, 1]
    assert np.all(lens >= 1) and np.all(lens <= 4)


# ---------------------------------------------------------------------------
# Positions: upstream decode_positions on the shifted context == the n1026
# ragged layout (each request's span starts where the rectangle does).
# ---------------------------------------------------------------------------


def _ragged_positions_n1026(starts, seqlens_q):
    return np.concatenate(
        [np.arange(s, s + q, dtype=np.int32) for s, q in zip(starts, seqlens_q)]
    )


@pytest.mark.parametrize("lengths", [[4, 4, 4], [1, 4, 2], [1, 1, 1], [3, 2, 4]])
def test_shifted_context_gives_the_ragged_positions(lengths):
    max_q = 4
    lengths = np.asarray(lengths, dtype=np.int32)
    # Context after verify_ctx_lens: the full rectangle's KV end.
    ctx = np.array([17, 5, 130], dtype=np.int32)
    cu = np.zeros(len(lengths) + 1, dtype=np.int32)
    np.cumsum(lengths, out=cu[1:])
    shifted = ctx - (max_q - lengths)  # what stage_decode does on a varlen step
    np.testing.assert_array_equal(
        decode_positions(shifted, lengths, cu),
        _ragged_positions_n1026(ctx - max_q, lengths),
    )


# ---------------------------------------------------------------------------
# The MLA builder's varlen predicate
# ---------------------------------------------------------------------------


def _varlen_step(batch, max_q, *, sparse=False, dcp_local=False):
    # aiter's triton MLA probes the GPU arch at import (falls back to jax on a
    # host without one): runs where the builder imports, skips elsewhere.
    try:
        from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder
    except ImportError as e:
        pytest.skip(f"aiter_mla does not import here: {e}")

    builder = SimpleNamespace(is_sparse=sparse, _publishes_dcp_local_lens=dcp_local)
    return AiterMLAMetadataBuilder._varlen_step(builder, batch, max_q)


def test_varlen_step_predicate():
    planned = SimpleNamespace(is_dummy_run=False, varlen_lens=np.array([1, 4]))
    assert _varlen_step(planned, 4)
    assert not _varlen_step(planned, 1)
    assert not _varlen_step(SimpleNamespace(is_dummy_run=False), 4)
    assert not _varlen_step(
        SimpleNamespace(is_dummy_run=True, varlen_lens=np.array([1, 4])), 4
    )
    # Not planned => the step stays on upstream's ragged_decode_refusal path.
    assert not query_is_uniform(np.array([1, 4]), 4)


@pytest.mark.parametrize("kw", [{"sparse": True}, {"dcp_local": True}])
def test_varlen_step_refuses_sparse_and_dcp_local_lens(kw):
    planned = SimpleNamespace(is_dummy_run=False, varlen_lens=np.array([1, 4]))
    with pytest.raises(NotImplementedError, match="dense MLA only"):
        _varlen_step(planned, 4, **kw)


# ---------------------------------------------------------------------------
# ForwardMode._decide_varlen
# ---------------------------------------------------------------------------


def _decide(scheduled_bs, scheduled_tokens, *, eager=False, sizes=(1, 2, 4, 8, 16)):
    from atom.utils.forward_context import ForwardMode

    running = np.zeros(1, dtype=np.int64)
    mode = ForwardMode._decide_varlen(
        scheduled_bs=scheduled_bs,
        scheduled_tokens=scheduled_tokens,
        eager=eager,
        graph_sizes=list(sizes),
        max_num_seqs=4,
        max_seqlen_q=4,
        sync=SimpleNamespace(),
        running_tokens_per_dp_rank=running,
    )
    return mode, running


def test_decide_varlen_replays_the_smallest_graph_holding_the_step():
    mode, running = _decide(3, 7)
    assert mode.use_cudagraph and mode.varlen_graph_tokens == 8
    assert (mode.running_bs, mode.running_tokens) == (4, 8)
    assert not mode.tbo_collective_active and not mode.is_prefill
    assert running.tolist() == [8]


@pytest.mark.parametrize("kw", [{"eager": True}, {"sizes": (1, 2, 4)}])
def test_decide_varlen_runs_eagerly_without_a_graph(kw):
    mode, _ = _decide(3, 7, **kw)
    assert not mode.use_cudagraph and mode.varlen_graph_tokens == 0
    assert (mode.running_bs, mode.running_tokens) == (3, 7)


# ---------------------------------------------------------------------------
# Config refusals
# ---------------------------------------------------------------------------


def test_dspark_config_varlen_excludes_the_other_schedulers():
    DSparkConfig(varlen_verify=True)
    with pytest.raises(ValueError, match="varlen_verify replaces"):
        DSparkConfig(varlen_verify=True, confidence_schedule=True)
    with pytest.raises(ValueError, match="varlen_graph_interval"):
        DSparkConfig(varlen_verify=True, varlen_graph_interval=0)
    with pytest.raises(ValueError, match="varlen_max_q"):
        DSparkConfig(varlen_verify=True, varlen_max_q=-1)


def test_varlen_verify_refuses_pp():
    spec = SimpleNamespace(method="dspark", use_dspark=lambda: True)
    cfg = SimpleNamespace(
        pipeline_parallel_size=2,
        hf_config=SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"]),
        speculative_config=spec,
        dspark=SimpleNamespace(confidence_schedule=False, varlen_verify=False),
        kv_transfer_config=None,
        enable_tbo=False,
    )
    Config._check_pp_support(cfg)
    cfg.dspark.varlen_verify = True
    with pytest.raises(ValueError, match="varlen_verify.*pipeline_parallel_size"):
        Config._check_pp_support(cfg)


@pytest.mark.parametrize("tbo_decode", [False, True])
def test_varlen_verify_refuses_decode_tbo_only(tbo_decode):
    cfg = SimpleNamespace(
        enable_tbo=True,
        enable_tbo_decode=tbo_decode,
        speculative_config=SimpleNamespace(method="dspark"),
        hf_config=SimpleNamespace(model_type="deepseek_v3", kv_lora_rank=512),
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        dspark=SimpleNamespace(varlen_verify=True),
    )
    if tbo_decode:
        with pytest.raises(ValueError, match="varlen_verify.*decode TBO"):
            Config._check_tbo_support(cfg)
    else:
        Config._check_tbo_support(cfg)

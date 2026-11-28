# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM_MLA_GATHER_FP8_OUT: the cached-prefix gather writes FP8 K/V with
descales bounded by Cauchy-Schwarz, |w_j . c_t| <= ||w_j|| ||c_t||, so the FP8
FMHA gets its K/V without fused_kv_per_tensor_quant and without clipping.

Three parts, CPU only:
- the flag's parsing;
- the bound: `kv_b_proj_row_norm_maxima` and `kv_gather_bound_descales`
  against the exact amax of the expanded K/V, on random data, never below it.
  The Triton scan runs on a GPU or under TRITON_INTERPRET=1; the formula is
  also checked through a torch reference everywhere;
- dispatch: which gather `_kv_b_proj_gather` launches, with what outputs and
  descales, and that the flag off leaves every call exactly as it was.
  attention_mla imports aiter (which probes the GPU arch at import), so the
  methods under test are lifted out of its source, as the K3 series does, and
  run against stubs.
"""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from atom.utils import envs

_ROOT = Path(__file__).resolve().parents[1]
_ATTN_MLA = _ROOT / "atom" / "model_ops" / "attention_mla.py"
_FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0
_LATENT, _ROPE, _NOPE, _V, _HEADS = 512, 64, 128, 128, 12

# ---------------------------------------------------------------- env flag


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, False),
        ("", False),
        ("0", False),
        ("off", False),
        ("1", True),
        ("true", True),
    ],
)
def test_flag_parsing(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("ATOM_MLA_GATHER_FP8_OUT", raising=False)
    else:
        monkeypatch.setenv("ATOM_MLA_GATHER_FP8_OUT", raw)
    assert envs.ATOM_MLA_GATHER_FP8_OUT is expected


def test_flag_is_documented():
    doc = (_ROOT / "docs" / "environment_variables.md").read_text()
    assert "**ATOM_MLA_GATHER_FP8_OUT**" in doc


# ------------------------------------------------------------------- bound

quant = pytest.importorskip(
    "atom.model_ops.triton_fused_qkv_quant", reason="needs triton"
)

_CAN_LAUNCH = torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _weight(seed: int, heads: int = _HEADS) -> torch.Tensor:
    """BF16 kv_b_proj rows with uneven norms, like a trained checkpoint."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(heads * (_NOPE + _V), _LATENT, generator=g) * 0.05
    w *= torch.rand(heads * (_NOPE + _V), 1, generator=g) * 3 + 0.1
    return w.to(torch.bfloat16)


def _cache(seed: int, rows: int, k_scale: float, dtype=_FP8) -> torch.Tensor:
    """[rows, 576] compressed KV: gamma-scaled RMS-normalized latent with a
    few outlier channels, unnormalized RoPE columns, stored with k_scale."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, _LATENT, generator=g)
    x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
    gamma = torch.rand(_LATENT, generator=g) * 2
    gamma[torch.randperm(_LATENT, generator=g)[:8]] *= 20
    rope = torch.randn(rows, _ROPE, generator=g) * 4
    rope[
        torch.randint(rows, (3,), generator=g), torch.randint(_ROPE, (3,), generator=g)
    ] = 60
    return (torch.cat((x * gamma, rope), -1) / k_scale).to(dtype)


def _exact_amax(rows, indices, n, k_scale, weight):
    """Exact |K| (nope + rope) and |V| maxima of the gather, in FP64."""
    c = rows[indices[:n].long()].double() * k_scale
    w = weight.double().view(-1, _NOPE + _V, _LATENT)
    kv = torch.einsum("tl,hdl->thd", c[:, :_LATENT], w)
    k = max(kv[..., :_NOPE].abs().max().item(), c[:, _LATENT:].abs().max().item())
    return k, kv[..., _NOPE:].abs().max().item()


def _reference_descales(rows, indices, n, k_scale, norms):
    """The documented formula, in torch."""
    c = rows[indices[:n].long()].float()
    latent = c[:, :_LATENT].pow(2).sum(-1).max().sqrt() if n else torch.tensor(0.0)
    rope = c[:, _LATENT:].abs().max() if n else torch.tensor(0.0)
    scale = k_scale * quant.GATHER_BOUND_MARGIN / _FP8_MAX
    k = torch.maximum(latent * norms[0], rope) * scale
    return k.clamp_min(1e-6).item(), (latent * norms[1] * scale).clamp_min(1e-6).item()


def test_row_norm_maxima_matches_rows():
    w = _weight(0)
    got = quant.kv_b_proj_row_norm_maxima(w, _NOPE, _V)
    rows = w.float().view(_HEADS, _NOPE + _V, _LATENT).norm(dim=-1)
    assert got.dtype == torch.float32 and got.shape == (2,)
    torch.testing.assert_close(
        got, torch.stack((rows[:, :_NOPE].max(), rows[:, _NOPE:].max()))
    )
    with pytest.raises(ValueError):
        quant.kv_b_proj_row_norm_maxima(w[:-1], _NOPE, _V)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("k_scale", [1.0, 4.0])
def test_reference_bound_never_clips(seed, k_scale):
    """Cauchy-Schwarz: no expanded K or V value exceeds descale * 448, for K
    including the RoPE columns copied from the cache."""
    w = _weight(seed)
    norms = quant.kv_b_proj_row_norm_maxima(w, _NOPE, _V)
    rows = _cache(seed, 300, k_scale)
    idx = torch.randperm(300, generator=torch.Generator().manual_seed(seed))
    k_amax, v_amax = _exact_amax(rows, idx, 200, k_scale, w)
    kd, vd = _reference_descales(rows, idx, 200, k_scale, norms)
    assert kd * _FP8_MAX >= k_amax and vd * _FP8_MAX >= v_amax
    # It is a bound, not a guess: loose by a bounded factor (sqrt(latent) at
    # worst, a few x on data like this).
    assert kd * _FP8_MAX < 16 * k_amax and vd * _FP8_MAX < 16 * v_amax


needs_launch = pytest.mark.skipif(
    not _CAN_LAUNCH, reason="needs a GPU or TRITON_INTERPRET=1"
)


@needs_launch
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("dtype", [_FP8, torch.bfloat16])
@pytest.mark.parametrize("num_rows", [1, 37, 1000])
def test_kernel_matches_formula_and_never_clips(seed, dtype, num_rows):
    """The scan reads exactly indices[:num_rows] through a strided row view:
    rows outside that set (here huge) must not move the descales. A BF16
    cache is not dequantized (aiter's gather ignores k_scale for it), so the
    bound must ignore the 0.5 passed in too."""
    k_scale = 0.5
    applied = 1.0 if dtype == torch.bfloat16 else k_scale
    total = num_rows + 64
    w = _weight(seed)
    norms = quant.kv_b_proj_row_norm_maxima(w, _NOPE, _V).to(_DEVICE)
    rows = _cache(seed, total, k_scale).float()
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(total, generator=gen).to(torch.int32)
    # Poison every row the gather will not read.
    rows[idx[num_rows:].long()] = 400.0
    rows = rows.to(dtype)
    # The page-size-1 cache is [slots, 1, 576], inside a wider allocation.
    padded = torch.zeros(total, 1, 640)
    padded[:, 0, :576] = rows.float()
    buffer = padded.to(dtype)[..., :576].to(_DEVICE)
    # A longer index tensor than the chunk, as for a reused buffer.
    indices = torch.cat((idx, idx[:5])).to(_DEVICE)
    k_scale_t = torch.tensor([k_scale], dtype=torch.float32, device=_DEVICE)

    kd, vd = quant.kv_gather_bound_descales(
        buffer[:, 0], indices, num_rows, k_scale_t, norms, latent_dim=_LATENT
    )
    assert kd.shape == vd.shape == (1,) and kd.dtype == torch.float32
    ref = _reference_descales(rows, idx, num_rows, applied, norms.cpu())
    torch.testing.assert_close(
        torch.tensor([kd.item(), vd.item()]), torch.tensor(ref), rtol=1e-5, atol=0
    )
    k_amax, v_amax = _exact_amax(rows, idx, num_rows, applied, w)
    assert kd.item() * _FP8_MAX >= k_amax and vd.item() * _FP8_MAX >= v_amax


@needs_launch
def test_kernel_empty_chunk_floors_descales():
    norms = torch.ones(2, device=_DEVICE)
    rows = torch.zeros(4, 576, dtype=_FP8, device=_DEVICE)
    kd, vd = quant.kv_gather_bound_descales(
        rows,
        torch.zeros(4, dtype=torch.int32, device=_DEVICE),
        0,
        torch.ones(1, device=_DEVICE),
        norms,
        latent_dim=_LATENT,
    )
    assert kd.item() == vd.item() == pytest.approx(1e-6)


def test_bound_rejects_bad_arguments():
    rows = torch.zeros(4, 576, dtype=_FP8)
    ok = {"latent_dim": _LATENT}
    idx, one, two = torch.zeros(4, dtype=torch.int32), torch.ones(1), torch.ones(2)
    with pytest.raises(ValueError):
        quant.kv_gather_bound_descales(rows, idx, 5, one, two, **ok)
    with pytest.raises(ValueError):
        quant.kv_gather_bound_descales(rows, idx, 4, one, two, latent_dim=576)
    with pytest.raises(ValueError):
        quant.kv_gather_bound_descales(rows, idx, 4, two, two, **ok)
    with pytest.raises(ValueError):
        quant.kv_gather_bound_descales(rows, idx, 4, one, two.double(), **ok)


# ---------------------------------------------------------------- dispatch

_METHODS = (
    "_init_gather_fp8_bound",
    "_kv_b_proj_gather",
    "_gather_fp8_bound_ok",
    "_bounded_kv_out_scales",
    "_triton_gather_fp8_views",
    "_flash_attn_prefill",
)


def _lift_methods() -> dict:
    """MLAAttention's methods above, compiled as plain functions."""
    tree = ast.parse(_ATTN_MLA.read_text())
    (cls,) = [
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MLAAttention"
    ]
    funcs = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in _METHODS
    ]
    assert sorted(f.name for f in funcs) == sorted(_METHODS)
    return {f.name: ast.unparse(f) for f in funcs}


_SOURCES = _lift_methods()


class _Calls:
    def __init__(self):
        self.triton, self.flydsl, self.bound, self.probe = [], [], [], []


@pytest.fixture
def harness():
    """Namespace for the lifted methods: aiter and the bound kernel are stubs
    that record their calls; the bound returns recognisable descales."""
    calls = _Calls()
    bounded = (torch.full((1,), 3.0), torch.full((1,), 5.0))

    def bound(rows, indices, n, k_scale, norms, *, latent_dim):
        calls.bound.append(SimpleNamespace(rows=rows, indices=indices, n=n))
        return bounded

    def probe(*args, **kwargs):
        calls.probe.append((args, kwargs))
        return calls.probe_answer

    class FakeMLA:
        pass

    ns = {
        "torch": torch,
        "logger": logging.getLogger("atom"),
        "MLAAttention": FakeMLA,
        "QuantType": SimpleNamespace(No=SimpleNamespace(value=0)),
        "_FLYDSL_GATHER_AVAILABLE": True,
        "_maybe_view_mxfp4_weight_for_gather": lambda _proj, w: w,
        "gather_kv_b_proj": lambda *a, **k: calls.triton.append((a, k)),
        "gather_kv_b_proj_flydsl": lambda *a, **k: calls.flydsl.append((a, k)),
        "gather_kv_b_proj_flydsl_supported": lambda *a: calls.flydsl_ok,
        "gather_kv_b_proj_flydsl_fp8_supported": lambda *a, **k: True,
        "gather_kv_b_proj_fp8_supported": probe,
        "kv_gather_bound_descales": bound,
        "kv_b_proj_row_norm_maxima": quant.kv_b_proj_row_norm_maxima,
        "fused_kv_per_tensor_quant": Mock(side_effect=AssertionError("quant")),
        "fused_qkv_per_tensor_quant": Mock(side_effect=AssertionError("quant")),
        "quant_fp8_per_tensor": Mock(side_effect=AssertionError("quant")),
        "flydsl_flash_attn_fp8_func": lambda *a, **k: (a, k),
    }
    for src in _SOURCES.values():
        exec(compile(src, str(_ATTN_MLA), "exec"), ns)  # noqa: S102 -- our own source
    for name in _METHODS:
        setattr(FakeMLA, name, ns[name])
    calls.ns, calls.cls, calls.bounded = ns, FakeMLA, bounded
    calls.probe_answer, calls.flydsl_ok = True, False
    return calls


def _impl(h, *, flag=True, norms=True, flydsl=False, **over):
    impl = h.cls()
    impl.__dict__.update(
        kv_b_proj=SimpleNamespace(
            weight=SimpleNamespace(is_shuffled=False, dtype=torch.bfloat16),
            quant_type=SimpleNamespace(value=0),
        ),
        _k_scale=torch.ones(1),
        _k_scale_device=torch.ones(1),
        kv_lora_rank=_LATENT,
        qk_nope_head_dim=_NOPE,
        v_head_dim=_V,
        layer_num=3,
        use_flydsl_gather_kv_b_proj=flydsl,
        _flydsl_gather_ok=None,
        _flydsl_gather_fp8_ok=None,
        gather_fp8_out=flag,
        _kv_b_row_norms=torch.ones(2) if norms else None,
        _triton_gather_fp8_ok=None,
        _flydsl_fp8_mha_ok=True,
        scale=0.1,
    )
    impl.__dict__.update(over)
    return impl


def _tensors(tokens=16, page=1):
    kv_buffer = torch.zeros(64, page, _LATENT + _ROPE, dtype=_FP8)
    k = torch.empty(tokens, _HEADS, _NOPE + _ROPE, dtype=torch.bfloat16)
    v = torch.empty(tokens, _HEADS, _V, dtype=torch.bfloat16)
    indices = torch.arange(tokens, dtype=torch.int32)
    indptr = torch.tensor([0, tokens], dtype=torch.int32)
    heuristic = (torch.full((1,), 7.0), torch.full((1,), 11.0))
    return kv_buffer, indptr, indices, k, v, heuristic


def _gather(impl, kv_buffer, indptr, indices, k, v, scales):
    return impl._kv_b_proj_gather(kv_buffer, indptr, indices, indptr, k, v, scales)


@pytest.mark.parametrize("scales", [True, False])
def test_flag_off_is_todays_bf16_gather(harness, scales):
    kv_buffer, indptr, indices, k, v, heuristic = _tensors()
    impl = _impl(harness, flag=False)
    out = _gather(impl, kv_buffer, indptr, indices, k, v, heuristic if scales else None)
    assert out is None
    ((args, kwargs),) = harness.triton
    assert args[7] is k and args[8] is v
    assert kwargs == {"weight_preshuffle": False}
    assert harness.bound == [] and harness.probe == []


@pytest.mark.parametrize("layout", ["paged", "dcp"])
def test_flag_on_triton_writes_fp8_with_bounded_descales(harness, layout):
    """Non-DCP: the page-size-1 cache and the chunk's slot ids. DCP: the
    AllGather block, unsqueezed to one row per block, and ag_row_indices."""
    kv_buffer, indptr, indices, k, v, heuristic = _tensors()
    if layout == "dcp":
        kv_buffer = torch.zeros(40, _LATENT + _ROPE, dtype=_FP8).unsqueeze(1)
        indices = torch.randperm(40)[:16].to(torch.int32)
    impl = _impl(harness)
    for _ in range(3):
        harness.triton.clear()
        k8, v8, ks, vs = _gather(impl, kv_buffer, indptr, indices, k, v, heuristic)
        ((args, kwargs),) = harness.triton
        assert args[7] is k8 and args[8] is v8
        assert k8.dtype == v8.dtype == _FP8
        assert k8.shape == k.shape and v8.shape == v.shape
        assert k8.data_ptr() == k.data_ptr() and v8.data_ptr() == v.data_ptr()
        assert (ks, vs) == harness.bounded
        assert kwargs["k_out_scale"] is ks and kwargs["v_out_scale"] is vs
        call = harness.bound[-1]
        assert call.indices is indices and call.n == k.shape[0]
        assert call.rows.shape == (kv_buffer.shape[0], _LATENT + _ROPE)
        assert call.rows.data_ptr() == kv_buffer.data_ptr()
    # The capability answer is fixed by weights/cache/workspaces: asked once.
    assert len(harness.probe) == 1
    probe_kwargs = harness.probe[0][1]
    assert set(probe_kwargs) == {"k_out_scale", "v_out_scale"}


@pytest.mark.parametrize(
    "case", ["declined", "old_aiter", "bf16_fmha", "paged16", "no_norms", "fp16"]
)
def test_flag_on_falls_back_to_bf16_gather(harness, caplog, case):
    page = 16 if case == "paged16" else 1
    kv_buffer, indptr, indices, k, v, heuristic = _tensors(page=page)
    if case == "fp16":
        k, v = k.half(), v.half()
    harness.probe_answer = case != "declined"
    if case == "old_aiter":
        harness.ns["gather_kv_b_proj_fp8_supported"] = None
    harness.cls._triton_gather_fp8_fallback_logged = False
    impl = _impl(harness, norms=case != "no_norms")
    scales = None if case == "bf16_fmha" else heuristic
    for _ in range(2):
        assert _gather(impl, kv_buffer, indptr, indices, k, v, scales) is None
    assert len(harness.triton) == 2
    for args, kwargs in harness.triton:
        assert args[7] is k and args[8] is v
        assert kwargs == {"weight_preshuffle": False}
    assert harness.bound == []
    warned = case in ("declined", "old_aiter")
    assert caplog.text.count("ATOM_MLA_GATHER_FP8_OUT=1 requested") == int(warned)
    assert len(harness.probe) == int(case == "declined")


@pytest.mark.parametrize("flag", [False, True])
def test_flydsl_branch_takes_bounded_descales_only_under_flag(harness, flag):
    kv_buffer, indptr, indices, k, v, heuristic = _tensors()
    harness.flydsl_ok = True
    impl = _impl(harness, flag=flag, flydsl=True)
    _, _, ks, vs = _gather(impl, kv_buffer, indptr, indices, k, v, heuristic)
    ((_, kwargs),) = harness.flydsl
    assert harness.triton == []
    expected = harness.bounded if flag else heuristic
    assert (ks, vs) == expected
    assert (kwargs["k_out_scale"], kwargs["v_out_scale"]) == expected
    assert len(harness.bound) == int(flag)


def test_fp8_gather_outputs_skip_kv_quant(harness):
    """The FMHA consumes the gather's (k8, v8, ks, vs) as they are."""
    impl = _impl(harness)
    q8 = (torch.zeros(4, _HEADS, 192, dtype=_FP8), torch.ones(1))
    kv8 = (
        torch.zeros(4, _HEADS, 192, dtype=_FP8),
        torch.zeros(4, _HEADS, _V, dtype=_FP8),
        *harness.bounded,
    )
    cu = torch.tensor([0, 4], dtype=torch.int32)
    args, kwargs = impl._flash_attn_prefill(
        None,
        None,
        None,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=4,
        max_seqlen_k=4,
        min_seqlen_q=4,
        dropout_p=0.0,
        causal=False,
        return_lse=True,
        q_fp8=q8,
        kv_fp8=kv8,
    )
    assert args[1] is kv8[0] and args[2] is kv8[1]
    assert kwargs["k_descale"] is kv8[2] and kwargs["v_descale"] is kv8[3]


def test_both_context_paths_hand_their_scales_to_the_gather():
    """The non-DCP chunk loop and the DCP context both pass kv_out_scales into
    the one wiring point, so the flag covers both."""
    tree = ast.parse(_ATTN_MLA.read_text())
    (cls,) = [
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MLAAttention"
    ]
    callers = {}
    for fn in cls.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("_kv_b_proj_gather", "_gather_cached_kv_b_proj")
                and any(kw.arg == "kv_out_scales" for kw in node.keywords)
            ):
                callers.setdefault(fn.name, []).append(node.func.attr)
    assert "_kv_b_proj_gather" in callers["_dcp_compute_prefill_context"]
    assert "_gather_cached_kv_b_proj" in callers["_forward_prefill_cached_chunked"]
    assert "_kv_b_proj_gather" in callers["_gather_cached_kv_b_proj"]


@pytest.mark.parametrize(
    "flag, shuffled, quantized, expect",
    [
        (False, False, False, False),
        (True, False, False, True),
        (True, True, False, False),
        (True, True, True, True),
    ],
)
def test_load_time_norms(harness, caplog, flag, shuffled, quantized, expect):
    impl = _impl(harness, flag=flag, norms=False)
    impl.kv_b_proj = SimpleNamespace(
        weight=SimpleNamespace(is_shuffled=shuffled),
        quant_type=SimpleNamespace(value=1 if quantized else 0),
    )
    w = _weight(1)
    impl._init_gather_fp8_bound(w)
    if expect:
        torch.testing.assert_close(
            impl._kv_b_row_norms, quant.kv_b_proj_row_norm_maxima(w, _NOPE, _V)
        )
    else:
        assert impl._kv_b_row_norms is None
    assert ("weight is shuffled" in caplog.text) is (
        flag and shuffled and not quantized
    )

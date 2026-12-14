# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_K3_DSA_FLYDSL_MLA`` (model_ops/kimi_k3/flydsl_sparse_mla.py): off by
default, and the host-side predicate that decides which DCP8 sparse decodes
the FlyDSL many-head kernel takes. CPU only: every check before the device
one runs on CPU tensors. The kernel's numerics against the asm decode are a
GPU check (bench/decode/README in the InferenceX k31-atom tree)."""

import pytest
import torch
from aiter_stub import atom_without_aiter

F = None
MLA = None


@pytest.fixture(scope="module", autouse=True)
def _module():
    # The kimi_k3 package imports AITER names; the CPU job runs under the stand-ins.
    global F, MLA
    with atom_without_aiter() as load:
        F = load("atom.model_ops.kimi_k3.flydsl_sparse_mla")
        MLA = load("atom.model_ops.attention_mla")
        assert MLA.flydsl_sparse_mla is F
        yield
    F = MLA = None


FP8 = torch.float8_e4m3fn
T = 60  # B = 12 verify rows x 5 tokens


def _call(t=T, heads=96, qdtype=FP8, kv=None, indptr=None, indices=None, out=None):
    q = torch.zeros((t, heads, F.ROW_BYTES), dtype=qdtype)
    kv = torch.zeros((1024, F.ROW_BYTES), dtype=FP8) if kv is None else kv
    indptr = torch.zeros(t + 1, dtype=torch.int32) if indptr is None else indptr
    indices = torch.zeros(4096, dtype=torch.int32) if indices is None else indices
    return F.call_reason(q, kv, indptr, indices, out)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_DSA_FLYDSL_MLA", raising=False)
    assert not F.enabled()
    for value, on in (("1", True), ("fp8pv", True), ("0", False), ("yes", False)):
        monkeypatch.setenv("ATOM_K3_DSA_FLYDSL_MLA", value)
        assert F.enabled() is on


def test_well_formed_call_reaches_the_device_check():
    # Every shape / dtype / layout check passes; only "not on a GPU" is left.
    assert _call() == "q is not on a GPU"


@pytest.mark.parametrize(
    ("kw", "needle"),
    [
        ({"heads": 128}, "query heads"),
        ({"heads": 12}, "query heads"),
        ({"qdtype": torch.bfloat16}, "float8_e4m3fn"),
        ({"indptr": torch.zeros(T, dtype=torch.int32)}, "kv_indptr has"),
        ({"indices": torch.zeros((2, 8), dtype=torch.int32)}, "kv_indices"),
        ({"indptr": torch.zeros(T + 1, dtype=torch.float32)}, "kv_indptr dtype"),
        ({"kv": torch.zeros((1024, 656), dtype=torch.uint8)}, "576-byte"),
        ({"kv": torch.zeros((1024, 576), dtype=torch.bfloat16)}, "576-byte"),
        (
            {"out": torch.zeros((T, 96, 512), dtype=torch.float32)},
            "out is not bf16",
        ),
        ({"out": torch.zeros((T, 96, 256), dtype=torch.bfloat16)}, "out shape"),
    ],
)
def test_declines(kw, needle):
    why = _call(**kw)
    assert why is not None and needle in why, why


def test_kv_rows_layouts():
    rows = F.kv_rows(torch.zeros((64, F.ROW_BYTES), dtype=FP8))
    assert (
        rows is not None
        and rows.shape == (64, F.ROW_BYTES)
        and rows.dtype == torch.uint8
    )
    # ATOM's page-size-1 views: [N, 1, 576], [N, 1, 1, 576], and a dense paged pool.
    for shape in ((64, 1, F.ROW_BYTES), (64, 1, 1, F.ROW_BYTES), (4, 16, F.ROW_BYTES)):
        r = F.kv_rows(torch.zeros(shape, dtype=FP8))
        assert r is not None and r.shape == (64, F.ROW_BYTES), shape
    # A padded page pitch is not plain rows.
    padded = torch.zeros((4, 16, F.ROW_BYTES + 64), dtype=FP8)[..., : F.ROW_BYTES]
    assert F.kv_rows(padded) is None
    # The same bytes are addressed: row i of the view is row i of the cache.
    kv = torch.arange(3 * F.ROW_BYTES, dtype=torch.uint8).reshape(3, 1, F.ROW_BYTES)
    assert torch.equal(F.kv_rows(kv)[2], kv[2, 0])


def test_strided_head_slice_is_accepted():
    # The decode hands the kernel q[:, :96] / o[:, :96] of a padded width.
    q = torch.zeros((T, 128, F.ROW_BYTES), dtype=FP8)[:, :96]
    o = torch.zeros((T, 128, 512), dtype=torch.bfloat16)[:, :96]
    kv = torch.zeros((1024, F.ROW_BYTES), dtype=FP8)
    why = F.call_reason(
        q,
        kv,
        torch.zeros(T + 1, dtype=torch.int32),
        torch.zeros(8, dtype=torch.int32),
        o,
    )
    assert why == "q is not on a GPU"


def test_config_by_rows():
    assert F._config(60) == F._SPLIT_WG
    assert F._config(200) == F._ROW_WG
    assert F._config(300) == F._SPLIT_WG


def test_kernel_module_imports_where_flydsl_exists():
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter.ops.flydsl.kernels.tensor_shim")
    import importlib

    K = importlib.import_module("atom.model_ops.kimi_k3.flydsl_sparse_mla_gfx950")

    assert K.KV_LORA_RANK == 512 and K.QK_ROPE_HEAD_DIM == 64
    with pytest.raises(ValueError):
        K.build_sparse_mla_fp8ds_mh_module(
            96, True, 2, 2, kv_per_tensor=True, q_fp8=False
        )


# ---- the MLA layer's side (attention_mla.MLAAttention) -----------------------


@pytest.fixture
def mla():
    return MLA


def _layer(mod, **kw):
    from types import SimpleNamespace as NS

    cls = next(
        c
        for c in vars(mod).values()
        if isinstance(c, type) and hasattr(c, "_flydsl_mla_decode")
    )
    base = {
        "is_sparse_mla": True,
        "dcp_world_size": 8,
        "num_heads": 12,
        "use_triton_mla": False,
        "use_seg_mla": False,
        "kv_shuffled": False,
        "kv_cache_dtype": "fp8",
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "scale": 0.1,
        "_q_scale": torch.tensor(1.0),
        "_k_scale": torch.tensor(0.5),
    }
    base.update(kw)
    layer = NS(**base)
    layer._prepare_flydsl_mla = cls._prepare_flydsl_mla.__get__(layer)
    layer._flydsl_mla_decode = cls._flydsl_mla_decode.__get__(layer)
    return layer


def test_layer_off_without_the_env(monkeypatch, mla):
    monkeypatch.delenv("ATOM_K3_DSA_FLYDSL_MLA", raising=False)
    layer = _layer(mla)
    layer._prepare_flydsl_mla()
    assert layer._flydsl_mla is None


@pytest.mark.parametrize(
    "kw",
    [
        {"dcp_world_size": 4},
        {"is_sparse_mla": False},
        {"num_heads": 16},
        {"use_seg_mla": True},
        {"kv_cache_dtype": "bf16"},
    ],
)
def test_layer_off_outside_the_slice(monkeypatch, mla, kw):
    monkeypatch.setenv("ATOM_K3_DSA_FLYDSL_MLA", "1")
    monkeypatch.setattr(F, "warmup", lambda dev: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    layer = _layer(mla, **kw)
    layer._prepare_flydsl_mla()
    assert layer._flydsl_mla is None


def test_layer_folds_the_descales(monkeypatch, mla):
    monkeypatch.setenv("ATOM_K3_DSA_FLYDSL_MLA", "fp8pv")
    monkeypatch.setattr(F, "warmup", lambda dev: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    layer = _layer(mla)
    layer._prepare_flydsl_mla()
    assert layer._flydsl_mla == pytest.approx((0.1 * 1.0 * 0.5, 0.5))


@pytest.mark.parametrize("pad", [0, 32])
def test_decode_hands_the_kernel_96_heads(monkeypatch, mla, pad):
    monkeypatch.setenv("ATOM_K3_DSA_FLYDSL_MLA", "1")
    layer = _layer(mla)
    layer._flydsl_mla = (0.05, 0.5)
    calls = []
    monkeypatch.setattr(F, "call_reason", lambda *a, **k: None)

    def fwd(q, kv, indptr, indices, scale, *, output_scale, out, return_lse):
        calls.append((q.shape, out.shape, scale, output_scale, return_lse))
        return out, torch.zeros(q.shape[0], 96)

    monkeypatch.setattr(F, "forward", fwd)
    q = torch.zeros((T, 96 + pad, 576), dtype=FP8)
    o = torch.zeros((T, 96 + pad, 512), dtype=torch.bfloat16)
    o_out, lse = layer._flydsl_mla_decode(q, None, None, None, o, True)
    assert calls == [((T, 96, 576), (T, 96, 512), 0.05, 0.5, True)]
    assert o_out is o and lse.shape == (T, 96 + pad)
    if pad:
        assert bool(torch.isinf(lse[:, 96:]).all())


def test_a_declined_decode_returns_none(monkeypatch, mla):
    layer = _layer(mla)
    layer._flydsl_mla = (0.05, 0.5)
    monkeypatch.setattr(F, "call_reason", lambda *a, **k: "kv cache is not plain")
    q = torch.zeros((T, 96, 576), dtype=FP8)
    o = torch.zeros((T, 96, 512), dtype=torch.bfloat16)
    assert layer._flydsl_mla_decode(q, None, None, None, o, True) is None

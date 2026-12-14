# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_K3_AKR_ATTNRES_AR`` (kimi_k3/akr_attnres.py): off by default, which
sites it binds, and what a call hands the amd_kernels entry. The kernel itself
is checked on 8 GPUs against ATOM's all-reduce + AttnRes by
notes/tp8dcp8/kda/attnres_check.py (torchrun)."""

from types import SimpleNamespace as NS

import pytest
import torch

from atom.models.kimi_k3 import akr_attnres

H = akr_attnres.HIDDEN


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_AKR_ATTNRES_AR", raising=False)
    assert not akr_attnres.enabled()
    assert akr_attnres.site_fusion(NS(layer_idx=3)) is None


class Site:
    def __init__(self, num_blocks=2, quant=None, enabled=True):
        self.enabled = enabled
        self.num_blocks = num_blocks
        self.out_quant_dtype = quant
        self.eps = 1e-6
        self.out_eps = 2e-6
        self.norm = NS(weight=torch.ones(H, dtype=torch.float32))
        self.proj = NS(weight=torch.full((1, H), 0.5, dtype=torch.bfloat16))
        self.out_norm = NS(weight=torch.full((H,), 2.0, dtype=torch.bfloat16))

    def window(self, bank):
        return None if bank is None else bank[:, : self.num_blocks]


class Lib:
    def __init__(self, available=True, why=None):
        self._available, self.why, self.blocked = available, why, []
        self.why_fp8 = None

    def available(self):
        return self._available

    def prepare_attnres_comm(self, rank, group, device, *, hidden):
        assert hidden == H
        return Comm()

    def allreduce_attnres_rmsnorm_blocker(self, comm, *args, **kw):
        self.blocked.append((args, kw) if kw else args)
        return self.why_fp8 if kw.get("quant_out") else self.why


class Comm:
    def __init__(self):
        self.calls = []

    def allreduce_attnres_rmsnorm(self, *args, **kw):
        self.calls.append((args, kw) if kw else args)
        if kw.get("quant_out"):
            return ("codes", "scale"), "prefix"
        return "out", "prefix"


@pytest.fixture
def lib(monkeypatch):
    lib = Lib()
    monkeypatch.setattr(akr_attnres, "_lib", lambda: lib)
    monkeypatch.setattr(akr_attnres, "_COMM", {})
    monkeypatch.setattr(
        akr_attnres,
        "_comm",
        lambda device: lib.prepare_attnres_comm(0, None, device, hidden=H),
    )
    monkeypatch.setenv("ATOM_K3_AKR_ATTNRES_AR", "1")
    return lib


def layer(site, hidden=H):
    return NS(mlp_attn_res=site, hidden_size=hidden, layer_idx=5)


def test_a_call_hands_the_entry_the_site_and_its_live_bank_rows(lib):
    fusion = akr_attnres.site_fusion(layer(Site(num_blocks=2)))
    assert fusion.reason is None
    partial, prefix = torch.zeros(4, H), torch.zeros(4, H)
    bank = torch.zeros(4, 8, H)
    assert fusion(partial, prefix, bank) == ("out", "prefix")
    (args,) = fusion.comm.calls
    assert args[0] is partial and args[1] is prefix
    assert args[2].shape == (4, 2, H) and args[2].data_ptr() == bank.data_ptr()
    assert args[5] == 2 and args[6] == -1
    # bf16 weights (the entry's contract), the norm weight cast once at bind
    assert all(w.dtype == torch.bfloat16 for w in args[3:5] + (args[7],))
    assert args[3] is fusion.norm_w and args[7] is fusion.out_w
    assert (args[8], args[9]) == (1e-6, 2e-6)
    # cached on the layer
    assert akr_attnres.site_fusion(fusion_layer := layer(Site())) is not fusion
    assert akr_attnres.site_fusion(fusion_layer) is fusion_layer._akr_attnres


def test_no_bank_reads_no_rows(lib):
    fusion = akr_attnres.site_fusion(layer(Site()))
    fusion(torch.zeros(2, H), None, None)
    (args,) = fusion.comm.calls
    assert args[1] is None and args[2] is None and args[5] == 0


def test_a_blocked_call_launches_nothing(lib):
    lib.why = "allreduce_attnres_rmsnorm: 300 rows (the kernel takes 1..256)"
    fusion = akr_attnres.site_fusion(layer(Site()))
    assert fusion(torch.zeros(300, H), None, None) is None
    assert not fusion.comm.calls and len(lib.blocked) == 1


@pytest.mark.parametrize(
    "site,hidden,available,reason",
    [
        (Site(quant=torch.float8_e4m3fn), H, True, "folds the consumer's quant"),
        (Site(enabled=False), H, True, "enabled AttnRes"),
        (Site(), 4096, True, "hidden 4096"),
        (Site(), H, False, "gfx950"),
    ],
)
def test_sites_it_cannot_take_keep_the_stock_path(lib, site, hidden, available, reason):
    lib._available = available
    fusion = akr_attnres.site_fusion(layer(site, hidden))
    assert reason in fusion.reason
    assert fusion(torch.zeros(2, H), None, None) is None


# ---- ATOM_K3_AKR_ATTNRES_INPUT ----------------------------------------------


class InSite(Site):
    def __init__(self, layer_idx, quant=None):
        super().__init__(num_blocks=-(-layer_idx // 12), quant=quant)
        self.block_size, self.layer_idx = 12, layer_idx
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "stock", "stock-prefix"


def pair(
    monkeypatch, lib, layer_idx=13, row_tail=False, hooks=False, chain=True, quant=None
):
    from atom.models.kimi_k3 import akr_moe

    monkeypatch.setenv("ATOM_K3_AKR_ATTNRES_INPUT", "1")
    monkeypatch.setattr(
        akr_moe, "layer_chain", lambda moe: NS(reason=None) if chain else None
    )
    monkeypatch.setattr(akr_moe, "max_rows", lambda: 192)
    monkeypatch.setattr(akr_attnres.InputSite, "comm_rows", lambda self: 256)
    prev = NS(
        block_sparse_moe=NS(takes_row_tail=lambda rows: row_tail),
        _forward_hooks={1: "tap"} if hooks else {},
        _forward_pre_hooks={},
    )
    cur = NS(
        self_attention_attn_res=InSite(layer_idx, quant=quant),
        hidden_size=H,
        layer_idx=layer_idx,
    )
    return akr_attnres.InputSite(cur, prev), cur


def test_input_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_AKR_ATTNRES_INPUT", raising=False)
    assert not akr_attnres.input_enabled()


@pytest.mark.parametrize(
    "rows,kw,defers",
    [
        (80, {}, True),
        (192, {}, True),
        (0, {}, False),
        (193, {}, False),
        (80, {"row_tail": True}, False),
        (80, {"hooks": True}, False),
        (80, {"chain": False}, False),
    ],
)
def test_both_ends_decide_from_the_rows(monkeypatch, lib, rows, kw, defers):
    site, _ = pair(monkeypatch, lib, **kw)
    assert site.defers(rows) is defers
    assert site.defers(rows) is defers  # bound once, same answer


@pytest.mark.parametrize("layer_idx,closes", [(13, False), (24, True)])
def test_input_call_reduces_the_partial_in_the_site(
    monkeypatch, lib, layer_idx, closes
):
    site, cur = pair(monkeypatch, lib, layer_idx=layer_idx)
    assert site.defers(16)
    partial, prefix, bank = (
        torch.zeros(16, H),
        torch.zeros(16, H),
        torch.zeros(16, 8, H),
    )
    out, prefix_out = site(partial, prefix, bank)
    (args,) = site.comm.calls
    nb = -(-layer_idx // 12)
    assert args[0] is partial and args[1] is prefix and args[5] == nb
    assert args[2].shape[1] == nb + int(closes)
    assert args[6] == (layer_idx // 12 if closes else -1)
    assert out == "out" and prefix_out == (None if closes else "prefix")
    assert not cur.self_attention_attn_res.calls


def test_a_declined_input_call_reduces_then_runs_the_stock_site(monkeypatch, lib):
    site, cur = pair(monkeypatch, lib)
    assert site.defers(16)
    lib.why = "allreduce_attnres_rmsnorm: layout"
    import importlib

    comm_op = importlib.import_module("aiter.dist.communication_op")

    monkeypatch.setattr(
        comm_op, "tensor_model_parallel_all_reduce", lambda t: ("AR", t)
    )
    partial, prefix, bank = (
        torch.zeros(16, H),
        torch.zeros(16, H),
        torch.zeros(16, 8, H),
    )
    assert site(partial, prefix, bank) == ("stock", "stock-prefix")
    ((args, kwargs),) = cur.self_attention_attn_res.calls
    assert args[0] is prefix and args[1] is bank
    assert args[2][0] == "AR" and args[2][1] is partial
    assert args[3] is None and kwargs == {"close_block": True}


def test_pairing_leaves_the_module_tree_alone(monkeypatch):
    """The producer's link to the next layer must not register it as a
    submodule: its parameters would be renamed and miss the checkpoint."""
    from torch import nn

    from atom.models.kimi_k3 import akr_moe, model

    monkeypatch.setenv("ATOM_K3_AKR_ATTNRES_INPUT", "1")
    monkeypatch.setattr(akr_moe, "enabled", lambda: True)
    ctx = {}
    monkeypatch.setattr(
        model,
        "get_current_atom_config",
        lambda: NS(compilation_config=NS(static_forward_context=ctx)),
    )

    class Layer(nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
            self.layer_name = f"model.layers.{idx}"
            self.post_attention_op = True
            self.self_attention_attn_res = NS(
                enabled=True, block_size=12, layer_idx=idx
            )
            self._akr_input = None
            self._akr_next = None

    layers = nn.ModuleList([Layer(i) for i in range(3)])
    names = [n for n, _ in layers.named_parameters()]
    stub = NS(layers=layers, start_layer=0, end_layer=3)
    model.KimiLinearModel._wire_akr_input_sites(stub)
    assert [n for n, _ in layers.named_parameters()] == names
    assert layers[0]._akr_next is layers[1] and layers[1]._akr_next is layers[2]
    assert layers[0]._akr_input is None and layers[2]._akr_input.prev is layers[1]
    assert not layers[0]._modules and set(ctx) == {"model.layers.1", "model.layers.2"}


# ---- ATOM_K3_AKR_ATTNRES_INPUT_FP8 -------------------------------------------


def test_input_fp8_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_K3_AKR_ATTNRES_INPUT_FP8", raising=False)
    assert not akr_attnres.input_fp8_enabled()


def _rows():
    return torch.zeros(16, H), torch.zeros(16, H), torch.zeros(16, 8, H)


@pytest.mark.parametrize("kernel_has_it", [True, False])
def test_fp8_input_comes_from_the_fused_kernel(monkeypatch, lib, kernel_has_it):
    monkeypatch.setenv("ATOM_K3_AKR_ATTNRES_INPUT_FP8", "1")
    monkeypatch.setattr(akr_attnres, "_kernel_quant_out", lambda: kernel_has_it)
    site, _ = pair(monkeypatch, lib, quant=torch.float8_e4m3fn)
    assert site.defers(16)
    if not kernel_has_it:
        # an amd_kernels without quant_out: the bf16 call + the separate quant
        import aiter

        monkeypatch.setattr(
            aiter,
            "get_hip_quant",
            lambda qt: (lambda x, quant_dtype: ("hipq", x, quant_dtype)),
            raising=False,
        )
        out, _ = site(*_rows())
        assert out[0] == "hipq" and out[1] == "out"
        ((args),) = site.comm.calls
        assert not isinstance(args[-1], dict)
        return
    out, prefix_out = site(*_rows())
    assert out == ("codes", "scale") and prefix_out == "prefix"
    ((args, kw),) = site.comm.calls
    assert kw == {"quant_out": True}


def test_fp8_input_declined_falls_back_to_bf16_and_quant(monkeypatch, lib):
    monkeypatch.setenv("ATOM_K3_AKR_ATTNRES_INPUT_FP8", "1")
    monkeypatch.setattr(akr_attnres, "_kernel_quant_out", lambda: True)
    import aiter

    monkeypatch.setattr(
        aiter,
        "get_hip_quant",
        lambda qt: (lambda x, quant_dtype: ("hipq", x, quant_dtype)),
        raising=False,
    )
    site, _ = pair(monkeypatch, lib, quant=torch.float8_e4m3fn)
    assert site.defers(16)
    lib.why_fp8 = "allreduce_attnres_rmsnorm: this kernel has no FP8 output"
    out, _ = site(*_rows())
    assert out[0] == "hipq" and out[1] == "out"
    (args,) = site.comm.calls
    assert not isinstance(args[-1], dict)


def test_fp8_input_needs_e4m3fn(monkeypatch, lib):
    monkeypatch.setenv("ATOM_K3_AKR_ATTNRES_INPUT_FP8", "1")
    monkeypatch.setattr(akr_attnres, "_kernel_quant_out", lambda: True)
    site, _ = pair(monkeypatch, lib, quant=torch.float8_e4m3fnuz)
    assert site.defers(16)
    assert site.quant_out is False


def test_fp8_input_build_failure_falls_back_once(monkeypatch, lib):
    monkeypatch.setenv("ATOM_K3_AKR_ATTNRES_INPUT_FP8", "1")
    monkeypatch.setattr(akr_attnres, "_kernel_quant_out", lambda: True)
    import aiter

    monkeypatch.setattr(
        aiter,
        "get_hip_quant",
        lambda qt: (lambda x, quant_dtype: ("hipq", x, quant_dtype)),
        raising=False,
    )
    site, _ = pair(monkeypatch, lib, quant=torch.float8_e4m3fn)
    assert site.defers(16)
    calls = site.comm.calls
    real = site.comm.allreduce_attnres_rmsnorm

    def boom(*args, **kw):
        if kw.get("quant_out"):
            raise RuntimeError("flydsl compile")
        return real(*args, **kw)

    site.comm.allreduce_attnres_rmsnorm = boom
    out, _ = site(*_rows())
    assert out[0] == "hipq" and site.quant_out is False and len(calls) == 1
    out, _ = site(*_rows())
    assert out[0] == "hipq" and len(calls) == 2

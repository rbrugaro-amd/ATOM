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

    def available(self):
        return self._available

    def prepare_attnres_comm(self, rank, group, device, *, hidden):
        assert hidden == H
        return Comm()

    def allreduce_attnres_rmsnorm_blocker(self, comm, *args):
        self.blocked.append(args)
        return self.why


class Comm:
    def __init__(self):
        self.calls = []

    def allreduce_attnres_rmsnorm(self, *args):
        self.calls.append(args)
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

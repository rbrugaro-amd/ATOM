# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 mono's row cap past 64 (``ATOM_K3_MONO_MAX_ROWS``).

16 DSpark verifies of 5 tokens are 80 rows. At the default cap of 64 a decode
running 13 .. 16 requests declines every step to the production path; at 80
they run on the kernels. These pin the plain-Python parts: the cap's parsing
and bounds, what the routing wrapper serves at each cap, and the build-time
arithmetic that makes a fifth token group fit (its AttnRes CTAs, K2's LDS).
Whether the kernels are right at 80 rows is
``test_kimi_k3_mono_wide_rows_twin.py``'s.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from atom.models.kimi_k3.mono import config as k3_config
from atom.models.kimi_k3.mono import plan


def _metadata(requests: int, qlen: int):
    return SimpleNamespace(
        spec_sequence_masks=object(),
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=requests,
        num_actual_tokens=requests * qlen,
        spec_state_indices_tensor=torch.zeros(requests, qlen, dtype=torch.int32),
        num_accepted_tokens=torch.ones(requests, dtype=torch.int32),
        replayssm=False,
        has_state_fork=False,
    )


# ---------------------------------------------------------------- the cap
def test_the_default_cap_is_64(monkeypatch):
    monkeypatch.delenv("ATOM_K3_MONO_MAX_ROWS", raising=False)
    assert k3_config.max_rows() == k3_config.DEFAULT_MAX_ROWS == 64


@pytest.mark.parametrize("rows", [1, 16, 64, 65, 80])
def test_the_env_sets_the_cap(monkeypatch, rows):
    monkeypatch.setenv("ATOM_K3_MONO_MAX_ROWS", str(rows))
    assert k3_config.max_rows() == rows


@pytest.mark.parametrize("rows", [0, -5, 81, 128])
def test_a_cap_the_kernels_do_not_fit_is_refused(monkeypatch, rows):
    monkeypatch.setenv("ATOM_K3_MONO_MAX_ROWS", str(rows))
    with pytest.raises(ValueError, match="1 .. 80"):
        k3_config.max_rows()


@pytest.mark.parametrize(("env", "cap"), [(None, 64), ("80", 80)])
def test_the_module_cap_is_read_at_import(env, cap):
    """``MAX_ROWS`` (what ``plan`` and the runner size by) follows the env
    the process imported the config with."""
    environ = {k: v for k, v in os.environ.items() if k != "ATOM_K3_MONO_MAX_ROWS"}
    if env is not None:
        environ["ATOM_K3_MONO_MAX_ROWS"] = env
    code = "from atom.models.kimi_k3.mono import plan; print(plan.MAX_ROWS)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env=environ,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-1] == str(cap)


# ---------------------------------------------------------------- serving
@pytest.mark.parametrize(
    ("cap", "requests", "served"),
    [
        (64, 12, True),
        (64, 13, False),
        (64, 16, False),
        (80, 13, True),
        (80, 16, True),
        (80, 17, False),
    ],
)
def test_a_5_token_verify_is_served_within_the_cap(monkeypatch, cap, requests, served):
    monkeypatch.setattr(plan, "MAX_ROWS", cap)
    qlen, why = plan.step_shape(_metadata(requests, 5), requests * 5)
    assert (qlen == 5) is served
    if not served:
        assert why == f"{requests * 5} rows > the {cap}-row buffers"


def test_the_widest_step_is_five_token_groups():
    assert k3_config.groups(k3_config.WIDE_MAX_ROWS) == 5
    assert k3_config.group_rows(70, 4) == 6


# ---------------------------------------------------------------- the kernels
@pytest.fixture
def kernels():
    pytest.importorskip("flydsl", reason="the K3 mono kernels are FlyDSL")
    pytest.importorskip("aiter", reason="the K3 mono kernels import aiter")
    from atom.models.kimi_k3.mono.kernels import layer as k2
    from atom.models.kimi_k3.mono.kernels.attention import kda as k1
    from atom.models.kimi_k3.mono.kernels.stages import moe as k2b

    return SimpleNamespace(k1=k1, k2=k2, k2b=k2b)


def test_a_fifth_group_shares_the_first_groups_ctas(kernels):
    """Four 56-CTA AttnRes blocks fit the 256 CTAs; group 4 is block 0's
    second, so no group's tasks are left unplaced."""
    k1 = kernels.k1
    assert k1.ARES_SPANS == 4 and k1.NA * k1.ARES_SPANS <= k1.BLOCKS
    assert [k1.ares_span(g) for g in range(5)] == [0, 1, 2, 3, 0]


def test_k2_holds_64_latent_rows_in_lds(kernels):
    """Past 64 rows the latent's later rows stay in the peer buffer; up to 64
    the stage is sized as it was."""
    k2b = kernels.k2b
    for s in (1, 16, 60, 64):
        assert k2b.lds_latent_rows(s) == s
    for s in (65, 80):
        assert k2b.lds_latent_rows(s) == k3_config.LDS_LATENT_ROWS == 64


def test_k2_xl_is_unchanged_up_to_64_rows(kernels):
    """Up to 64 rows ``xl`` is the widest early slab of one group, as before
    (so those builds are byte-identical); past it, the shared down's h rows."""
    k2, k2b, gemv = kernels.k2, kernels.k2b, kernels.k2.gemv
    for s in (8, 16, 40, 64):
        sg = min(s, 16)
        xcols = max(gemv.slab_width(k2b.early_shape(k)[0], sg) for k in (0, 1, 2))
        assert k2.xl_bf16(s) == sg * (xcols + gemv.LDS_PAD)
    assert k2.xl_bf16(80) == 80 * (k2b.SI + gemv.LDS_PAD)


def test_k2_lds_fits_at_80_rows(kernels):
    """The LDS K2 allocates at 80 rows -- reduce rows and stamps, the route
    table, and the stage union's widest member -- fits gfx950's 160 KiB. The
    whole latent (154 KB of ug alone) would not: 64 rows of it do."""
    k1, k2, k2b = kernels.k1, kernels.k2, kernels.k2b
    s = 80

    def route(s):
        u = k2b.max_u(s)
        return 4 * sum(
            -(-n // 4) * 4
            for n in (s * 2 * k2b.TOPK, k2b.E, u, u + 1, s * k2b.TOPK, k2.WAVES)
        )

    def ug(rows_in_lds):
        return 4 * (rows_in_lds * k2b.LAT // 8 + s * k2b.LAT // 128 + k2.THREADS)

    smem = 4 * k2.WAVES * 64 * 4 + 8 * k2.TL_POINTS
    union = max(
        2 * k2.xl_bf16(s),
        ug(k2b.lds_latent_rows(s)),
        4 * s * k2b.TOPK * k2b.ROWS,  # down's contributions
        4 * k2b.E * k2b.mask_words(s),
    )
    assert smem + route(s) + union <= k1.LDS_LIMIT
    assert smem + route(s) + max(union, ug(s)) > k1.LDS_LIMIT

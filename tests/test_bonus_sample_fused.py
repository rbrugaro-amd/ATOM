# SPDX-License-Identifier: MIT
"""ATOM_SPEC_BONUS_FUSED: flag-off dispatch unchanged; fused kernels match the race.

The kernel checks run the Triton kernels under TRITON_INTERPRET=1 in a child
process (the interpreter is chosen when `triton.jit` decorates, so it cannot be
switched on inside an already-importing test process), against a torch
reference of the same race on the same exponential noise.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

sampler = pytest.importorskip(
    "atom.model_ops.sampler",
    reason="sampler requires the Triton/AITER runtime",
    exc_type=ImportError,
)

ATOM_ROOT = str(Path(__file__).resolve().parent.parent)


def _tracked_temperature_sample(calls):
    def fake(logits, temperatures, needs_independent_noise=False):
        calls.append(needs_independent_noise)
        return torch.zeros(logits.shape[0], dtype=torch.int)

    return fake


def _torch_topk_select(probs, k, *, tie):
    assert k == 1 and tie == "low"
    return None, probs.argmax(-1, keepdim=True).to(torch.int32)


def test_flag_defaults_off():
    if os.environ.get("ATOM_SPEC_BONUS_FUSED") is None:
        assert sampler._BONUS_FUSED is False
        assert not hasattr(sampler, "bonus_temperature_sample")


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("noise", [False, True])
def test_unfiltered_dispatch_off_cuda_or_flag_off_is_unchanged(
    monkeypatch, flag, noise
):
    # Flag off: always `_temperature_sample`. Flag on but CPU logits: the
    # fused path (CUDA only) must not run either.
    monkeypatch.setattr(sampler, "_BONUS_FUSED", flag)
    monkeypatch.setattr(
        sampler,
        "bonus_temperature_sample",
        lambda *a, **k: pytest.fail("fused bonus path taken"),
        raising=False,
    )
    monkeypatch.setattr(sampler, "topk_select", _torch_topk_select)
    instance = sampler.Sampler()
    calls = []
    monkeypatch.setattr(
        instance, "_temperature_sample", _tracked_temperature_sample(calls)
    )
    logits = torch.randn(3, 16)
    temps = torch.ones(3)
    instance(logits, temps, None, None, needs_independent_noise=noise)
    assert calls == [noise]


_INTERP_CHILD = textwrap.dedent("""
    import torch
    from atom.model_ops.bonus_sample import bonus_temperature_sample

    EPS = 1e-10
    g = torch.Generator().manual_seed(1234)
    for rows, vocab in [(1, 37), (5, 10000), (7, 4096), (3, 4097)]:
        logits = (torch.randn(rows, vocab, generator=g) * 3).to(torch.bfloat16)
        # Greedy tie across two tiles (or within one): lowest id must win.
        logits[0, 3] = logits[0, vocab - 2] = 50.0
        temps = torch.rand(rows, generator=g) * 2 + 0.1
        temps[0] = EPS
        if rows > 2:
            temps[2] = EPS
        exp = torch.empty(rows, vocab).exponential_(1, generator=g)
        got = bonus_temperature_sample(logits, temps, exp, EPS, EPS)
        x = logits.float() / temps.clamp(min=1e-5)[:, None]
        ref = (torch.softmax(x, -1) / (exp + EPS)).argmax(-1).to(torch.int32)
        greedy = temps <= EPS
        ref[greedy] = logits.float()[greedy].argmax(-1).to(torch.int32)
        assert got.dtype == torch.int32 and got.shape == (rows,)
        assert torch.equal(got, ref), (rows, vocab, got.tolist(), ref.tolist())
        assert int(got[0]) == 3
    empty = bonus_temperature_sample(
        torch.empty(0, 8), torch.empty(0), torch.empty(0, 8), EPS, EPS
    )
    assert empty.shape == (0,)
    print("BONUS_OK")
    """)


def test_fused_kernels_match_race_reference_interpreted():
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1")
    env["PYTHONPATH"] = ATOM_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", _INTERP_CHILD],
        env=env,
        cwd=ATOM_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0 and "BONUS_OK" in proc.stdout, (
        proc.stdout[-2000:] + proc.stderr[-4000:]
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_gpu_greedy_rows_bit_identical_to_topk_select():
    from atom.model_ops.bonus_sample import bonus_temperature_sample

    rows, vocab = 8, 163840
    g = torch.Generator(device="cuda").manual_seed(7)
    logits = torch.randn(rows, vocab, device="cuda", generator=g).to(torch.bfloat16)
    logits[:, 11] = logits[:, vocab - 5] = 40.0
    temps = torch.full((rows,), sampler.SAMPLER_EPS, device="cuda")
    exp = torch.empty(rows, vocab, device="cuda").exponential_(1)
    got = bonus_temperature_sample(
        logits, temps, exp, sampler.SAMPLER_EPS, sampler.SAMPLER_EPS
    )
    ref = sampler.topk_select(logits, 1, tie="low")[1].view(-1)
    assert torch.equal(got, ref.to(torch.int32))

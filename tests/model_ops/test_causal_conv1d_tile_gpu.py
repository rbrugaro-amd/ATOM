"""ATOM_CAUSAL_CONV1D_TILE: every prefill tile gives the default tile's bits (outputs and conv states)."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from atom.model_ops.mamba_ops.causal_conv1d import (
    causal_conv1d_fn,
    compute_causal_conv1d_metadata,
    prefill_tile,
)

DEV = "cuda"
LENS = [1, 7, 8, 9, 300, 1025, 33, 4]


def _run(lens, kd, vd, metadata=None):
    torch.manual_seed(0)
    width, B, T = 4, len(lens), sum(lens)
    dim = 2 * kd + vd
    qsl = torch.tensor([0] + lens, dtype=torch.int32, device=DEV).cumsum(0).to(torch.int32)
    # A strided view, as the KDA mixer passes a slice of its fused projection.
    x = torch.randn(T, dim + 512, device=DEV, dtype=torch.bfloat16)[:, :dim].T
    w = torch.randn(dim, width, device=DEV, dtype=torch.bfloat16)
    states = torch.randn(B + 3, dim, width - 1, device=DEV, dtype=torch.bfloat16)
    idx = torch.arange(B, dtype=torch.int32, device=DEV) + 2
    has_init = torch.arange(B, device=DEV) % 2 == 0
    q, k, v = causal_conv1d_fn(
        x, w, None, activation="silu", conv_states=states, has_initial_state=has_init,
        cache_indices=idx, query_start_loc=qsl, k_dim_size=kd, v_dim_size=vd, metadata=metadata,
    )
    return q, k, v, states


@pytest.mark.parametrize("tile", ["16x512", "32x512", "64x256", "8x1024", "32x128"])
def test_tile_matches_default(tile, monkeypatch):
    kd = vd = 1024
    monkeypatch.delenv("ATOM_CAUSAL_CONV1D_TILE", raising=False)
    ref = _run(LENS, kd, vd)
    monkeypatch.setenv("ATOM_CAUSAL_CONV1D_TILE", tile)
    assert prefill_tile() == tuple(int(t) for t in tile.split("x"))
    got = _run(LENS, kd, vd)
    for name, a, b in zip(("q", "k", "v", "states"), ref, got):
        assert torch.equal(a, b), f"{tile}: {name} differs"


def test_tile_metadata_from_the_same_tile(monkeypatch):
    # A program map built for another BLOCK_M is rebuilt, not reused.
    lens = [300, 1025]
    qsl = torch.tensor([0] + lens, dtype=torch.int32, device=DEV).cumsum(0).to(torch.int32)
    monkeypatch.delenv("ATOM_CAUSAL_CONV1D_TILE", raising=False)
    nums, bp, op = compute_causal_conv1d_metadata(qsl, sum(lens))

    class Meta:
        nums_dict, batch_ptr, token_chunk_offset_ptr = nums, bp, op

    ref = _run(lens, 512, 512)
    monkeypatch.setenv("ATOM_CAUSAL_CONV1D_TILE", "32x512")
    got = _run(lens, 512, 512, metadata=Meta)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)


@pytest.mark.parametrize("spec", ["32", "7x512", "32x300", "axb"])
def test_bad_tile_rejected(spec, monkeypatch):
    monkeypatch.setenv("ATOM_CAUSAL_CONV1D_TILE", spec)
    with pytest.raises(ValueError):
        prefill_tile()

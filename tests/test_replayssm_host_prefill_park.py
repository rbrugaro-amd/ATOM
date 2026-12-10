# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_REPLAYSSM_HOST_PREFILL_PARK: a prefill parks the same ReplaySSM cursors
from the host copy of its slots as from the device mask, PAD rows and a stale
tail past the step's requests included."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    # gdn_attn's import probes the GPU arch (aiter Triton), as the other GDN tests.
    pytest.skip("gdn_attn needs a GPU to import", allow_module_level=True)

from atom.model_ops.attentions.gdn_attn import GDNStateMixin  # noqa: E402
from atom.utils import envs  # noqa: E402


def _builder(slots, num_slots=8):
    np_slots = np.array(slots, dtype=np.int32)
    buf = SimpleNamespace(np=np_slots, gpu=torch.from_numpy(np_slots.copy()))
    write_pos = torch.arange(num_slots, dtype=torch.int32) + 3
    b = object.__new__(GDNStateMixin)
    b.model_runner = SimpleNamespace(
        forward_vars={"non_spec_state_indices": buf}, replayssm_write_pos=write_pos
    )
    b.replayssm_cache_len = 16
    b.replayssm_route = None
    b.replayssm_max_query_len = 1
    b._fork_slots = []
    return b, write_pos


@pytest.mark.parametrize(
    "slots, num_reqs",
    [
        ([3, 0, 5, 2], 4),
        ([6, -1, 1, -1], 4),  # PAD rows (filtered `per_req_cache_groups`)
        ([4, 7, -1, 2, 5], 3),  # a stale tail past the step's requests
        ([-1, -1], 2),  # nothing to park
    ],
)
def test_host_park_matches_the_device_mask(monkeypatch, slots, num_reqs):
    results = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("ATOM_REPLAYSSM_HOST_PREFILL_PARK", flag)
        assert envs.ATOM_REPLAYSSM_HOST_PREFILL_PARK is (flag == "1")
        b, write_pos = _builder(slots)
        md = SimpleNamespace()
        b._attach_replayssm(md, num_reqs, is_prefill=True)
        assert md.replayssm and md.write_pos is write_pos
        results[flag] = write_pos.clone()
    assert torch.equal(results["0"], results["1"])
    live = {s for s in slots[:num_reqs] if s >= 0}
    for slot, pos in enumerate(results["1"].tolist()):
        assert pos == (-1 if slot in live else slot + 3)


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("ATOM_REPLAYSSM_HOST_PREFILL_PARK", raising=False)
    assert envs.ATOM_REPLAYSSM_HOST_PREFILL_PARK is False

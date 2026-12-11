# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Distinct routed experts a Kimi-K3 mono step touches (diagnostic, off by
default: ``ATOM_K3_MONO_ROUTE_STATS``).

K2 streams the weights of every expert some row of the step picked (the
union ``moe.load_route`` builds), so the size of that union, not the row
count, sets how many bytes a layer reads. A bench whose prompts route to
fewer experts than real traffic understates K2. This records the union per
layer and step width from K2's own route table (the ``route`` region of the
step scratch, left by the layer's K2 launch: (expert, tag) pairs, token t's
top-k at pairs t 2 TOPK + k) with a few graph-capturable tensor ops after
each K2 launch, summed on the device.

Nothing is read back on the step's stream. A host thread writes the sums to
``<path>`` (JSON) every ``PERIOD_S`` seconds, once ``<path>.go`` exists: the
caller creates it after the CUDA graphs are captured, so the thread's copies
never overlap a capture. One rank records (every rank holds the same routes).
"""

import json
import os
import threading
import time

import torch

from atom.models.kimi_k3.mono.kernels.stages import moe as k2b

PERIOD_S = 10.0


class RouteStats:
    """The per-(width, layer) sum of the step's distinct experts, and the
    steps of each width, on ``device``."""

    def __init__(self, path: str, k2_layers, max_rows: int, device) -> None:
        """``k2_layers``: the layer ids K2 runs on (a mono step runs all)."""
        self.path = path
        layers = 1 + max(k2_layers)
        # on the device before any capture: a step copies nothing from the host
        self.idx = torch.tensor(list(k2_layers), dtype=torch.long, device=device)
        self.layers = frozenset(k2_layers)
        self.mask = torch.zeros(layers, k2b.E, dtype=torch.int32, device=device)
        self.sums = torch.zeros(max_rows + 1, layers, dtype=torch.int64, device=device)
        self.steps = torch.zeros(max_rows + 1, dtype=torch.int64, device=device)
        self._thread = None

    def samples(self, layer: int) -> bool:
        """Whether layer ``layer`` is one this records."""
        return layer in self.layers

    def record(self, layer: int, rows: int, scratch: torch.Tensor, offset: int) -> None:
        """After layer ``layer``'s K2 launch (stream order): its routes, at
        byte ``offset`` of ``scratch`` (``k2.scratch_layout(key)["route"]``),
        into the layer's expert mask."""
        pairs = scratch[offset : offset + rows * 2 * k2b.TOPK * 8]
        ids = pairs.view(torch.int32).view(rows, 2 * k2b.TOPK, 2)[:, : k2b.TOPK, 0]
        # clamped as K2's ``pick_expert`` reads them
        ids = ids.reshape(-1).clamp(0, k2b.E - 1).long()
        m = self.mask[layer]
        m.zero_()
        m.scatter_(0, ids, 1)

    def end_step(self, rows: int) -> None:
        """The step's masks into width ``rows``' sums."""
        got = self.mask.index_select(0, self.idx).sum(1)
        self.sums[rows].index_add_(0, self.idx, got.long())
        self.steps[rows] += 1

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while not os.path.exists(self.path + ".go"):
            time.sleep(PERIOD_S)
        stream = torch.cuda.Stream(device=self.sums.device)
        while True:
            with torch.cuda.stream(stream):
                sums = self.sums.to("cpu")
                steps = self.steps.to("cpu")
            write_summary(self.path, sums, steps)
            time.sleep(PERIOD_S)


def summarize(sums: torch.Tensor, steps: torch.Tensor) -> dict:
    """Width -> its steps, the mean distinct experts a layer (over the
    layers that ran K2), and that mean per layer."""
    out = {}
    for rows in range(steps.numel()):
        n = int(steps[rows])
        if n == 0:
            continue
        per_layer = sums[rows].double() / n
        ran = per_layer[sums[rows] > 0]
        out[str(rows)] = {
            "steps": n,
            "mean_distinct": round(float(ran.mean()), 1) if ran.numel() else 0.0,
            "per_layer": [round(float(v), 1) for v in per_layer.tolist()],
        }
    return out


def write_summary(path: str, sums: torch.Tensor, steps: torch.Tensor) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"time": time.time(), "widths": summarize(sums, steps)}, f)
    os.replace(tmp, path)

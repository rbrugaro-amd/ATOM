# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A host-memory tier under the paged KV pool of one engine.

`pool.HostTierBlockPool` is the scheduler's half: ATOM's own `BlockPool` plus
an index of blocks whose bytes also sit in host memory. `worker.HostTierWorker`
is each rank's half: the host arena and the copies. A connector that already
talks to its rank workers every step (the Mooncake P/D consumer) carries the
operations between the two.
"""

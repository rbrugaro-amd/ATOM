# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A rank's half of the host-memory tier: bytes out and back, per PAGE region.

Run over a pool in host memory, so no device is needed; the device path differs
only in going through the pinned staging buffer.
"""

import time

import torch

from atom.kv_transfer.pool.host_tier.pool import HostTierOps
from atom.kv_transfer.pool.host_tier.worker import HostTierWorker


def pool_views(num_blocks=6, units=(8, 3)):
    """PAGE views as `page_region` publishes them: uint8 [blocks, 1, unit]."""
    gen = torch.Generator().manual_seed(0)
    return [
        torch.randint(0, 256, (num_blocks, 1, unit), dtype=torch.uint8, generator=gen)
        for unit in units
    ]


def run(worker: HostTierWorker, *batches: HostTierOps) -> dict[str, bool]:
    worker.submit(batches)
    done: dict[str, bool] = {}
    deadline = time.monotonic() + 10
    while len(done) < len(batches) and time.monotonic() < deadline:
        done.update(worker.take_completions())
        time.sleep(0.005)
    return done


def test_a_block_saved_and_loaded_is_byte_identical_in_every_region():
    views = pool_views()
    before = [v.clone() for v in views]
    worker = HostTierWorker(views, host_blocks=4, staging_blocks=2)
    assert worker.block_bytes == 11

    # Blocks 1, 4, 5 out to slots 3, 0, 2 (more than one staging chunk).
    assert run(worker, HostTierOps("s", saves=((1, 3), (4, 0), (5, 2)))) == {"s": True}
    for v in views:
        v.zero_()  # the pool handed the blocks out and they were overwritten
    # Back into other block ids, as a fetch takes whichever blocks are free.
    assert run(worker, HostTierOps("l", loads=((0, 3), (2, 0), (3, 2)))) == {"l": True}
    for v, b in zip(views, before):
        assert torch.equal(v[0], b[1])
        assert torch.equal(v[2], b[4])
        assert torch.equal(v[3], b[5])
        assert not v[1].any() and not v[4].any() and not v[5].any()
    worker.close()


def test_one_thread_runs_batches_in_the_order_they_were_submitted():
    views = pool_views(num_blocks=2, units=(4,))
    first = views[0][0].clone()
    worker = HostTierWorker(views, host_blocks=1, workers=1)
    # Save block 0, overwrite the slot with block 1, load it into block 0.
    done = run(
        worker,
        HostTierOps("a", saves=((0, 0),)),
        HostTierOps("b", saves=((1, 0),)),
        HostTierOps("c", loads=((0, 0),)),
    )
    assert done == {"a": True, "b": True, "c": True}
    assert torch.equal(views[0][0], views[0][1]) and not torch.equal(views[0][0], first)
    worker.close()


def test_batches_on_several_threads_each_move_their_own_blocks():
    views = pool_views(num_blocks=64, units=(16, 5))
    before = [v.clone() for v in views]
    worker = HostTierWorker(views, host_blocks=32, staging_blocks=3, workers=4)
    saves = [
        HostTierOps(f"s{i}", saves=tuple((b, b) for b in range(i * 4, i * 4 + 4)))
        for i in range(8)
    ]
    assert all(run(worker, *saves).values())
    for v in views:
        v.zero_()
    # Slot s back into block 63 - s, eight batches at once.
    loads = [
        HostTierOps(f"l{i}", loads=tuple((63 - s, s) for s in range(i * 4, i * 4 + 4)))
        for i in range(8)
    ]
    assert all(run(worker, *loads).values())
    for v, b in zip(views, before):
        assert torch.equal(v[32:], b[:32].flip(0))
    worker.close()


def test_a_slot_outside_the_arena_fails_the_batch_and_nothing_else():
    views = pool_views(num_blocks=2, units=(4,))
    worker = HostTierWorker(views, host_blocks=1)
    done = run(
        worker,
        HostTierOps("bad", saves=((0, 5),)),
        HostTierOps("good", saves=((0, 0),)),
    )
    assert done == {"bad": False, "good": True}
    worker.close()


def test_a_closed_worker_reports_what_it_is_handed_as_failed():
    worker = HostTierWorker(pool_views(num_blocks=2, units=(4,)), host_blocks=1)
    worker.close()
    worker.submit([HostTierOps("late", saves=((0, 0),))])
    assert worker.take_completions() == [("late", False)]


def test_verify_fails_a_load_whose_bytes_changed_in_host_memory():
    views = pool_views(num_blocks=2, units=(4,))
    worker = HostTierWorker(views, host_blocks=2, verify=True)
    assert run(worker, HostTierOps("s", saves=((0, 0), (1, 1)))) == {"s": True}
    assert run(worker, HostTierOps("ok", loads=((1, 0),))) == {"ok": True}
    worker._arenas[0][1] ^= 0xFF  # the arena row of slot 1 is damaged
    assert run(worker, HostTierOps("bad", loads=((0, 1),))) == {"bad": False}
    worker.close()

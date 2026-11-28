# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Opt-in amdgpu GEM backing for GPU buffers an RDMA NIC will pin.

On amdgpu drivers whose KFD allocation limit does not credit a dma-buf pin
back (kernels without torvalds/linux 9131cc85d0de), a ``hipMalloc`` buffer
that Mooncake registers with a NIC is charged to free VRAM twice: once as a
KFD allocation, once as pinned. Registering the KV cache then takes its size
again out of what ``hipMemGetInfo`` reports and new allocations draw from, so
a pool sized for ``--gpu-memory-utilization 0.90`` leaves nothing for the
first allocation after registration.

``mooncake.allocator.HipGemAllocator`` (kvcache-ai/Mooncake#5584) allocates
each buffer as an amdgpu GEM BO imported into HIP, which is charged once.
``ATOM_KV_HIP_GEM_POOL=1`` routes the allocations made inside
``nic_pinned_pool`` to a ``torch.cuda.MemPool`` over that allocator. It needs
a Mooncake build that ships ``hip_gem_allocator.so`` and a transfer engine
that knows these buffers (the same PR): an older engine would hand them to
``ibv_reg_mr``, which the amdgpu peer-memory client cannot take.

The allocator pins every buffer once, through the first RDMA device that
takes a dma-buf MR, unless ``MC_HIP_GEM_PIN_NIC`` names one. amdgpu pins a BO
into VRAM only while every attached device can reach the GPU peer to peer, so
``ATOM_KV_HIP_GEM_PIN_NIC_FMT`` (e.g. ``ionic_{gpu}``) lets each rank pin
through the NIC it registers on; ``{gpu}`` is the rank's visible device index.

Scope: ``torch.cuda.use_mem_pool`` routes the calling thread's allocations on
one device, so only what is allocated inside the ``with`` goes to the pool;
weights, activations and CUDA graph pools stay with torch's default pool.
HIP has no IPC handle for imported memory, so a pool allocated here cannot be
shared with ``export_kv_cache_ipc_handle``.
"""

import contextlib
import ctypes
import logging
import os
import threading

import torch

logger = logging.getLogger("atom")

_lock = threading.Lock()
# Held for the life of the process: a MemPool that is collected takes its
# segments with it.
_pools: dict[int, "torch.cuda.MemPool"] = {}
_lookup = None


def enabled() -> bool:
    return os.getenv("ATOM_KV_HIP_GEM_POOL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _physical_index(visible_idx: int) -> int:
    """Same visible->physical mapping as mooncake_connector (ROCR first)."""
    visible_env = (
        os.environ.get("ROCR_VISIBLE_DEVICES")
        or os.environ.get("HIP_VISIBLE_DEVICES")
        or os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    if visible_env:
        visible_list = [d for d in visible_env.split(",") if d != ""]
        return int(visible_list[visible_idx])
    return visible_idx


def _auto_pin_nic(phys_idx: int) -> str:
    """rdma{N} if present, else ionic_{N}; '' if neither exists."""
    for name in (f"rdma{phys_idx}", f"ionic_{phys_idx}"):
        if os.path.exists(f"/sys/class/infiniband/{name}"):
            return name
    return ""


_charge_log: list = []
_pool_seen: dict = {}


def _pool_bytes_delta(pool) -> int:
    """Bytes newly reserved in `pool` since the previous call (0 on first)."""
    try:
        used = pool.snapshot()  # list of segments of this pool
        now = sum(seg.get("total_size", 0) for seg in used)
    except Exception:  # noqa: BLE001 - stats are best effort
        return 0
    prev = _pool_seen.get(id(pool), 0)
    _pool_seen[id(pool)] = now
    return now - prev


def _pool_for(index: int) -> "torch.cuda.MemPool":
    global _lookup
    with _lock:
        pool = _pools.get(index)
        if pool is not None:
            return pool
        try:
            from mooncake.allocator import HipGemAllocator
        except ImportError as exc:
            raise RuntimeError(
                "ATOM_KV_HIP_GEM_POOL=1 needs a Mooncake build with "
                "mooncake.allocator.HipGemAllocator (kvcache-ai/Mooncake#5584)"
            ) from exc
        if not os.getenv("MC_HIP_GEM_PIN_NIC"):
            # Read by hip_gem_allocator.so at each allocation; a rank is one
            # process on one device. The pin NIC must reach this GPU peer to
            # peer: a NIC under another PCI root "accepts" the one-page MR but
            # amdgpu then pins the BO in system memory (GTT), charged to VRAM
            # not at all (seen on Spur: GPU 4 pinned via ionic_0). Default to
            # the GPU-local HCA the way mooncake_connector picks its rail.
            phys = _physical_index(index)
            pin_fmt = os.getenv("ATOM_KV_HIP_GEM_PIN_NIC_FMT", "")
            nic = pin_fmt.format(gpu=phys) if pin_fmt else _auto_pin_nic(phys)
            if not nic:
                raise RuntimeError(
                    f"ATOM_KV_HIP_GEM_POOL=1: no RDMA device found for GPU "
                    f"{phys} (rdma{phys}/ionic_{phys}); set "
                    "ATOM_KV_HIP_GEM_PIN_NIC_FMT or MC_HIP_GEM_PIN_NIC"
                )
            os.environ["MC_HIP_GEM_PIN_NIC"] = nic
        allocator = HipGemAllocator.get_allocator(torch.device("cuda", index))
        # get_allocator loaded the library RTLD_GLOBAL; the transfer engine
        # finds mc_hip_gem_lookup the same way.
        lookup = HipGemAllocator._library.mc_hip_gem_lookup
        lookup.restype = ctypes.c_int
        lookup.argtypes = [ctypes.c_void_p] * 5
        _lookup = lookup
        # c10::cuda::MemPool registers the pool with the CURRENT device's
        # caching allocator; created under another device, `index` would keep
        # allocating from its default pool with no error (seen in the GPU test).
        with torch.cuda.device(index):
            pool = torch.cuda.MemPool(allocator.allocator())
        _pools[index] = pool
        logger.info(
            "ATOM_KV_HIP_GEM_POOL: NIC-pinned buffers of cuda:%d come from "
            "amdgpu GEM BOs (MC_HIP_GEM_PIN_NIC=%s)",
            index,
            os.getenv("MC_HIP_GEM_PIN_NIC", "<first NIC that takes a dma-buf MR>"),
        )
        return pool


@contextlib.contextmanager
def nic_pinned_pool(device=None):
    """Route this thread's allocations on `device` to the GEM pool, if enabled.

    Keep the body to the allocations Mooncake will register: anything else
    allocated inside becomes a GEM BO (2 MiB granularity, one extra one-page
    MR each) for no benefit.
    """
    if not enabled():
        yield
        return
    index = None if device is None else torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    pool = _pool_for(index)
    free_before = torch.cuda.mem_get_info(index)[0]
    with torch.cuda.use_mem_pool(pool, index):
        yield
    # A GEM BO is charged to KFD free VRAM once, when the allocator pins it. If
    # free VRAM did not drop, the pin NIC could not reach this GPU peer to peer
    # and the BO was pinned in system memory: the server would start, register
    # and serve KV from host RAM. Fail here instead.
    dropped = free_before - torch.cuda.mem_get_info(index)[0]
    allocated = _pool_bytes_delta(pool)
    _charge_log.append((dropped, allocated))
    if allocated > (64 << 20) and dropped < 0.9 * allocated:
        raise RuntimeError(
            f"ATOM_KV_HIP_GEM_POOL=1: {allocated / 2**30:.2f} GiB allocated in "
            f"the GEM pool of cuda:{index} but free VRAM dropped by only "
            f"{dropped / 2**30:.2f} GiB: pinned outside VRAM (GTT)? Check "
            f"MC_HIP_GEM_PIN_NIC={os.getenv('MC_HIP_GEM_PIN_NIC')} is the "
            "GPU-local HCA."
        )
    logger.info(
        "ATOM_KV_HIP_GEM_POOL: cuda:%d GEM pool +%.2f GiB, free VRAM -%.2f GiB",
        index, allocated / 2**30, dropped / 2**30,
    )


def check_nic_pinned(tensors, what: str) -> None:
    """Fail at startup if a tensor meant for the GEM pool did not land in it.

    A buffer that fell through to torch's default pool is registered the old
    way and charged twice, which shows up only later, as an OOM or a failed
    stream after registration.
    """
    if not enabled():
        return
    total = 0
    for name, tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
            continue
        if not tensor.numel():
            continue
        if _lookup is None or _lookup(tensor.data_ptr(), None, None, None, None) != 0:
            raise RuntimeError(
                f"ATOM_KV_HIP_GEM_POOL=1 but {what} tensor {name!r} "
                f"({tensor.numel() * tensor.element_size()} B at "
                f"{tensor.data_ptr():#x}) is not in a hip_gem_allocator buffer"
            )
        total += tensor.numel() * tensor.element_size()
    logger.info(
        "ATOM_KV_HIP_GEM_POOL: %s is GEM-backed (%.2f GiB)", what, total / (1 << 30)
    )

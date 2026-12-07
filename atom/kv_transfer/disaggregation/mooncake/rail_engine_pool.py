# SPDX-License-Identifier: MIT
"""Bounded, single-HCA Mooncake engines for a physically separated RDMA fabric."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

logger = logging.getLogger("atom")


class RailEnginePool:
    """Keep each engine on one rail; never mutate a shared engine per request.

    Memory belongs to the connector and must outlive this pool. All engines
    register exactly the same MR ranges, but own separate lkeys and metadata.
    Additional engines are created once, under a lock, on the first request,
    using the RPC address supplied by local_ip_for_device. Multiple rails can
    share a reachable host address while retaining separate HCA filters.
    A failed rail stays failed until restart rather than retrying registration
    on every request or silently falling back to an unreachable rail.
    """

    def __init__(
        self,
        factory,
        primary,
        primary_device,
        devices,
        local_ip_for_device: Callable[[str], str],
    ):
        self._factory = factory
        self._primary_device = primary_device
        self._devices = frozenset(devices)
        if not primary_device or primary_device not in self._devices:
            raise ValueError("The primary HCA must be one of the configured rails")
        self._engines = {primary_device: primary}
        self._errors = {}
        self._local_ip_for_device = local_ip_for_device
        self._regions = None
        self._lock = threading.Lock()

    def set_regions(self, ptrs, sizes):
        if len(ptrs) != len(sizes) or not ptrs:
            raise ValueError("Nonempty, aligned registration lists are required")
        with self._lock:
            if self._regions is not None:
                raise RuntimeError(
                    "Replacing live rail memory registrations is unsupported"
                )
            self._regions = tuple(zip(ptrs, sizes))

    def get(self, device):
        if not isinstance(device, str) or not device or device not in self._devices:
            raise ValueError(
                f"Consumer HCA {device!r} is not a configured matching rail"
            )
        with self._lock:
            if self._regions is None:
                raise RuntimeError("Rail memory regions are not ready")
            if device in self._errors:
                raise RuntimeError(
                    f"Rail {device} initialization previously failed: {self._errors[device]}"
                )
            if device in self._engines:
                return self._engines[device]
            return self._build_engine(device)

    def prebuild(self, parallel: bool = False) -> int:
        """Build every configured rail now instead of on its first write.

        Without this, each rail's engine (``initialize`` plus one
        ``register_memory`` per KV chunk, 20-70 s on an MI355X node) is built
        inside the first write request that targets it, under the producer's
        ``PD_TRANSFER_DEADLINE_S``: the first request after start-up spends
        the rail bring-up of up to 7 rails inside its deadline and fails.
        Called from ``register_kv_caches`` after ``set_regions`` so the cost
        lands before ``ready to accept``. Holds the pool lock throughout: no
        write request can observe a half-built pool. ``parallel`` builds the
        missing rails on one thread each (engines are independent objects);
        the default is serial, the order the lazy path would have used.
        Returns the number of rails built; a rail that fails is recorded in
        ``_errors`` exactly as a lazy failure would be, and the rest proceed.
        """
        started = time.monotonic()
        with self._lock:
            if self._regions is None:
                raise RuntimeError("Rail memory regions are not ready")
            todo = sorted(
                d for d in self._devices if d not in self._engines and d not in self._errors
            )
            built = 0

            def one(device):
                try:
                    self._build_engine(device)
                    return True
                except Exception:
                    logger.exception("PD_RAIL_PREBUILD failed for %s", device)
                    return False

            if parallel and len(todo) > 1:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=len(todo)) as pool:
                    built = sum(1 for ok in pool.map(one, todo) if ok)
            else:
                built = sum(1 for d in todo if one(d))
        logger.info(
            "PD_RAILS_PREBUILT built=%d of %d (parallel=%s, failed=%d) in %.1f s; "
            "the first write on every rail starts without a bring-up inside "
            "its deadline",
            built,
            len(todo),
            parallel,
            len(self._errors),
            time.monotonic() - started,
        )
        return built

    def _build_engine(self, device):
        """Build and register one rail's engine; caller holds ``_lock``."""
        if True:
            engine = None
            registered = []
            started = time.monotonic()
            try:
                # Resolve the control-plane RPC address independently of the
                # HCA filter used for RDMA transfers.
                local_ip = self._local_ip_for_device(device)
                if not isinstance(local_ip, str) or not local_ip:
                    raise ValueError(f"No local address resolved for rail {device}")
                engine = self._factory()
                ret = engine.initialize(local_ip, "P2PHANDSHAKE", "rdma", device)
                if ret != 0:
                    raise RuntimeError(
                        f"initialize({device}, {local_ip}) returned {ret}"
                    )
                # Individual registration makes rollback exact on partial failure.
                for ptr, size in self._regions:
                    ret = engine.register_memory(ptr, size)
                    if ret != 0:
                        raise RuntimeError(
                            f"register_memory({device}, {ptr:#x}, {size}) returned {ret}"
                        )
                    registered.append(ptr)
                logger.info(
                    "PD_RAIL_READY device=%s local_ip=%s rpc_port=%d "
                    "chunks=%d elapsed_ms=%.3f",
                    device,
                    local_ip,
                    engine.get_rpc_port(),
                    len(registered),
                    (time.monotonic() - started) * 1000,
                )
                self._engines[device] = engine
                return engine
            except Exception as exc:
                self._errors[device] = str(exc)
                if engine is not None:
                    for ptr in reversed(registered):
                        try:
                            ret = engine.unregister_memory(ptr)
                            if ret != 0:
                                logger.error(
                                    "Rail rollback failed: device=%s ptr=%#x ret=%s",
                                    device,
                                    ptr,
                                    ret,
                                )
                        except Exception:
                            logger.exception(
                                "Rail rollback failed: device=%s ptr=%#x", device, ptr
                            )
                raise

"""Fixed R2 placement with dynamic, current-work dispatch; default disabled.

No per-forward collective or host load observation. IPC exchange happens once
at startup. Layer counters live until every service pool and native reader has
drained; they never reset or change ownership while any peer can access them.
"""

import logging
import re

import torch
import torch.distributed as dist
from cuda.bindings import runtime as cuda_runtime
from .v2_replica_layout import MODE, validate_layout, verify_loaded
from sglang.srt.runtime_context import get_resources
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor


class LayerRouter:
    def __init__(self, owner, layer):
        self.owner, self.layer = owner, layer
        kw = {"device": owner.device, "dtype": torch.int64}
        self.logical = torch.empty((4096, 6), **kw)
        self.generation = torch.tensor([1], **kw)
        self.control = torch.empty(1, **kw)
        self.error = torch.zeros(1, device=owner.device, dtype=torch.int32)
        self.moves = torch.empty(256, **kw)
        self.receipts = torch.empty(owner.world, **kw)


def allocate_ipc_counters(device):
    # A private legacy cudaMalloc segment can be imported by sibling Slurm
    # workers without pidfd_getfd privileges. Other model allocations retain
    # the configured expandable allocator. All checkpoint loaders have joined.
    saved = torch._C._accelerator_getAllocatorSettings()
    settings = re.sub(r"(?i)(expandable_segments\s*:\s*)(true|false)", r"\g<1>False", saved)
    if "expandable_segments" not in saved.lower():
        settings = ",".join(filter(None, (saved, "expandable_segments:False")))
    pool = torch.cuda.MemPool()
    try:
        torch._C._accelerator_setAllocatorSettings(settings)
        with torch.cuda.use_mem_pool(pool, device):
            counters = torch.full((43, 2), (1 << 33) | (1 << 32), dtype=torch.int64, device=device)
    finally:
        torch._C._accelerator_setAllocatorSettings(saved)
    return pool, counters


class AsyncWorkLedger:
    def __init__(self, *, metadata, rank, group, mode):
        self.mode, self.rank = mode, rank
        self.world = dist.get_world_size(group.cpu_group)
        self.primary = 256 // self.world
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.quant_stream = torch.cuda.Stream(device=self.device)
        if self.world != 8 or self.device.index != rank:
            raise ValueError("Single-node EP8 rank/device identity required")
        layout = metadata.physical_to_logical_map_cpu.cpu().tolist()
        self.mapping_cpu = validate_layout(layout, self.world)
        self.inverse = torch.tensor(layout, dtype=torch.int64, device=self.device)
        self.ipc_pool, self.counters = allocate_ipc_counters(self.device)
        self.peers = {rank: self.counters}
        torch.cuda.synchronize(self.device)
        exports = {
            d: reduce_tensor(self.counters)[1]
            for d in range(self.world)
            if d != rank
        }
        gathered = [None] * self.world
        dist.all_gather_object(gathered, exports, group=group.cpu_group)
        for peer in range(self.world):
            if peer == rank:
                continue
            if not torch.cuda.can_device_access_peer(rank, peer):
                raise ValueError("Native peer access required")
            error, native_atomic = cuda_runtime.cudaDeviceGetP2PAttribute(
                cuda_runtime.cudaDeviceP2PAttr.cudaDevP2PAttrNativeAtomicSupported,
                rank,
                peer,
            )
            if int(error) or not native_atomic:
                raise ValueError("Native peer atomics required")
            # Import via PyTorch IPC to enable access lazily in this rank.
            descriptor = list(gathered[peer][rank])
            descriptor[6] = rank
            self.peers[peer] = rebuild_cuda_tensor(*descriptor)
        torch.cuda.set_device(rank)
        self.work_ptrs = torch.tensor(
            [
                [self.peers[d].data_ptr() + l * 16 for d in range(self.world)]
                for l in range(43)
            ],
            dtype=torch.int64,
            device=self.device,
        )
        self.lease_ptrs = self.work_ptrs + 8
        torch.cuda.synchronize(self.device)
        dist.barrier(group=group.cpu_group)
        self.stats = torch.zeros((43, 3), dtype=torch.int64, device=self.device)
        from .async_raw_planner import RawOptLayerRouter
        self.layers = [RawOptLayerRouter(self, l) for l in range(43)]
        logging.getLogger(__name__).info(
            "Async current-work ledger ready: mode=%s EP=%d physical=%d lifetime_epoch=1",
            mode,
            self.world,
            self.primary + 2,
        )

    def diagnostic_snapshot(self):
        # Explicit control-plane query after replay, excluded from timing.
        torch.cuda.synchronize(self.device)
        words = self.counters.cpu().tolist()
        return {
            "mode": self.mode,
            "rank": self.rank,
            "admitted_moved_calls": self.stats.cpu().tolist(),
            "work": [r[0] & 0xFFFFFFFF for r in words],
            "outstanding_rows": [r[1] & 0xFFFFFFFF for r in words],
            "lifetime_epoch_ok": all((v >> 33) == 1 for r in words for v in r),
        }

    def route(self, ids, layer):
        if not 0 <= layer < 43:
            raise ValueError("Layer identity required")
        return self.layers[layer].route(ids)


def initialize(*, model, metadata, rank, group):
    mode = MODE
    if mode == "off":
        return None
    if mode not in ("static", "rawopt"):
        raise ValueError("Unknown current-work ledger mode")
    try:
        verify_loaded(model, metadata, rank)
        error = None
    except (ValueError, AttributeError, IndexError, TypeError) as exc:
        error = f"rank {rank}: {exc}"
    errors = [None] * dist.get_world_size(group.cpu_group)
    dist.all_gather_object(errors, error, group=group.cpu_group)
    if any(errors):
        raise RuntimeError("Replica checkpoint validation failed: " + ", ".join(e for e in errors if e))
    if mode == "static":
        return None
    resources = get_resources()
    if "async_work_ledger" in resources.buffers:
        raise RuntimeError("One model owner per ledger lifetime")
    controller = AsyncWorkLedger(metadata=metadata, rank=rank, group=group, mode=mode)
    resources.buffers["async_work_ledger"] = controller
    return controller

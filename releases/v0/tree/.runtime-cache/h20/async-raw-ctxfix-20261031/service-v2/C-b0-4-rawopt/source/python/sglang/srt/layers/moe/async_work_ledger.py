"""Fixed R2 placement with dynamic, current-work dispatch; default disabled.

No per-forward collective or host load observation. IPC exchange happens once
at startup. Layer counters live until every service pool and native reader has
drained; they never reset or change ownership while any peer can access them.
"""

import logging

import torch
import torch.distributed as dist
import triton
from cuda.bindings import runtime as cuda_runtime
from sglang.kernels.ops.communication.async_work_ledger import (
    _emit,
    _histogram,
    _plan,
    bind_slot,
    publish_slot,
    recover_primary,
    reset_router,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_resources
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor


class LayerRouter:
    def __init__(self, owner, layer):
        self.owner, self.layer = owner, layer
        kw = {"device": owner.device, "dtype": torch.int64}
        self.logical = torch.empty((4096, 6), **kw)
        self.output = torch.empty_like(self.logical)
        self.generation = torch.tensor([1], **kw)
        self.control = torch.empty(1, **kw)
        self.error = torch.zeros(1, device=owner.device, dtype=torch.int32)
        self.invalid = torch.zeros_like(self.error)
        self.counts = torch.zeros(256, device=owner.device, dtype=torch.int32)
        self.moves = torch.empty(256, **kw)
        self.receipts = torch.empty(owner.world, **kw)
        self.meta = torch.empty(6 * owner.world, **kw)
        self.block_counts = torch.empty(
            (48, 256), device=owner.device, dtype=torch.int32
        )

    def route(self, ids):
        n = ids.numel()
        if (
            ids.ndim != 2
            or ids.shape[1] != 6
            or ids.shape[0] > 4096
            or not ids.is_contiguous()
        ):
            raise ValueError("Current-work dispatch requires at most 4096 tokens, top6")
        owner = self.owner
        blocks = max(1, triton.cdiv(n, 512))
        logical, output = self.logical[: ids.shape[0]], self.output[: ids.shape[0]]
        recover_primary[(blocks,)](
            ids,
            owner.inverse[self.layer],
            logical,
            output,
            n,
            owner.world * (owner.primary + 2),
            owner.primary,
            owner.mode == "static",
        )
        if owner.mode == "static":
            return output.clone()
        reset_router[(1,)](self.counts, self.control, self.invalid, self.error, 256)
        _histogram[(blocks,)](
            logical, self.counts, self.block_counts, self.invalid, n, 256, 512
        )
        _plan[(1,)](
            self.counts,
            owner.mapping[self.layer],
            owner.work_ptrs[self.layer],
            owner.lease_ptrs[self.layer],
            self.generation,
            self.control,
            self.invalid,
            self.error,
            self.moves,
            self.receipts,
            self.meta,
            owner.world,
            256,
            3 if owner.mode == "stage" else 1,
            owner.primary,
            owner.stats[self.layer],
        )
        _emit[(blocks,)](
            logical,
            self.block_counts,
            self.meta,
            output,
            self.error,
            n,
            256,
            owner.world,
            48,
            64,
            512,
            owner.primary,
        )
        # Native dispatch/reduce retain IDs across asynchronous readers.
        # Give the dispatch its own storage, independent of planner reuse.
        return output.clone()


class AsyncWorkLedger:
    def __init__(self, *, metadata, rank, group, mode):
        self.mode, self.rank = mode, rank
        self.world = dist.get_world_size(group.cpu_group)
        self.primary = 256 // self.world
        self.device = torch.device("cuda", torch.cuda.current_device())
        if mode == "rawopt":
            from sglang.srt.runtime_context import get_stream

            self.quant_stream = get_stream("async_raw_planner_quant")
        if self.world not in (4, 8) or self.device.index != rank:
            raise ValueError("Single-node EP4/8 rank/device identity required")
        layout = metadata.physical_to_logical_map_cpu.cpu().tolist()
        if len(layout) != 43 or any(len(r) != 256 + 2 * self.world for r in layout):
            raise ValueError("Expected 43 full-model layers and exactly R2 per rank")
        maps = []
        for row in layout:
            mapping = [0] * 256
            for destination in range(self.world):
                start = destination * (self.primary + 2)
                if row[start : start + self.primary] != list(
                    range(destination * self.primary, (destination + 1) * self.primary)
                ):
                    raise ValueError("Primary placement must remain contiguous/default")
                for slot in range(2):
                    expert = row[start + self.primary + slot]
                    if (
                        not 0 <= expert < 256
                        or expert // self.primary == destination
                        or mapping[expert]
                    ):
                        raise ValueError("Require distinct foreign replica experts")
                    mapping[expert] = start + self.primary + slot + 1
            maps.append(mapping)
        self.inverse = torch.tensor(layout, dtype=torch.int64, device=self.device)
        self.mapping = torch.tensor(maps, dtype=torch.int64, device=self.device)
        if mode == "rawopt":
            self.mapping_cpu = maps
        self.counters = torch.full(
            (43, 2), (1 << 33) | (1 << 32), dtype=torch.int64, device=self.device
        )
        self.peers = {rank: self.counters}
        if mode != "static":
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
                # Keep the frozen stage arm unchanged. For raw/nomove/rawopt,
                # PyTorch's CUDA IPC import enables access lazily in this rank's
                # context. Explicit runtime enable creates a primary context on
                # every peer (~320 MiB per peer on the measured H20 runtime).
                if mode == "stage":
                    (error,) = cuda_runtime.cudaDeviceEnablePeerAccess(peer, 0)
                    if int(error) not in (0, 704):
                        raise RuntimeError(error)
                    if int(error) == 704:
                        cuda_runtime.cudaGetLastError()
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
        router_type = LayerRouter
        if mode in ("nomove", "rawopt"):
            from .async_raw_planner import NoMoveLayerRouter, RawOptLayerRouter

            router_type = NoMoveLayerRouter if mode == "nomove" else RawOptLayerRouter
        self.layers = [router_type(self, l) for l in range(43)]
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

    def bind(self, row, layer, slot):
        bind_slot[(1,)](
            row.counts,
            row.ledger_task,
            row.generation_value,
            row.error,
            slot,
            self.world,
            self.primary + 2,
            triton.next_power_of_2(self.primary + 2),
        )

    def publish(self, row, layer, slot, phase):
        if self.mode == "stage" or phase == 2:
            publish_slot[(1,)](
                row.ledger_task,
                self.counters[layer],
                row.generation_value,
                slot,
                phase,
                self.mode == "stage",
            )


def initialize(*, metadata, rank, group):
    mode = envs.SGLANG_USE_ASYNC_WORK_LEDGER.get()
    if mode == "off":
        return None
    if mode not in ("static", "raw", "stage", "nomove", "rawopt"):
        raise ValueError("Unknown current-work ledger mode")
    resources = get_resources()
    if "async_work_ledger" in resources.buffers:
        raise RuntimeError("One model owner per ledger lifetime")
    controller = AsyncWorkLedger(metadata=metadata, rank=rank, group=group, mode=mode)
    resources.buffers["async_work_ledger"] = controller
    return controller

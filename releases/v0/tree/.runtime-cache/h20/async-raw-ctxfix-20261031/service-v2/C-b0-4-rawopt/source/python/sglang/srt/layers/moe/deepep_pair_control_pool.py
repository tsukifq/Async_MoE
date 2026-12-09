"""Opt-in, buffer-owned EP8 control storage; payload slots are unaffected."""
import os
from types import MethodType

import torch


class PairControlPool:
    """Three control slots match the existing K3 submission-credit boundary.

    Native credit may precede our order snapshot. Reuse therefore also waits
    for a private retirement event after that snapshot, entirely on the GPU.
    Pool events are private; callers/collectors receive per-generation epochs.
    """

    def __init__(self, device, shape):
        self.device = device
        self.shape = shape
        self.init_stream = torch.cuda.Stream(device=device)
        self.slots = []
        self.last_generation = 0
        self.acquisitions = 0
        self.closed = False
        with torch.cuda.stream(self.init_stream):
            for _ in range(3):
                storage = torch.empty(25, dtype=torch.int64, device=device)
                self.slots.append(dict(storage=storage, counter=storage[:1], order=storage[1:9],
                    ready=storage[9:17], done=storage[17:25], initialized=torch.cuda.Event(),
                    retired=torch.cuda.Event(), has_retirement=False, leased_generation=None))

    def acquire(self, generation):
        if self.closed or not 0 < generation < (1 << 63) or generation <= self.last_generation:
            raise RuntimeError("control-pool generation must be live and strictly increasing")
        index = (generation - 1) % len(self.slots)
        slot = self.slots[index]
        if slot["leased_generation"] is not None:
            raise RuntimeError("control slot reused before retirement submission")
        with torch.cuda.stream(self.init_stream):
            if slot["has_retirement"]:
                self.init_stream.wait_event(slot["retired"])
            slot["storage"].zero_()
            slot["initialized"].record(self.init_stream)
        slot["leased_generation"] = generation
        self.last_generation = generation
        self.acquisitions += 1
        return index, slot

    def retire(self, index, generation, stream):
        slot = self.slots[index]
        if slot["leased_generation"] != generation:
            raise RuntimeError("control retirement does not match its lease")
        # Includes all users plus the independent historical-order snapshot.
        slot["storage"].record_stream(stream)
        slot["retired"].record(stream)
        slot["has_retirement"] = True
        slot["leased_generation"] = None

    def close(self):
        """Only shape changes/destruction may synchronize the host."""
        if self.closed:
            return
        if any(v["leased_generation"] is not None for v in self.slots):
            raise RuntimeError("cannot drain an unretired control lease")
        for slot in self.slots:
            if slot["has_retirement"]:
                slot["retired"].synchronize()
        self.init_stream.synchronize()
        self.slots.clear()
        self.closed = True

    def stats(self):
        return dict(slots=len(self.slots), control_bytes=25 * 8 * len(self.slots),
                    acquisitions=self.acquisitions, last_generation=self.last_generation,
                    active_host_leases=sum(v["leased_generation"] is not None for v in self.slots),
                    closed=self.closed)


def acquire_pool(buffer, device, shape):
    required = dict(EP_STREAMING_PACKED_BUFFER_SLOTS="1", EP_STREAMING_SLOT_GPU_WAIT="1",
                    EP_STREAMING_SLOT_LANE_DRAIN="1", EP_STREAMING_SLOT_MAX_INFLIGHT="3")
    if any(os.getenv(k) != v for k, v in required.items()):
        raise ValueError("control pooling requires the verified single-payload lane-drain K3 configuration")
    if buffer.runtime is None or buffer.num_ranks != 8:
        raise ValueError("control pooling requires a live EP8 ElasticBuffer")
    pool = getattr(buffer, "_asyncep_pair_control_pool", None)
    if pool is not None and (pool.device != device or pool.shape != shape):
        pool.close()
        pool = None
    if pool is None:
        pool = PairControlPool(device, shape)
        buffer._asyncep_pair_control_pool = pool
        if not getattr(buffer, "_asyncep_pair_destroy_wrapped", False):
            original_destroy = type(buffer).destroy

            def destroy_with_control_drain(owner):
                current = getattr(owner, "_asyncep_pair_control_pool", None)
                if current is not None:
                    current.close()
                original_destroy(owner)
                owner._asyncep_pair_control_pool = None

            buffer.destroy = MethodType(destroy_with_control_drain, buffer)
            buffer._asyncep_pair_destroy_wrapped = True
    return pool

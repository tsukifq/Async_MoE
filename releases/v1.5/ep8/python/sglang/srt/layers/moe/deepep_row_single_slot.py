"""Direct FP8 ingress for a prefill with exactly one physical source."""
from dataclasses import dataclass

import torch


def active_source(counts, rank, local_tokens, capacity, num_sources=4):
    if (num_sources not in (4, 8) or not isinstance(counts, (list, tuple))
            or len(counts) != num_sources or rank not in range(num_sources)):
        return None
    if any(type(n) is not int or not 0 <= n <= capacity for n in counts):
        return None
    if counts[rank] != local_tokens:
        return None
    nonempty = [i for i, n in enumerate(counts) if n]
    return nonempty[0] if len(nonempty) == 1 else None


@dataclass(frozen=True)
class SlotDispatch:
    owner: object
    graph: object
    source: int

    def native_target(self):
        slot = self.owner
        return self.source, slot.x, slot.scale_storage, slot.psum, slot.available.cuda_event

    def compute(self, row, dispatch, lane_output, drain_stream):
        from .deepep_row_multistream import wait64
        from .deepep_row_tasks import RowTaskRun

        if not row.submitted_generation < dispatch.generation < (1 << 63):
            raise ValueError("single-source generation must advance")
        if row.last_completed is not None and row._reuse_after is None:
            raise RuntimeError("previous single-source bank has no retirement fence")
        shared = row.shared_contexts
        stream = row.contexts[0].stream
        stream.wait_stream(row.stream)
        if row._reuse_after is not None:
            stream.wait_event(row._reuse_after)
            row._reuse_after = None
        if row._generation_gate is not None:
            stream.wait_event(row._generation_gate)
            row._generation_gate = None
        stream.wait_event(shared.initialized)
        stream.wait_event(shared.reader_done)
        stream.wait_event(shared.scratch_done)
        wait64(dispatch.pack_done_seq, self.source, dispatch.generation, stream)
        with torch.cuda.stream(stream):
            if self.owner.source_id is not None:
                self.owner.source_id.fill_(self.source)
            self.graph.replay()
            if self.owner.last_retired is not None and dispatch.replica_layer_id >= 0:
                from sglang.srt.runtime_context import get_resources
                from sglang.kernels.ops.communication.async_work_ledger import retire_direct
                ledger = get_resources().buffers["async_work_ledger"]
                retire_direct[(1,)](self.owner.psum, ledger.counters[dispatch.replica_layer_id],
                                     self.owner.last_retired, dispatch.generation, self.owner.psum.numel())
        # Native ingress for the next direct generation can reuse X/SF/psum
        # after W2. The W2 output arena has a separate mapped-return reader fence.
        shared.scratch_done.record(stream)
        completed = torch.cuda.Event()
        completed.record(stream)
        self.owner.available = completed
        row.last_completed, row.completion_stream = completed, drain_stream
        row.submitted_generation = dispatch.generation
        return RowTaskRun(lane_output, dispatch.pack_done_seq, completed, row)


class SingleSourceSlot:
    def __init__(self, row):
        self.row = row
        rows = row.config.batch_capacity
        self.x = torch.empty((rows, 4096), device=row.device, dtype=torch.float8_e4m3fn)
        self.scale_storage = torch.empty((32, rows), device=row.device, dtype=torch.float32)
        self.last_retired = torch.zeros(1, device=row.device, dtype=torch.int64) if row.num_experts in (34, 66) else None
        self.psum = torch.zeros(row.num_experts, device=row.device, dtype=torch.int32)
        self.available = torch.cuda.Event()
        self.available.record(torch.cuda.current_stream(row.device))
        self.source_id = (torch.zeros(1, dtype=torch.int32, device=row.device)
                          if row.prefold_weights is not None else None)
        self.variants = {}

    def prepare(self, weights, limit, native_ends):
        import deep_gemm

        row = self.row
        key = row._signature((), weights, limit)
        if key in self.variants:
            return
        graph = torch.cuda.CUDAGraph()
        prior_sms = deep_gemm.get_num_sms()
        deep_gemm.set_num_sms(row.num_sms)
        try:
            with row._bind(0, 0):
                row.x, row.scales, row.psum = self.x, self.scale_storage.t(), self.psum
                if self.source_id is not None:
                    from sglang.kernels.ops.moe.ep_moe_kernels import weight_slot_scales_
                    weight_slot_scales_(row.down_scales, row.prefold_weights, row.starts, row.destinations,
                                        row.counts, row.psum, source_id=self.source_id, native_ends=native_ends,
                                        warmup=True)
                with torch.cuda.graph(graph, stream=row.contexts[0].stream):
                    row._compute(weights, limit, row.prefold_weights, source_id=self.source_id,
                                 native_ends=native_ends)
        finally:
            deep_gemm.set_num_sms(prior_sms)
        # Retain the weights for the lifetime of their captured addresses.
        self.variants[key] = graph, weights

    def lookup(self, source, weights, limit):
        variant = self.variants.get(self.row._signature((), weights, limit))
        return SlotDispatch(self, variant[0], source) if variant is not None else None

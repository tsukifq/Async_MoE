"""Bounded three-generation leases for the experimental row/token executor."""
from dataclasses import dataclass
import os

import torch

from .deepep_row_conditional import RowConditionalWorkspace
from .deepep_row_token_loop import RowTokenLoopWorkspace


@dataclass
class EpochLease:
    row: RowConditionalWorkspace
    tokens: RowTokenLoopWorkspace
    pending: bool = False
    generation: int = 0
    consumer_fence: object | None = None


class RowEpochPool:
    """Three private control/scratch banks with source-certified shared lane output.

    Warm each bank on a drained published dispatch before live submission.
    Output consumption must be registered explicitly; epoch fencing never
    depends on a CPU readiness query. Exact capacity/weight variants are fixed.
    """
    def __init__(self, config, *, device, lane_capacity, metadata_capacity,
                 source_tokens, pooled_budget=True, banks=3, adaptive_source_tokens=False,
                 num_sms=78, work_streams=None, num_sources=8, num_experts=32, topk=6,
                 lane_output=None, mapped_output=False):
        if banks != 3:
            raise ValueError('this prototype requires K=3, below transport retention4')
        self.device = torch.device(device)
        self.inplace_output = mapped_output or lane_output is not None
        if work_streams is not None and len(work_streams) != banks:
            raise ValueError('one event work stream is required per bank')
        from .deepep_row_slot_reference import flag
        workspace = RowConditionalWorkspace
        self.shared_contexts = None
        workspace_options = {}
        if flag('ROW_SLOTS'):
            from .deepep_row_slots import RowSlotsWorkspace
            workspace = RowSlotsWorkspace
            from .deepep_row_slot_reference import reserve_slot_scratch
            config = reserve_slot_scratch(config, source_tokens,
                os.getenv('SGLANG_DEEPEP_STREAMING_ROW_SLOT_POLICY', 'waterfill'),
                num_experts=num_experts, topk=topk)
            from .deepep_row_multistream_reference import slot_streams
            if slot_streams() != 1:
                from .deepep_row_slot_contexts import SharedSlotContexts
                from .deepep_row_multistream import RowMultiSlotsWorkspace
                workspace = RowMultiSlotsWorkspace
                self.shared_contexts = SharedSlotContexts(config, self.device, num_sources=num_sources)
                workspace_options = dict(shared_contexts=self.shared_contexts)
        output_shape = (num_sources, lane_capacity, 4096)
        if mapped_output:
            if self.shared_contexts is None or self.shared_contexts.slot_output is None:
                raise ValueError("mapped output needs stable per-slot storage")
            arena = self.shared_contexts.slot_output.view(-1, 4096)
            # The legacy run/validation API also carries a lane-shaped output view.
            # The mapped kernels read W2 via slot_output and never write through this view.
            lane_output = arena[:num_sources * lane_capacity].view(output_shape)
        if lane_output is None:
            lane_output = torch.empty(output_shape, dtype=torch.bfloat16, device=self.device)
        if (lane_output.shape != output_shape or lane_output.dtype != torch.bfloat16
                or lane_output.device != self.device or not lane_output.is_contiguous()):
            raise ValueError("invalid native lane output")
        self.output = lane_output
        self.source_stage_done = None
        source_output = None
        if self.inplace_output:
            if os.getenv("SGLANG_DEEPEP_STREAMING_ROW_SOURCE_PARALLEL_RETURN") != "1":
                raise ValueError("reusing source staging requires source-parallel returns")
            source_output = torch.empty((source_tokens, 4096), dtype=torch.bfloat16, device=self.device)
            self.source_stage_done = torch.cuda.Event()
            self.source_stage_done.record(torch.cuda.current_stream(self.device))
        self.leases = tuple(EpochLease(
            workspace(config, device=self.device, lane_capacity=lane_capacity,
                                    pooled_budget=pooled_budget, num_sms=num_sms,
                                    num_sources=num_sources, num_experts=num_experts,
                                    work_stream=work_streams[i] if work_streams is not None else None,
                                    **workspace_options),
            RowTokenLoopWorkspace(device=self.device, metadata_capacity=metadata_capacity,
                                  source_tokens=source_tokens, adaptive_source_tokens=adaptive_source_tokens,
                                  num_sources=num_sources, num_experts=num_experts,
                                  output_buffer=source_output)) for i in range(banks))
        self.next_bank = 0
        self.warmed = 0

    def prepare_next(self, dispatch, weights, *, streams, drain_stream):
        if self.warmed == len(self.leases):
            raise RuntimeError('all banks are already prepared')
        lease = self.leases[self.warmed]
        result, run = lease.tokens.prepare(dispatch, lease.row, self.output, weights,
                                          streams=streams, drain_stream=drain_stream)
        lease.pending, lease.generation = True, dispatch.generation
        self.warmed += 1
        return lease, result, run

    def submit(self, dispatch, weights, *, streams, drain_stream):
        if self.warmed != len(self.leases):
            raise RuntimeError('warm all three exact banks before pipeline submission')
        lease = self.leases[self.next_bank]
        if lease.pending:
            raise RuntimeError('register the last output consumer before bank reuse')
        result, run = lease.tokens.submit(dispatch, lease.row, self.output, weights,
                                         streams=streams, drain_stream=drain_stream)
        lease.pending, lease.generation = True, dispatch.generation
        self.next_bank = (self.next_bank + 1) % len(self.leases)
        return lease, result, run

    def consumed(self, lease, result, event):
        if not any(lease is v for v in self.leases) or not lease.pending:
            raise RuntimeError('not an outstanding pool lease')
        if lease.generation != result.dispatch.generation:
            raise RuntimeError('output consumer belongs to another generation')
        # Event-driven graphs may be resubmitted after later ingress. Never
        # place a future consumer wait on their producer stream: that would
        # prevent the notification-triggered graph from producing its output.
        stream = lease.row.completion_stream if lease.row.event_driven else lease.row.stream
        with torch.cuda.stream(stream):
            stream.wait_event(event)
            stream.wait_event(result.epoch_drained)
            fence = torch.cuda.Event()
            fence.record(stream)
        lease.consumer_fence = fence
        lease.tokens.retire_after(fence)
        lease.pending = False
        return fence

    def destroy_after_drain(self):
        if any(v.pending for v in self.leases):
            raise RuntimeError('unregistered output consumers remain')
        for lease in self.leases:
            if lease.consumer_fence is not None:
                lease.consumer_fence.synchronize()
            lease.row.destroy_after_drain()
        if self.shared_contexts is not None:
            self.shared_contexts.close_after_drain()

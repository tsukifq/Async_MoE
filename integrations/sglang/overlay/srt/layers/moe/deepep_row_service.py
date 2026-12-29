"""Default-off serving adapter for the source-certified conditional row executor."""
from dataclasses import replace
import logging
import os

import torch
from cuda.bindings import driver as cuda

from async_moe.geometry import GEOMETRIES, first_live_gate, second_gate, slot_budget
from .deepep_row_epoch_pool import RowEpochPool
from .deepep_row_task_reference import RowTaskConfig

logger = logging.getLogger(__name__)


def enabled():
    return os.getenv('SGLANG_DEEPEP_STREAMING_ROW_TOKEN_LOOP','0') == '1'


class ServicePool:
    def __init__(self, dispatch, fold_route_weights):
        if os.getenv('ASYNCEP_ROW_ERROR_JOURNAL_DIR'):
            from .deepep_row_error_journal import attach
            attach(dispatch.buffer)
        self.num_sources, self.num_experts = dispatch.expert_psum.shape
        capacity, remainder = divmod(dispatch.src_metadata.size(0), self.num_sources)
        if remainder:
            raise ValueError("native source metadata is not evenly partitioned")
        source_tokens = capacity if self.num_sources == 8 else dispatch.buffer.num_max_tokens_per_rank
        self.audit_pending = os.getenv("SGLANG_DEEPEP_STREAMING_ROW_VERIFY", "0") == "1"
        # Match the existing streaming GEMM budget override. A graph variant
        # freezes this budget at pool creation; it cannot change while live.
        num_sms = int(os.getenv('SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS', '78'))
        if not 1 <= num_sms <= torch.cuda.get_device_properties(dispatch.x.device).multi_processor_count:
            raise ValueError('row-token GEMM SM budget exceeds this device')
        # This is a physical scratch ceiling, not a wait-for-all threshold.
        # The planner still consumes currently ready BM64 rows immediately.
        task_cap = int(os.getenv('SGLANG_DEEPEP_STREAMING_ROW_TASK_CAP_ROWS', '256'))
        self.event_stream_lease = None
        work_streams = None
        if os.getenv('SGLANG_DEEPEP_STREAMING_ROW_EVENT_DRIVEN', '0') == '1':
            from .deepep_row_event_streams import lease_streams
            self.event_stream_lease = lease_streams(dispatch.x.device, count=4 + self.num_sources)
            private = self.event_stream_lease.streams
            work_streams = private[:3]
            self.streams, self.drain = private[3:-1], private[-1]
        lane_output = None
        mapped = os.getenv("EP_STREAMING_SLOT_SCATTER") == "mapped"
        if mapped and not (self.num_sources in (4, 8) and os.getenv("ASYNCEP_FFN_MULTISTREAM") == "1"
                           and os.getenv("ASYNCEP_FAST_C") == "1" and work_streams is not None
                           and os.getenv("EP_STREAMING_INPLACE_ROW_OUTPUT") == "1"):
            raise ValueError("mapped return requires the event-driven multistream native submission path")
        if not mapped and os.getenv("EP_STREAMING_INPLACE_ROW_OUTPUT", "0") == "1":
            if self.num_sources != 4 or os.getenv("SGLANG_DEEPEP_STREAMING_ROW_SLOTS") != "1":
                raise ValueError("in-place row output requires the EP4 slot executor")
            lane_output = dispatch.buffer.get_streaming_inplace_row_output()
            if lane_output.data_ptr() != dispatch.x.data_ptr():
                raise RuntimeError("native output must share the FP8 packed input allocation")
        self.fold_route_weights = fold_route_weights
        self.first_target = int(os.getenv("EP_STREAMING_FIRST_TOKENS", "0"))
        if self.first_target not in (0, 1, 3072):
            raise ValueError("Invalid first FFN planner target")
        self.second_wait = os.getenv("ASYNC_MOE_SECOND_WAIT") == "1"
        self.first_default = int(os.getenv("ROW_FIRST_GATE_SOURCES", "1"))
        self.eager_slots = int(os.getenv("EP_STREAMING_BOUND_EARLY", "-1"))
        self.tail_limit = int(os.getenv("EP_STREAMING_BOUND_TAIL_LIMIT", str(self.num_sources - 1)))
        self.bound_slots = (mapped and (self.num_sources, self.num_experts) in GEOMETRIES
                            and self.eager_slots >= 0 and os.getenv("ASYNCEP_FFN_COALESCE_SYNC") == "1")
        # The optional native multiplier is omitted only for weight-before-W2.
        prefolded_return = (
            mapped and fold_route_weights and (self.num_sources, self.num_experts) in GEOMETRIES
            and os.getenv("EP_STREAMING_PREFOLDED_RETURN") == "1"
        )
        identity = torch.ones_like(dispatch.route_weights) if fold_route_weights and not prefolded_return else None
        self.pool = RowEpochPool(RowTaskConfig(64,task_cap,None,24),device=dispatch.x.device,
            lane_capacity=dispatch.route_weights.size(1),metadata_capacity=capacity,source_tokens=source_tokens,
            pooled_budget=True,adaptive_source_tokens=True,num_sms=num_sms,
            work_streams=work_streams, num_sources=self.num_sources, num_experts=self.num_experts,
            topk=dispatch.source_topk_idx.size(1), lane_output=lane_output, mapped_output=mapped)
        if fold_route_weights:
            for lease in self.pool.leases:
                lease.row.prefold_weights = dispatch.route_weights
                lease.tokens.mapped_return_weights = identity
                lease.tokens.prefolded_return = prefolded_return
        self.single_slot = None
        if (mapped and os.getenv("EP_STREAMING_COMPACT_SOURCE_X") == "1"
                and os.getenv("ASYNCEP_FFN_SINGLE_SOURCE_SLOT") == "1"):
            from .deepep_row_single_slot import SingleSourceSlot
            self.single_slot = SingleSourceSlot(self.pool.leases[0].row)
        if mapped:
            contexts = self.pool.shared_contexts
            maps = sum(lease.row.stable_row_map.nbytes for lease in self.pool.leases)
            logger.info("EP%d mapped return rank=%d arena_mib=%.2f compute_scratch_mib=%.2f "
                        "output_maps_mib=%.2f ingress_x_mib=%.2f",
                        self.num_sources, dispatch.buffer.scaleup_rank_idx, contexts.slot_output.nbytes / (1 << 20),
                        (contexts.scratch_bytes - contexts.slot_output.nbytes) / (1 << 20),
                        maps / (1 << 20), dispatch.x.nbytes / (1 << 20))
        if lane_output is not None:
            logger.info("L2-4s in-place row output rank=%d output_mib=%.2f scratch_mib=%.2f",
                        dispatch.buffer.scaleup_rank_idx,
                        lane_output.numel() * lane_output.element_size() / (1 << 20),
                        self.pool.shared_contexts.scratch_bytes / (1 << 20))
        if self.event_stream_lease is None:
            # Preserve the default-off stream allocation order exactly.
            self.streams = tuple(torch.cuda.Stream() for _ in range(self.num_sources))
            self.drain = torch.cuda.Stream()
        self.keys = set()
        self.native_signature = (dispatch.x.data_ptr(),dispatch.sf.data_ptr(),
            dispatch.route_weights.data_ptr(),dispatch.expert_psum.data_ptr(),
            dispatch.pack_done_seq.data_ptr(),dispatch.src_metadata.data_ptr(),
            tuple(dispatch.x.shape),tuple(dispatch.sf.stride()),dispatch.layout_version,
            dispatch.route_to_token.data_ptr() if dispatch.route_to_token is not None else None)

    def key(self, dispatch, weights, limit):
        return self.pool.leases[0].row._signature((dispatch.x,dispatch.sf,dispatch.route_weights,
            self.pool.output,dispatch.expert_psum,dispatch.pack_done_seq),weights,limit)

    def warm(self, dispatch, weights, limit):
        key = self.key(dispatch,weights,limit)
        if key in self.keys:
            return
        if getattr(dispatch, "single_slot", None) is not None:
            raise RuntimeError("direct ingress requires an already-warmed native layout")
        # Exact cold variants only. Every source producer has been submitted
        # before these waits; no new conditional graph/reducer is active yet.
        stream = torch.cuda.current_stream(dispatch.x.device)
        ready = dispatch.pack_done_seq
        for lane in range(self.num_sources):
            status = cuda.cuStreamWaitValue64(cuda.CUstream(stream.cuda_stream),
                cuda.CUdeviceptr(ready.data_ptr()+lane*ready.stride(0)*ready.element_size()),
                dispatch.generation,int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ))
            if status[0] != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(status)
        stream.synchronize()
        for lease in self.pool.leases:
            lease.row.prepare_variant(dispatch,self.pool.output,weights,lease.tokens,limit)
            if not lease.tokens.prepared:
                lease.tokens.prepared = True
                warm_done = torch.cuda.Event()
                warm_done.record(stream)
                lease.tokens.reuse_after = warm_done
        if self.single_slot is not None:
            self.single_slot.prepare(weights, limit, dispatch.expert_psum)
        self.pool.warmed = 3
        self.keys.add(key)

    def launch(self, dispatch, weights, limit):
        self.warm(dispatch,weights,limit)
        lease = self.pool.leases[self.pool.next_bank]
        if lease.pending:
            raise RuntimeError("register the previous output consumer before service bank reuse")
        lease.row.activate_variant(dispatch,self.pool.output,weights,limit)
        if self.bound_slots:
            from sglang.srt import runtime_context
            from sglang.srt.model_executor import forward_context
            lease.row.first_gate = self.first_default
            lease.row.slot_budget = None
            if not self.audit_pending and dispatch.single_slot is None and forward_context.has_forward_context():
                parallel = runtime_context.get_parallel()
                rank = dispatch.buffer.scaleup_rank_idx
                if parallel.attn_dp_size == self.num_sources and parallel.attn_dp_rank == rank:
                    lease.row.slot_budget = slot_budget(
                        forward_context.get_forward_context().moe_single_slot_counts,
                        rank=rank, local_tokens=dispatch.source_topk_idx.size(0),
                        capacity=dispatch.buffer.num_max_tokens_per_rank, topk=dispatch.source_topk_idx.size(1),
                        batch_capacity=lease.row.config.batch_capacity, eager=self.eager_slots,
                        tail_limit=self.tail_limit, num_experts=self.num_experts)
                    if self.first_target and lease.row.slot_budget is not None and self.eager_slots == 1:
                        counts = forward_context.get_forward_context().moe_single_slot_counts
                        if counts.count(0) <= self.num_sources - 2:
                            lease.row.first_gate = max(
                                self.first_default, first_live_gate(counts, self.first_target))
                            if (self.second_wait and self.num_sources == 8 and self.first_target == 3072
                                    and dispatch.buffer.num_max_tokens_per_rank == 4096):
                                lease.row.slot_budget = second_gate(
                                    tuple(counts), lease.row.first_gate, lease.row.slot_budget,
                                    self.num_experts, lease.row.config.batch_capacity)
        # Pool.submit uses the same exact clamp value as the graph signature.
        source_stream = torch.cuda.current_stream(dispatch.x.device)
        # Retain the source reducer fence across bank transitions.
        stage_done = self.pool.source_stage_done
        if stage_done is not None:
            source_stream.wait_event(stage_done)
        result,run = lease.tokens.submit(dispatch,lease.row,self.pool.output,weights,
            streams=self.streams,drain_stream=self.drain,swiglu_limit=limit)
        lease.pending,lease.generation = True,dispatch.generation
        self.pool.next_bank = (self.pool.next_bank+1)%3
        result.source_ready.current_stream_wait()
        # Downstream consumers own their output independently of bank reuse.
        output = result.output if lease.tokens.fresh_reduce_output else result.output.clone()
        consumed = torch.cuda.Event()
        consumed.record(source_stream)
        if stage_done is not None:
            stage_done.record(source_stream)
        self.pool.consumed(lease,result,consumed)
        if self.audit_pending:
            result.epoch_drained.synchronize()
            returned = lease.tokens.audit_after_completion(dispatch)
            planned = lease.row.audit_after_completion()
            if planned["error"] or planned["eos"] != 1 or planned["completed_sources"] != self.num_sources:
                raise RuntimeError(f"L2-4s row-return audit failed: {planned}")
            logger.info(
                "L2-4s row-return verified rank=%d generation=%d sources=%d experts=%d "
                "slots=%d streams=%d return_certificates=%s",
                dispatch.buffer.scaleup_rank_idx, dispatch.generation, self.num_sources,
                self.num_experts, planned["slots"], planned["slot_streams"],
                returned["source_certificates"],
            )
            self.audit_pending = False
        return replace(result,output=output)

    def close(self):
        # Shape/layout replacement is a cold lifecycle transition. Every
        # native reader and cloned-output consumer must end before graph free.
        self.pool.destroy_after_drain()
        if self.event_stream_lease is not None:
            self.event_stream_lease.release_after_drain()


def direct_slot_target(buffer, local_tokens, weights, limit, *, fold_route_weights=False):
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
    from .deepep_row_single_slot import active_source

    owner = getattr(buffer, "_ffn_pool", None)
    if (owner is None or owner.single_slot is None or owner.audit_pending or limit is None
            or owner.fold_route_weights != fold_route_weights):
        return None
    if (not has_forward_context() or get_parallel().attn_dp_size != owner.num_sources
            or get_parallel().attn_dp_rank != buffer.scaleup_rank_idx):
        return None
    counts = get_forward_context().moe_single_slot_counts
    source = active_source(counts, buffer.scaleup_rank_idx,
                           local_tokens, buffer.num_max_tokens_per_rank, owner.num_sources)
    return None if source is None else owner.single_slot.lookup(source, weights, limit, counts[source])


def launch(dispatch,w13,w2,s13,s2,block_shape,*,swiglu_limit,is_fp4_expert=False,fold_route_weights=False):
    geometry = (dispatch.x.size(0), dispatch.expert_psum.size(1))
    if (is_fp4_expert or tuple(block_shape)!=(128,128) or swiglu_limit is None or
        geometry not in GEOMETRIES or dispatch.x.size(2)!=4096 or
        dispatch.sf is None or dispatch.sf.dtype!=torch.float32 or w2.size(2)!=2048):
        raise ValueError('Expected EP4/64 or EP8/32(+2) with H4096/I2048 and FP32 activation scales')
    if os.getenv('CUDA_DEVICE_MAX_CONNECTIONS')!='32' or os.getenv('EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE')!='1':
        raise ValueError('enable private native token API and CUDA32 at process startup: '
            f'CUDA_DEVICE_MAX_CONNECTIONS={os.getenv("CUDA_DEVICE_MAX_CONNECTIONS")}, '
            f'EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE={os.getenv("EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE")}')
    if not hasattr(dispatch.buffer,'streaming_token_retire_source'):
        raise RuntimeError('private source-certified DeepEP API not loaded')
    signature = (dispatch.x.data_ptr(),dispatch.sf.data_ptr(),dispatch.route_weights.data_ptr(),
        dispatch.expert_psum.data_ptr(),dispatch.pack_done_seq.data_ptr(),dispatch.src_metadata.data_ptr(),
        tuple(dispatch.x.shape),tuple(dispatch.sf.stride()),dispatch.layout_version,
            dispatch.route_to_token.data_ptr() if dispatch.route_to_token is not None else None)
    owner = getattr(dispatch.buffer, "_ffn_pool", None)
    slot = getattr(dispatch, "single_slot", None)
    if slot is not None and (owner is None or owner.single_slot is not slot.owner or owner.native_signature != signature):
        raise RuntimeError("direct dispatch and FFN must use the same warmed arena and native layout")
    if owner is not None and (owner.native_signature != signature or owner.fold_route_weights != fold_route_weights):
        owner.close()
        dispatch.buffer._ffn_pool = None
        owner = None
    if owner is None:
        owner = dispatch.buffer._ffn_pool = ServicePool(dispatch, fold_route_weights)
    return owner.launch(dispatch,(w13,s13,w2,s2),float(swiglu_limit))


def close(buffer):
    """Drain the graphs belonging to this transport before its collective close."""
    owner = getattr(buffer, "_ffn_pool", None)
    if owner is not None:
        owner.close()
        buffer._ffn_pool = None

"""Default-off serving adapter for the source-certified conditional row executor."""
from dataclasses import replace
import os

import torch
from cuda.bindings import driver as cuda

from .deepep_row_epoch_pool import RowEpochPool
from .deepep_row_task_reference import RowTaskConfig

_POOLS = {}


def weight_swap_scratch(required_bytes, *, drain=False):
    """Lease existing scratch only at a caller-owned global forward boundary.

    The single scheduler thread cannot submit another forward until the caller
    finishes copying and publishing the placement. No new GPU memory is owned
    by this lease. Before initial warmup there is no scratch and no swap occurs.
    """
    candidates = []
    for owner in _POOLS.values():
        contexts = owner.pool.shared_contexts
        if contexts is not None and not contexts.closed:
            candidates.extend(c.scratch.x for c in contexts.contexts
                              if c.scratch.x.numel() >= required_bytes)
    if not candidates:
        return None
    if drain:
        for owner in _POOLS.values():
            owner.pool.drain_for_weight_update()
        # Includes model/sampler streams and native readers outside the pool.
        torch.cuda.synchronize(candidates[0].device)
    return candidates[0].view(torch.uint8).flatten()[:required_bytes]


def enabled():
    return os.getenv('SGLANG_DEEPEP_STREAMING_ROW_TOKEN_LOOP','0') == '1'


class ServicePool:
    def __init__(self, dispatch):
        if os.getenv('ASYNCEP_ROW_ERROR_JOURNAL_DIR'):
            from .deepep_row_error_journal import attach
            attach(dispatch.buffer)
        self.num_sources = dispatch.x.size(0)
        self.num_experts = dispatch.expert_psum.size(1)
        capacity = dispatch.src_metadata.size(0)//self.num_sources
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
            self.event_stream_lease = lease_streams(dispatch.x.device, count=self.num_sources + 4)
            private = self.event_stream_lease.streams
            work_streams = private[:3]
            self.streams, self.drain = private[3:3+self.num_sources], private[3+self.num_sources]
        self.pool = RowEpochPool(RowTaskConfig(64,task_cap,None,24,num_sources=self.num_sources,num_experts=self.num_experts),device=dispatch.x.device,
            lane_capacity=dispatch.x.size(1),metadata_capacity=capacity,source_tokens=capacity,
            pooled_budget=True,adaptive_source_tokens=True,num_sms=num_sms,
            work_streams=work_streams)
        if self.event_stream_lease is None:
            # Preserve the default-off stream allocation order exactly.
            self.streams = tuple(torch.cuda.Stream() for _ in range(self.num_sources))
            self.drain = torch.cuda.Stream()
        self.keys = set()
        self.native_signature = (dispatch.x.data_ptr(),dispatch.sf.data_ptr(),
            dispatch.route_weights.data_ptr(),dispatch.expert_psum.data_ptr(),
            dispatch.pack_done_seq.data_ptr(),dispatch.src_metadata.data_ptr(),
            tuple(dispatch.x.shape),tuple(dispatch.sf.stride()),dispatch.layout_version)

    def key(self, dispatch, weights, limit):
        return self.pool.leases[0].row._signature((dispatch.x,dispatch.sf,dispatch.route_weights,
            self.pool.output,dispatch.expert_psum,dispatch.pack_done_seq),weights,limit)

    def warm(self, dispatch, weights, limit):
        key = self.key(dispatch,weights,limit)
        if key in self.keys:
            return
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
        self.pool.warmed = 3
        self.keys.add(key)

    def launch(self, dispatch, weights, limit):
        self.warm(dispatch,weights,limit)
        lease = self.pool.leases[self.pool.next_bank]
        if lease.pending:
            raise RuntimeError("register the previous output consumer before service bank reuse")
        lease.row.activate_variant(dispatch,self.pool.output,weights,limit)
        # Pool.submit uses the same exact clamp value as the graph signature.
        result,run = lease.tokens.submit(dispatch,lease.row,self.pool.output,weights,
            streams=self.streams,drain_stream=self.drain,swiglu_limit=limit)
        lease.pending,lease.generation = True,dispatch.generation
        self.pool.next_bank = (self.pool.next_bank+1)%3
        result.source_ready.current_stream_wait()
        # A serving-owned output keeps downstream consumers independent of
        # private bank reuse. Only this copy, not model attention, fences the
        # old private output. Allocation/copy cost requires live trace checks.
        output = result.output.clone()
        consumed = torch.cuda.Event()
        consumed.record(torch.cuda.current_stream(dispatch.x.device))
        self.pool.consumed(lease,result,consumed)
        return replace(result,output=output)

    def close(self):
        # Shape/layout replacement is a cold lifecycle transition. Every
        # native reader and cloned-output consumer must end before graph free.
        self.pool.destroy_after_drain()
        if self.event_stream_lease is not None:
            self.event_stream_lease.release_after_drain()


def launch(dispatch,w13,w2,s13,s2,block_shape,*,swiglu_limit,is_fp4_expert=False):
    if (is_fp4_expert or tuple(block_shape)!=(128,128) or swiglu_limit is None or
        dispatch.x.size(0) not in (4, 8) or dispatch.x.size(2)!=4096 or
        dispatch.expert_psum.size(1) not in (256//dispatch.x.size(0), 256//dispatch.x.size(0)+2) or
        w13.size(0)!=dispatch.expert_psum.size(1) or w2.size(0)!=dispatch.expert_psum.size(1) or
        dispatch.sf is None or dispatch.sf.dtype!=torch.float32 or w2.size(2)!=2048):
        raise ValueError('row-token serving prototype requires EP4/8 H4096/I2048 primary/R2 FP32 activation scales')
    if (dispatch.x.size(0), dispatch.expert_psum.size(1)) != (8, 32):
        if (os.getenv('SGLANG_DEEPEP_STREAMING_ROW_SLOTS') != '1' or
                os.getenv('SGLANG_DEEPEP_STREAMING_ROW_SLOT_STREAMS') != '4'):
            raise ValueError('EP4/R2 requires the four-context finite-slot executor')
    if os.getenv('CUDA_DEVICE_MAX_CONNECTIONS')!='32' or os.getenv('EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE')!='1':
        raise ValueError('enable private native token API and CUDA32 at process startup: '
            f'CUDA_DEVICE_MAX_CONNECTIONS={os.getenv("CUDA_DEVICE_MAX_CONNECTIONS")}, '
            f'EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE={os.getenv("EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE")}')
    if not hasattr(dispatch.buffer,'streaming_token_retire_source'):
        raise RuntimeError('private source-certified DeepEP API not loaded')
    key = id(dispatch.buffer)
    signature = (dispatch.x.data_ptr(),dispatch.sf.data_ptr(),dispatch.route_weights.data_ptr(),
        dispatch.expert_psum.data_ptr(),dispatch.pack_done_seq.data_ptr(),dispatch.src_metadata.data_ptr(),
        tuple(dispatch.x.shape),tuple(dispatch.sf.stride()),dispatch.layout_version)
    owner = _POOLS.get(key)
    if owner is not None and owner.native_signature != signature:
        owner.close()
        del _POOLS[key]
        owner = None
    if owner is None:
        owner = _POOLS[key] = ServicePool(dispatch)
    return owner.launch(dispatch,(w13,s13,w2,s2),float(swiglu_limit))

"""GPU-terminated general row compute loop, isolated and default off.

Conditional WHILE owns task count; conditional IF skips the compute child
when the planner has no rows. Arbitrary native per-expert counts are accepted
within lane capacity. Return integration is a separate required component.
"""
import json
import os
import torch
import deep_gemm

from sglang.srt.layers.moe.async_ffn_kernels.row_graph import row_graph_module
from .deepep_row_tasks import RowTaskWorkspace, RowTaskRun
from .deepep_row_general_kernels import _plan_general, _retire_general
from .deepep_row_reset_kernel import _reset_generation


class RowConditionalWorkspace(RowTaskWorkspace):
    def __init__(self, config, *, pooled_budget=False, work_stream=None, **kwargs):
        super().__init__(config, **kwargs)
        from .deepep_row_slot_reference import flag
        self.row_slots = False
        self.hoist_prologue = flag('ROW_HOIST_PROLOGUE')
        self._generation_gate = None
        self.pooled_budget = bool(pooled_budget)
        self.pool_waterfill = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_POOL_WATERFILL', '0') == '1'
        if self.pool_waterfill and not self.pooled_budget:
            raise ValueError('row pool waterfill requires the shared physical scratch budget')
        self.return_after_retire = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_RETURN_AFTER_RETIRE', '0') == '1'
        if os.getenv('SGLANG_DEEPEP_STREAMING_ROW_NONRESIDENT', '0') == '1':
            self.return_after_retire = True
        self.generation_value = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.iterations = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.useful_iterations = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.history_counts = torch.empty((256, self.num_experts), dtype=torch.int32, device=self.device)
        self.history_times = torch.empty((256, 3), dtype=torch.int64, device=self.device)
        self.variants = {}
        self.event_driven = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_EVENT_DRIVEN', '0') == '1'
        self.event_coalesce = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_EVENT_COALESCE', '0') == '1'
        source_parallel = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_SOURCE_PARALLEL_RETURN', '0')
        if source_parallel not in ('0', '1'):
            raise ValueError('ROW_SOURCE_PARALLEL_RETURN must be 0 or 1')
        self.source_parallel_return = source_parallel == '1'
        if self.source_parallel_return and (not self.event_driven or not self.event_coalesce):
            raise ValueError('source-parallel return requires coalesced finite event rows')
        complete_own = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_COMPLETE_OWN_IN_BATCH', '0')
        if complete_own not in ('0', '1'):
            raise ValueError('ROW_COMPLETE_OWN_IN_BATCH must be 0 or 1')
        self.complete_own_in_batch = complete_own == '1'
        expert_remap = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_EXPERT_REMAP', '0')
        if expert_remap not in ('0', '1'):
            raise ValueError('ROW_EXPERT_REMAP must be 0 or 1')
        self.expert_remap = expert_remap == '1'
        if self.expert_remap and (not self.pool_waterfill or not self.source_parallel_return):
            raise ValueError('expert-major remap requires pooled waterfill and source-parallel return')
        if self.hoist_prologue and not (self.event_driven and self.event_coalesce and self.source_parallel_return):
            raise ValueError('prologue hoisting requires coalesced source-parallel event rows')
        self.own_source = -1
        if self.complete_own_in_batch and (not self.source_parallel_return or not self.pool_waterfill):
            raise ValueError('own-source completion requires source-parallel return and pooled waterfill')
        if self.event_coalesce and not self.event_driven:
            raise ValueError('event coalescing requires the finite GPU notification executor')
        if self.event_driven:
            if work_stream is None:
                raise ValueError('event row workspace requires a leased independent work stream')
            self.stream = work_stream
        self.scheduler = 0
        self.completion_stream = None
        self._event_stream_ids = None
        self._return_ready = None
        if self.event_driven:
            if (os.getenv('SGLANG_DEEPEP_STREAMING_ROW_NONRESIDENT', '0') != '1' or
                    os.getenv('EP_STREAMING_TOKEN_NONRESIDENT', '0') != '2'):
                raise ValueError('event-driven rows require stream-notified nonresident source reduce')
            self.wake_return = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.final_allowed = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.epoch_done = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.loop_handle = 0
        self.loop_signature = None
        self.initialized.record(torch.cuda.current_stream(self.device))

    def _plan(self, native_psum, ready):
        cfg = self.config
        if self.complete_own_in_batch and self.own_source not in range(8):
            raise ValueError('Own-source completion must bind the actual native scaleup source before capture')
        if self.event_driven and cfg.deadline_ns is not None:
            raise ValueError('event planning supports arrival/EOS flushing; timer deadlines are not implemented')
        _plan_general[(1,)](
            native_psum, ready, self.seen, self.order, self.times,
            self.source_starts, self.source_counts, self.consumed,
            self.starts, self.counts, self.destinations, self.psum,
            self.eos, self.error, self.history_counts, self.history_times,
            self.generation_value, self.iterations,
            PSUM_STRIDE=native_psum.stride(0), READY_STRIDE=ready.stride(0),
            MIN_ROWS=cfg.launch_min_rows, CAP_ROWS=cfg.task_cap_rows,
            LANE_CAPACITY=self.lane_capacity,
            DEADLINE_NS=-1 if cfg.deadline_ns is None else cfg.deadline_ns,
            TIMEOUT_NS=cfg.timeout_ns, POOLED_BUDGET=self.pooled_budget,
            POOL_WATERFILL=self.pool_waterfill,
            COMPLETE_OWN_IN_BATCH=self.complete_own_in_batch, OWN_SOURCE=self.own_source,
            SINGLE_PASS=self.event_driven, num_warps=4)

    def _retire(self):
        _retire_general[(1,)](
            self.seen, self.source_counts, self.counts, self.completed_rows,
            self.completed_prefix, self.done, self.consumed, self.eos,
            self.error, self.history_times, self.generation_value,
            self.iterations, self.useful_iterations, num_warps=4)

    def _reset_loop(self, generation):
        owner = getattr(self, 'token_owner', None)
        # Only preallocated state is reset. Old native readers and the final
        # output consumer are fenced by submit() before this kernel is queued.
        _reset_generation[(32,)](
            self.seen, self.order, self.times, self.source_starts, self.source_counts,
            self.consumed, self.eos, self.error, self.completed_rows,
            self.completed_prefix, self.done, self.generation_value, self.iterations,
            self.useful_iterations, self.history_counts, self.history_times,
            self.eos if owner is None else owner.returned,
            self.done if owner is None else owner.snapshot_ready,
            self.done if owner is None else owner.return_complete,
            self.error if owner is None else owner.snapshot_error,
            generation, TOKEN=owner is not None, BLOCK=256)

    def _signature(self, tensors, weights, limit):
        return (float(limit), tuple((t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype))
                                  for t in (*tensors, *weights)))

    def prepare(self, lane_x, lane_scales, lane_weights, lane_output, native_psum, ready,
                *, generation, weights, swiglu_limit=10.0, token_owner=None, dispatch=None, execute=True,
                event_streams=None, completion_stream=None):
        self._validate(lane_x, lane_scales, lane_weights, lane_output, native_psum, ready)
        if self.complete_own_in_batch:
            if dispatch is None or dispatch.buffer.scaleup_rank_idx not in range(8):
                raise ValueError('Own-source completion requires an EP8 native dispatch')
            source = dispatch.buffer.scaleup_rank_idx
            if self.own_source != -1 and self.own_source != source:
                raise ValueError('Cannot rebind a private row bank to another native source')
            self.own_source = source
        if self.event_driven and token_owner is None:
            raise ValueError('event-driven graph needs native token return ownership')
        if self.loop_handle:
            raise RuntimeError("prepare a new conditional workspace rather than replacing a live graph")
        if ready.cpu().tolist() != [generation] * 8:
            raise ValueError("conditional graph preparation requires all native sources published")
        module = row_graph_module()  # Compile/load outside any capture or future wait.
        self.stream.wait_event(self.initialized)
        original_sms = deep_gemm.get_num_sms()
        deep_gemm.set_num_sms(self.num_sms)
        try:
            with torch.cuda.stream(self.stream):
                self._reset_loop(generation)
                self._plan(native_psum, ready)
                self._pack(lane_x, lane_scales)
                self._compute(weights, swiglu_limit)
                # Another bank may still return its rows from shared output.
                # Cold preparation compiles scatter without writing payload.
                self._scatter(lane_output, lane_weights, prepare_only=True)
                self._retire()
            self.stream.synchronize()  # Untimed, exact cold-variant preparation.
            if self.error.item():
                raise RuntimeError(f"general planner preparation failed {self.error.item()}")
            self.plan_graph = torch.cuda.CUDAGraph(keep_graph=True)
            self.ffn_graph = torch.cuda.CUDAGraph(keep_graph=True)
            self.retire_graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(self.plan_graph, stream=self.stream):
                self._plan(native_psum, ready)
            with torch.cuda.graph(self.ffn_graph, stream=self.stream):
                self._pack(lane_x, lane_scales)
                self._compute(weights, swiglu_limit)
                self._scatter(lane_output, lane_weights)
            with torch.cuda.graph(self.retire_graph, stream=self.stream):
                self._retire()
            if token_owner is None:
                self.loop_handle = int(module.create(
                    self.plan_graph.raw_cuda_graph(), self.ffn_graph.raw_cuda_graph(),
                    self.retire_graph.raw_cuda_graph(), self.psum, self.eos, self.error))
            else:
                if dispatch is None:
                    raise ValueError("native dispatch is required for token graph capture")
                self.token_owner = token_owner
                token_owner.prepare_graph_return(dispatch, self, lane_output)
                self.return_graph = torch.cuda.CUDAGraph(keep_graph=True)
                if not self.source_parallel_return:
                    with torch.cuda.graph(self.return_graph, stream=self.stream):
                        token_owner.graph_return(dispatch, self, lane_output)
                controls = token_owner.control_snapshot
                args = (
                    self.plan_graph.raw_cuda_graph(), self.ffn_graph.raw_cuda_graph(),
                    self.retire_graph.raw_cuda_graph(),
                    0 if self.source_parallel_return else self.return_graph.raw_cuda_graph(),
                    self.psum, self.eos, self.error, self.generation_value,
                    token_owner.return_complete, controls, token_owner.returned,
                    token_owner.return_complete.stride(0), controls.stride(0))
                if self.event_driven:
                    if not self.return_after_retire:
                        raise ValueError('event return must follow its batch retirement')
                    if self.event_coalesce and not self.scheduler:
                        self._return_ready = dispatch.buffer.get_streaming_return_ready_seq()
                        self.scheduler = int(module.scheduler_create_coalesced(
                            self.device.index if self.device.index is not None else torch.cuda.current_device(),
                            self.stream.cuda_stream, self.wake_return, self.final_allowed))
                    notice_address = (module.scheduler_notice_address(self.scheduler)
                                      if self.event_coalesce else 0)
                    if self.source_parallel_return:
                        self.loop_handle = int(module.create_event_compute(
                            self.plan_graph.raw_cuda_graph(), self.ffn_graph.raw_cuda_graph(),
                            self.retire_graph.raw_cuda_graph(), self.psum, self.eos, self.error,
                            self.generation_value, self.done, self.wake_return,
                            self.final_allowed, self.epoch_done, notice_address))
                    else:
                        self.loop_handle = int(module.create_event_overlap(
                            *args, self.wake_return, self.final_allowed, self.epoch_done, notice_address))
                    if not self.scheduler:
                        self._return_ready = dispatch.buffer.get_streaming_return_ready_seq()
                        self.scheduler = int(module.scheduler_create(
                            self.device.index if self.device.index is not None else torch.cuda.current_device(),
                            self.stream.cuda_stream,
                            self.wake_return, self.final_allowed))
                else:
                    self.loop_handle = int(module.create_overlap(*args, self.return_after_retire))
            tensors = (lane_x, lane_scales, lane_weights, lane_output, native_psum, ready)
            self.loop_signature = self._signature(tensors, weights, swiglu_limit)
            self.loop_inputs = (*tensors, *weights)
            self.prepared = True
            if not execute:
                return None
            return self.submit(*tensors, generation=generation, weights=weights, swiglu_limit=swiglu_limit,
                               setup=True, event_streams=event_streams, completion_stream=completion_stream)
        finally:
            deep_gemm.set_num_sms(original_sms)

    def prepare_variant(self, dispatch, lane_output, weights, token_owner, swiglu_limit=10.0):
        tensors = (dispatch.x,dispatch.sf,dispatch.route_weights,lane_output,
                   dispatch.expert_psum,dispatch.pack_done_seq)
        key = self._signature(tensors,weights,swiglu_limit)
        if key in self.variants:
            self.loop_handle,self.loop_inputs,self.loop_signature,self.graphs = self.variants[key]
            self.prepared = True
            return
        if self.last_completed is not None:
            if self._reuse_after is None or token_owner.reuse_after is None:
                raise RuntimeError("native/output lifetime fence required before cold variant preparation")
            self._reuse_after.synchronize()
            token_owner.reuse_after.synchronize()
        self.loop_handle = 0
        self.prepare(*tensors,generation=dispatch.generation,weights=weights,
            swiglu_limit=swiglu_limit,token_owner=token_owner,dispatch=dispatch,execute=False)
        self.graphs = (self.plan_graph,self.ffn_graph,self.retire_graph,self.return_graph)
        self.variants[key] = (self.loop_handle,self.loop_inputs,self.loop_signature,self.graphs)

    def activate_variant(self, dispatch, lane_output, weights, swiglu_limit=10.0):
        tensors = (dispatch.x,dispatch.sf,dispatch.route_weights,lane_output,
                   dispatch.expert_psum,dispatch.pack_done_seq)
        key = self._signature(tensors,weights,swiglu_limit)
        if key not in self.variants:
            raise RuntimeError("warm this exact weight/native-pointer variant before live launch")
        self.loop_handle,self.loop_inputs,self.loop_signature,self.graphs = self.variants[key]

    def submit(self, lane_x, lane_scales, lane_weights, lane_output, native_psum, ready,
               *, generation, weights, swiglu_limit=10.0, setup=False,
               event_streams=None, completion_stream=None):
        tensors = (lane_x, lane_scales, lane_weights, lane_output, native_psum, ready)
        self._validate(*tensors)
        if not self.loop_handle or self.loop_signature != self._signature(tensors, weights, swiglu_limit):
            raise RuntimeError("prepare exact stable-pointer conditional graph variant")
        if not 0 < generation < (1 << 63):
            raise ValueError("invalid generation")
        if self.last_completed is not None and self._reuse_after is None:
            raise RuntimeError("retire_after must cover every old native reader")
        self.stream.wait_event(self.initialized)
        if self._reuse_after is not None:
            self.stream.wait_event(self._reuse_after)
        self._reuse_after = None
        with torch.cuda.stream(self.stream):
            self._reset_loop(generation)
            if self.event_driven:
                self.wake_return.zero_()
                self.final_allowed.zero_()
            else:
                row_graph_module().launch(self.loop_handle, self.stream.cuda_stream)
        if self.event_driven:
            if event_streams is None or len(event_streams) != 8 or completion_stream is None:
                raise ValueError('event rows need existing lane-retire streams and a separate drain stream')
            if completion_stream.cuda_stream == self.stream.cuda_stream:
                raise ValueError('completion wait cannot block future graph producer launches')
            ids = [stream.cuda_stream for stream in event_streams]
            if self.stream.cuda_stream in ids or completion_stream.cuda_stream in ids:
                raise ValueError('notification, graph and drain streams must be distinct')
            if self._event_stream_ids is None:
                self._event_stream_ids = torch.tensor(ids, dtype=torch.int64, device='cpu')
            elif self._event_stream_ids.tolist() != ids:
                raise ValueError('event channel assignment changed while bank is live')
            self.completion_stream = completion_stream
            module = row_graph_module()
            if self.hoist_prologue:
                if self._generation_gate is None and not setup:
                    raise RuntimeError('hoisted live loop requires its local-publish gate')
                module.scheduler_begin_hoisted(self.scheduler, self.loop_handle, generation,
                    ready, self._return_ready, self._event_stream_ids,
                    0 if self._generation_gate is None else self._generation_gate.cuda_event)
                self._generation_gate = None
            else:
                module.scheduler_begin(self.scheduler, self.loop_handle, generation,
                                       ready, self._return_ready, self._event_stream_ids)
            with torch.cuda.stream(completion_stream):
                module.scheduler_wait_done(self.epoch_done, generation, completion_stream.cuda_stream)
                if self.event_coalesce:
                    # Source reduce is independent. Preserve the old lifetime
                    # boundary for bank reuse, native view release and cold
                    # graph destruction, even if final certification happened
                    # before the remaining duplicate roots ran their entry.
                    module.scheduler_wait_queue(self.scheduler, completion_stream.cuda_stream)
                completed = torch.cuda.Event()
                completed.record(completion_stream)
        else:
            completed = torch.cuda.Event()
            completed.record(self.stream)
        self.last_completed = completed
        for tensor in (*self.loop_inputs, *(v for v in vars(self).values() if isinstance(v, torch.Tensor))):
            if tensor.is_cuda:
                tensor.record_stream(self.stream)
                if self.event_driven:
                    tensor.record_stream(completion_stream)
        return RowTaskRun(lane_output, self.done, completed, self)

    def audit_after_completion(self):
        if self.last_completed is None:
            raise RuntimeError("conditional graph not submitted")
        self.last_completed.synchronize()
        event_stats = None
        if self.event_driven:
            row_graph_module().scheduler_wait_idle(self.scheduler)
            event_stats = json.loads(row_graph_module().scheduler_stats(self.scheduler))
        iteration = self.iterations.item()
        return dict(error=self.error.item(), eos=self.eos.item(),
                    seen=self.seen.cpu().tolist(), source_order=self.order.cpu().tolist(),
                    source_counts=self.source_counts.cpu().tolist(),
                    completed_prefix=self.completed_prefix.cpu().tolist(),
                    completed_rows=self.completed_rows.cpu().tolist(), done=self.done.cpu().tolist(),
                    iterations=iteration, useful_iterations=self.useful_iterations.item(),
                    executed_ffn_batches=self.useful_iterations.item(),
                    history_wrapped=iteration > 256,
                    batch_counts=self.history_counts.cpu().tolist(),
                    batch_times_ns=self.history_times.cpu().tolist(),
                    task_cap_rows=self.config.task_cap_rows, launch_min_rows=self.config.launch_min_rows,
                    pooled_budget=self.pooled_budget, pool_waterfill=self.pool_waterfill,
                    scratch_rows=self.config.batch_capacity,
                    event_driven=self.event_driven, event_coalesce=self.event_coalesce,
                    source_parallel_return=self.source_parallel_return,
                    complete_own_in_batch=self.complete_own_in_batch, own_source=self.own_source,
                    expert_remap=self.expert_remap, hoist_prologue=self.hoist_prologue,
                    remap_layout='expert-major' if self.expert_remap else 'source-major',
                    remap_row_parts=4 if self.expert_remap else 1,
                    event_scheduler=event_stats,
                    scope="general native row compute component; return integration required")

    def destroy_after_drain(self):
        if self.last_completed is not None:
            self.last_completed.synchronize()
        if self._reuse_after is not None:
            self._reuse_after.synchronize()
        if self.scheduler:
            row_graph_module().scheduler_destroy(self.scheduler)
            self.scheduler = 0
        handles = {v[0] for v in self.variants.values()}
        if self.loop_handle:
            handles.add(self.loop_handle)
        for handle in handles:
            row_graph_module().destroy(handle)
        self.variants.clear()
        self.loop_handle = 0

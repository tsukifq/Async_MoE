"""Default-off finite slots. No conditional graph, root, claim, or repeat node."""
import os
import torch
import deep_gemm
import triton

from sglang.srt.layers.moe.async_ffn_kernels.row_slots import row_slots_module
from sglang.srt.layers.moe.async_ffn_kernels.row_graph import row_graph_module
from .deepep_row_conditional import RowConditionalWorkspace
from .deepep_row_tasks import RowTaskRun
from .deepep_streaming_kernels import _remap_rank_merged_rows_kernel
from .deepep_row_slot_reference import SlotConfig
from .deepep_row_slot_plan import _plan_slot
from .deepep_row_slot_storage import CONTROL_FIELDS, control_layout
from .deepep_row_slot_scatter import (
    _slot_scatter_source, _slot_scatter_expert, _slot_write_live_pairs, _slot_retire_after_write)


class RowSlotsWorkspace(RowConditionalWorkspace):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.row_slots = True
        self.slot_scatter_mode = os.getenv("EP_STREAMING_SLOT_SCATTER", "legacy")
        if self.slot_scatter_mode not in ("legacy", "sparse", "mapped"):
            raise ValueError("EP_STREAMING_SLOT_SCATTER must be legacy, sparse, or mapped")
        self.native_expert_alignment = 1 if os.getenv("EP_STREAMING_INPLACE_ROW_OUTPUT") == "1" else 128
        self.hoist_prologue = True
        if not (self.event_driven and self.source_parallel_return and self.pool_waterfill):
            raise ValueError('slots require event streams, source-parallel return and pooled waterfill')
        if config.deadline_ns is not None or self.complete_own_in_batch:
            raise ValueError('slot timer deadlines and own-tail extension are not supported')
        policy = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_SLOT_POLICY', 'waterfill')
        self.slot_config = SlotConfig(policy=policy, slots=self.num_sources // 2 if policy == 'fixed2' else self.num_sources,
                                      scratch_rows=config.batch_capacity, min_rows=config.launch_min_rows,
                                      num_sources=self.num_sources, num_experts=self.num_experts)
        if policy == 'fixed2' and self.expert_remap:
            raise ValueError('L4 must use the same source-major helper body as FG')
        self.arrivals = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.source_notices = torch.zeros((self.num_sources,), dtype=torch.int64, device=self.device)
        self.scatter_tickets = torch.zeros((self.num_sources,), dtype=torch.int32, device=self.device)
        self.slot_variants = {}
        self.empty_node_update = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_SLOT_EMPTY_NODES', '0') == '1'
        self.slot_node_variants = {}
        self._node_templates = self._node_updates_ready = None
        self.notifications = 0
        self._generation_gate = None
        self.submitted_generation = 0
        self.control_storage = None
        self._control_owner = None
        self.initialized.record(torch.cuda.current_stream(self.device))

    def _prepare_control_storage(self, token_owner):
        if self.control_storage is not None:
            if self._control_owner is not token_owner:
                raise RuntimeError('a control bank cannot change its token owner')
            return
        owners={'row':self,'token':token_owner}
        original=[getattr(owners[owner],name) for owner,name in CONTROL_FIELDS]
        if any(t.device!=self.device or not t.is_contiguous()
               or t.dtype not in (torch.int32,torch.int64) for t in original):
            raise ValueError('contiguous device-private integer reset state required')
        layout,nbytes=control_layout([(owner,name,tuple(t.shape),t.element_size())
            for (owner,name),t in zip(CONTROL_FIELDS,original)])
        storage=torch.empty((nbytes,),dtype=torch.uint8,device=self.device)
        for field,tensor in zip(layout,original):
            view=storage.narrow(0,field.offset,field.nbytes).view(tensor.dtype).view(field.shape)
            setattr(owners[field.owner],field.name,view)
        self.control_storage,self._control_owner=storage,token_owner
        self.control_layout=layout
        # This cold allocation precedes every work-stream memset and graph.
        self.initialized.record(torch.cuda.current_stream(self.device))

    def _reset_loop(self, generation):
        # One stream-ordered clear plus generation write. The cost remains a
        # GPU memset operation and must be retained by diagnostic collection.
        row_slots_module().reset(self.notifications,self.control_storage,
                                 self.generation_value,generation)

    def _plan_slot(self, native_psum, ready, slot):
        _plan_slot[(1,)](
            native_psum, ready, self.seen, self.order, self.times,
            self.source_starts, self.source_counts, self.consumed,
            self.starts, self.counts, self.destinations, self.psum,
            self.eos, self.error, self.history_counts, self.history_times,
            self.generation_value, self.iterations,
            PSUM_STRIDE=native_psum.stride(0), READY_STRIDE=ready.stride(0),
            NUM_SOURCES=self.num_sources, NUM_EXPERTS=self.num_experts,
            MIN_ROWS=64, CAP_ROWS=self.config.task_cap_rows, LANE_CAPACITY=self.lane_capacity,
            NATIVE_ALIGNMENT=self.native_expert_alignment,
            DEADLINE_NS=-1, TIMEOUT_NS=self.config.timeout_ns,
            POOLED_BUDGET=True, POOL_WATERFILL=self.slot_config.policy == 'waterfill',
            SINGLE_PASS=True, FIXED_PAIR=slot if self.slot_config.policy == 'fixed2' else -1,
            node_updates=self._node_templates[slot] if self.empty_node_update else None,
            node_updates_ready=self._node_updates_ready,
            UPDATE_EMPTY_NODES=self.empty_node_update,
            num_warps=4)

    def _pack_slot(self, lane_x, lane_scales, slot):
        if self.slot_config.policy != 'fixed2':
            return self._pack(lane_x, lane_scales)
        # Same two-source source-major grid and row arithmetic as FG. Narrow
        # native tensors/maps on the host; no eight-source empty CTA inflation.
        x, scales = lane_x.narrow(0, 2 * slot, 2), lane_scales.narrow(0, 2 * slot, 2)
        starts = self.starts.narrow(0, 2 * slot, 2)
        destinations = self.destinations.narrow(0, 2 * slot, 2)
        counts = self.counts.narrow(0, 2 * slot, 2)
        _remap_rank_merged_rows_kernel[(2 * 32, triton.cdiv(self.hidden, 256))](
            x, self.x, starts, destinations, counts, self.x, self.x, scales, self.scales, x,
            source_lane_stride=x.stride(0), source_row_stride=x.stride(1), source_col_stride=x.stride(2),
            destination_lane_stride=0, destination_row_stride=self.x.stride(0), destination_col_stride=1,
            route_lane_stride=0, route_row_stride=0, num_experts=32, num_cols=self.hidden,
            REVERSE=False, APPLY_ROUTE_WEIGHT=False, WRITE_ROW_MAP=False,
            lane_capacity=self.lane_capacity, BLOCK_M=32, BLOCK_N=256,
            FUSE_FP8_SCALES=True, scale_lane_stride=scales.stride(0), scale_row_stride=scales.stride(1),
            scale_col_stride=scales.stride(2), destination_scale_col_stride=self.scales.stride(1), num_warps=4)

    def _scatter_slot(self, output, route_weights, slot, *, prepare_only=False):
        if self.slot_scatter_mode != "legacy":
            if (not getattr(self, "parallel_retire", False) or self.num_sources not in (4, 8)
                    or self.slot_config.policy != "waterfill"
                    or (self.empty_node_update and self.slot_scatter_mode != "mapped")):
                raise ValueError("sparse/mapped scatter requires waterfill with parallel slot retirement")
            mapped = self.slot_scatter_mode == "mapped"
            dest = self.stable_row_map if mapped else output
            stride = self.stable_slot_stride if mapped else 0
            if mapped and (dest.device != output.device or dest.dtype != torch.int32
                           or tuple(dest.shape) != (self.num_sources, self.lane_capacity)
                           or not dest.is_contiguous() or stride < self.config.batch_capacity
                           or self.slot_config.slots * stride > 2**31):
                raise ValueError("mapped scatter requires an int32 lane-row map and addressable per-slot W2 storage")
            # A source/expert pair owns all its output rows. In mapped mode no
            # hidden-dimension work or weighted BF16 payload write is needed.
            grid = (self.num_sources * self.num_experts, 1 if mapped else triton.cdiv(self.hidden, 1024))
            args = (self.result, route_weights, dest, self.starts, self.destinations, self.counts)
            options = dict(EXPERTS=self.num_experts, COLS=self.hidden,
                           RESULT_ROW=self.result.stride(0), WEIGHT_LANE=route_weights.stride(0),
                           WEIGHT_ROW=route_weights.stride(1), OUT_LANE=dest.stride(0),
                           OUT_ROW=dest.stride(1), OUT_COL=0 if mapped else dest.stride(2),
                           MAP_ONLY=mapped, SLOT_BASE=slot * stride,
                           BLOCK_M=64 if mapped else 8, BLOCK_N=1024, num_warps=4)
            retire_args = (self.counts, self.completed_rows, self.completed_prefix, self.done,
                           self.retire_totals, self.retire_known, self.eos, self.error,
                           self.completed_sources, self.history_times, self.generation_value,
                           self.iterations, self.useful_iterations)
            retire_options = dict(SLOT=slot, SOURCES=self.num_sources, EXPERTS=self.num_experts,
                                  num_warps=4)
            if prepare_only:
                _slot_write_live_pairs.warmup(*args, grid=grid, **options)
                _slot_retire_after_write.warmup(*retire_args, grid=(1,), **retire_options)
            else:
                _slot_write_live_pairs[grid](*args, **options)
                _slot_retire_after_write[(1,)](*retire_args, **retire_options)
            return
        extra = dict(slot_psum_ptr=self.psum, full_batch_counts_ptr=self.counts, tickets_ptr=self.scatter_tickets, seen_ptr=self.seen,
            source_counts_ptr=self.source_counts, completed_ptr=self.completed_rows,
            prefix_ptr=self.completed_prefix, done_ptr=self.done, consumed_ptr=self.consumed,
            eos_ptr=self.eos, error_ptr=self.error, history_times_ptr=self.history_times,
            generation_ptr=self.generation_value, iterations_ptr=self.iterations,
            useful_ptr=self.useful_iterations, SLOT=slot,
            FINAL=slot == self.slot_config.slots - 1)
        if self.expert_remap:
            grid = (32 * 4, triton.cdiv(self.hidden, 256))
            fn = _slot_scatter_expert
            kwargs = dict(NATIVE_LANE_STRIDE=output.stride(0), NATIVE_ROW_STRIDE=output.stride(1),
                NATIVE_COL_STRIDE=output.stride(2), MERGED_ROW_STRIDE=self.result.stride(0),
                ROUTE_LANE_STRIDE=route_weights.stride(0), ROUTE_ROW_STRIDE=route_weights.stride(1),
                SCALE_LANE_STRIDE=0, SCALE_ROW_STRIDE=0, SCALE_COL_STRIDE=0,
                MERGED_SCALE_COL_STRIDE=0, SOURCES=8, EXPERTS=32, COLS=self.hidden,
                REVERSE=True, FUSE_SCALES=False, BLOCK_M=8, BLOCK_N=256, ROW_PARTS=4)
            args = (output, self.result, self.starts, self.destinations, self.counts, self.psum,
                    route_weights, self.result, self.result)
        else:
            pair = self.slot_config.policy == 'fixed2'
            starts, destinations, counts = self.starts, self.destinations, self.counts
            if pair:
                output = output.narrow(0, 2 * slot, 2)
                route_weights = route_weights.narrow(0, 2 * slot, 2)
                starts = starts.narrow(0, 2 * slot, 2)
                destinations = destinations.narrow(0, 2 * slot, 2)
                counts = counts.narrow(0, 2 * slot, 2)
            grid = ((2 if pair else self.num_sources) * self.num_experts, triton.cdiv(self.hidden, 256))
            fn = _slot_scatter_source
            kwargs = dict(source_lane_stride=0, source_row_stride=self.result.stride(0), source_col_stride=1,
                destination_lane_stride=output.stride(0), destination_row_stride=output.stride(1),
                destination_col_stride=output.stride(2), route_lane_stride=route_weights.stride(0),
                route_row_stride=route_weights.stride(1), num_experts=self.num_experts, num_cols=self.hidden,
                num_sources=self.num_sources,
                REVERSE=True, APPLY_ROUTE_WEIGHT=True, WRITE_ROW_MAP=False,
                lane_capacity=self.lane_capacity, BLOCK_M=8, BLOCK_N=256)
            args = (self.result, output, starts, destinations, counts,
                    route_weights, self.result, self.result, self.result, self.result)
        kwargs.update(extra, CTAS=grid[0] * grid[1], num_warps=4)
        if getattr(self, 'parallel_retire', False):
            kwargs.update(completed_sources_ptr=self.completed_sources,
                retire_totals_ptr=self.retire_totals, retire_known_ptr=self.retire_known,
                PARALLEL=True)
        if prepare_only:
            fn.warmup(*args, grid=grid, **kwargs)
        else:
            fn[grid](*args, **kwargs)

    def prepare(self, lane_x, lane_scales, lane_weights, lane_output, native_psum, ready,
                *, generation, weights, swiglu_limit=10.0, token_owner=None, dispatch=None,
                execute=True, event_streams=None, completion_stream=None):
        tensors = (lane_x, lane_scales, lane_weights, lane_output, native_psum, ready)
        self._validate(*tensors)
        if token_owner is None or dispatch is None or not token_owner.source_parallel_return:
            raise ValueError('finite slots require native classic-return ownership')
        if ready.cpu().tolist() != [generation] * self.num_sources:
            raise ValueError('cold slot preparation requires all native sources published')
        self._prepare_control_storage(token_owner)
        if self.empty_node_update:
            from sglang.srt.layers.moe.async_ffn_kernels.row_slot_nodes import row_slot_nodes_module
            node_module = row_slot_nodes_module()
            self._node_templates = torch.empty((self.slot_config.slots, 2, 5, 40),
                                               dtype=torch.uint8, device=self.device)
            self._node_updates_ready = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.initialized.record(torch.cuda.current_stream(self.device))
        self.token_owner = token_owner
        self.stream.wait_event(self.initialized)
        # _finish_source_parallel uses these hardware-wait/certificate entry
        # points. Loading its JIT module after future ingress waits are queued
        # can synchronize the driver while producers still need CPU progress.
        row_graph_module()
        module = row_slots_module()
        if not self.notifications:
            device = self.device.index if self.device.index is not None else torch.cuda.current_device()
            self.notifications = int(module.create(device, self.stream.cuda_stream))
        token_owner.prepare_graph_return(dispatch, self, lane_output)
        original_sms = deep_gemm.get_num_sms()
        deep_gemm.set_num_sms(self.num_sms)
        try:
            # Compile every specialization before capture. Never write shared
            # lane output in cold warmup; another bank may still be returning.
            for slot in range(self.slot_config.slots):
                with torch.cuda.stream(self.stream):
                    self._reset_loop(generation)
                    self._plan_slot(native_psum, ready, slot)
                    self._pack_slot(lane_x, lane_scales, slot)
                    self._compute(weights, swiglu_limit)
                    self._scatter_slot(lane_output, lane_weights, slot, prepare_only=True)
            self.stream.synchronize()
            if self.error.item():
                raise RuntimeError('slot cold preparation failed capacity/metadata validation')
            graphs = []
            for slot in range(self.slot_config.slots):
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(graph, stream=self.stream):
                    self._plan_slot(native_psum, ready, slot)
                    self._pack_slot(lane_x, lane_scales, slot)
                    self._compute(weights, swiglu_limit)
                    self._scatter_slot(lane_output, lane_weights, slot)
                if self.empty_node_update:
                    host_templates = torch.empty((2, 5, 40), dtype=torch.uint8, device='cpu')
                    node_module.configure(graph.raw_cuda_graph(), host_templates)
                    with torch.cuda.stream(self.stream):
                        self._node_templates[slot].copy_(host_templates)
                graph.instantiate()
                if self.empty_node_update:
                    node_module.upload(graph.raw_cuda_graph_exec(), self.stream.cuda_stream)
                graphs.append(graph)
            if self.empty_node_update:
                with torch.cuda.stream(self.stream):
                    self._node_updates_ready.fill_(1)
                    self.initialized.record(self.stream)
                # Sole cold setup barrier. No graph update/copy/upload in submit.
                self.stream.synchronize()
            self.slot_graphs = tuple(graphs)
            self.loop_signature = self._signature(tensors, weights, swiglu_limit)
            self.loop_inputs = (*tensors, *weights)
            self.prepared = True
            if execute:
                return self.submit(*tensors, generation=generation, weights=weights,
                    swiglu_limit=swiglu_limit, event_streams=event_streams,
                    completion_stream=completion_stream, setup=True)
        finally:
            deep_gemm.set_num_sms(original_sms)

    def prepare_variant(self, dispatch, lane_output, weights, token_owner, swiglu_limit=10.0):
        tensors = (dispatch.x, dispatch.sf, dispatch.route_weights, lane_output,
                   dispatch.expert_psum, dispatch.pack_done_seq)
        key = self._signature(tensors, weights, swiglu_limit)
        if key not in self.slot_variants:
            if self.last_completed is not None:
                if self._reuse_after is None or token_owner.reuse_after is None:
                    raise RuntimeError('old private output and native reader fences required')
                self._reuse_after.synchronize()
                token_owner.reuse_after.synchronize()
            self.prepare(*tensors, generation=dispatch.generation, weights=weights,
                swiglu_limit=swiglu_limit, token_owner=token_owner, dispatch=dispatch, execute=False)
            self.slot_variants[key] = (self.slot_graphs, self.loop_inputs)
            self.slot_node_variants[key] = (self._node_templates, self._node_updates_ready)
        self.slot_graphs, self.loop_inputs = self.slot_variants[key]
        self._node_templates, self._node_updates_ready = self.slot_node_variants[key]
        self.loop_signature, self.prepared = key, True

    def activate_variant(self, dispatch, lane_output, weights, swiglu_limit=10.0):
        tensors = (dispatch.x, dispatch.sf, dispatch.route_weights, lane_output,
                   dispatch.expert_psum, dispatch.pack_done_seq)
        key = self._signature(tensors, weights, swiglu_limit)
        if key not in self.slot_variants:
            raise RuntimeError('warm this exact finite-slot variant before submission')
        self.slot_graphs, self.loop_inputs = self.slot_variants[key]
        self._node_templates, self._node_updates_ready = self.slot_node_variants[key]
        self.loop_signature = key

    def submit(self, lane_x, lane_scales, lane_weights, lane_output, native_psum, ready,
               *, generation, weights, swiglu_limit=10.0, setup=False,
               event_streams=None, completion_stream=None):
        tensors = (lane_x, lane_scales, lane_weights, lane_output, native_psum, ready)
        self._validate(*tensors)
        if not self.prepared or self.loop_signature != self._signature(tensors, weights, swiglu_limit):
            raise RuntimeError('prepare exact stable-pointer finite-slot graphs')
        if not self.submitted_generation < generation < (1 << 63):
            raise ValueError('generation must advance monotonically')
        if self.last_completed is not None and self._reuse_after is None:
            raise RuntimeError('old bank/private-reader retirement fence required')
        if self._generation_gate is None and not setup:
            raise RuntimeError('local dispatch gate must precede every live slot')
        if event_streams is None or len(event_streams) != 8 or completion_stream is None:
            raise ValueError('eight notice/return streams and a drain stream required')
        ids = [stream.cuda_stream for stream in event_streams]
        if len(set(ids + [self.stream.cuda_stream, completion_stream.cuda_stream])) != 10:
            raise ValueError('notice, slot producer and drain streams must be distinct')
        if self._event_stream_ids is None:
            self._event_stream_ids = torch.tensor(ids, dtype=torch.int64, device='cpu')
        elif self._event_stream_ids.tolist() != ids:
            raise ValueError('cannot reassign live notice streams')
        self.stream.wait_event(self.initialized)
        if self._reuse_after is not None:
            self.stream.wait_event(self._reuse_after)
        self._reuse_after = None
        with torch.cuda.stream(self.stream):
            self._reset_loop(generation)
        module = row_slots_module()
        module.begin(self.notifications, generation, ready, self._event_stream_ids,
                     self.arrivals, self.source_notices)
        # begin() recorded reset_done and queued all ingress notices before
        # this gate. Only real claim/pack/GEMM waits for local dispatch/publish.
        if self._generation_gate is not None:
            self.stream.wait_event(self._generation_gate)
        self._generation_gate = None
        for slot, graph in enumerate(self.slot_graphs):
            if self.slot_config.policy == 'fixed2':
                module.wait_pair(self.notifications, self.source_notices, slot, generation)
            else:
                module.wait_arrivals(self.notifications, self.arrivals, slot + 1)
            # An ordinary straight graph: plan, pack, GG13, act, GG2, scatter+retire.
            with torch.cuda.stream(self.stream):
                graph.replay()
        module.end(self.notifications)
        module.wait_queue(self.notifications, completion_stream.cuda_stream)
        completed = torch.cuda.Event()
        completed.record(completion_stream)
        self.last_completed, self.completion_stream = completed, completion_stream
        self.submitted_generation = generation
        for tensor in (*self.loop_inputs, *(v for v in vars(self).values() if isinstance(v, torch.Tensor))):
            if tensor.is_cuda:
                tensor.record_stream(self.stream)
                tensor.record_stream(completion_stream)
        return RowTaskRun(lane_output, self.done, completed, self)

    def audit_after_completion(self):
        if self.last_completed is None:
            raise RuntimeError('finite slots not submitted')
        self.last_completed.synchronize()
        return dict(error=self.error.item(), eos=self.eos.item(),
            seen=self.seen.cpu().tolist(), source_order=self.order.cpu().tolist(),
            source_counts=self.source_counts.cpu().tolist(), completed_rows=self.completed_rows.cpu().tolist(),
            completed_prefix=self.completed_prefix.cpu().tolist(), done=self.done.cpu().tolist(),
            iterations=self.iterations.item(), useful_iterations=self.useful_iterations.item(),
            executed_ffn_batches=self.useful_iterations.item(),
            batch_counts=self.history_counts.cpu().tolist(), batch_times_ns=self.history_times.cpu().tolist(),
            row_slots=True, slot_policy=self.slot_config.policy, slots=self.slot_config.slots,
            arrivals=self.arrivals.item(), source_notices=self.source_notices.cpu().tolist(),
            scatter_tickets=self.scatter_tickets.cpu().tolist(), scratch_rows=self.config.batch_capacity,
            expert_remap=self.expert_remap, source_parallel_return=True,
            conditional_nodes=0, root_claim_set_task_repeat=0,
            expected_control_kernel_submissions=self.num_sources + self.slot_config.slots,
            reset_kernel_submissions=0,
            reset_memset_submissions=1, reset_generation_write_submissions=1,
            control_reset_bytes=self.control_storage.numel(),
            scope='drained control audit; real GPU byte equality and timing require independent proof')

    def destroy_after_drain(self):
        if self.last_completed is not None:
            self.last_completed.synchronize()
        if self._reuse_after is not None:
            self._reuse_after.synchronize()
        if self.notifications:
            row_slots_module().destroy(self.notifications)
            self.notifications = 0
        self.slot_variants.clear()
        self.slot_graphs = ()

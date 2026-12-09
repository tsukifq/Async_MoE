"""Default-off multi-stream slots; contexts are shared, bank state is private."""
from contextlib import contextmanager
from types import SimpleNamespace
import torch
import triton
import deep_gemm
from cuda.bindings import driver as cuda

from sglang.jit_kernel.dsv4.row_slots import row_slots_module
from sglang.jit_kernel.dsv4.row_graph import row_graph_module
from .deepep_row_slots import RowSlotsWorkspace
from .deepep_row_tasks import RowTaskRun
from .deepep_row_multistream_plan import _plan_slot_parallel
from .deepep_row_multistream_reference import (
    DESCRIPTOR_FIELDS, SCRATCH_FIELDS, SCRATCH_VIEWS, slot_contexts, slot_streams)
from .deepep_row_slot_storage import CONTROL_FIELDS, ControlField, control_layout


def wait64(tensor, index, threshold, stream):
    if tensor.dtype != torch.int64 or tensor.ndim != 1 or threshold < 0:
        raise ValueError('hardware wait requires int64 vector and nonnegative threshold')
    if not 0 <= index < tensor.numel():
        raise ValueError('hardware wait index out of bounds')
    status = cuda.cuStreamWaitValue64(cuda.CUstream(stream.cuda_stream),
        cuda.CUdeviceptr(tensor.data_ptr() + index * tensor.stride(0) * tensor.element_size()),
        threshold, int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ))
    if status[0] != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError('slot hardware wait failed: ' + str(status))


class RowMultiSlotsWorkspace(RowSlotsWorkspace):
    def __init__(self, config, *, shared_contexts, **kwargs):
        self.stream_count = slot_streams()
        super().__init__(config, shared_scratch=shared_contexts.contexts[0].scratch, **kwargs)
        self.context_assignment = slot_contexts(self.slot_config.policy, self.stream_count, self.num_sources)
        self.shared_contexts = shared_contexts
        self.contexts = shared_contexts.contexts[:self.stream_count]
        if self.slot_config.policy != "waterfill" and (self.num_sources, self.num_experts) != (8, 32):
            raise ValueError("new geometry is qualified only for waterfill")
        self.parallel_retire = True
        self.plan_seq = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.completed_sources = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.retire_totals = torch.empty((self.num_sources,), dtype=torch.int32, device=self.device)
        self.retire_known = torch.empty((self.num_sources,), dtype=torch.int32, device=self.device)
        from sglang.srt.environ import envs
        self.descriptor_fields = DESCRIPTOR_FIELDS
        if envs.SGLANG_USE_ASYNC_WORK_LEDGER.get() in ('raw', 'stage', 'nomove', 'rawopt'):
            self.ledger_task = torch.zeros(1, dtype=torch.int64, device=self.device)
            self.descriptor_fields += ('ledger_task',)
        self._ledger = None
        self._ledger_slot = None
        self.descriptors = []
        for index in range(self.stream_count):
            if index == 0:
                descriptor = SimpleNamespace(**{n: getattr(self, n) for n in self.descriptor_fields})
            else:
                descriptor = SimpleNamespace(**{n: (torch.zeros_like(getattr(self, n)) if n == "ledger_task" else torch.empty_like(getattr(self, n))) for n in self.descriptor_fields})
            self.descriptors.append(descriptor)
        self.reset_done = torch.cuda.Event()
        self.context_done = tuple(torch.cuda.Event() for _ in self.contexts)
        self.initialized.record(torch.cuda.current_stream(self.device))

    @contextmanager
    def _bind(self, index):
        names = self.descriptor_fields + SCRATCH_FIELDS + SCRATCH_VIEWS
        previous = {name: getattr(self, name) for name in names}
        self.contexts[index].scratch.bind(self, rows=self.config.batch_capacity,
            device=self.device, hidden=self.hidden, intermediate=self.intermediate)
        for name in self.descriptor_fields:
            setattr(self, name, getattr(self.descriptors[index], name))
        try:
            yield
        finally:
            for name, value in previous.items():
                setattr(self, name, value)

    def _prepare_control_storage(self, token_owner):
        if self.control_storage is not None:
            if self._control_owner is not token_owner:
                raise RuntimeError('a control bank cannot change its token owner')
            return
        owners = {'row': self, 'token': token_owner}
        original = [getattr(owners[o], n) for o, n in CONTROL_FIELDS]
        if any(t.device != self.device or not t.is_contiguous() or t.dtype not in (torch.int32, torch.int64)
               for t in original):
            raise ValueError('contiguous device-private integer reset state required')
        if (self.plan_seq.shape != (1,) or self.plan_seq.dtype != torch.int64 or
                self.completed_sources.shape != (1,) or self.completed_sources.dtype != torch.int32):
            raise ValueError('exact int64 plan sequence and int32 completion count required')
        specs = [(o, n, tuple(t.shape), t.element_size())
                 for (o, n), t in zip(CONTROL_FIELDS, original)]
        layout, size = control_layout(specs)
        layout = list(layout)
        for name in ('plan_seq', 'completed_sources'):
            tensor = getattr(self, name)
            size = (size + 7) // 8 * 8
            layout.append(ControlField('row', name, tuple(tensor.shape), tensor.element_size(),
                                       size, tensor.numel() * tensor.element_size()))
            original.append(tensor)
            size += layout[-1].nbytes
        storage = torch.empty(((size + 7) // 8 * 8,), dtype=torch.uint8, device=self.device)
        for field, tensor in zip(layout, original):
            view = storage.narrow(0, field.offset, field.nbytes).view(tensor.dtype).view(field.shape)
            setattr(owners[field.owner], field.name, view)
        self.control_storage, self._control_owner = storage, token_owner
        self.control_layout = tuple(layout)
        self.initialized.record(torch.cuda.current_stream(self.device))

    def _parallel_plan(self, native_psum, ready, slot, *, prepare_only=False):
        args = (native_psum, ready, self.seen, self.order, self.times,
            self.source_starts, self.source_counts, self.consumed,
            self.starts, self.counts, self.destinations, self.psum, self.error,
            self.history_counts, self.history_times, self.generation_value,
            self.plan_seq, self.retire_totals, self.retire_known)
        options = dict(PSUM_STRIDE=native_psum.stride(0), READY_STRIDE=ready.stride(0),
            CAP_ROWS=self.config.task_cap_rows, LANE_CAPACITY=self.lane_capacity,
            SLOT=slot, FIXED_PAIR=slot if self.slot_config.policy == 'fixed2' else -1,
            FINAL=slot == self.slot_config.slots - 1,
            W=self.num_sources, E=self.num_experts, EPAD=triton.next_power_of_2(self.num_experts),
            node_updates=self._node_templates[slot] if self.empty_node_update else None,
            node_updates_ready=self._node_updates_ready,
            UPDATE_EMPTY_NODES=self.empty_node_update, num_warps=4)
        if prepare_only:
            _plan_slot_parallel.warmup(*args, grid=(1,), **options)
        else:
            _plan_slot_parallel[(1,)](*args, **options)

    def prepare(self, lane_x, lane_scales, lane_weights, lane_output, native_psum, ready,
                *, generation, weights, swiglu_limit=10.0, token_owner=None, dispatch=None,
                execute=True, event_streams=None, completion_stream=None):
        from sglang.srt.environ import envs
        if envs.SGLANG_USE_ASYNC_WORK_LEDGER.get() in ('raw', 'stage', 'nomove', 'rawopt'):
            from sglang.srt.runtime_context import get_resources
            self._ledger = get_resources().buffers['async_work_ledger']
            self._ledger_layer = dispatch.tailfetch_layer_id
        tensors = (lane_x, lane_scales, lane_weights, lane_output, native_psum, ready)
        self._validate(*tensors)
        if token_owner is None or dispatch is None or not token_owner.source_parallel_return:
            raise ValueError('multistream slots require native classic-return ownership')
        if ready.cpu().tolist() != [generation] * self.num_sources:
            raise ValueError('cold preparation requires all native sources published')
        self.shared_contexts.drain_for_cold()
        self._prepare_control_storage(token_owner)
        self.token_owner = token_owner
        if self.empty_node_update:
            from sglang.jit_kernel.dsv4.row_slot_nodes import row_slot_nodes_module
            node_module = row_slot_nodes_module()
            self._node_templates = torch.empty((self.slot_config.slots, 2, 5, 40),
                                               dtype=torch.uint8, device=self.device)
            self._node_updates_ready = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.initialized.record(torch.cuda.current_stream(self.device))
        row_graph_module()
        module = row_slots_module()
        self.stream.wait_event(self.initialized)
        if not self.notifications:
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            self.notifications = int(module.create(index, self.stream.cuda_stream))
        token_owner.prepare_graph_return(dispatch, self, lane_output)
        original_sms = deep_gemm.get_num_sms()
        deep_gemm.set_num_sms(self.num_sms)
        try:
            for slot, index in enumerate(self.context_assignment):
                context = self.contexts[index]
                context.stream.wait_event(self.initialized)
                context.stream.wait_event(self.shared_contexts.initialized)
                with torch.cuda.stream(self.stream):
                    self._reset_loop(generation)
                    self.reset_done.record(self.stream)
                context.stream.wait_event(self.reset_done)
                with self._bind(index), torch.cuda.stream(context.stream):
                    # Fill real maps for safe eager GEMM warmup with the old
                    # serial planner; compile the sequenced planner without
                    # executing it against a freshly-zeroed k>0 sequence.
                    if (self.num_sources, self.num_experts) == (8, 32):
                        RowSlotsWorkspace._plan_slot(self, native_psum, ready, slot)
                    else:
                        self._parallel_plan(native_psum, ready, 0)
                    self._parallel_plan(native_psum, ready, slot, prepare_only=True)
                    self._pack_slot(lane_x, lane_scales, slot)
                    self._compute(weights, swiglu_limit)
                    self._scatter_slot(lane_output, lane_weights, slot, prepare_only=True)
                # Cold-only; no later reset can race this warmup metadata.
                context.stream.synchronize()
            if self.error.item():
                raise RuntimeError('multistream cold metadata/capacity validation failed')
            graphs = []
            for slot, index in enumerate(self.context_assignment):
                context = self.contexts[index]
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                self._ledger_slot = slot
                with self._bind(index), torch.cuda.graph(graph, stream=context.stream):
                    self._parallel_plan(native_psum, ready, slot)
                    self._pack_slot(lane_x, lane_scales, slot)
                    self._compute(weights, swiglu_limit)
                    self._scatter_slot(lane_output, lane_weights, slot)
                    if self._ledger is not None:
                        self._ledger.publish(self, self._ledger_layer, slot, 2)
                self._ledger_slot = None
                if self.empty_node_update:
                    host = torch.empty((2, 5, 40), dtype=torch.uint8, device='cpu')
                    node_module.configure(graph.raw_cuda_graph(), host)
                    with torch.cuda.stream(context.stream):
                        self._node_templates[slot].copy_(host)
                graph.instantiate()
                if self.empty_node_update:
                    node_module.upload(graph.raw_cuda_graph_exec(), context.stream.cuda_stream)
                graphs.append(graph)
            self.shared_contexts.drain_for_cold()
            if self.empty_node_update:
                with torch.cuda.stream(self.stream):
                    self._node_updates_ready.fill_(1)
                    self.initialized.record(self.stream)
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

    def submit(self, lane_x, lane_scales, lane_weights, lane_output, native_psum, ready,
               *, generation, weights, swiglu_limit=10.0, setup=False,
               event_streams=None, completion_stream=None):
        tensors = (lane_x, lane_scales, lane_weights, lane_output, native_psum, ready)
        self._validate(*tensors)
        if not self.prepared or self.loop_signature != self._signature(tensors, weights, swiglu_limit):
            raise RuntimeError('prepare exact multistream pointer variants')
        if not self.submitted_generation < generation < (1 << 63):
            raise ValueError('generation must advance monotonically')
        if self.last_completed is not None and self._reuse_after is None:
            raise RuntimeError('old bank/private-reader retirement fence required')
        if self._generation_gate is None and not setup:
            raise RuntimeError('local dispatch gate must precede every live slot')
        if event_streams is None or len(event_streams) != self.num_sources or completion_stream is None:
            raise ValueError('eight notice/return streams and a drain stream required')
        ids = [s.cuda_stream for s in event_streams]
        all_ids = ids + [self.stream.cuda_stream, completion_stream.cuda_stream] + [c.stream.cuda_stream for c in self.contexts]
        if len(set(all_ids)) != len(all_ids):
            raise ValueError('notice, bank reset, drain and context streams must be distinct')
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
        self.reset_done.record(self.stream)
        for context in self.contexts:
            context.stream.wait_event(self.shared_contexts.initialized)
            context.stream.wait_event(self.reset_done)
            if self._generation_gate is not None:
                context.stream.wait_event(self._generation_gate)
        self._generation_gate = None
        for slot, (graph, index) in enumerate(zip(self.slot_graphs, self.context_assignment)):
            context = self.contexts[index]
            if self.slot_config.policy == 'fixed2':
                wait64(self.source_notices, 2 * slot, generation, context.stream)
                wait64(self.source_notices, 2 * slot + 1, generation, context.stream)
            else:
                wait64(self.arrivals, 0, slot + 1, context.stream)
                if slot:
                    wait64(self.plan_seq, 0, slot, context.stream)
            with torch.cuda.stream(context.stream):
                graph.replay()
        for context, done in zip(self.contexts, self.context_done):
            done.record(context.stream)
            completion_stream.wait_event(done)
        module.end(self.notifications)
        module.wait_queue(self.notifications, completion_stream.cuda_stream)
        completed = torch.cuda.Event()
        completed.record(completion_stream)
        self.last_completed, self.completion_stream = completed, completion_stream
        self.submitted_generation = generation
        keep = list(self.loop_inputs) + [v for v in vars(self).values() if isinstance(v, torch.Tensor)]
        keep += [getattr(d, n) for d in self.descriptors for n in self.descriptor_fields]
        keep += [getattr(c.scratch, n) for c in self.contexts for n in SCRATCH_FIELDS]
        for tensor in keep:
            if tensor.is_cuda:
                for context in self.contexts:
                    tensor.record_stream(context.stream)
                tensor.record_stream(self.stream)
                tensor.record_stream(completion_stream)
        return RowTaskRun(lane_output, self.done, completed, self)

    def audit_after_completion(self):
        result = super().audit_after_completion()
        result.update(slot_streams=self.stream_count, context_assignment=list(self.context_assignment),
            shared_contexts=4, shared_scratch_bytes=self.shared_contexts.scratch_bytes,
            plan_seq=self.plan_seq.item(), completed_sources=self.completed_sources.item(),
            parallel_retire=True, slot_history_index='static_slot', KV_capacity_qualified=False)
        return result

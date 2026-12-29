"""Conditional general row FFN with a parallel native token-return branch.

The sole source reducer runs on the serving stream, while the graph continues
local FFN/return work. Arithmetic and whole-source ACK boundaries remain native.
"""
import os

import torch

from async_moe.geometry import GEOMETRIES

from .deepep_streaming import DeepEPStreamingLayerResult, _require_per_lane_release
from .deepep_token_combine import TokenCombineWorkspace
from .deepep_source_retire_kernels import _snapshot_metadata, _certify_source
from . import deepep_local_copy_wait


class RowTokenLoopWorkspace(TokenCombineWorkspace):
    def __init__(self, *, adaptive_source_tokens=False, num_experts=32, **kwargs):
        self.adaptive_source_tokens = bool(adaptive_source_tokens)
        self.fast_returns = os.environ.get("ASYNCEP_FAST_C") == "1"
        self._fast_lane_ids = None
        self.mapped_return_weights = None
        self.prefolded_return = False
        self.nonresident = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_NONRESIDENT', '0') == '1'
        local_dispatch_first = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_LOCAL_DISPATCH_FIRST', '1')
        if local_dispatch_first not in ('0', '1'):
            raise ValueError('ROW_LOCAL_DISPATCH_FIRST must be 0 or 1')
        # This executor is already default-off. Keep 0 only for the diagnostic
        # control which reproduces GEMM overtaking its own source dispatch.
        self.local_dispatch_first = local_dispatch_first == '1'
        self.own_copy_first = deepep_local_copy_wait.enabled()
        if self.own_copy_first and not self.local_dispatch_first:
            raise ValueError('Own-copy control requires own-send/publish protection')
        self.source_parallel_return = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_SOURCE_PARALLEL_RETURN', '0') == '1'
        if self.source_parallel_return and os.getenv('EP_STREAMING_TOKEN_EOS_ONLY', '0') != '0':
            raise ValueError('source-parallel classic return cannot be combined with token EOS-only')
        if self.nonresident and os.getenv('EP_STREAMING_TOKEN_NONRESIDENT', '0') not in ('1', '2'):
            raise ValueError('nonresident row adapter requires its private native dispatcher')
        super().__init__(batch_returns=True, **kwargs)
        self.fresh_reduce_output = (
            (self.num_sources, num_experts) in GEOMETRIES and self.fast_returns
            and self.source_parallel_return and os.getenv("EP_STREAMING_FRESH_REDUCE") == "1"
        )
        self.metadata_snapshot = torch.empty((self.num_sources * self.metadata_capacity, 8), dtype=torch.int32, device=self.device)
        self.control_snapshot = torch.empty((self.num_sources, num_experts + 2), dtype=torch.int32, device=self.device)
        self.snapshot_ready = torch.zeros((self.num_sources,), dtype=torch.int64, device=self.device)
        self.return_complete = torch.zeros((self.num_sources,), dtype=torch.int64, device=self.device)
        self.snapshot_error = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.active_source_tokens = self.source_tokens
        self.initialized.record(torch.cuda.current_stream(self.device))

    def _source_views(self, dispatch):
        tokens = dispatch.source_topk_idx.size(0)
        if tokens > self.source_tokens or (not self.adaptive_source_tokens and tokens != self.source_tokens):
            raise ValueError("source token count exceeds this exact capacity variant")
        return self.output.narrow(0,0,tokens), self.reduced.narrow(0,0,tokens)

    def _validate(self, dispatch, row_workspace, lane_output, streams):
        if (getattr(row_workspace, 'complete_own_in_batch', False)
                and row_workspace.own_source != dispatch.buffer.scaleup_rank_idx):
            raise ValueError('Own-source completion bank belongs to another native source')
        if not self.adaptive_source_tokens:
            return super()._validate(dispatch,row_workspace,lane_output,streams)
        self._source_views(dispatch)
        if (len(streams)!=self.num_sources or lane_output.shape != (*dispatch.route_weights.shape, self.hidden) or
            dispatch.x.device!=self.device or row_workspace.device!=self.device or
            dispatch.src_metadata.size(0)!=self.num_sources*self.metadata_capacity or dispatch.x.size(2)!=self.hidden):
            raise ValueError("prepare this exact native capacity/device/hidden variant")
        if not row_workspace.prepared or not hasattr(dispatch.buffer,"streaming_token_retire_source"):
            raise RuntimeError("prepare source-certified private native API before submission")

    def _snapshot(self, dispatch, row_workspace):
        psum = dispatch.expert_psum
        controls = psum.as_strided((8,34), psum.stride(), psum.storage_offset()-2)
        _snapshot_metadata[(8,)](
            dispatch.src_metadata, controls, dispatch.pack_done_seq,
            self.metadata_snapshot, self.control_snapshot, self.snapshot_ready,
            row_workspace.generation_value, self.snapshot_error,
            META=self.metadata_capacity, WIDTH=8, CONTROL_STRIDE=controls.stride(0),
            READY_STRIDE=dispatch.pack_done_seq.stride(0), BLOCK=256, num_warps=4)

    def _certify(self, row_workspace):
        _certify_source[(1,)](
            self.control_snapshot, self.snapshot_ready, self.returned,
            row_workspace.done, self.return_complete, row_workspace.generation_value,
            self.snapshot_error)

    def graph_return(self, dispatch, row_workspace, lane_output, *, prepare=False):
        if self.source_parallel_return:
            raise RuntimeError('source-parallel return must never be captured in the FFN graph')
        if not prepare:
            self._snapshot(dispatch, row_workspace)
        dispatch.buffer.streaming_token_return_all(
            lane_output, self.metadata_snapshot, row_workspace.completed_prefix,
            self.snapshot_ready, self.sent, self.returned, dispatch.generation,
            prepare_only=prepare, graph_generation=row_workspace.generation_value,
            owned_control=self.control_snapshot)
        if not prepare:
            self._certify(row_workspace)

    def _mapped_weights(self, dispatch):
        if self.prefolded_return:
            return None
        return self.mapped_return_weights if self.mapped_return_weights is not None else dispatch.route_weights

    def prepare_graph_return(self, dispatch, row_workspace, lane_output):
        if self.source_parallel_return:
            if not hasattr(dispatch.buffer, 'streaming_combine_reduce_into'):
                raise RuntimeError('source-parallel return requires cold/preallocated classic reduce API')
            metadata = dispatch.src_metadata.narrow(0, 0, self.metadata_capacity)
            if getattr(row_workspace, "stable_slot_output", None) is not None:
                dispatch.buffer.runtime.prepare_streaming_mapped_returns(
                    row_workspace.stable_slot_output, row_workspace.stable_row_map,
                    self._mapped_weights(dispatch), dispatch.src_metadata, dispatch.generation)
            else:
                dispatch.buffer.prepare_streaming_combine_return(lane_output[0], metadata, dispatch.generation)
            output, _ = self._source_views(dispatch)
            dispatch.buffer.streaming_combine_reduce_into(
                output, dispatch.source_topk_idx, dispatch.generation, prepare_only=True)
            return
        # Warm both Triton kernels and native variants before any future wait.
        self._snapshot(dispatch, row_workspace)
        self._certify(row_workspace)
        self.graph_return(dispatch, row_workspace, lane_output, prepare=True)
        metadata = dispatch.src_metadata.narrow(0, 0, self.metadata_capacity)
        dispatch.buffer.prepare_streaming_combine_return(lane_output[0], metadata, dispatch.generation)
        output, reduced = self._source_views(dispatch)
        if self.nonresident:
            dispatch.buffer.streaming_token_reduce_nonresident(
                output, dispatch.source_topk_idx, reduced, dispatch.generation, prepare_only=True)
        else:
            dispatch.buffer.streaming_token_reduce(
                output, dispatch.source_topk_idx, reduced, dispatch.generation, prepare_only=True)
        # Cold setup has no future-dependent payload waits. Drain the warm
        # snapshot writers before capture/reset on the graph stream.
        torch.cuda.current_stream(self.device).synchronize()

    def prepare(self, dispatch, row_workspace, lane_output, weights, *, streams,
                drain_stream, swiglu_limit=10.0):
        if dispatch.pack_done_seq.cpu().tolist() != [dispatch.generation] * 8:
            raise ValueError("prepare requires all source publications complete")
        run = row_workspace.prepare(
            dispatch.x, dispatch.sf, dispatch.route_weights, lane_output,
            dispatch.expert_psum, dispatch.pack_done_seq, generation=dispatch.generation,
            weights=weights, swiglu_limit=swiglu_limit, token_owner=self, dispatch=dispatch,
            event_streams=streams, completion_stream=drain_stream)
        self.prepared = True
        self.last_generation = dispatch.generation
        return self._finish(dispatch, row_workspace, lane_output, run,
                            streams=streams, drain_stream=drain_stream)

    def submit(self, dispatch, row_workspace, lane_output, weights, *, streams,
               drain_stream, swiglu_limit=10.0):
        self._validate(dispatch, row_workspace, lane_output, streams)
        if not self.prepared or row_workspace.token_owner is not self:
            raise RuntimeError("prepare this exact row/token conditional loop")
        if dispatch.generation <= self.last_generation or self.reuse_after is None:
            raise RuntimeError("advance generation after output consumer and native epoch retirement")
        hoist = getattr(row_workspace, 'hoist_prologue', False)
        if hoist and not self.local_dispatch_first:
            raise ValueError('hoisted slots/loops require local dispatch protection')
        if self.local_dispatch_first and not hoist:
            if dispatch.transport_event is None:
                raise RuntimeError('local dispatch completion event required before row compute')
            # In the exported-lane native path this event follows only this
            # source's send/publish on comm_stream, without the bulk receive
            # epilogue or any all-source join. Host submission order across
            # streams is insufficient: already-arrived remote rows could
            # otherwise start a persistent GEMM while local attention is
            # still running, and delay the later-ready local dispatch grid.
            # Queue a GPU dependency before reset/graph launch; never block
            # the host or wait for other sources' pack_done notifications.
            with torch.cuda.stream(row_workspace.stream):
                dispatch.transport_event.current_stream_wait()
        row_workspace.stream.wait_event(self.reuse_after)
        torch.cuda.current_stream(self.device).wait_event(self.reuse_after)
        if self.own_copy_first and not hoist:
            # The old bank and its private output consumer are already
            # fenced. Only this rank's own input payload must be ready before
            # the new planner/packing/GEMM; other sources may arrive later.
            deepep_local_copy_wait.enqueue(dispatch, row_workspace.stream)
        if hoist:
            if dispatch.transport_event is None:
                raise RuntimeError('local dispatch completion event required for hoisted compute')
            # Only this small gate is recorded on the serving stream. The
            # private bank resets and launches ingress notices independently
            # before waiting for it. A CPU lead is never treated as readiness.
            gate_stream = torch.cuda.current_stream(self.device)
            dispatch.transport_event.current_stream_wait()
            if self.own_copy_first:
                deepep_local_copy_wait.enqueue(dispatch, gate_stream)
            gate = torch.cuda.Event()
            gate.record(gate_stream)
            row_workspace._generation_gate = gate
        self.reuse_after = None
        self.last_generation = dispatch.generation
        slot = getattr(dispatch, "single_slot", None)
        if slot is not None:
            run = slot.compute(row_workspace, dispatch, lane_output, drain_stream)
        else:
            run = row_workspace.submit(
                dispatch.x, dispatch.sf, dispatch.route_weights, lane_output,
                dispatch.expert_psum, dispatch.pack_done_seq,
                generation=dispatch.generation, weights=weights, swiglu_limit=swiglu_limit,
                event_streams=streams, completion_stream=drain_stream)
        return self._finish(dispatch, row_workspace, lane_output, run,
                            streams=streams, drain_stream=drain_stream)

    def _finish(self, dispatch, row_workspace, lane_output, run, *, streams, drain_stream):
        if self.source_parallel_return:
            return self._finish_source_parallel(
                dispatch, row_workspace, lane_output, run, streams=streams, drain_stream=drain_stream)
        source_stream = torch.cuda.current_stream(self.device)
        source_stream.wait_event(self.initialized)
        # All graph producers have been submitted. Do not depend on whole
        # graph completion: source reduce may consume tokens during later FFN.
        output, reduced = self._source_views(dispatch)
        self.active_source_tokens = dispatch.source_topk_idx.size(0)
        if self.nonresident:
            source_ready = dispatch.buffer.streaming_token_reduce_nonresident(
                output, dispatch.source_topk_idx, reduced, dispatch.generation)
        else:
            source_ready = dispatch.buffer.streaming_token_reduce(
                output, dispatch.source_topk_idx, reduced, dispatch.generation)
        release = _require_per_lane_release(dispatch.buffer)
        returns = []
        # Graph producer is already enqueued. Each lane waits solely on its
        # own reader-complete certificate, with no whole-graph join here.
        for lane, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                dispatch.buffer.streaming_token_retire_source(
                    self.return_complete, lane, dispatch.generation)
                release(lane, dispatch.generation)
                returned = torch.cuda.Event()
                returned.record(stream)
                returns.append(returned)
        with torch.cuda.stream(drain_stream):
            source_ready.current_stream_wait()
            for returned in returns:
                drain_stream.wait_event(returned)
            drain_stream.wait_event(run.completed)
            dispatch.transport_event.current_stream_wait()
            dispatch.buffer.release_streaming_lane_view()
            epoch = torch.cuda.Event()
            epoch.record(drain_stream)
        row_workspace.retire_after(epoch)
        for tensor in (self.sent, self.returned, self.reduced, self.output, self.metadata_snapshot,
                       self.control_snapshot, self.snapshot_ready, self.return_complete, self.snapshot_error):
            for stream in (row_workspace.stream, source_stream, *streams, drain_stream):
                tensor.record_stream(stream)
        run.return_owner = self
        return DeepEPStreamingLayerResult(
            output=output, source_ready=source_ready, source_stream=source_stream,
            epoch_drained=epoch, lane_return_done=tuple(returns), dispatch=dispatch), run

    def _finish_source_parallel(self, dispatch, row_workspace, lane_output, run,
                                *, streams, drain_stream):
        from sglang.srt.layers.moe.async_ffn_kernels.row_graph import row_graph_module
        module = row_graph_module()
        source_stream = torch.cuda.current_stream(self.device)
        source_stream.wait_event(self.initialized)
        output, _ = self._source_views(dispatch)
        self.active_source_tokens = dispatch.source_topk_idx.size(0)
        mapped = getattr(row_workspace, "stable_slot_output", None) is not None
        native_returns = self.fast_returns and (mapped or self.num_sources == 4)
        if native_returns:
            if self._fast_lane_ids is None:
                self._fast_lane_ids = tuple(s.cuda_stream for s in streams)
            if mapped:
                row_map, done = row_workspace.stable_row_map, row_workspace.done
                slot = getattr(dispatch, "single_slot", None)
                if slot is not None:
                    # Empty lanes still ACK their own native publication. Only
                    # the active lane reads W2 and must wait for its graph.
                    streams[slot.source].wait_event(run.completed)
                    row_map, done = dispatch.route_to_token, dispatch.pack_done_seq
                returns = dispatch.buffer.runtime.streaming_submit_mapped_returns(
                    row_workspace.stable_slot_output, row_map,
                    self._mapped_weights(dispatch), dispatch.src_metadata, done,
                    self.return_complete, self._fast_lane_ids, dispatch.generation)
                # Join only local readers here. Source-side reduction can proceed independently.
                for returned in (dict.fromkeys(returns) if slot is not None else returns):
                    drain_stream.wait_event(returned)
                row_workspace.shared_contexts.reader_done.record(drain_stream)
            else:
                returns = dispatch.buffer.runtime.streaming_submit_returns(
                    lane_output, dispatch.src_metadata, row_workspace.done, self.return_complete,
                    self._fast_lane_ids, dispatch.generation)
        else:
            release = _require_per_lane_release(dispatch.buffer)
            returns = []
            # All finite compute producers and notification roots are already
            # queued. Waits occupy no SM and depend only on this source's last
            # weighted scatter; return never becomes a predecessor of another FFN.
            for lane, stream in enumerate(streams):
                with torch.cuda.stream(stream):
                    module.scheduler_wait_done(
                        row_workspace.done.narrow(0, lane, 1), dispatch.generation, stream.cuda_stream)
                    metadata = dispatch.src_metadata.narrow(
                        0, lane * self.metadata_capacity, self.metadata_capacity)
                    dispatch.buffer.streaming_combine_return(
                        lane_output[lane], metadata, lane, dispatch.generation)
                    module.publish_return_certificate(
                        self.return_complete.narrow(0, lane, 1), dispatch.generation, stream.cuda_stream)
                    release(lane, dispatch.generation)
                    returned = torch.cuda.Event()
                    returned.record(stream)
                    returns.append(returned)
            ready = dispatch.buffer.get_streaming_return_ready_seq()
            for destination in range(self.num_sources):
                module.scheduler_wait_done(
                    ready.narrow(0, destination, 1), dispatch.generation, source_stream.cuda_stream)
        # Preserve source arithmetic and ACK order for both output owners.
        if self.fresh_reduce_output:
            # The serving stream owns this output through downstream consumers.
            # No later bank can overwrite it while an earlier result is in use.
            output = torch.empty_like(output)
        source_ready = dispatch.buffer.streaming_combine_reduce_into(
            output, dispatch.source_topk_idx, dispatch.generation)
        if source_ready is None:
            raise RuntimeError('live classic reduce must return a completion event')
        with torch.cuda.stream(drain_stream):
            source_ready.current_stream_wait()
            # The native view release below already joins every return/ACK.
            if not native_returns:
                for returned in returns:
                    drain_stream.wait_event(returned)
            drain_stream.wait_event(run.completed)
            dispatch.transport_event.current_stream_wait()
            dispatch.buffer.release_streaming_lane_view()
            epoch = torch.cuda.Event()
            epoch.record(drain_stream)
        row_workspace.retire_after(epoch)
        for tensor in (self.output, self.return_complete):
            for stream in (row_workspace.stream, source_stream, *streams, drain_stream):
                tensor.record_stream(stream)
        run.return_owner = self
        return DeepEPStreamingLayerResult(
            output=output, source_ready=source_ready, source_stream=source_stream,
            epoch_drained=epoch, lane_return_done=tuple(returns), dispatch=dispatch), run

    def audit_after_completion(self, dispatch):
        if self.source_parallel_return:
            generation = dispatch.generation
            certificates = self.return_complete.cpu().tolist()
            if certificates != [generation] * self.num_sources:
                raise RuntimeError('missing source-parallel return retirement certificate')
            return dict(generation=generation, source_certificates=certificates,
                        per_source_retirement=True, source_parallel_return=True,
                        return_granularity='whole source after expert-row FFN',
                        token_packet_counters_applicable=False,
                        return_calls_per_epoch=self.num_sources, source_reduce_calls_per_epoch=1,
                        partial_reduce=False, resident_return_or_reduce=False,
                        local_dispatch_first=self.local_dispatch_first,
                        own_copy_first=self.own_copy_first,
                        source_token_capacity=self.source_tokens,
                        reduced_tokens=self.active_source_tokens,
                        scope='Drained source certificates; payload bytes and actual kernel counts require independent proof')
        # Later generations may already reuse the native packed controls.
        # The epoch-owned snapshot is the sole expected-count authority here.
        generation = dispatch.generation
        counts = self.control_snapshot[:,0].cpu().tolist()
        actual = (self.sent.cpu() == generation).sum(1).tolist()
        returned = self.returned.cpu().tolist()
        if actual != counts or returned != [n if n else -1 for n in counts]:
            raise RuntimeError("private snapshot token coverage mismatch")
        if self.reduced[:self.active_source_tokens].cpu().tolist() != [generation]*self.active_source_tokens:
            raise RuntimeError("source token reduction coverage mismatch")
        if self.snapshot_error.item() or self.snapshot_ready.cpu().tolist() != [generation]*8:
            raise RuntimeError("metadata snapshot failure")
        certificates = self.return_complete.cpu().tolist()
        if certificates != [generation]*8:
            raise RuntimeError("missing per-source reader retirement certificate")
        return dict(generation=generation, native_metadata_tokens=counts, sent_tokens=actual,
                    return_counters=returned, reduced_tokens=self.active_source_tokens,source_token_capacity=self.source_tokens,
                    source_certificates=certificates, snapshot_metadata_counts=counts,
                    per_source_retirement=True, batch_returns=True, return_calls_per_batch=1,
                    nonresident=self.nonresident,
                    local_dispatch_first=self.local_dispatch_first,
                    own_copy_first=self.own_copy_first,
                    nonresident_mode=int(os.getenv('EP_STREAMING_TOKEN_NONRESIDENT', '0')),
                    reducer_stats=(dispatch.buffer.streaming_token_reducer_stats()
                                   if self.nonresident else None),
                    progress=None, scope="private epoch snapshot counts; service unqualified")

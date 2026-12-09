"""Isolated EP8 token-ready return/reduce prototype, disabled in serving.

Use with an explicitly prepared RowTaskWorkspace and private native extension.
No routing decision or token-readiness decision is copied to the host. Native
metadata, post-scatter expert frontiers and generation tags own all readiness.
Output reuse requires an explicit event covering its final consumer.
"""
import os

import torch
import triton
import triton.language as tl

from .deepep_streaming import DeepEPStreamingLayerResult, _require_per_lane_release
from .deepep_row_tasks import _global_ns, _acquire_generation


@triton.jit(do_not_specialize=["generation", "batch", "lane"],
            do_not_specialize_on_alignment=["generation", "batch", "lane"])
def _snapshot_progress(sent, reduced, history, generation, batch, lane,
                       META: tl.constexpr, TOKENS: tl.constexpr,
                       BLOCK: tl.constexpr):
    # Diagnostic only: release/acquire tags prove useful progress. Read no
    # payload being concurrently written by a source-reduce warp.
    returned, combined = tl.full((), 0, tl.int32), tl.full((), 0, tl.int32)
    for start in range(tl.cdiv(META, BLOCK)):
        index = start * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(sent + lane * META + index, index < META, other=0)
        returned += tl.sum((value == generation).to(tl.int32), 0)
    for start in range(tl.cdiv(TOKENS, BLOCK)):
        index = start * BLOCK + tl.arange(0, BLOCK)
        # Guarded vector acquire is an inline assembly load with a predicate;
        # normal .cg reads are sufficient for a monotonic diagnostic snapshot.
        value = tl.load(reduced + index, index < TOKENS, other=0, cache_modifier=".cg")
        combined += tl.sum((value == generation).to(tl.int32), 0)
    base = (batch * 8 + lane) * 3
    tl.store(history + base, returned.to(tl.int64))
    tl.store(history + base + 1, combined.to(tl.int64))
    tl.store(history + base + 2, _global_ns())


class TokenCombineWorkspace:
    def __init__(self, *, device, metadata_capacity, source_tokens, hidden=4096,
                 diagnostic=False, batch_returns=False, num_sources=8, output_buffer=None):
        if not 0 < metadata_capacity <= 32768 or not 0 <= source_tokens <= metadata_capacity:
            raise ValueError("invalid EP8 token capacity")
        if os.getenv("CUDA_DEVICE_MAX_CONNECTIONS") != "32":
            raise ValueError("token combine requires CUDA_DEVICE_MAX_CONNECTIONS=32 at process startup")
        if os.getenv("EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE") != "1":
            raise ValueError("token combine requires the explicit experimental native flag")
        self.device = torch.device(device)
        self.num_sources = num_sources
        self.metadata_capacity, self.source_tokens, self.hidden = metadata_capacity, source_tokens, hidden
        self.sent = torch.zeros((num_sources, metadata_capacity), dtype=torch.int64, device=self.device)
        self.returned = torch.zeros((num_sources,), dtype=torch.int32, device=self.device)
        self.reduced = torch.zeros((source_tokens,), dtype=torch.int64, device=self.device)
        output_shape = (source_tokens, hidden)
        if output_buffer is None:
            output_buffer = torch.empty(output_shape, dtype=torch.bfloat16, device=self.device)
        if (output_buffer.shape != output_shape or output_buffer.device != self.device
                or output_buffer.dtype != torch.bfloat16 or not output_buffer.is_contiguous()):
            raise ValueError("invalid source reduction output buffer")
        self.output = output_buffer
        self.initialized = torch.cuda.Event()
        self.initialized.record(torch.cuda.current_stream(self.device))
        self.prepared = False
        self.diagnostic = diagnostic
        self.batch_returns = batch_returns
        self.history = None
        self.last_generation = 0
        self.reuse_after = None
        self.batch_events = ()

    def _validate(self, dispatch, row_workspace, lane_output, streams):
        if len(streams) != 8 or lane_output.shape != dispatch.x.shape:
            raise ValueError("need8 lane return streams and full native BF16 output")
        if (dispatch.x.device != self.device or dispatch.source_topk_idx.size(0) != self.source_tokens
                or dispatch.src_metadata.size(0) != 8 * self.metadata_capacity
                or dispatch.x.size(2) != self.hidden or row_workspace.device != self.device):
            raise ValueError("prepare a separate workspace for each exact capacity/token shape")
        if not row_workspace.prepared:
            raise RuntimeError("prepare row-task FFN before token combine")
        if not hasattr(dispatch.buffer, "streaming_token_return"):
            raise RuntimeError("the loaded DeepEP lacks the experimental token API")
        if self.batch_returns and not hasattr(dispatch.buffer, "streaming_token_return_all"):
            raise RuntimeError("the loaded DeepEP lacks batched token return")

    def _return(self, dispatch, row_workspace, lane_output, lane, *, final, prepare=False):
        metadata = dispatch.src_metadata.narrow(0, lane * self.metadata_capacity, self.metadata_capacity)
        dispatch.buffer.streaming_token_return(
            lane_output[lane], metadata, row_workspace.completed_prefix[lane],
            dispatch.pack_done_seq.narrow(0, lane, 1), self.sent[lane],
            self.returned.narrow(0, lane, 1), lane, dispatch.generation,
            final_scan=final, prepare_only=prepare,
        )

    def _return_all(self, dispatch, row_workspace, lane_output, *, final, prepare=False):
        dispatch.buffer.streaming_token_return_all(
            lane_output, dispatch.src_metadata, row_workspace.completed_prefix,
            dispatch.pack_done_seq, self.sent, self.returned, dispatch.generation,
            final_scan=final, prepare_only=prepare)

    def prepare(self, dispatch, row_workspace, lane_output, *, streams):
        """Untimed load/configure only, on a fully published native fixture.

        Must precede any pending row-plan or native return waits. Preparation
        submits no token payload and does not consume the native lane ledger.
        """
        self._validate(dispatch, row_workspace, lane_output, streams)
        if dispatch.pack_done_seq.cpu().tolist() != [dispatch.generation] * 8:
            raise ValueError("prepare requires all8 native copies complete")
        for final in (False, True):
            if self.batch_returns:
                self._return_all(dispatch, row_workspace, lane_output, final=final, prepare=True)
            else:
                self._return(dispatch, row_workspace, lane_output, 0, final=final, prepare=True)
        # Load the independent native ingress ACK variant before future waits.
        metadata = dispatch.src_metadata.narrow(0, 0, self.metadata_capacity)
        dispatch.buffer.prepare_streaming_combine_return(lane_output[0], metadata, dispatch.generation)
        for final in (False, True):
            dispatch.buffer.streaming_token_reduce(
                self.output, dispatch.source_topk_idx, self.reduced, dispatch.generation,
                final_scan=final, prepare_only=True)
        self.batch_events = row_workspace.batch_events
        if self.diagnostic:
            self.history = torch.empty((row_workspace.config.max_batches, 8, 3),
                                       dtype=torch.int64, device=self.device)
            _snapshot_progress[(1,)](
                self.sent, self.reduced, self.history, dispatch.generation, 0, 0,
                META=self.metadata_capacity, TOKENS=self.source_tokens, BLOCK=256)
        self.prepared = True

    def submit(self, dispatch, row_workspace, lane_output, weights, *, streams, drain_stream,
               swiglu_limit=10.0):
        self._validate(dispatch, row_workspace, lane_output, streams)
        if not self.prepared or self.batch_events != row_workspace.batch_events:
            raise RuntimeError("prepare this exact row workspace before live submission")
        if dispatch.generation <= self.last_generation:
            raise ValueError("generation must advance")
        if self.last_generation and self.reuse_after is None:
            raise RuntimeError("retire_after must cover the final output reader")
        row_workspace.stream.wait_event(self.initialized)
        if row_workspace._reuse_after is not None:
            # Counter reset is also a native-return consumer hazard. Order it
            # behind the old epoch fence before _enqueue resets FFN state.
            row_workspace.stream.wait_event(row_workspace._reuse_after)
        if self.reuse_after is not None:
            row_workspace.stream.wait_event(self.reuse_after)
        with torch.cuda.stream(row_workspace.stream):
            self.returned.zero_()
        self.reuse_after = None
        self.last_generation = dispatch.generation
        release_lane = _require_per_lane_release(dispatch.buffer)
        return_events = [None] * 8
        source_stream = torch.cuda.current_stream(self.device)
        source_stream.wait_event(self.initialized)

        def after_batch(batch, producer_ready, workspace):
            final = batch == workspace.config.max_batches - 1
            selected_streams = (streams[0],) if self.batch_returns else streams
            for lane, stream in enumerate(selected_streams):
                # This event's FFN producer has already been submitted. Native
                # return scans skip unavailable rows rather than blocking on
                # an opaque flag for a future batch in the same hardware queue.
                stream.wait_event(producer_ready)
                with torch.cuda.stream(stream):
                    if self.batch_returns:
                        self._return_all(dispatch, workspace, lane_output, final=final)
                        lanes = range(8)
                    else:
                        self._return(dispatch, workspace, lane_output, lane, final=final)
                        lanes = (lane,)
                    if self.diagnostic:
                        for observed in lanes:
                            _snapshot_progress[(1,)](
                                self.sent, self.reduced, self.history, dispatch.generation, batch, observed,
                                META=self.metadata_capacity, TOKENS=self.source_tokens, BLOCK=256)
                    if final:
                        for released in lanes:
                            release_lane(released, dispatch.generation)
                        done = torch.cuda.Event()
                        done.record(stream)
                        for released in lanes:
                            return_events[released] = done
            if not final:
                # Submit source-side useful work with each producer batch;
                # waiting until all bounded FFN submissions have finished
                # can erase the GPU's already-ready token window.
                source_stream.wait_event(producer_ready)
                with torch.cuda.stream(source_stream):
                    dispatch.buffer.streaming_token_reduce(
                        self.output, dispatch.source_topk_idx, self.reduced, dispatch.generation,
                        final_scan=False)

        run = row_workspace.submit(
            dispatch.x, dispatch.sf, dispatch.route_weights, lane_output,
            dispatch.expert_psum, dispatch.pack_done_seq,
            generation=dispatch.generation, weights=weights, swiglu_limit=swiglu_limit,
            after_batch=after_batch,
        )
        source_ready = dispatch.buffer.streaming_token_reduce(
            self.output, dispatch.source_topk_idx, self.reduced, dispatch.generation)
        with torch.cuda.stream(drain_stream):
            source_ready.current_stream_wait()
            for event in return_events:
                drain_stream.wait_event(event)
            drain_stream.wait_event(run.completed)
            dispatch.transport_event.current_stream_wait()
            dispatch.buffer.release_streaming_lane_view()
            epoch_drained = torch.cuda.Event()
            epoch_drained.record(drain_stream)
        row_workspace.retire_after(epoch_drained)
        for tensor in (self.sent, self.returned, self.reduced, self.output):
            tensor.record_stream(row_workspace.stream)
            tensor.record_stream(source_stream)
            tensor.record_stream(drain_stream)
            for stream in streams:
                tensor.record_stream(stream)
        result = DeepEPStreamingLayerResult(
            output=self.output, source_ready=source_ready, source_stream=source_stream,
            epoch_drained=epoch_drained, lane_return_done=tuple(return_events), dispatch=dispatch)
        # Keep all borrowed native views, events and generation-owned control
        # alive. Allocator stream records do not authorize explicit reuse.
        run.return_owner = self
        return result, run

    def audit_after_completion(self, dispatch):
        """Test-only CPU readback after native epoch drain, before reuse."""
        psum = dispatch.expert_psum
        control = psum.as_strided((8, 34), psum.stride(), psum.storage_offset() - 2)
        counts = control[:, 0].cpu().tolist()
        sent = self.sent.cpu()
        actual = (sent == dispatch.generation).sum(1).tolist()
        returned = self.returned.cpu().tolist()
        expected = [n if n else -1 for n in counts]
        if actual != counts or returned != expected:
            raise RuntimeError(f"native token coverage/count mismatch {actual}/{returned}/{counts}")
        if self.reduced.cpu().tolist() != [dispatch.generation] * self.source_tokens:
            raise RuntimeError("not every local source token was reduced exactly once")
        return dict(generation=dispatch.generation, native_metadata_tokens=counts,
                    sent_tokens=actual, return_counters=returned,
                    reduced_tokens=self.source_tokens,
                    batch_returns=self.batch_returns,
                    return_calls_per_batch=1 if self.batch_returns else 8,
                    progress=self.history.cpu().tolist() if self.history is not None else None,
                    scope="drained balanced fixture; no K3 or service qualification")

    def retire_after(self, output_consumed_event):
        if not self.last_generation:
            raise RuntimeError("no submitted token generation")
        # This supplements row/native lifetime fences; the caller must include
        # both epoch_drained and the last output consumer in this event.
        self.reuse_after = output_consumed_event

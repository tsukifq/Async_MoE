"""Source-lane prefill transport sharing an EPBuffer 2.6 NCCL context."""
import os
import weakref
from typing import Optional, Tuple

import torch
import torch.distributed as dist

from deep_ep import EPBuffer, EventHandle, EventOverlap, _C, comm
from deep_ep.utils.envs import check_torch_deterministic


class RowTransport:
    def __init__(self, ep, payload_bytes, *, prefill_lanes=False):
        self.scaleup_rank_idx = ep.scaleup_rank_idx
        self.num_max_tokens_per_rank = ep.num_max_tokens_per_rank
        # Use the public EP buffer's bandwidth model and communicator.
        self._ep = weakref.proxy(ep)
        self.runtime = _C.RowTransport(ep.main_context, payload_bytes, prefill_lanes)

    def dispatch_prefill(self, x, ids, weights, experts, alignment, num_sms, tma_scales, single_slot):
        check_torch_deterministic()
        payload, scale = x if isinstance(x, tuple) else (x, None)
        sms = num_sms or self._ep.get_theoretical_num_sms(experts, ids.shape[1], prefer_overlap_with_compute=True)
        qps = self._ep.get_theoretical_num_qps(sms)
        if qps > self._ep.num_allocated_qps:
            raise ValueError("Insufficient QPs for async dispatch")
        result = self.runtime.dispatch(
            payload, scale, ids, weights,
            None,   # optional statistics
            None, None, None, None, None, None, None, None, None, None,  # fresh layout
            self.num_max_tokens_per_rank, experts, alignment, sms, qps,
            EPBuffer.capture(), None, True, True, True, False, True, False,
            tma_scales, single_slot, True,
        )
        # Hold metadata and views through the epoch alongside its transport event.
        return result[:-1], EventOverlap(result[-1])

    def get_comm_stream(self) -> torch.Stream:
        """
        Get the communication stream.

        Returns:
            stream: the communication stream.
        """
        ts: torch.Stream = self.runtime.get_comm_stream()
        return torch.cuda.Stream(stream_id=ts.stream_id, device_index=ts.device_index, device_type=ts.device_type)

    def get_streaming_generation(self) -> int:
        """Return the latest generation emitted on the streaming control plane."""
        return self.runtime.get_streaming_generation()

    def prepare_streaming_pair_enqueue(self, storage: torch.Tensor, generation: int,
                                       publication_value: int, initialized: torch.cuda.Event) -> None:
        """One-shot opt-in descriptor. The caller owns the event through retirement."""
        if os.getenv('EP_STREAMING_PAIR_ENQUEUE_FUSION', '0') != '1':
            raise ValueError('Native pair enqueue fusion is disabled')
        if not isinstance(initialized, torch.cuda.Event) or initialized.device != storage.device:
            raise ValueError('Pair initialization event must be recorded on the storage device')
        self.runtime.prepare_streaming_pair_enqueue(storage, generation, publication_value,
                                                    initialized.cuda_event)

    def get_streaming_lane_protocol_version(self) -> int:
        """Return the lane-view/return ABI version for pre-dispatch gating."""
        return self.runtime.get_streaming_lane_protocol_version()

    def get_streaming_lane_view(self):
        """Return lane tensors, snapshot psums, doorbells, and generation without a rank barrier."""
        return self.runtime.get_streaming_lane_view()

    def get_streaming_inplace_row_output(self):
        return self.runtime.get_streaming_inplace_row_output()

    def get_streaming_x_is_rank_merged(self) -> bool:
        """Whether this generation's X storage already uses the merged layout."""
        return self.runtime.get_streaming_x_is_rank_merged()

    def get_streaming_merged_wave_size(self) -> int:
        """Sources per input layout group in the outstanding generation, or zero."""
        return self.runtime.get_streaming_merged_wave_size()

    def get_streaming_return_ready_seq(self) -> torch.Tensor:
        """Borrow inbound return doorbells for stream waits before source reduce.

        Destination-indexed, generation-tagged int64 words with a non-unit
        stride. Retain this buffer until the queued waits and reduce complete.
        """
        return self.runtime.get_streaming_return_ready_seq()

    def release_streaming_lane(self, source_rank: int, generation: int) -> None:
        """Release one source ingress after observing its pack doorbell.

        Queue this on the same lane stream after its generation-tagged
        ``pack_done_seq`` wait. The device-side ACK waits for the copy kernel's
        ingress snapshot marker. Call ``release_streaming_lane_view`` after all
        lane work and source reduction have been submitted to finalize the
        local view.
        """
        self.runtime.release_streaming_lane(source_rank, generation)

    def release_streaming_lane_view(self) -> None:
        """Finalize the view and compatibly ACK any unreleased source lanes."""
        self.runtime.release_streaming_lane_view()

    def prepare_streaming_combine_return(
        self, lane_output: torch.Tensor, lane_src_metadata: torch.Tensor,
        generation: int,
    ) -> None:
        """Load/configure return and ACK kernels without submitting device work.

        Invoke before queuing waits for FFN work that is not yet submitted.
        Preparation is cached by kernel shape/configuration on this buffer.
        """
        self.runtime.prepare_streaming_combine_return(
            lane_output, lane_src_metadata, generation
        )

    def streaming_combine_return(
        self,
        lane_output: torch.Tensor,
        lane_src_metadata: torch.Tensor,
        source_rank: int,
        generation: int,
    ) -> None:
        """Return one ready source lane without an all-rank combine barrier."""
        self.runtime.streaming_combine_return(
            lane_output, lane_src_metadata, source_rank, generation
        )

    def streaming_combine_return_merged(
        self,
        merged_output: torch.Tensor,
        lane_to_merged: torch.Tensor,
        lane_weights: torch.Tensor,
        lane_src_metadata: torch.Tensor,
        source_rank: int,
        generation: int,
    ) -> None:
        """Return a full-wave merged output, rounding weighted routes to BF16."""
        self.runtime.streaming_combine_return_merged(
            merged_output, lane_to_merged, lane_weights, lane_src_metadata,
            source_rank, generation,
        )

    def streaming_token_return(
        self, lane_output, lane_src_metadata, completed_prefix, metadata_ready,
        sent_tokens, completed_tokens, source_rank, generation, *,
        final_scan=False, prepare_only=False,
    ) -> None:
        """Experimental nonblocking token-ready scan; final scan owns lane retirement.

        The owner must serialize scans per source and provide a CUDA event
        after weighted scatter/prefix release before each scan. All exact
        variants must be prepared before any unresolved work is submitted.
        """
        self.runtime.streaming_token_return(
            lane_output, lane_src_metadata, completed_prefix, metadata_ready,
            sent_tokens, completed_tokens, source_rank, generation,
            final_scan, prepare_only,
        )

    def streaming_token_return_all(
        self, output, metadata, prefixes, ready, sent, completed, generation, *,
        final_scan=False, prepare_only=False, graph_generation=None, owned_control=None,
    ) -> None:
        """One opportunistic kernel, with source-independent CTA readiness checks.

        Serial scans and CUDA-visible FFN producer events remain required.
        The final kernel owns the existing generation lifetime ledger.
        """
        self.runtime.streaming_token_return_all(
            output, metadata, prefixes, ready, sent, completed, generation,
            final_scan, prepare_only, graph_generation, owned_control,
        )

    def streaming_token_retire_source(self, certificate, source_rank, generation) -> None:
        """Fence one source's existing return ledger on its graph completion certificate.

        The experimental caller must enqueue the producer before this method;
        the certificate covers all source data readers, not just source reduce.
        """
        self.runtime.streaming_token_retire_source(certificate, source_rank, generation)

    def streaming_token_reduce(
        self, combined_x, topk_idx, completed_tokens, generation, *, final_scan=True, prepare_only=False,
    ) -> Optional[EventHandle]:
        """Experimental per-token ready reduction into preallocated output.

        Completion retains the existing whole-source ACK boundary. The owner
        retains output and generation tags until all native consumers finish.
        """
        return self.runtime.streaming_token_reduce(
            combined_x, topk_idx, completed_tokens, generation, final_scan, prepare_only,
        )

    def streaming_token_reduce_nonresident(
        self, combined_x, topk_idx, completed_tokens, generation, *, prepare_only=False,
    ) -> Optional[EventHandle]:
        """CPU notification dispatcher; every GPU reduction is a finite scan.

        Cold preparation owns pinned observation storage and a private worker
        stream. The returned native event includes final payload and ACK work.
        """
        return self.runtime.streaming_token_reduce_nonresident(
            combined_x, topk_idx, completed_tokens, generation, prepare_only)

    def streaming_token_reducer_stats(self):
        return dict(zip(('submitted', 'completed', 'observations', 'partial_scans'),
                        self.runtime.streaming_token_reducer_stats()))

    def streaming_combine_reduce(
        self,
        topk_idx: torch.Tensor,
        generation: int,
    ) -> Tuple[torch.Tensor, EventHandle]:
        """Reduce this source's returned rank slots and publish source done."""
        return self.runtime.streaming_combine_reduce(topk_idx, generation)

    def streaming_combine_reduce_into(
        self, combined_x, topk_idx, generation, *, prepare_only=False,
    ) -> Optional[EventHandle]:
        """Classic source reduce into epoch-owned output; cold prepare launches nothing."""
        return self.runtime.streaming_combine_reduce_into(
            combined_x, topk_idx, generation, prepare_only)


class AsyncEPBuffer(EPBuffer):
    """Use stock EP operations for bulk and the same registered window for lanes."""
    def __init__(self, group, *, num_max_tokens_per_rank, hidden, num_topk,
                 use_fp8_dispatch, allow_hybrid_mode, prefill_lanes=False, **options):
        if not options.get("explicitly_destroy"):
            raise ValueError("AsyncEPBuffer requires explicit collective destruction")
        if prefill_lanes:
            if allow_hybrid_mode or group.size() not in (2, 4, 8):
                raise ValueError("Prefill lanes require a single NVLink domain of 2, 4 or 8 ranks")
            if hidden <= 0 or hidden % 256 or not 1 <= num_topk <= 32:
                raise ValueError("Invalid hidden width or top-k for prefill")
        else:
            if allow_hybrid_mode or group.size() not in (4, 8) or not use_fp8_dispatch:
                raise ValueError("Async FFN requires direct, single-node FP8 EP4 or EP8")
            if hidden != 4096 or num_topk != 6:
                raise ValueError("Async FFN requires hidden=4096 and top-k=6")
        comm_handle = comm.get_nccl_comm_handle(group)
        bulk = EPBuffer.get_buffer_size_hint(group, num_max_tokens_per_rank, hidden, num_topk,
                                             use_fp8_dispatch, allow_hybrid_mode)
        lanes = _C.row_payload_bytes(comm_handle.get(), num_max_tokens_per_rank, hidden, num_topk,
                                     use_fp8_dispatch, allow_hybrid_mode, True, prefill_lanes)
        payload = max(bulk, lanes)
        super().__init__(group, num_bytes=payload + _C.row_workspace_bytes(),
                         num_max_tokens_per_rank=num_max_tokens_per_rank, hidden=hidden,
                         num_topk=num_topk, use_fp8_dispatch=use_fp8_dispatch,
                         allow_hybrid_mode=False, **options)
        self.lanes = RowTransport(self, payload, prefill_lanes=prefill_lanes)
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def resize(self, *args, **kwargs):
        raise RuntimeError("Rebuild the async EP buffer collectively when changing its geometry")

    def destroy(self):
        if self.lanes is not None:
            self.lanes.runtime.close()
            self.lanes = None
        super().destroy()

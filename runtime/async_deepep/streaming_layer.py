"""Inference-only single-layer adapter for streaming DeepEP return/combine.

This is the functional lane-granular path. It proves the end-to-end event and
data lifetime before the lane DeepGEMMs are replaced by a device tile queue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .lane_gemm import LaneLocalDispatch, _check_driver


@dataclass(frozen=True, slots=True)
class StreamingLayerResult:
    """Output and lifetime handles for one source-local layer completion.

    ``source_stream`` is the stream that submitted the source reduce.  The
    next layer may consume ``output`` immediately on that same stream: CUDA
    stream order is already the complete dependency and no event wait is
    needed.  A consumer on another stream must call
    :meth:`handoff_to_next_attention`, which inserts only a local event wait.

    ``epoch_drained`` is deliberately not part of the serving dependency.  It
    protects reuse of the shared lane storage and may finish after the next
    layer has started.
    """

    output: Any
    source_ready: Any
    source_stream: Any
    epoch_drained: Any
    lane_return_done: tuple[Any, ...]
    dispatch: LaneLocalDispatch

    def handoff_to_next_attention(self, stream: Any | None = None) -> Any:
        """Make ``output`` visible to the next attention without a rank gate.

        Same-stream handoff emits no CUDA wait at all.  Cross-stream handoff
        enqueues a wait for this source's reduce event on the target stream;
        it never waits for another DP rank or for the epoch drain.
        """

        import torch

        attention_stream = stream or torch.cuda.current_stream()
        if attention_stream.device != self.source_stream.device:
            raise ValueError("next attention must run on the source CUDA device")
        if attention_stream.cuda_stream != self.source_stream.cuda_stream:
            with torch.cuda.stream(attention_stream):
                self.source_ready.current_stream_wait()
        self.output.record_stream(attention_stream)
        return self.output


def launch_bf16_streaming_layer(
    elastic_buffer: Any,
    weights: Any,
    source_topk_idx: Any,
    *,
    lane_output: Any | None = None,
    streams: Sequence[Any] | None = None,
    drain_stream: Any | None = None,
) -> StreamingLayerResult:
    """Run lane GEMM, route return, and source-local combine without host sync.

    The caller invokes this after asynchronous dispatch submission. Each lane
    stream waits directly on its own pack doorbell, launches DeepGEMM over the
    aliased lane, and immediately submits the matching return kernel. The
    source reduce kernel is submitted without joining lane events; it waits on
    generation-tagged return doorbells on device.

    The current implementation uses one grouped-GEMM launch per source lane as
    a correctness milestone. It is not the performance path and must be
    replaced by the ready expert-tile queue before zero-skew benchmarking.
    """

    import deep_gemm
    import torch
    from cuda.bindings import driver as cuda

    dispatch = LaneLocalDispatch.from_runtime(
        elastic_buffer.get_streaming_lane_view()
    )
    if dispatch.x.dtype != torch.bfloat16 or weights.dtype != torch.bfloat16:
        raise ValueError("streaming layer currently supports BF16 only")
    if weights.ndim != 3:
        raise ValueError("weights must have shape [local_experts, N, K]")
    lanes, lane_capacity, hidden = dispatch.x.shape
    local_experts, output_width, weight_hidden = weights.shape
    if output_width != hidden or weight_hidden != hidden:
        raise ValueError(
            "functional streaming layer requires hidden-to-hidden expert output"
        )
    if dispatch.expert_psum.size(1) != local_experts:
        raise ValueError("expert psum and weights disagree on local expert count")
    if source_topk_idx.ndim != 2 or source_topk_idx.size(1) <= 0:
        raise ValueError("source_topk_idx must have shape [tokens, topk]")
    if not source_topk_idx.is_cuda or not source_topk_idx.is_contiguous():
        raise ValueError("source_topk_idx must be a contiguous CUDA tensor")
    if dispatch.src_metadata.ndim != 2:
        raise ValueError("lane source metadata must have shape [lanes*tokens, 2+topk]")
    if dispatch.src_metadata.size(0) % lanes != 0:
        raise ValueError("lane source metadata cannot be divided by source rank")
    metadata_capacity = dispatch.src_metadata.size(0) // lanes
    if dispatch.src_metadata.size(1) != source_topk_idx.size(1) + 2:
        raise ValueError("metadata and source top-k widths are inconsistent")

    if lane_output is None:
        lane_output = torch.empty_like(dispatch.x)
    if tuple(lane_output.shape) != (lanes, lane_capacity, hidden):
        raise ValueError("lane_output must have shape [lanes, capacity, hidden]")
    if lane_output.dtype != torch.bfloat16 or not lane_output.is_cuda:
        raise ValueError("lane_output must be a CUDA BF16 tensor")

    if streams is None:
        streams = tuple(torch.cuda.Stream(priority=0) for _ in range(lanes))
    if len(streams) != lanes:
        raise ValueError(f"expected {lanes} lane streams, got {len(streams)}")

    returned = []
    seq_stride_bytes = (
        dispatch.pack_done_seq.stride(0)
        * dispatch.pack_done_seq.element_size()
    )
    for lane, stream in enumerate(streams):
        _check_driver(
            cuda.cuStreamWaitValue64(
                cuda.CUstream(stream.cuda_stream),
                cuda.CUdeviceptr(
                    dispatch.pack_done_seq.data_ptr()
                    + lane * seq_stride_bytes
                ),
                dispatch.generation,
                int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ),
            ),
            f"wait lane {lane} generation {dispatch.generation}",
            cuda,
        )
        metadata = dispatch.src_metadata.narrow(
            0, lane * metadata_capacity, metadata_capacity
        )
        with torch.cuda.stream(stream):
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                dispatch.x[lane],
                weights,
                lane_output[lane],
                dispatch.expert_psum[lane],
                use_psum_layout=True,
            )
            elastic_buffer.streaming_combine_return(
                lane_output[lane], metadata, lane, dispatch.generation
            )
            event = torch.cuda.Event()
            event.record(stream)
            returned.append(event)
        dispatch.x.record_stream(stream)
        dispatch.src_metadata.record_stream(stream)
        weights.record_stream(stream)
        lane_output.record_stream(stream)

    # This kernel is intentionally submitted before joining lane events. It
    # waits only on this source's return doorbells and publishes source_done.
    source_stream = torch.cuda.current_stream()
    combined_x, source_ready = elastic_buffer.streaming_combine_reduce(
        source_topk_idx, dispatch.generation
    )
    if drain_stream is None:
        drain_stream = torch.cuda.Stream(priority=0)
    with torch.cuda.stream(drain_stream):
        for event in returned:
            drain_stream.wait_event(event)
        elastic_buffer.release_streaming_lane_view()
        epoch_drained = torch.cuda.Event()
        epoch_drained.record(drain_stream)
    return StreamingLayerResult(
        output=combined_x,
        source_ready=source_ready,
        source_stream=source_stream,
        epoch_drained=epoch_drained,
        lane_return_done=tuple(returned),
        dispatch=dispatch,
    )

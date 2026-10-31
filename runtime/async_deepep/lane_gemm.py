"""Barrier-free DeepGEMM consumer for DeepEP's exported lane-local sidecar."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class LaneLocalDispatch:
    """Tensor views exported by patched ``ElasticBuffer`` without host sync."""

    x: Any
    sf: Any | None
    topk_weights: Any | None
    src_metadata: Any
    expert_psum: Any
    pack_done_seq: Any
    generation: int

    @classmethod
    def from_runtime(cls, raw: tuple[Any, ...]) -> "LaneLocalDispatch":
        if len(raw) != 7:
            raise ValueError(f"expected seven lane-view fields, got {len(raw)}")
        view = cls(*raw)
        view.validate()
        return view

    def validate(self) -> None:
        if self.generation <= 0:
            raise ValueError("lane generation must be positive")
        if self.x.ndim != 3:
            raise ValueError("lane activation must have shape [lanes, capacity, K]")
        lanes = self.x.size(0)
        if self.expert_psum.ndim != 2 or self.expert_psum.size(0) != lanes:
            raise ValueError("expert psum must have shape [lanes, local_experts]")
        if self.pack_done_seq.ndim != 1 or self.pack_done_seq.size(0) != lanes:
            raise ValueError("pack doorbells must have shape [lanes]")
        if not self.x.is_cuda or not self.expert_psum.is_cuda or not self.pack_done_seq.is_cuda:
            raise ValueError("lane tensors and doorbells must be CUDA-resident")
        for lane in range(lanes):
            if not self.x[lane].is_contiguous():
                raise ValueError(f"lane {lane} does not alias a contiguous activation slice")
            if not self.expert_psum[lane].is_contiguous():
                raise ValueError(f"lane {lane} psum row must be contiguous")


@dataclass(frozen=True, slots=True)
class LaneGemmResult:
    output: Any
    lane_done: tuple[Any, ...]
    dispatch: LaneLocalDispatch


def _check_driver(result: tuple[Any, ...], operation: str, cuda: Any) -> None:
    if result != (cuda.CUresult.CUDA_SUCCESS,):
        raise RuntimeError(f"{operation} failed: {result}")


def launch_bf16_lane_grouped_gemm(
    elastic_buffer: Any,
    weights: Any,
    *,
    output: Any | None = None,
    streams: Sequence[Any] | None = None,
) -> LaneGemmResult:
    """Launch one direct DeepGEMM consumer per independently ready source lane.

    No host polling, aggregate-count read, compact, or activation copy occurs.
    Every CUDA stream waits on its lane's generation-tagged ``pack_done_seq``
    address and then passes the aliased lane plus its device psum row directly
    to DeepGEMM.  The current stream joins the lane completion events only to
    protect workspace reuse; the Python call itself does not synchronize.
    """

    import deep_gemm
    import torch
    from cuda.bindings import driver as cuda

    dispatch = LaneLocalDispatch.from_runtime(
        elastic_buffer.get_streaming_lane_view()
    )
    if dispatch.x.dtype != torch.bfloat16 or weights.dtype != torch.bfloat16:
        raise ValueError("M1C lane consumer currently supports BF16 only")
    if weights.ndim != 3:
        raise ValueError("weights must have shape [local_experts, N, K]")
    lanes, lane_capacity, hidden = dispatch.x.shape
    local_experts, output_width, weight_hidden = weights.shape
    if hidden != weight_hidden or dispatch.expert_psum.size(1) != local_experts:
        raise ValueError("activation, weight, and psum shapes are inconsistent")

    if output is None:
        output = torch.empty(
            (lanes, lane_capacity, output_width),
            dtype=torch.bfloat16,
            device=dispatch.x.device,
        )
    if tuple(output.shape) != (lanes, lane_capacity, output_width):
        raise ValueError("output must have shape [lanes, capacity, N]")
    if output.dtype != torch.bfloat16 or not output.is_cuda:
        raise ValueError("output must be a CUDA BF16 tensor")

    if streams is None:
        streams = tuple(torch.cuda.Stream(priority=0) for _ in range(lanes))
    if len(streams) != lanes:
        raise ValueError(f"expected {lanes} consumer streams, got {len(streams)}")

    done = []
    seq_stride_bytes = dispatch.pack_done_seq.stride(0) * dispatch.pack_done_seq.element_size()
    for lane, stream in enumerate(streams):
        _check_driver(
            cuda.cuStreamWaitValue64(
                cuda.CUstream(stream.cuda_stream),
                cuda.CUdeviceptr(
                    dispatch.pack_done_seq.data_ptr() + lane * seq_stride_bytes
                ),
                dispatch.generation,
                int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ),
            ),
            f"wait lane {lane} generation {dispatch.generation}",
            cuda,
        )
        with torch.cuda.stream(stream):
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                dispatch.x[lane],
                weights,
                output[lane],
                dispatch.expert_psum[lane],
                use_psum_layout=True,
            )
            event = torch.cuda.Event()
            event.record(stream)
            done.append(event)
        dispatch.x.record_stream(stream)
        output.record_stream(stream)

    release_stream = torch.cuda.current_stream(dispatch.x.device)
    for event in done:
        release_stream.wait_event(event)
    elastic_buffer.release_streaming_lane_view()
    return LaneGemmResult(output, tuple(done), dispatch)

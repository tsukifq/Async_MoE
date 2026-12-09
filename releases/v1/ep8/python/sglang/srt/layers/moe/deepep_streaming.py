from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable
import os
import torch

@dataclass(frozen=True, slots=True)
class DeepEPStreamingDispatch:
    """One generation of lane-local dispatch state."""

    buffer: Any
    x: torch.Tensor
    sf: torch.Tensor | None
    route_weights: torch.Tensor | None
    src_metadata: torch.Tensor
    expert_psum: torch.Tensor
    pack_done_seq: torch.Tensor
    generation: int
    source_topk_idx: torch.Tensor
    transport_handle: Any
    transport_event: Any
    profile_events: dict[str, torch.cuda.Event] | None = None
    wavefront_slot: int = 0
    x_is_rank_merged: bool = False
    merged_input_wave_size: int = 0
    layout_version: int = 0
    tailfetch_layer_id: int = -1
    tailfetch_controller: Any = None
    native_pair_control: Any = None
    route_to_token: torch.Tensor | None = None
    single_slot: Any = None
    replica_layer_id: int = -1

    @classmethod
    def from_runtime(
        cls,
        *,
        buffer: Any,
        raw: tuple[Any, ...],
        source_topk_idx: torch.Tensor,
        transport_handle: Any,
        transport_event: Any,
        profile_events: dict[str, torch.cuda.Event] | None = None,
        wavefront_slot: int = 0,
        layout_version: int = 0,
        tailfetch_layer_id: int = -1,
        tailfetch_controller: Any = None,
        single_slot: Any = None,
        replica_layer_id: int = -1,
    ) -> "DeepEPStreamingDispatch":
        if len(raw) != 7:
            raise ValueError(f"expected seven DeepEP lane-view fields, got {len(raw)}")
        prepared = getattr(buffer, "_asyncep_prepared_pair_control", None)
        fusion = os.getenv("EP_STREAMING_PAIR_ENQUEUE_FUSION", "0") == "1"
        if fusion:
            if prepared is None or prepared.dispatch_generation != raw[-1]:
                raise RuntimeError("native pair enqueue descriptor does not match dispatch generation")
        elif prepared is not None:
            raise RuntimeError("prepared pair control with fusion disabled")
        view = cls(
            buffer,
            *raw,
            source_topk_idx,
            transport_handle,
            transport_event,
            dict(profile_events or {}),
            wavefront_slot,
            bool(buffer.get_streaming_x_is_rank_merged())
            if hasattr(buffer, "get_streaming_x_is_rank_merged") else False,
            int(buffer.get_streaming_merged_wave_size())
            if hasattr(buffer, "get_streaming_merged_wave_size") else 0,
            layout_version,
            tailfetch_layer_id,
            tailfetch_controller,
            prepared if fusion else None,
            buffer.runtime.get_streaming_route_to_token()
            if os.getenv("EP_STREAMING_COMPACT_SOURCE_X") == "1" else None,
            single_slot,
            replica_layer_id,
        )
        view.validate()
        if fusion:
            buffer._asyncep_prepared_pair_control = None
        return view

    def validate(self) -> None:
        if self.generation <= 0:
            raise ValueError("DeepEP streaming generation must be positive")
        if self.wavefront_slot < 0:
            raise ValueError("DeepEP streaming wavefront slot must be non-negative")
        if self.x.ndim != 3:
            raise ValueError(
                "lane activation must have shape [lanes, capacity, hidden]"
            )
        lanes = self.x.size(0)
        if self.x_is_rank_merged and self.x.dtype != torch.float8_e4m3fn:
            raise ValueError("direct merged input requires FP8 X")
        if self.x.dtype == torch.bfloat16:
            if self.sf is not None:
                raise ValueError("BF16 streaming payload must not carry FP8 scales")
        elif self.x.dtype == torch.float8_e4m3fn:
            if self.sf is None or self.sf.ndim != 3:
                raise ValueError(
                    "FP8 streaming payload requires lane-local activation scales"
                )
            if tuple(self.sf.shape[:2]) != tuple(self.x.shape[:2]):
                raise ValueError(
                    "FP8 activation scales must match payload lanes and capacity"
                )
        else:
            raise ValueError(f"unsupported streaming payload dtype {self.x.dtype}")
        if self.expert_psum.ndim != 2 or self.expert_psum.size(0) != lanes:
            raise ValueError("expert psum must have shape [lanes, local_experts]")
        if self.pack_done_seq.ndim != 1 or self.pack_done_seq.size(0) != lanes:
            raise ValueError("pack doorbells must have shape [lanes]")
        if self.route_weights is None:
            raise ValueError("streaming MoE requires routed top-k weights")
        if self.source_topk_idx.ndim != 2 or not self.source_topk_idx.is_contiguous():
            raise ValueError("source top-k ids must be a contiguous rank-local matrix")
        if self.route_to_token is not None:
            if (os.getenv("SGLANG_DEEPEP_STREAMING_ROW_TOKEN_LOOP") != "1"
                    or os.getenv("ASYNCEP_FFN_MULTISTREAM") != "1"
                    or os.getenv("EP_STREAMING_SLOT_SCATTER") != "mapped"):
                raise ValueError("compact source payload requires the mapped row executor")
            expected = (lanes, self.x.size(1) * self.source_topk_idx.size(1))
            if (lanes not in (4, 8) or self.x.dtype != torch.float8_e4m3fn or self.x_is_rank_merged
                    or self.route_weights.shape != expected or self.route_to_token.shape != expected
                    or self.route_to_token.dtype != torch.int32 or not self.route_to_token.is_contiguous()
                    or self.route_to_token.device != self.x.device):
                raise ValueError("compact source payload and native route descriptors disagree")
        elif tuple(self.route_weights.shape[:2]) != tuple(self.x.shape[:2]):
            raise ValueError("route weights must have shape [lanes, capacity]")
        if self.src_metadata.ndim != 2 or self.src_metadata.size(0) % lanes != 0:
            raise ValueError("source metadata must be evenly partitioned by lane")
        if self.src_metadata.size(1) != self.source_topk_idx.size(1) + 2:
            raise ValueError("source metadata and top-k widths disagree")
        for tensor in (
            self.x,
            self.sf,
            self.route_weights,
            self.src_metadata,
            self.expert_psum,
            self.pack_done_seq,
            self.source_topk_idx,
        ):
            if tensor is not None and not tensor.is_cuda:
                raise ValueError("DeepEP streaming tensors must be CUDA-resident")


@dataclass(frozen=True, slots=True)
class DeepEPStreamingLayerResult:
    """Source-local output plus objects that protect the in-flight epoch."""

    output: torch.Tensor
    source_ready: Any
    source_stream: torch.cuda.Stream
    epoch_drained: torch.cuda.Event
    lane_return_done: tuple[torch.cuda.Event, ...]
    dispatch: DeepEPStreamingDispatch
    source_pair_order: torch.Tensor | None = None
    # Pooled controls snapshot order on the lifetime stream. Callers reading
    # that optional tensor must observe this per-generation completion fence.
    source_pair_order_ready: torch.cuda.Event | None = None

    def handoff_to_stream(self, stream: torch.cuda.Stream) -> torch.Tensor:
        """Add only the local source dependency when changing CUDA streams."""

        if stream.device != self.source_stream.device:
            raise ValueError("streaming output cannot cross CUDA devices")
        if stream.cuda_stream != self.source_stream.cuda_stream:
            with torch.cuda.stream(stream):
                self.source_ready.current_stream_wait()
        self.output.record_stream(stream)
        return self.output


def _require_per_lane_release(buffer: Any) -> Callable[[int, int], None]:
    """Return the v2 generation-aware lane releaser or fail before submission.

    Protocol v1 publishes its safe-release marker in combine-return, so
    queuing that ACK before GEMM would deadlock the lane stream. Falling back
    to destination-wide ``release_streaming_lane_view`` after all returns
    would restore the slowest-lane coupling. Protocol v2 snapshots every
    downstream input during pack and can acknowledge ingress before GEMM.
    """

    release_lane = getattr(buffer, "release_streaming_lane", None)
    finalize_view = getattr(buffer, "release_streaming_lane_view", None)
    protocol_version = getattr(buffer, "get_streaming_lane_protocol_version", None)
    runtime = getattr(buffer, "runtime", None)
    runtime_release_lane = (
        getattr(runtime, "release_streaming_lane", None)
        if runtime is not None
        else release_lane
    )
    runtime_protocol_version = (
        getattr(runtime, "get_streaming_lane_protocol_version", None)
        if runtime is not None
        else protocol_version
    )
    if (
        not callable(release_lane)
        or not callable(finalize_view)
        or not callable(runtime_release_lane)
        or not callable(protocol_version)
        or not callable(runtime_protocol_version)
    ):
        raise RuntimeError(
            "streaming DeepEP requires protocol v2 and the generation-aware "
            "buffer.release_streaming_lane(source_rank, generation) API; "
            "refusing the destination-wide release_streaming_lane_view "
            "fallback because it is not per-lane safe"
        )
    wrapper_version = protocol_version()
    native_version = runtime_protocol_version()
    if wrapper_version != 2 or native_version != 2:
        raise RuntimeError(
            "streaming DeepEP requires lane protocol v2 before transport; "
            f"wrapper={wrapper_version!r}, native={native_version!r}"
        )
    return release_lane

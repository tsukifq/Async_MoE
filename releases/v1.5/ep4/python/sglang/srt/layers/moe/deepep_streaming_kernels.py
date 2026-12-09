"""Small device-side kernels used by DeepEP streaming MoE."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True, slots=True)
class RankMergedExpertLayout:
    """Device-resident map between lane-local and owner-rank expert rows."""

    source_starts: torch.Tensor
    counts: torch.Tensor
    destination_starts: torch.Tensor
    expert_psum: torch.Tensor
    lane_capacity: int
    alignment: int
    lane_ids: torch.Tensor | None = None
    source_lanes: int | None = None


@triton.jit
def _build_rank_merged_expert_layout_kernel(
    expert_psum_ptr,
    source_starts_ptr,
    counts_ptr,
    destination_starts_ptr,
    merged_psum_ptr,
    lane_ids_ptr,
    num_lanes: tl.constexpr,
    num_experts: tl.constexpr,
    psum_lane_stride: tl.constexpr,
    alignment: tl.constexpr,
    source_alignment: tl.constexpr,
    BLOCK_L: tl.constexpr,
    INDEXED_LANES: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK_L)
    lane_mask = lanes < num_lanes
    source_lanes = tl.load(lane_ids_ptr + lanes, lane_mask, 0) if INDEXED_LANES else lanes
    merged_start = 0
    for expert in tl.static_range(0, num_experts):
        end = tl.load(
            expert_psum_ptr + source_lanes * psum_lane_stride + expert,
            mask=lane_mask,
            other=0,
        ).to(tl.int32)
        if expert == 0:
            source_start = tl.zeros((BLOCK_L,), dtype=tl.int32)
        else:
            previous_end = tl.load(
                expert_psum_ptr + source_lanes * psum_lane_stride + expert - 1,
                mask=lane_mask,
                other=0,
            ).to(tl.int32)
            source_start = (
                (previous_end + source_alignment - 1) // source_alignment * source_alignment
            )
        count = tl.maximum(end - source_start, 0)
        count = tl.where(lane_mask, count, 0)
        lane_prefix = tl.cumsum(count, axis=0) - count
        offsets = lanes * num_experts + expert
        tl.store(source_starts_ptr + offsets, source_start, mask=lane_mask)
        tl.store(counts_ptr + offsets, count, mask=lane_mask)
        tl.store(
            destination_starts_ptr + offsets,
            merged_start + lane_prefix,
            mask=lane_mask,
        )
        merged_end = merged_start + tl.sum(count, axis=0)
        tl.store(merged_psum_ptr + expert, merged_end)
        merged_start = (merged_end + alignment - 1) // alignment * alignment


def build_rank_merged_expert_layout(
    expert_psum: torch.Tensor,
    lane_capacity: int,
    *,
    alignment: int = 128,
    source_alignment: int | None = None,
    lane_ids: torch.Tensor | None = None,
) -> RankMergedExpertLayout:
    """Merge equal experts across source lanes without a host count readback."""

    if expert_psum.ndim != 2 or expert_psum.stride(1) != 1:
        raise ValueError("expert_psum must be [lanes, experts] with contiguous expert columns")
    if not expert_psum.is_cuda:
        raise ValueError("expert_psum must be CUDA-resident")
    if expert_psum.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert_psum must contain integer offsets")
    if lane_capacity <= 0:
        raise ValueError("lane_capacity must be positive")
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("alignment must be a positive power of two")

    source_alignment = alignment if source_alignment is None else source_alignment
    if source_alignment <= 0 or source_alignment & (source_alignment - 1):
        raise ValueError("source_alignment must be a positive power of two")

    lanes, experts = expert_psum.shape
    source_lanes = lanes
    if lane_ids is not None:
        if (lane_ids.ndim != 1 or not lane_ids.is_contiguous()
                or lane_ids.dtype not in (torch.int32, torch.int64)
                or lane_ids.device != expert_psum.device
                or not 0 < lane_ids.numel() <= lanes):
            raise ValueError("lane_ids must be a CUDA integer vector selecting source lanes")
        lanes = lane_ids.numel()
    if lanes <= 0 or experts <= 0:
        raise ValueError("expert_psum must contain at least one lane and expert")
    # DeepEP's sidecar has two control words between each lane's expert rows.
    # Read that stride directly, while keeping our generated maps contiguous.
    source_starts = torch.empty((lanes, experts), dtype=expert_psum.dtype, device=expert_psum.device)
    counts = torch.empty_like(source_starts)
    destination_starts = torch.empty_like(source_starts)
    merged_psum = torch.empty(
        (experts,), dtype=expert_psum.dtype, device=expert_psum.device
    )
    _build_rank_merged_expert_layout_kernel[(1,)](
        expert_psum,
        source_starts,
        counts,
        destination_starts,
        merged_psum,
        lane_ids if lane_ids is not None else expert_psum,
        num_lanes=lanes,
        num_experts=experts,
        psum_lane_stride=expert_psum.stride(0),
        alignment=alignment,
        source_alignment=source_alignment,
        BLOCK_L=triton.next_power_of_2(lanes),
        INDEXED_LANES=lane_ids is not None,
        num_warps=1,
    )
    return RankMergedExpertLayout(
        source_starts=source_starts,
        counts=counts,
        destination_starts=destination_starts,
        expert_psum=merged_psum,
        lane_capacity=lane_capacity,
        alignment=alignment,
        lane_ids=lane_ids,
        source_lanes=source_lanes,
    )


@triton.jit
def _remap_rank_merged_rows_kernel(
    source_ptr,
    destination_ptr,
    source_starts_ptr,
    destination_starts_ptr,
    counts_ptr,
    route_weights_ptr,
    row_map_ptr,
    source_scale_ptr,
    destination_scale_ptr,
    lane_ids_ptr,
    source_lane_stride: tl.constexpr,
    source_row_stride: tl.constexpr,
    source_col_stride: tl.constexpr,
    destination_lane_stride: tl.constexpr,
    destination_row_stride: tl.constexpr,
    destination_col_stride: tl.constexpr,
    route_lane_stride: tl.constexpr,
    route_row_stride: tl.constexpr,
    num_experts: tl.constexpr,
    num_cols: tl.constexpr,
    REVERSE: tl.constexpr,
    APPLY_ROUTE_WEIGHT: tl.constexpr,
    WRITE_ROW_MAP: tl.constexpr,
    lane_capacity: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROW_PARTS: tl.constexpr = 1,
    ROW_MAP_OFFSET: tl.constexpr = 0,
    FUSE_FP8_SCALES: tl.constexpr = False,
    scale_lane_stride: tl.constexpr = 0,
    scale_row_stride: tl.constexpr = 0,
    scale_col_stride: tl.constexpr = 0,
    destination_scale_col_stride: tl.constexpr = 0,
    INDEXED_LANES: tl.constexpr = False,
    COMPACT_SOURCE: tl.constexpr = False,
):
    pair = tl.program_id(0) // ROW_PARTS
    lane = pair // num_experts
    expert = pair - lane * num_experts
    column_offsets = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    column_mask = column_offsets < num_cols
    layout_offset = lane * num_experts + expert
    physical_lane = tl.load(lane_ids_ptr + lane).to(tl.int32) if INDEXED_LANES else lane
    lane_start = tl.load(source_starts_ptr + layout_offset).to(tl.int32)
    merged_start = tl.load(destination_starts_ptr + layout_offset).to(tl.int32)
    count = tl.load(counts_ptr + layout_offset).to(tl.int32)
    if REVERSE:
        source_start = merged_start
        destination_start = lane_start
    else:
        source_start = lane_start
        destination_start = merged_start

    row_base = (tl.program_id(0) % ROW_PARTS) * BLOCK_M
    while row_base < count:
        row_offsets = row_base + tl.arange(0, BLOCK_M)
        row_mask = row_offsets < count
        input_rows = source_start + row_offsets
        scale_rows = lane_start + row_offsets
        if COMPACT_SOURCE:
            tl.static_assert(not REVERSE and not WRITE_ROW_MAP and FUSE_FP8_SCALES)
            input_rows = tl.load(row_map_ptr + physical_lane * lane_capacity + input_rows,
                                 mask=row_mask, other=0)
            scale_rows = input_rows
        source_offsets = (
            physical_lane * source_lane_stride
            + input_rows[:, None] * source_row_stride
            + column_offsets[None, :] * source_col_stride
        )
        destination_offsets = (
            physical_lane * destination_lane_stride
            + (destination_start + row_offsets[:, None])
            * destination_row_stride
            + column_offsets[None, :] * destination_col_stride
        )
        mask = row_mask[:, None] & column_mask[None, :]
        values = tl.load(source_ptr + source_offsets, mask=mask)
        if APPLY_ROUTE_WEIGHT:
            weights = tl.load(
                route_weights_ptr
                + physical_lane * route_lane_stride
                + (lane_start + row_offsets) * route_row_stride,
                mask=row_mask,
                other=0.0,
            )
            values = values * weights[:, None]
        tl.store(destination_ptr + destination_offsets, values, mask=mask)
        if FUSE_FP8_SCALES:
            # Each X column tile owns its FP32 quantization groups. Reuse the
            # row map/counts and write directly into this wave's TMA layout.
            scale_cols = tl.program_id(1) * (BLOCK_N // 128) + tl.arange(0, BLOCK_N // 128)
            scale_mask = row_mask[:, None] & (scale_cols[None, :] < num_cols // 128)
            scales = tl.load(source_scale_ptr + physical_lane * scale_lane_stride
                             + scale_rows[:, None] * scale_row_stride
                             + scale_cols[None, :] * scale_col_stride, mask=scale_mask)
            tl.store(destination_scale_ptr + merged_start + row_offsets[:, None]
                     + scale_cols[None, :] * destination_scale_col_stride, scales, mask=scale_mask)
        if WRITE_ROW_MAP:
            if tl.program_id(1) == 0:
                tl.store(row_map_ptr + physical_lane * lane_capacity + lane_start + row_offsets,
                         ROW_MAP_OFFSET + merged_start + row_offsets, mask=row_mask)
        row_base += ROW_PARTS * BLOCK_M


def _validate_rank_merged_remap(
    lane_tensor: torch.Tensor,
    merged_tensor: torch.Tensor,
    layout: RankMergedExpertLayout,
) -> tuple[int, int, int]:
    if lane_tensor.ndim != 3 or merged_tensor.ndim != 2:
        raise ValueError("rank-merged remap expects [lanes, rows, cols] and [rows, cols]")
    lanes, lane_capacity, columns = lane_tensor.shape
    expected_source_lanes = layout.source_lanes if layout.lane_ids is not None else layout.counts.size(0)
    if lanes != expected_source_lanes or lane_capacity != layout.lane_capacity:
        raise ValueError("lane tensor shape does not match rank-merged layout")
    lanes = layout.counts.size(0)
    if merged_tensor.shape != (lanes * lane_capacity, columns):
        raise ValueError("merged tensor must preserve total lane capacity")
    if lane_tensor.dtype != merged_tensor.dtype:
        raise ValueError("rank-merged source and destination dtypes must match")
    if (
        lane_tensor.device != merged_tensor.device
        or lane_tensor.device != layout.counts.device
    ):
        raise ValueError("rank-merged tensors must share one CUDA device")
    return lanes, layout.counts.size(1), columns


def pack_rank_merged_rows(
    lane_tensor: torch.Tensor,
    merged_tensor: torch.Tensor,
    layout: RankMergedExpertLayout,
    *,
    row_map: torch.Tensor | None = None,
    row_map_offset: int = 0,
    lane_scales: torch.Tensor | None = None,
    merged_scales: torch.Tensor | None = None,
    block_m: int = 8,
    row_parts: int = 1,
) -> None:
    """Pack valid lane-local expert rows into one owner-rank layout."""

    lanes, experts, columns = _validate_rank_merged_remap(
        lane_tensor, merged_tensor, layout
    )
    if row_map is not None and (
        row_map.shape != lane_tensor.shape[:2] or row_map.dtype != torch.int32
        or row_map.device != lane_tensor.device or not row_map.is_contiguous()
    ):
        raise ValueError("row_map must be contiguous int32 [lanes, lane_capacity]")
    if block_m not in (8, 16, 32, 64) or row_parts not in (1, 2, 4):
        raise ValueError("unsupported rank-merged pack tile")
    if (lane_scales is None) != (merged_scales is None):
        raise ValueError("fused scale pack requires both source and destination scales")
    if lane_scales is not None:
        _validate_rank_merged_remap(lane_scales, merged_scales, layout)
        if (lane_tensor.dtype != torch.float8_e4m3fn or columns % 128
                or lane_scales.dtype != torch.float32 or lane_scales.size(2) != columns // 128
                or merged_scales.stride(0) != 1):
            raise ValueError("fused scale pack requires FP8 X and column-major FP32 group-128 scales")
    block_n = 256
    _remap_rank_merged_rows_kernel[(lanes * experts * row_parts, triton.cdiv(columns, block_n))](
        lane_tensor,
        merged_tensor,
        layout.source_starts,
        layout.destination_starts,
        layout.counts,
        merged_tensor,
        row_map if row_map is not None else merged_tensor,
        lane_scales if lane_scales is not None else lane_tensor,
        merged_scales if merged_scales is not None else merged_tensor,
        layout.lane_ids if layout.lane_ids is not None else lane_tensor,
        source_lane_stride=lane_tensor.stride(0),
        source_row_stride=lane_tensor.stride(1),
        source_col_stride=lane_tensor.stride(2),
        destination_lane_stride=0,
        destination_row_stride=merged_tensor.stride(0),
        destination_col_stride=merged_tensor.stride(1),
        route_lane_stride=0,
        route_row_stride=0,
        num_experts=experts,
        num_cols=columns,
        REVERSE=False,
        APPLY_ROUTE_WEIGHT=False,
        WRITE_ROW_MAP=row_map is not None,
        lane_capacity=layout.lane_capacity,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        ROW_PARTS=row_parts,
        ROW_MAP_OFFSET=row_map_offset,
        FUSE_FP8_SCALES=lane_scales is not None,
        scale_lane_stride=lane_scales.stride(0) if lane_scales is not None else 0,
        scale_row_stride=lane_scales.stride(1) if lane_scales is not None else 0,
        scale_col_stride=lane_scales.stride(2) if lane_scales is not None else 0,
        destination_scale_col_stride=merged_scales.stride(1) if merged_scales is not None else 0,
        INDEXED_LANES=layout.lane_ids is not None,
        num_warps=4,
    )


def scatter_rank_merged_rows(
    merged_tensor: torch.Tensor,
    lane_tensor: torch.Tensor,
    layout: RankMergedExpertLayout,
    *,
    route_weights: torch.Tensor | None = None,
) -> None:
    """Scatter owner-rank results and optionally apply lane-local routing weights."""

    lanes, experts, columns = _validate_rank_merged_remap(
        lane_tensor, merged_tensor, layout
    )
    if route_weights is not None:
        if route_weights.shape != lane_tensor.shape[:2]:
            raise ValueError("route_weights must have shape [lanes, lane_capacity]")
        if route_weights.device != lane_tensor.device:
            raise ValueError("route_weights must share the output CUDA device")
        route_pointer = route_weights
        route_lane_stride = route_weights.stride(0)
        route_row_stride = route_weights.stride(1)
    else:
        route_pointer = merged_tensor
        route_lane_stride = 0
        route_row_stride = 0
    block_m, block_n = 8, 256
    _remap_rank_merged_rows_kernel[(lanes * experts, triton.cdiv(columns, block_n))](
        merged_tensor,
        lane_tensor,
        layout.source_starts,
        layout.destination_starts,
        layout.counts,
        route_pointer,
        merged_tensor,
        merged_tensor,
        merged_tensor,
        layout.lane_ids if layout.lane_ids is not None else lane_tensor,
        source_lane_stride=0,
        source_row_stride=merged_tensor.stride(0),
        source_col_stride=merged_tensor.stride(1),
        destination_lane_stride=lane_tensor.stride(0),
        destination_row_stride=lane_tensor.stride(1),
        destination_col_stride=lane_tensor.stride(2),
        route_lane_stride=route_lane_stride,
        route_row_stride=route_row_stride,
        num_experts=experts,
        num_cols=columns,
        REVERSE=True,
        APPLY_ROUTE_WEIGHT=route_weights is not None,
        WRITE_ROW_MAP=False,
        lane_capacity=layout.lane_capacity,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        INDEXED_LANES=layout.lane_ids is not None,
        num_warps=4,
    )


@triton.jit
def _pack_rank_merged_scales_kernel(
    source, destination, starts, counts, merged_starts, row_map, lane_ids,
    lane_stride: tl.constexpr, source_row_stride: tl.constexpr,
    source_col_stride: tl.constexpr, destination_col_stride: tl.constexpr,
    experts: tl.constexpr, columns: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, ROW_PARTS: tl.constexpr,
    WRITE_ROW_MAP: tl.constexpr, ROW_MAP_OFFSET: tl.constexpr, LANE_CAPACITY: tl.constexpr,
    INDEXED_LANES: tl.constexpr,
):
    pair = tl.program_id(0)
    lane = pair // experts
    physical_lane = tl.load(lane_ids + lane).to(tl.int32) if INDEXED_LANES else lane
    count = tl.load(counts + pair)
    src = tl.load(starts + pair)
    dst = tl.load(merged_starts + pair)
    cols = tl.arange(0, BLOCK_N)
    row_base = tl.program_id(1) * BLOCK_M
    while row_base < count:
        rows = row_base + tl.arange(0, BLOCK_M)
        mask = (rows[:, None] < count) & (cols[None, :] < columns)
        values = tl.load(source + physical_lane * lane_stride + (src + rows[:, None]) * source_row_stride
                         + cols[None, :] * source_col_stride, mask=mask)
        tl.store(destination + dst + rows[:, None] + cols[None, :] * destination_col_stride,
                 values, mask=mask)
        if WRITE_ROW_MAP:
            tl.store(row_map + physical_lane * LANE_CAPACITY + src + rows,
                     ROW_MAP_OFFSET + dst + rows, mask=rows < count)
        row_base += ROW_PARTS * BLOCK_M


def pack_rank_merged_scales(
    lane_tensor: torch.Tensor, merged_tensor: torch.Tensor, layout: RankMergedExpertLayout,
    *, block_m: int = 128, row_parts: int = 4,
    row_map: torch.Tensor | None = None, row_map_offset: int = 0,
) -> None:
    """Pack narrow FP32 scale rows into column-major GEMM storage."""
    lanes, experts, columns = _validate_rank_merged_remap(lane_tensor, merged_tensor, layout)
    if lane_tensor.dtype != torch.float32 or merged_tensor.stride(0) != 1:
        raise ValueError("specialized scale pack requires FP32 and column-major output")
    if block_m not in (32, 64, 128, 256) or row_parts not in (1, 2, 4, 8):
        raise ValueError("unsupported scale-pack tiling")
    if row_map is not None and (
        row_map.shape != lane_tensor.shape[:2] or row_map.dtype != torch.int32
        or row_map.device != lane_tensor.device or not row_map.is_contiguous()
    ):
        raise ValueError("row_map must be contiguous int32 [lanes, lane_capacity]")
    _pack_rank_merged_scales_kernel[(lanes * experts, row_parts)](
        lane_tensor, merged_tensor, layout.source_starts, layout.counts, layout.destination_starts,
        row_map if row_map is not None else merged_tensor,
        layout.lane_ids if layout.lane_ids is not None else lane_tensor,
        lane_tensor.stride(0), lane_tensor.stride(1), lane_tensor.stride(2), merged_tensor.stride(1),
        experts, columns, block_m, triton.next_power_of_2(columns), row_parts,
        row_map is not None, row_map_offset, layout.lane_capacity,
        layout.lane_ids is not None, num_warps=4,
    )


@triton.jit
def _masked_route_weight_mul_kernel(
    output_ptr,
    route_weight_ptr,
    active_rows_ptr,
    num_rows: tl.constexpr,
    num_cols: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_offsets = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    active_rows = tl.load(active_rows_ptr).to(tl.int32)
    row_mask = (row_offsets < active_rows) & (row_offsets < num_rows)
    offsets = row_offsets[:, None] * num_cols + col_offsets[None, :]
    mask = row_mask[:, None] & (col_offsets[None, :] < num_cols)
    values = tl.load(output_ptr + offsets, mask=mask)
    weights = tl.load(route_weight_ptr + row_offsets, mask=row_mask)
    tl.store(output_ptr + offsets, values * weights[:, None], mask=mask)


def masked_route_weight_mul_(
    output: torch.Tensor,
    route_weights: torch.Tensor,
    active_rows: torch.Tensor,
) -> None:
    """Multiply only the expert-packed rows published for one source lane."""

    if output.ndim != 2 or not output.is_contiguous():
        raise ValueError("output must be a contiguous 2D tensor")
    if route_weights.ndim != 1 or route_weights.numel() != output.size(0):
        raise ValueError("route weights must have one value per output row")
    if active_rows.numel() != 1 or active_rows.device != output.device:
        raise ValueError("active_rows must be one device scalar")
    if not output.is_cuda or route_weights.device != output.device:
        raise ValueError("output and route weights must share one CUDA device")
    if not route_weights.is_contiguous():
        raise ValueError("route weights must be contiguous")
    if active_rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("active_rows must be an integer scalar")

    block_m, block_n = 4, 256
    grid = (
        triton.cdiv(output.size(0), block_m),
        triton.cdiv(output.size(1), block_n),
    )
    _masked_route_weight_mul_kernel[grid](
        output,
        route_weights,
        active_rows,
        num_rows=output.size(0),
        num_cols=output.size(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )

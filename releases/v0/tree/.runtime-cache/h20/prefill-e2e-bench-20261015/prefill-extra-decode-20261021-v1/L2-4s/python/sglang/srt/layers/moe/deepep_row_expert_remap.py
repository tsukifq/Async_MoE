"""Opt-in expert-major row remap; unchanged source selections and arithmetic."""
import triton
import triton.language as tl


@triton.jit
def _remap_row_expert_kernel(
    native_ptr, merged_ptr, starts_ptr, destinations_ptr, counts_ptr, psum_ptr,
    route_ptr, native_scale_ptr, merged_scale_ptr,
    NATIVE_LANE_STRIDE: tl.constexpr, NATIVE_ROW_STRIDE: tl.constexpr,
    NATIVE_COL_STRIDE: tl.constexpr, MERGED_ROW_STRIDE: tl.constexpr,
    ROUTE_LANE_STRIDE: tl.constexpr, ROUTE_ROW_STRIDE: tl.constexpr,
    SCALE_LANE_STRIDE: tl.constexpr, SCALE_ROW_STRIDE: tl.constexpr,
    SCALE_COL_STRIDE: tl.constexpr, MERGED_SCALE_COL_STRIDE: tl.constexpr,
    SOURCES: tl.constexpr, EXPERTS: tl.constexpr, COLS: tl.constexpr,
    REVERSE: tl.constexpr, FUSE_SCALES: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, ROW_PARTS: tl.constexpr,
):
    expert = tl.program_id(0) // ROW_PARTS
    part = tl.program_id(0) % ROW_PARTS
    previous = tl.load(psum_ptr + expert - 1, mask=expert > 0, other=0)
    begin = (previous + 63) // 64 * 64
    end = tl.load(psum_ptr + expert)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    base = begin + part * BLOCK_M
    while base < end:
        merged_rows = base + tl.arange(0, BLOCK_M)
        valid = merged_rows < end
        source_ids = tl.full((BLOCK_M,), 0, tl.int32)
        native_rows = tl.full((BLOCK_M,), 0, tl.int32)
        found = tl.full((BLOCK_M,), False, tl.int1)
        # The selected native source spans partition this expert's valid
        # merged interval. Source order need not be numerical or sorted.
        for source in tl.static_range(SOURCES):
            at = source * EXPERTS + expert
            destination = tl.load(destinations_ptr + at)
            count = tl.load(counts_ptr + at)
            start = tl.load(starts_ptr + at)
            match = valid & (merged_rows >= destination) & (merged_rows < destination + count)
            source_ids = tl.where(match, source, source_ids)
            native_rows = tl.where(match, start + merged_rows - destination, native_rows)
            found |= match
        rows_mask = valid & found
        native_offsets = (source_ids[:, None] * NATIVE_LANE_STRIDE
                          + native_rows[:, None] * NATIVE_ROW_STRIDE
                          + cols[None, :] * NATIVE_COL_STRIDE)
        merged_offsets = merged_rows[:, None] * MERGED_ROW_STRIDE + cols[None, :]
        mask = rows_mask[:, None] & (cols[None, :] < COLS)
        if REVERSE:
            values = tl.load(merged_ptr + merged_offsets, mask=mask)
            weights = tl.load(route_ptr + source_ids * ROUTE_LANE_STRIDE
                              + native_rows * ROUTE_ROW_STRIDE, mask=rows_mask, other=0.)
            tl.store(native_ptr + native_offsets, values * weights[:, None], mask=mask)
        else:
            values = tl.load(native_ptr + native_offsets, mask=mask)
            tl.store(merged_ptr + merged_offsets, values, mask=mask)
        if FUSE_SCALES:
            scale_cols = tl.program_id(1) * (BLOCK_N // 128) + tl.arange(0, BLOCK_N // 128)
            scale_mask = rows_mask[:, None] & (scale_cols[None, :] < COLS // 128)
            values = tl.load(native_scale_ptr + source_ids[:, None] * SCALE_LANE_STRIDE
                             + native_rows[:, None] * SCALE_ROW_STRIDE
                             + scale_cols[None, :] * SCALE_COL_STRIDE, mask=scale_mask)
            tl.store(merged_scale_ptr + merged_rows[:, None]
                     + scale_cols[None, :] * MERGED_SCALE_COL_STRIDE, values, mask=scale_mask)
        base += ROW_PARTS * BLOCK_M

"""Weighted scatter with a ticketed, system-release source completion epilogue.

A nonempty batch uses one ticket per physical CTA. An empty batch lets
CTA(0,0) retire zero-row sources without a grid-wide ticket storm.
There is no grid barrier or SM-resident wait for another CTA.
"""
import triton
import triton.language as tl
from .deepep_row_general_kernels import _retire_general
from .deepep_row_parallel_retire import _retire_parallel


@triton.jit
def _slot_write_live_pairs(result, route_weights, output, starts, destinations, counts,
                           EXPERTS: tl.constexpr, COLS: tl.constexpr,
                           RESULT_ROW: tl.constexpr, WEIGHT_LANE: tl.constexpr,
                           WEIGHT_ROW: tl.constexpr, OUT_LANE: tl.constexpr,
                           OUT_ROW: tl.constexpr, OUT_COL: tl.constexpr,
                           MAP_ONLY: tl.constexpr, SLOT_BASE: tl.constexpr,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pair = tl.program_id(0)
    count = tl.load(counts + pair)
    if count > 0:
        lane = pair // EXPERTS
        native = tl.load(starts + pair)
        merged = tl.load(destinations + pair)
        base = 0
        while base < count:
            rows = base + tl.arange(0, BLOCK_M)
            valid = rows < count
            if MAP_ONLY:
                tl.store(output + lane * OUT_LANE + (native + rows) * OUT_ROW,
                         SLOT_BASE + merged + rows, mask=valid)
            else:
                cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
                mask = valid[:, None] & (cols[None, :] < COLS)
                values = tl.load(result + (merged + rows[:, None]) * RESULT_ROW
                                 + cols[None, :], mask=mask, other=0.)
                weights = tl.load(route_weights + lane * WEIGHT_LANE
                                  + (native + rows) * WEIGHT_ROW, mask=valid, other=0.)
                tl.store(output + lane * OUT_LANE + (native + rows[:, None]) * OUT_ROW
                         + cols[None, :] * OUT_COL, values * weights[:, None], mask=mask)
            base += BLOCK_M


@triton.jit
def _slot_retire_after_write(batch_counts, completed, prefix, done, totals, known,
                             eos, error, completed_sources, history_times, generation,
                             iterations, useful, SLOT: tl.constexpr,
                             SOURCES: tl.constexpr, EXPERTS: tl.constexpr):
    # The preceding graph node completed every store before this grid starts.
    # This also runs for empty slots to publish newly known zero-row sources.
    _retire_parallel(batch_counts, completed, prefix, done, totals, known, eos, error,
                     completed_sources, history_times, generation, iterations, useful,
                     SLOT, SOURCES, EXPERTS)


@triton.jit
def _slot_scatter_retire(slot_psum, tickets, seen, source_counts, batch_counts, completed,
                         completed_prefix, done, consumed, eos, error, history_times,
                         generation, iterations, useful,
                         SLOT: tl.constexpr, CTAS: tl.constexpr, FINAL: tl.constexpr,
                         completed_sources=None, retire_totals=None, retire_known=None,
                         PARALLEL: tl.constexpr = False,
                         NUM_SOURCES: tl.constexpr = 8, NUM_EXPERTS: tl.constexpr = 32):
    nonempty = tl.load(slot_psum + NUM_EXPERTS - 1) > 0
    last = (tl.program_id(0) == 0) & (tl.program_id(1) == 0)
    if nonempty:
        # A fence in every participating thread, then a CTA rendezvous, orders all
        # payload stores before the single scalar atomic increment. The acquire/
        # release RMW chain carries every CTA's stores to the last arriving CTA.
        lane = tl.arange(0, 128)
        tl.inline_asm_elementwise("membar.sys; mov.u32 $0, $1;", constraints="=r,r",
                                  args=[lane], dtype=tl.int32, is_pure=False, pack=1)
        tl.debug_barrier()
        old = tl.atomic_add(tickets + SLOT, 1, sem='acq_rel', scope='gpu')
        last = old == CTAS - 1
    if last:
        if PARALLEL:
            _retire_parallel(batch_counts, completed, completed_prefix, done,
                retire_totals, retire_known, eos, error, completed_sources,
                history_times, generation, iterations, useful, SLOT, NUM_SOURCES, NUM_EXPERTS)
        else:
            _retire_general(seen, source_counts, batch_counts, completed, completed_prefix,
                            done, consumed, eos, error, history_times, generation, iterations, useful)
        tl.debug_barrier()
        if FINAL and not PARALLEL:
            if tl.load(eos) == 0 or tl.load(error) != 0:
                # Finite slots must NEVER silently lose remaining rows or
                # leave source return waiting forever on an unpublished tag.
                tl.store(error, 6)
                tl.inline_asm_elementwise("trap; mov.u32 $0, 0;", constraints="=r", args=[],
                                          dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _slot_scatter_source(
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
    slot_psum_ptr, full_batch_counts_ptr, tickets_ptr, seen_ptr, source_counts_ptr, completed_ptr, prefix_ptr, done_ptr,
    consumed_ptr, eos_ptr, error_ptr, history_times_ptr, generation_ptr,
    iterations_ptr, useful_ptr,
    SLOT: tl.constexpr, CTAS: tl.constexpr, FINAL: tl.constexpr,
    source_lane_stride: tl.constexpr,
    source_row_stride: tl.constexpr,
    source_col_stride: tl.constexpr,
    destination_lane_stride: tl.constexpr,
    destination_row_stride: tl.constexpr,
    destination_col_stride: tl.constexpr,
    route_lane_stride: tl.constexpr,
    route_row_stride: tl.constexpr,
    num_experts: tl.constexpr,
    num_sources: tl.constexpr,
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
    completed_sources_ptr=None, retire_totals_ptr=None, retire_known_ptr=None,
    PARALLEL: tl.constexpr = False,
):
    if tl.load(slot_psum_ptr + num_experts - 1) > 0:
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
            source_offsets = (
                physical_lane * source_lane_stride
                + (source_start + row_offsets[:, None]) * source_row_stride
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
                                 + (lane_start + row_offsets[:, None]) * scale_row_stride
                                 + scale_cols[None, :] * scale_col_stride, mask=scale_mask)
                tl.store(destination_scale_ptr + merged_start + row_offsets[:, None]
                         + scale_cols[None, :] * destination_scale_col_stride, scales, mask=scale_mask)
            if WRITE_ROW_MAP:
                if tl.program_id(1) == 0:
                    tl.store(row_map_ptr + physical_lane * lane_capacity + lane_start + row_offsets,
                             ROW_MAP_OFFSET + merged_start + row_offsets, mask=row_mask)
            row_base += ROW_PARTS * BLOCK_M

    _slot_scatter_retire(slot_psum_ptr, tickets_ptr, seen_ptr, source_counts_ptr, full_batch_counts_ptr,
                         completed_ptr, prefix_ptr, done_ptr, consumed_ptr, eos_ptr,
                         error_ptr, history_times_ptr, generation_ptr, iterations_ptr,
                         useful_ptr, SLOT, CTAS, FINAL,
                         completed_sources_ptr, retire_totals_ptr, retire_known_ptr, PARALLEL,
                         num_sources, num_experts)


@triton.jit
def _slot_scatter_expert(
    native_ptr, merged_ptr, starts_ptr, destinations_ptr, counts_ptr, psum_ptr,
    route_ptr, native_scale_ptr, merged_scale_ptr,
    slot_psum_ptr, full_batch_counts_ptr, tickets_ptr, seen_ptr, source_counts_ptr, completed_ptr, prefix_ptr, done_ptr,
    consumed_ptr, eos_ptr, error_ptr, history_times_ptr, generation_ptr,
    iterations_ptr, useful_ptr,
    SLOT: tl.constexpr, CTAS: tl.constexpr, FINAL: tl.constexpr,
    NATIVE_LANE_STRIDE: tl.constexpr, NATIVE_ROW_STRIDE: tl.constexpr,
    NATIVE_COL_STRIDE: tl.constexpr, MERGED_ROW_STRIDE: tl.constexpr,
    ROUTE_LANE_STRIDE: tl.constexpr, ROUTE_ROW_STRIDE: tl.constexpr,
    SCALE_LANE_STRIDE: tl.constexpr, SCALE_ROW_STRIDE: tl.constexpr,
    SCALE_COL_STRIDE: tl.constexpr, MERGED_SCALE_COL_STRIDE: tl.constexpr,
    SOURCES: tl.constexpr, EXPERTS: tl.constexpr, COLS: tl.constexpr,
    REVERSE: tl.constexpr, FUSE_SCALES: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, ROW_PARTS: tl.constexpr,
    completed_sources_ptr=None, retire_totals_ptr=None, retire_known_ptr=None,
    PARALLEL: tl.constexpr = False,
):
    if tl.load(slot_psum_ptr + EXPERTS - 1) > 0:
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

    _slot_scatter_retire(slot_psum_ptr, tickets_ptr, seen_ptr, source_counts_ptr, full_batch_counts_ptr,
                         completed_ptr, prefix_ptr, done_ptr, consumed_ptr, eos_ptr,
                         error_ptr, history_times_ptr, generation_ptr, iterations_ptr,
                         useful_ptr, SLOT, CTAS, FINAL,
                         completed_sources_ptr, retire_totals_ptr, retire_known_ptr, PARALLEL,
                         SOURCES, EXPERTS)

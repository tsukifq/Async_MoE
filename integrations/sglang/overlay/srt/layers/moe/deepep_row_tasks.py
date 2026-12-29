"""Isolated GPU-planned row-task prototype; never enabled by a default flag.

Supported input domain: EP8,32 local experts, FP8 activations with FP32
group128 scales; each source has either24/96 rows at every expert or is wholly
empty. The planner checks that domain on the GPU. This is an experiment API,
not a general service implementation or a replacement for native ACK logic.

The launch threshold and task cap are independent. All work is pre-submitted
on one independent compute stream, with one immutable32-expert psum per batch.
No host readback selects a source, expert, task or launch time.
"""

import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from async_moe.geometry import GEOMETRIES
from .deepep_row_task_reference import RowTaskConfig
from .deepep_streaming_kernels import _remap_rank_merged_rows_kernel


@contextmanager
def _ffn_block_scope(integrated):
    """Limit column tiles during graph capture on the pinned Hopper stack."""
    width = int(os.getenv("EP_STREAMING_BLOCK_N", "0")) if integrated else 0
    if width == 0:
        yield
        return
    if width != 128:
        raise ValueError("EP_STREAMING_BLOCK_N supports 0 or 128")
    import deep_gemm

    # This image exposes a process-wide setter only. No other component
    # sets this constraint here. Restore the default before attention runs.
    deep_gemm.set_block_size_multiple_of((1, width))
    try:
        yield
    finally:
        deep_gemm.set_block_size_multiple_of(1)


@triton.jit
def _global_ns():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", constraints="=l", args=[],
        dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def _acquire_generation(ptr):
    return tl.inline_asm_elementwise(
        "ld.acquire.sys.global.u64 $0, [$1];", constraints="=l,l", args=[ptr],
        dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def _acquire_generation_masked(ptr, leader):
    return tl.inline_asm_elementwise(
        "mov.u64 $0, 0; @$2 ld.acquire.sys.global.u64 $0, [$1];",
        constraints="=l,l,b", args=[ptr, leader], dtype=tl.int64,
        is_pure=False, pack=1)


@triton.jit
def _acquire_generation_uniform(ptr):
    # Callers launch exactly four warps. A scalar asm load is replicated in
    # every warp; a changing doorbell is not a CTA-uniform branch condition.
    # Give only logical element0 the load, then broadcast through a reduction.
    #128 elements cover all128 threads, without a replicated tensor layout.
    threads = tl.arange(0, 128)
    tags = _acquire_generation_masked(ptr, threads == 0)
    return tl.sum(tags, 0)


@triton.jit(do_not_specialize=["generation", "batch_index"],
            do_not_specialize_on_alignment=["generation", "batch_index"])
def _plan_batch(
    native_psum, native_ready, seen, source_order, source_times,
    native_starts, source_counts, consumed,
    batch_starts, batch_counts, batch_destinations, batch_psum,
    eos_ptr, error_ptr, history_counts, history_times,
    generation, batch_index,
    PSUM_STRIDE: tl.constexpr, READY_STRIDE: tl.constexpr,
    MIN_ROWS: tl.constexpr, CAP_ROWS: tl.constexpr, EXPECTED_ROWS: tl.constexpr,
    DEADLINE_NS: tl.constexpr, TIMEOUT_NS: tl.constexpr,
):
    experts = tl.arange(0, 32)
    sources = tl.arange(0, 8)
    matrix = sources[:, None] * 32 + experts[None, :]
    # These maps are only reused after previous-batch scatter/retire in this
    # same stream. Clear every source, including sources not published yet.
    tl.store(batch_starts + matrix, 0)
    tl.store(batch_counts + matrix, 0)
    tl.store(batch_destinations + matrix, 0)
    tl.store(batch_psum + experts, 0)
    tl.store(history_counts + batch_index * 32 + experts, 0)
    begin = _global_ns()
    tl.store(history_times + batch_index * 3, begin)
    selected = tl.full((32,), 0, tl.int32)
    terminal = (tl.load(eos_ptr) != 0) | (tl.load(error_ptr) != 0)
    emit = tl.full((), False, tl.int1)
    while not (terminal | emit):
        now = _global_ns()
        next_order = tl.sum(tl.load(seen + sources), 0)
        # Source-independent polling: a low-ranked late source cannot block
        # a higher-ranked ready one. Timestamp means first observation here.
        for source in tl.static_range(0, 8):
            if tl.load(seen + source) == 0:
                ready = _acquire_generation(native_ready + source * READY_STRIDE)
                if ready == generation:
                    ends = tl.load(native_psum + source * PSUM_STRIDE + experts)
                    previous = tl.load(native_psum + source * PSUM_STRIDE + experts - 1,
                                       experts > 0, other=0)
                    starts = (previous + 127) // 128 * 128
                    counts = ends - starts
                    all_empty = tl.sum((counts != 0).to(tl.int32), 0) == 0
                    all_balanced = tl.sum((counts != EXPECTED_ROWS).to(tl.int32), 0) == 0
                    if not (all_empty | all_balanced):
                        # Ineligible input is an explicit failed experiment,
                        # never silently accepted under the fixture batch cap.
                        tl.store(error_ptr, 1)
                    tl.store(source_order + next_order, source)
                    next_order += 1
                    tl.store(source_times + source, now)
                    tl.store(native_starts + source * 32 + experts, starts)
                    tl.store(source_counts + source * 32 + experts, counts)
                    tl.store(seen + source, 1)
        # Snapshot stores above and the matrix reductions below may use
        # different Triton thread layouts. Establish a CTA memory boundary.
        tl.debug_barrier()
        known = tl.load(seen + sources)
        all_seen = tl.sum(known, 0) == 8
        available = tl.load(source_counts + matrix) - tl.load(consumed + matrix)
        pending = tl.sum(available, 0)
        timestamps = tl.load(source_times + sources)
        oldest = tl.min(tl.where(available > 0, timestamps[:, None], 0x7fffffffffffffff), 0)
        expired = tl.full((32,), False, tl.int1)
        if DEADLINE_NS >= 0:
            expired = (pending > 0) & (now - oldest >= DEADLINE_NS)
        may_flush = expired | all_seen
        full_rows = pending // 64 * 64
        selected = tl.where(may_flush, tl.minimum(pending, CAP_ROWS),
                            tl.where(pending >= MIN_ROWS,
                                     tl.minimum(full_rows, CAP_ROWS), 0))
        emit = tl.sum(selected, 0) > 0
        terminal = (all_seen & (tl.sum(pending, 0) == 0)) | (tl.load(error_ptr) != 0)
        if now - begin > TIMEOUT_NS:
            tl.store(error_ptr, 2)
            terminal = True
        if terminal:
            selected = tl.full((32,), 0, tl.int32)
            tl.store(eos_ptr, 1)
    if emit & (tl.load(error_ptr) == 0):
        padded = (selected + 63) // 64 * 64
        destination = tl.cumsum(padded, 0) - padded
        tl.store(batch_psum + experts, destination + selected)
        remaining = selected
        nseen = tl.sum(tl.load(seen + sources), 0)
        for order_idx in range(8):
            if order_idx < nseen:
                source = tl.load(source_order + order_idx)
                offsets = source * 32 + experts
                used = tl.load(consumed + offsets)
                counts = tl.load(source_counts + offsets)
                take = tl.minimum(remaining, counts - used)
                tl.store(batch_starts + offsets, tl.load(native_starts + offsets) + used)
                tl.store(batch_counts + offsets, take)
                tl.store(batch_destinations + offsets, destination + selected - remaining)
                tl.store(consumed + offsets, used + take)
                remaining -= take
        tl.store(history_counts + batch_index * 32 + experts, selected)
    tl.store(history_times + batch_index * 3 + 1, _global_ns())


@triton.jit(do_not_specialize=["generation", "batch_index"],
            do_not_specialize_on_alignment=["generation", "batch_index"])
def _retire_batch(seen, source_counts, batch_counts, completed, completed_prefix, done,
                  consumed, eos_ptr, error_ptr, history_times,
                  generation, batch_index, LAST: tl.constexpr):
    sources, experts = tl.arange(0, 8), tl.arange(0, 32)
    matrix = sources[:, None] * 32 + experts[None, :]
    fragments = tl.load(batch_counts + matrix)
    prefix = tl.load(completed_prefix + matrix) + fragments
    # Publication is strictly after weighted scatter. A token-return reader
    # acquires each expert prefix; aggregate source counts alone are unsafe
    # when the source contributes to experts with different progress.
    tl.inline_asm_elementwise(
        "st.release.sys.global.u32 [$1], $2; mov.u32 $0, 0;",
        constraints="=r,l,r", args=[completed_prefix + matrix, prefix],
        dtype=tl.int32, is_pure=False, pack=1)
    contribution = tl.sum(fragments, 1)
    total = tl.sum(tl.load(source_counts + matrix), 1)
    finished = tl.load(completed + sources) + contribution
    tl.store(completed + sources, finished)
    known = tl.load(seen + sources) != 0
    complete = known & (finished == total) & (tl.load(error_ptr) == 0)
    # All weighted scatter stores precede this kernel in the same stream.
    # Each lane receives an independent generation-qualified release.
    old_done = tl.load(done + sources)
    value = tl.where(complete, generation, old_done).to(tl.int64)
    tl.inline_asm_elementwise(
        "st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;",
        constraints="=r,l,l", args=[done + sources, value],
        dtype=tl.int32, is_pure=False, pack=1)
    all_complete = tl.sum(complete.to(tl.int32), 0) == 8
    if all_complete:
        tl.store(eos_ptr, 1)
    if LAST:
        if not all_complete:
            if tl.load(error_ptr) == 0:
                tl.store(error_ptr, 3)  # Static domain/batch-cap invariant failed.
    tl.store(history_times + batch_index * 3 + 2, _global_ns())


@dataclass
class RowTaskRun:
    output: torch.Tensor
    lane_done: torch.Tensor
    completed: torch.cuda.Event
    owner: object
    return_owner: object | None = None


class RowTaskWorkspace:
    """One leased experiment workspace; reuse requires its completed event.

    The caller separately owns lane_output until every native return ends.
    This class never sends ingress/return ACKs or mutates ElasticBuffer state.
    """

    def __init__(self, config: RowTaskConfig, *, device, lane_capacity,
                 hidden=4096, intermediate=2048, num_sms=78, shared_scratch=None,
                 num_sources=8, num_experts=32):
        if hidden != 4096 or intermediate != 2048 or lane_capacity <= 0:
            raise ValueError("prototype is limited to H4096/I2048 and positive capacity")
        self.config, self.device = config, torch.device(device)
        self.lane_capacity = lane_capacity
        self.num_sources = num_sources
        self.num_experts = num_experts
        self.hidden, self.intermediate, self.num_sms = hidden, intermediate, num_sms
        self.stream = torch.cuda.Stream(device=self.device)
        self.last_completed = None
        self._reuse_after = None
        self.prepared = False
        self._prepared_signature = None
        m = config.batch_capacity

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=self.device)

        self.seen = empty((num_sources,), torch.int32)
        self.order = empty((num_sources,), torch.int32)
        self.times = empty((num_sources,), torch.int64)
        self.source_starts = empty((num_sources, num_experts), torch.int32)
        self.source_counts = empty((num_sources, num_experts), torch.int32)
        self.consumed = empty((num_sources, num_experts), torch.int32)
        self.starts = empty((num_sources, num_experts), torch.int32)
        self.counts = empty((num_sources, num_experts), torch.int32)
        self.destinations = empty((num_sources, num_experts), torch.int32)
        self.psum = empty((num_experts,), torch.int32)
        self.eos = empty((1,), torch.int32)
        self.error = empty((1,), torch.int32)
        self.completed_rows = empty((num_sources,), torch.int32)
        self.completed_prefix = empty((num_sources, num_experts), torch.int32)
        self.done = empty((num_sources,), torch.int64)
        self.history_counts = empty((config.max_batches, num_experts), torch.int32)
        self.history_times = empty((config.max_batches, 3), torch.int64)
        self.batch_events = tuple(torch.cuda.Event() for _ in range(config.max_batches))
        if shared_scratch is None:
            self.x = empty((m, hidden), torch.float8_e4m3fn)
            self.scales_storage = empty((hidden // 128, m), torch.float32)
            self.scales = self.scales_storage.t()
            self.gate = empty((m, 2 * intermediate), torch.bfloat16)
            self.down = empty((m, intermediate), torch.float8_e4m3fn)
            self.down_scales_storage = empty((intermediate // 128, m), torch.float32)
            self.down_scales = self.down_scales_storage.t()
            self.result = empty((m, hidden), torch.bfloat16)
        else:
            shared_scratch.bind(self, rows=m, device=self.device,
                                hidden=hidden, intermediate=intermediate)
        self.initialized = torch.cuda.Event()
        self.initialized.record(torch.cuda.current_stream(self.device))

    def _reset(self):
        for tensor in (self.seen, self.order, self.times, self.source_starts,
                       self.source_counts, self.consumed, self.eos, self.error,
                       self.completed_rows, self.completed_prefix, self.done):
            tensor.zero_()

    def _validate(self, lane_x, lane_scales, lane_weights, lane_output, psum, ready):
        token_map = getattr(self, "route_to_token", None)
        payload_rows = self.lane_capacity if token_map is None else self.lane_capacity // 6
        if token_map is not None and (
                token_map.shape != (self.num_sources, self.lane_capacity)
                or token_map.device != self.device or token_map.dtype != torch.int32
                or not token_map.is_contiguous() or payload_rows * 6 != self.lane_capacity):
            raise ValueError("invalid compact route-to-token map")
        if lane_x.shape != (self.num_sources, payload_rows, self.hidden):
            raise ValueError("unexpected native activation shape")
        if lane_x.dtype != torch.float8_e4m3fn:
            raise TypeError("activation must be FP8 e4m3")
        if lane_scales.shape != (self.num_sources, payload_rows, self.hidden // 128):
            raise ValueError("unexpected native scale shape")
        if lane_scales.dtype != torch.float32:
            raise TypeError("prototype needs native FP32 scales")
        if lane_weights.shape != (self.num_sources, self.lane_capacity) or lane_weights.dtype != torch.float32:
            raise ValueError("expected FP32 route weights in native lane order")
        if lane_output.shape != (self.num_sources, self.lane_capacity, self.hidden) or lane_output.dtype != torch.bfloat16:
            raise ValueError("expected full native BF16 lane output")
        if psum.shape != (self.num_sources, self.num_experts) or psum.dtype != torch.int32 or psum.stride(1) != 1:
            raise ValueError("unexpected native int32 expert psum shape or strides")
        if ready.shape != (self.num_sources,) or ready.dtype != torch.int64:
            raise ValueError("expected one int64 generation doorbell per source")
        tensors = (lane_x, lane_scales, lane_weights, lane_output, psum, ready)
        if any(t.device != self.device or not t.is_cuda for t in tensors):
            raise ValueError("all inputs must be on the workspace CUDA device")
        return tuple((tuple(t.shape), tuple(t.stride()), str(t.dtype)) for t in tensors)

    def _pack(self, lane_x, lane_scales):
        if getattr(self, 'expert_remap', False):
            from .deepep_row_expert_remap import _remap_row_expert_kernel
            _remap_row_expert_kernel[(32 * 4, triton.cdiv(self.hidden, 256))](
                lane_x, self.x, self.starts, self.destinations, self.counts, self.psum,
                self.x, lane_scales, self.scales,
                NATIVE_LANE_STRIDE=lane_x.stride(0), NATIVE_ROW_STRIDE=lane_x.stride(1),
                NATIVE_COL_STRIDE=lane_x.stride(2), MERGED_ROW_STRIDE=self.x.stride(0),
                ROUTE_LANE_STRIDE=0, ROUTE_ROW_STRIDE=0,
                SCALE_LANE_STRIDE=lane_scales.stride(0), SCALE_ROW_STRIDE=lane_scales.stride(1),
                SCALE_COL_STRIDE=lane_scales.stride(2), MERGED_SCALE_COL_STRIDE=self.scales.stride(1),
                SOURCES=8, EXPERTS=32, COLS=self.hidden, REVERSE=False, FUSE_SCALES=True,
                BLOCK_M=32, BLOCK_N=256, ROW_PARTS=4, num_warps=4)
            return
        # Same arithmetic as qualified rank merge, but compact M=32*cap and
        # selected source spans. No full-lane-capacity validator or grid.
        token_map = getattr(self, "route_to_token", None)
        _remap_rank_merged_rows_kernel[(self.num_sources * self.num_experts, triton.cdiv(self.hidden, 256))](
            lane_x, self.x, self.starts, self.destinations, self.counts,
            self.x, token_map if token_map is not None else self.x,
            lane_scales, self.scales, lane_x,
            source_lane_stride=lane_x.stride(0), source_row_stride=lane_x.stride(1),
            source_col_stride=lane_x.stride(2), destination_lane_stride=0,
            destination_row_stride=self.x.stride(0), destination_col_stride=1,
            route_lane_stride=0, route_row_stride=0,
            num_experts=self.num_experts, num_cols=self.hidden, REVERSE=False,
            APPLY_ROUTE_WEIGHT=False, WRITE_ROW_MAP=False,
            COMPACT_SOURCE=token_map is not None,
            lane_capacity=self.lane_capacity, BLOCK_M=32, BLOCK_N=256,
            FUSE_FP8_SCALES=True, scale_lane_stride=lane_scales.stride(0),
            scale_row_stride=lane_scales.stride(1), scale_col_stride=lane_scales.stride(2),
            destination_scale_col_stride=self.scales.stride(1),
            num_warps=4)

    def _scatter(self, lane_output, lane_weights, *, prepare_only=False):
        if getattr(self, 'expert_remap', False):
            from .deepep_row_expert_remap import _remap_row_expert_kernel
            grid = (32 * 4, triton.cdiv(self.hidden, 256))
            if prepare_only:
                launch = lambda *args, **kwargs: _remap_row_expert_kernel.warmup(
                    *args, grid=grid, **kwargs)
            else:
                launch = _remap_row_expert_kernel[grid]
            launch(
                lane_output, self.result, self.starts, self.destinations, self.counts, self.psum,
                lane_weights, self.result, self.result,
                NATIVE_LANE_STRIDE=lane_output.stride(0), NATIVE_ROW_STRIDE=lane_output.stride(1),
                NATIVE_COL_STRIDE=lane_output.stride(2), MERGED_ROW_STRIDE=self.result.stride(0),
                ROUTE_LANE_STRIDE=lane_weights.stride(0), ROUTE_ROW_STRIDE=lane_weights.stride(1),
                SCALE_LANE_STRIDE=0, SCALE_ROW_STRIDE=0, SCALE_COL_STRIDE=0,
                MERGED_SCALE_COL_STRIDE=0, SOURCES=8, EXPERTS=32, COLS=self.hidden,
                REVERSE=True, FUSE_SCALES=False, BLOCK_M=8, BLOCK_N=256, ROW_PARTS=4, num_warps=4)
            return
        grid = (8 * 32, triton.cdiv(self.hidden, 256))
        if prepare_only:
            launch = lambda *args, **kwargs: _remap_rank_merged_rows_kernel.warmup(
                *args, grid=grid, **kwargs)
        else:
            launch = _remap_rank_merged_rows_kernel[grid]
        launch(
            self.result, lane_output, self.starts, self.destinations, self.counts,
            lane_weights, self.result, self.result, self.result, self.result,
            source_lane_stride=0, source_row_stride=self.result.stride(0), source_col_stride=1,
            destination_lane_stride=lane_output.stride(0),
            destination_row_stride=lane_output.stride(1),
            destination_col_stride=lane_output.stride(2),
            route_lane_stride=lane_weights.stride(0), route_row_stride=lane_weights.stride(1),
            num_experts=32, num_cols=self.hidden, REVERSE=True,
            APPLY_ROUTE_WEIGHT=True, WRITE_ROW_MAP=False,
            lane_capacity=self.lane_capacity, BLOCK_M=8, BLOCK_N=256, num_warps=4)

    def _compute(self, weights, swiglu_limit, route_weights=None, *, source_id=None, native_ends=None):
        import deep_gemm
        from sglang.srt.layers.moe.async_ffn_kernels.moe import silu_and_mul_psum_post_quant
        from sglang.srt.layers.deep_gemm_wrapper.entrypoint import contiguous_layout_alignment_scope

        w13, s13, w2, s2 = weights
        # The planner and activation kernel place each expert at a BM64 boundary.
        # Both grouped GEMMs must use that layout while recording the slot graph.
        integrated = (self.num_sources, self.num_experts) in GEOMETRIES
        with _ffn_block_scope(integrated), contiguous_layout_alignment_scope(64):
            if deep_gemm.get_mk_alignment_for_contiguous_layout() != 64:
                raise RuntimeError("Async FFN slots require BM64 grouped GEMM alignment")
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                (self.x, self.scales), (w13, s13), self.gate, self.psum,
                use_psum_layout=True, compiled_dims="nk")
            silu_and_mul_psum_post_quant(
                self.gate, self.down, self.down_scales, 128, self.psum,
                expert_alignment=64, swiglu_limit=swiglu_limit,
                use_pdl=False, round_bf16=True, column_major_scales=True,
                warp_row_map=True)
            if route_weights is not None:
                from sglang.kernels.ops.moe.ep_moe_kernels import weight_slot_scales_
                weight_slot_scales_(self.down_scales, route_weights, self.starts, self.destinations,
                                    self.counts, self.psum, source_id=source_id, native_ends=native_ends)
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                (self.down, self.down_scales), (w2, s2), self.result, self.psum,
                use_psum_layout=True, compiled_dims="nk")

    def _enqueue(self, lane_x, lane_scales, lane_weights, lane_output,
                 native_psum, ready, generation, weights, swiglu_limit,
                 after_batch=None):
        import deep_gemm
        if self.last_completed is not None and self._reuse_after is None:
            raise RuntimeError("retire_after must cover every prior lane_done/output consumer")
        previous_sms = deep_gemm.get_num_sms()
        deep_gemm.set_num_sms(self.num_sms)
        try:
            self.stream.wait_event(self.initialized)
            # prepare() already completed these exact weight allocations.
            # Native pack doorbells own activation/metadata readiness. Waiting
            # on the caller's source stream here would delay every ready source
            # behind this rank's own attention/input production.
            if self._reuse_after is not None:
                self.stream.wait_event(self._reuse_after)
            self._reuse_after = None
            with torch.cuda.stream(self.stream):
                self._reset()
                cfg = self.config
                for batch in range(cfg.max_batches):
                    _plan_batch[(1,)](
                        native_psum, ready, self.seen, self.order, self.times,
                        self.source_starts, self.source_counts, self.consumed,
                        self.starts, self.counts, self.destinations, self.psum,
                        self.eos, self.error, self.history_counts, self.history_times,
                        generation, batch,
                        PSUM_STRIDE=native_psum.stride(0), READY_STRIDE=ready.stride(0),
                        MIN_ROWS=cfg.launch_min_rows, CAP_ROWS=cfg.task_cap_rows,
                        EXPECTED_ROWS=cfg.balanced_rows,
                        DEADLINE_NS=-1 if cfg.deadline_ns is None else cfg.deadline_ns,
                        TIMEOUT_NS=cfg.timeout_ns, num_warps=4)
                    self._pack(lane_x, lane_scales)
                    self._compute(weights, swiglu_limit)
                    self._scatter(lane_output, lane_weights)
                    _retire_batch[(1,)](
                        self.seen, self.source_counts, self.counts,
                        self.completed_rows, self.completed_prefix, self.done, self.consumed,
                        self.eos, self.error, self.history_times, generation, batch,
                        LAST=batch == cfg.max_batches - 1, num_warps=4)
                    if after_batch is not None:
                        # Make this producer visible to CUDA scheduling before
                        # submitting a nonblocking opportunistic return scan.
                        batch_ready = self.batch_events[batch]
                        batch_ready.record(self.stream)
                        after_batch(batch, batch_ready, self)
                completed = torch.cuda.Event()
                completed.record(self.stream)
                self.last_completed = completed
            for tensor in (lane_x, lane_scales, lane_weights, lane_output,
                           native_psum, ready, *weights):
                tensor.record_stream(self.stream)
            # The returned run retains this workspace, and allocator stream
            # ownership also makes an early caller-side drop safe.
            for tensor in vars(self).values():
                if isinstance(tensor, torch.Tensor):
                    tensor.record_stream(self.stream)
            return RowTaskRun(lane_output, self.done, completed, self)
        finally:
            deep_gemm.set_num_sms(previous_sms)

    def prepare(self, lane_x, lane_scales, lane_weights, lane_output,
                native_psum, ready, *, generation, weights, swiglu_limit=10.0):
        """Compile/preload an exact variant using a fully published fixture.

        This untimed setup is allowed to synchronize. The caller must publish
        all8 ready flags before entering; live future-dependent waits are not
        a safe cold-compile warmup. prepare runs the entire chain to cover the
        final retirement specialization and post-EOS empty GEMMs as well.
        """
        signature = self._validate(lane_x, lane_scales, lane_weights, lane_output,
                                   native_psum, ready)
        # This setup-only guard is not runtime readiness polling.
        if ready.cpu().tolist() != [generation] * 8:
            raise ValueError("prepare requires all8 source-ready publications already complete")
        run = self._enqueue(lane_x, lane_scales, lane_weights, lane_output,
                            native_psum, ready, generation, weights, swiglu_limit)
        run.completed.synchronize()
        if self.error.item():
            raise RuntimeError(f"row-task prepare planner error {self.error.item()}")
        self.prepared = True
        self._prepared_signature = (signature, float(swiglu_limit),
                                    tuple((tuple(t.shape), tuple(t.stride()), str(t.dtype), t.data_ptr())
                                          for t in weights))
        # Setup has no native consumers. Subsequent measured generations must
        # explicitly retire after the actual native return/readers instead.
        self.retire_after(run.completed)
        return run

    def retire_after(self, event):
        """Authorize control/scratch reuse after ALL consumers on the GPU.

        Compute-only workers pass run.completed. Native integration passes
        the generation's epoch_drained event; compute completion alone would
        allow done flags to be reset before a return stream acquires them.
        """
        if self.last_completed is None:
            raise RuntimeError("cannot retire an unused row-task workspace")
        self._reuse_after = event

    def submit(self, lane_x, lane_scales, lane_weights, lane_output,
               native_psum, ready, *, generation, weights, swiglu_limit=10.0,
               after_batch=None):
        signature = self._validate(lane_x, lane_scales, lane_weights, lane_output,
                                   native_psum, ready)
        wanted = (signature, float(swiglu_limit),
                  tuple((tuple(t.shape), tuple(t.stride()), str(t.dtype), t.data_ptr()) for t in weights))
        if not self.prepared or wanted != self._prepared_signature:
            raise RuntimeError("prepare the exact row-task variant before submitting live waits")
        if not 0 < generation < (1 << 63):
            raise ValueError("generation must be a positive signed64 value")
        return self._enqueue(lane_x, lane_scales, lane_weights, lane_output,
                             native_psum, ready, generation, weights, swiglu_limit,
                             after_batch=after_batch)

    def audit_after_completion(self):
        """Test-only readback. Caller must finish/retire native return separately."""
        if self.last_completed is None:
            raise RuntimeError("workspace has no submitted run")
        self.last_completed.synchronize()
        error = self.error.item()
        counts = self.history_counts.cpu().tolist()
        return dict(error=error, eos=self.eos.item(), seen=self.seen.cpu().tolist(),
                    source_order=self.order.cpu().tolist(),
                    source_first_observed_ns=self.times.cpu().tolist(),
                    completed_rows=self.completed_rows.cpu().tolist(),
                    completed_prefix=self.completed_prefix.cpu().tolist(),
                    done=self.done.cpu().tolist(), batch_counts=counts,
                    batch_times_ns=self.history_times.cpu().tolist(),
                    nonempty_batches=sum(any(v) for v in counts),
                    prequeued_batches=self.config.max_batches,
                    launch_min_rows=self.config.launch_min_rows,
                    task_cap_rows=self.config.task_cap_rows,
                    deadline_ns=self.config.deadline_ns,
                    scope="balanced fixture compute only; native ACK unchanged")


def finish_native_dispatch(dispatch, run, *, streams, drain_stream):
    """Reuse qualified whole-lane return/reduce and ACK, without changing math.

    All bounded FFN batches must already be submitted. This wrapper is for
    the isolated EP8 worker; it does not enable this path in model execution.
    """
    from cuda.bindings import driver as cuda
    from .deepep_streaming import DeepEPStreamingLayerResult, _require_per_lane_release

    if len(streams) != 8 or run.output.shape != dispatch.x.shape:
        raise ValueError("native finish requires8 streams and full native lane output")

    def wait(stream, values, lane):
        result = cuda.cuStreamWaitValue64(
            cuda.CUstream(stream.cuda_stream),
            cuda.CUdeviceptr(values.data_ptr() + lane * values.stride(0) * values.element_size()),
            dispatch.generation, int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ))
        if result[0] != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"row-task native wait failed: {result}")

    metadata_capacity = dispatch.src_metadata.size(0) // 8
    source_stream = torch.cuda.current_stream(dispatch.x.device)
    release_lane = _require_per_lane_release(dispatch.buffer)
    returns = []
    for lane, stream in enumerate(streams):
        wait(stream, run.lane_done, lane)
        with torch.cuda.stream(stream):
            metadata = dispatch.src_metadata.narrow(0, lane * metadata_capacity, metadata_capacity)
            dispatch.buffer.streaming_combine_return(
                run.output[lane], metadata, lane, dispatch.generation)
            release_lane(lane, dispatch.generation)
            done = torch.cuda.Event()
            done.record(stream)
            returns.append(done)
        for tensor in (run.output, run.lane_done, dispatch.src_metadata,
                       dispatch.expert_psum, dispatch.route_weights, dispatch.x, dispatch.sf):
            tensor.record_stream(stream)
    inbound = dispatch.buffer.get_streaming_return_ready_seq()
    for lane in range(8):
        wait(source_stream, inbound, lane)
    output, source_ready = dispatch.buffer.streaming_combine_reduce(
        dispatch.source_topk_idx, dispatch.generation)
    with torch.cuda.stream(drain_stream):
        source_ready.current_stream_wait()
        for done in returns:
            drain_stream.wait_event(done)
        # Covers remaining EOS no-op planners as well as useful output work.
        drain_stream.wait_event(run.completed)
        dispatch.transport_event.current_stream_wait()
        dispatch.buffer.release_streaming_lane_view()
        epoch_drained = torch.cuda.Event()
        epoch_drained.record(drain_stream)
    run.owner.retire_after(epoch_drained)
    return DeepEPStreamingLayerResult(
        output=output, source_ready=source_ready, source_stream=source_stream,
        epoch_drained=epoch_drained, lane_return_done=tuple(returns),
        dispatch=dispatch)

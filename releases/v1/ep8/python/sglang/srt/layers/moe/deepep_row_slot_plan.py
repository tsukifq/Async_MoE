"""Single-scan slot planner. Capacity violations fail closed before any pack."""
import triton
import triton.language as tl
from .deepep_row_tasks import _global_ns, _acquire_generation, _acquire_generation_uniform
from .deepep_row_pool_kernels import _waterfill_rows
from .deepep_row_slot_nodes import _update_slot_nodes

@triton.jit()
def _plan_slot(
    native_psum, native_ready, seen, source_order, source_times,
    native_starts, source_counts, consumed,
    batch_starts, batch_counts, batch_destinations, batch_psum,
    eos_ptr, error_ptr, history_counts, history_times,
    generation_ptr, iteration_ptr,
    PSUM_STRIDE: tl.constexpr, READY_STRIDE: tl.constexpr,
    NUM_SOURCES: tl.constexpr, NUM_EXPERTS: tl.constexpr,
    MIN_ROWS: tl.constexpr, CAP_ROWS: tl.constexpr, LANE_CAPACITY: tl.constexpr,
    DEADLINE_NS: tl.constexpr, TIMEOUT_NS: tl.constexpr, POOLED_BUDGET: tl.constexpr = False,
    SINGLE_PASS: tl.constexpr = False,
    NATIVE_ALIGNMENT: tl.constexpr = 128,
    POOL_WATERFILL: tl.constexpr = False,
    COMPLETE_OWN_IN_BATCH: tl.constexpr = False,
    OWN_SOURCE: tl.constexpr = -1,
    FIXED_PAIR: tl.constexpr = -1,
    node_updates=None, node_updates_ready=None,
    UPDATE_EMPTY_NODES: tl.constexpr = False,
):
    generation = tl.load(generation_ptr)
    batch_index = tl.load(iteration_ptr) % 256
    experts = tl.arange(0, NUM_EXPERTS)
    sources = tl.arange(0, NUM_SOURCES)
    matrix = sources[:, None] * NUM_EXPERTS + experts[None, :]
    # These maps are only reused after previous-batch scatter/retire in this
    # same stream. Clear every source, including sources not published yet.
    tl.store(batch_starts + matrix, 0)
    tl.store(batch_counts + matrix, 0)
    tl.store(batch_destinations + matrix, 0)
    tl.store(batch_psum + experts, 0)
    tl.store(history_counts + batch_index * NUM_EXPERTS + experts, 0)
    begin = _global_ns()
    tl.store(history_times + batch_index * 3, begin)
    selected = tl.full((NUM_EXPERTS,), 0, tl.int32)
    terminal = (tl.load(eos_ptr) != 0) | (tl.load(error_ptr) != 0)
    emit = tl.full((), False, tl.int1)
    scanned = tl.full((), False, tl.int1)
    while not (terminal | emit | scanned):
        now = _global_ns()
        next_order = tl.sum(tl.load(seen + sources), 0)
        # Source-independent polling: a low-ranked late source cannot block
        # a higher-ranked ready one. Timestamp means first observation here.
        for source in tl.static_range(0, NUM_SOURCES):
            if (FIXED_PAIR < 0 or source // 2 == FIXED_PAIR) and tl.load(seen + source) == 0:
                ready = _acquire_generation_uniform(native_ready + source * READY_STRIDE)
                if ready == generation:
                    ends = tl.load(native_psum + source * PSUM_STRIDE + experts)
                    previous = tl.load(native_psum + source * PSUM_STRIDE + experts - 1,
                                       experts > 0, other=0)
                    starts = (previous + NATIVE_ALIGNMENT - 1) // NATIVE_ALIGNMENT * NATIVE_ALIGNMENT
                    counts = ends - starts
                    valid = (counts >= 0) & (ends <= LANE_CAPACITY)
                    if tl.sum(valid.to(tl.int32), 0) != NUM_EXPERTS:
                        tl.store(error_ptr, 1)
                    tl.store(source_order + next_order, source)
                    next_order += 1
                    tl.store(source_times + source, now)
                    tl.store(native_starts + source * NUM_EXPERTS + experts, starts)
                    tl.store(source_counts + source * NUM_EXPERTS + experts, counts)
                    tl.store(seen + source, 1)
        # Snapshot stores above and the matrix reductions below may use
        # different Triton thread layouts. Establish a CTA memory boundary.
        tl.debug_barrier()
        known = tl.load(seen + sources)
        all_seen = tl.sum(known, 0) == NUM_SOURCES
        available = tl.load(source_counts + matrix) - tl.load(consumed + matrix)
        pending = tl.sum(available, 0)
        timestamps = tl.load(source_times + sources)
        oldest = tl.min(tl.where(available > 0, timestamps[:, None], 0x7fffffffffffffff), 0)
        expired = tl.full((NUM_EXPERTS,), False, tl.int1)
        if DEADLINE_NS >= 0:
            expired = (pending > 0) & (now - oldest >= DEADLINE_NS)
        may_flush = expired | all_seen
        full_rows = pending // 64 * 64
        eligible = (pending > 0) & (may_flush | (pending >= MIN_ROWS))
        cap = tl.full((), CAP_ROWS, tl.int32)
        if POOLED_BUDGET:
            # Keep the original 32*CAP_ROWS physical scratch budget. When
            # fewer experts have ready work, let each use a larger share.
            active = tl.maximum(tl.sum(eligible.to(tl.int32), 0), 1)
            cap = (NUM_EXPERTS * CAP_ROWS // (active * 64)) * 64
        selected = tl.where(may_flush, tl.minimum(pending, cap),
                            tl.where(pending >= MIN_ROWS,
                                     tl.minimum(full_rows, cap), 0))
        if POOL_WATERFILL:
            # Keep the same BM64/tail/deadline eligibility and source FIFO.
            # Only remove per-expert quotas when the shared scratch can hold
            # more of the work that is already eligible right now.
            candidate = tl.where(may_flush, pending,
                                 tl.where(pending >= MIN_ROWS, full_rows, 0))
            selected = _waterfill_rows(candidate, NUM_EXPERTS * CAP_ROWS // 64)
        if COMPLETE_OWN_IN_BATCH:
            tl.static_assert(POOL_WATERFILL)
            tl.static_assert(OWN_SOURCE >= 0 and OWN_SOURCE < NUM_SOURCES)
            # Preserve a useful existing GEMM rather than launching an idle
            # tail-only batch. Extend only experts where the observed own
            # source would otherwise leave a prefix unfinished. Source FIFO
            # and all scatter/return retirement dependencies stay unchanged.
            own_known = tl.load(seen + OWN_SOURCE) != 0
            if (not all_seen) & own_known & (tl.sum(selected, 0) > 0):
                own_left = (tl.load(source_counts + OWN_SOURCE * NUM_EXPERTS + experts)
                            - tl.load(consumed + OWN_SOURCE * NUM_EXPERTS + experts))
                if tl.sum(own_left, 0) > 0:
                    required = tl.full((NUM_EXPERTS,), 0, tl.int32)
                    before_own = tl.full((), True, tl.int1)
                    nseen = tl.sum(known, 0)
                    for order_idx in range(NUM_SOURCES):
                        if order_idx < nseen:
                            prefix_source = tl.load(source_order + order_idx)
                            if before_own:
                                offsets = prefix_source * NUM_EXPERTS + experts
                                required += (tl.load(source_counts + offsets)
                                             - tl.load(consumed + offsets))
                            if prefix_source == OWN_SOURCE:
                                before_own = tl.full((), False, tl.int1)
                    needs_extension = (own_left > 0) & (selected < required)
                    finish_prefix = tl.minimum(pending, (required + 63) // 64 * 64)
                    extended = tl.where(needs_extension, tl.maximum(selected, finish_prefix), selected)
                    fits = tl.sum((extended + 63) // 64 * 64, 0) <= NUM_EXPERTS * CAP_ROWS
                    selected = tl.where(fits, extended, selected)
        if FIXED_PAIR >= 0:
            selected = pending
        padded_total = tl.sum((selected + 63) // 64 * 64, 0)
        if padded_total > NUM_EXPERTS * CAP_ROWS:
            tl.store(error_ptr, 4)  # Pooled physical capacity invariant.
        emit = tl.sum(selected, 0) > 0
        terminal = (all_seen & (tl.sum(pending, 0) == 0)) | (tl.load(error_ptr) != 0)
        if now - begin > TIMEOUT_NS:
            tl.store(error_ptr, 2)
            terminal = True
        if terminal:
            selected = tl.full((NUM_EXPERTS,), 0, tl.int32)
            tl.store(eos_ptr, 1)
        if SINGLE_PASS:
            # No ready full tiles is an idle return, not EOS. A later ingress
            # notification resumes planning; keep the same BM64/tail policy.
            scanned = True
    if tl.load(error_ptr) != 0:
        tl.inline_asm_elementwise("trap; mov.u32 $0, 0;", constraints="=r", args=[],
                                  dtype=tl.int32, is_pure=False, pack=1)
    if emit & (tl.load(error_ptr) == 0):
        padded = (selected + 63) // 64 * 64
        destination = tl.cumsum(padded, 0) - padded
        tl.store(batch_psum + experts, destination + selected)
        remaining = selected
        nseen = tl.sum(tl.load(seen + sources), 0)
        for order_idx in range(NUM_SOURCES):
            if order_idx < nseen:
                source = tl.load(source_order + order_idx)
                offsets = source * NUM_EXPERTS + experts
                used = tl.load(consumed + offsets)
                counts = tl.load(source_counts + offsets)
                take = tl.minimum(remaining, counts - used)
                tl.store(batch_starts + offsets, tl.load(native_starts + offsets) + used)
                tl.store(batch_counts + offsets, take)
                tl.store(batch_destinations + offsets, destination + selected - remaining)
                tl.store(consumed + offsets, used + take)
                remaining -= take
        tl.store(history_counts + batch_index * NUM_EXPERTS + experts, selected)
    tl.store(history_times + batch_index * 3 + 1, _global_ns())
    if UPDATE_EMPTY_NODES:
        tl.debug_barrier()
        _update_slot_nodes(node_updates, tl.sum(selected, 0) > 0, node_updates_ready)

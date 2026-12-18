"""One finite plan; waterfill sequences only plans, fixed pairs are independent."""
import triton
import triton.language as tl
from .deepep_row_tasks import _global_ns, _acquire_generation_uniform
from .deepep_row_pool_kernels import _waterfill_rows
from .deepep_row_slot_nodes import _update_slot_nodes


@triton.jit
def _uniform_wave_time():
    # Only thread zero reads the clock. All four warps must agree about
    # re-entering the planner loop before reaching its CTA barriers.
    leader = tl.arange(0, 128) == 0
    times = tl.inline_asm_elementwise(
        "mov.u64 $0, 0; @$1 mov.u64 $0, %globaltimer;",
        constraints="=l,b", args=[leader], dtype=tl.int64, is_pure=False, pack=1)
    return tl.sum(times, 0)


@triton.jit
def _release_plan_sequence(seq, value):
    lane = tl.arange(0, 128)
    tl.inline_asm_elementwise('membar.sys; mov.u32 $0, $1;', constraints='=r,r',
        args=[lane], dtype=tl.int32, is_pure=False, pack=1)
    tl.debug_barrier()
    tid = tl.inline_asm_elementwise('mov.u32 $0, %tid.x;', constraints='=r',
        args=[], dtype=tl.int32, is_pure=False, pack=1)
    if tid == 0:
        tl.inline_asm_elementwise('st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;',
            constraints='=r,l,l', args=[seq, value.to(tl.int64)],
            dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _plan_slot_parallel(native_psum, native_ready, seen, order, times,
    native_starts, source_counts, consumed, starts, counts, destinations, psum,
    error, history_counts, history_times, generation, plan_seq,
    retire_totals, retire_known,
    PSUM_STRIDE: tl.constexpr, READY_STRIDE: tl.constexpr,
    NUM_SOURCES: tl.constexpr, NUM_EXPERTS: tl.constexpr,
    CAP_ROWS: tl.constexpr, LANE_CAPACITY: tl.constexpr,
    SLOT: tl.constexpr, FIXED_PAIR: tl.constexpr, FINAL: tl.constexpr,
    node_updates=None, node_updates_ready=None, UPDATE_EMPTY_NODES: tl.constexpr = False, UPDATE_COUNT: tl.constexpr = 5,
    NATIVE_ALIGNMENT: tl.constexpr = 128,
    FIRST_ROWS: tl.constexpr = 0, FIRST_WAIT_NS: tl.constexpr = 0,
    wave_log=None, LOG_DEPTH: tl.constexpr = 0):
    tag = tl.load(generation)
    sources, experts = tl.arange(0, NUM_SOURCES), tl.arange(0, 64 if NUM_EXPERTS == 34 else NUM_EXPERTS)
    live = experts < NUM_EXPERTS
    matrix = sources[:, None] * NUM_EXPERTS + experts[None, :]
    allowed = tl.full((NUM_SOURCES,), True, tl.int1)
    if FIXED_PAIR >= 0:
        allowed = sources // 2 == FIXED_PAIR
    else:
        # Hardware stream wait precedes the kernel. The explicit acquire is
        # a validation/read-order edge, never an SM-resident polling loop.
        if _acquire_generation_uniform(plan_seq) < SLOT:
            tl.store(error, 9)
    tl.store(starts + matrix, 0, live[None, :])
    tl.store(counts + matrix, 0, live[None, :])
    tl.store(destinations + matrix, 0, live[None, :])
    tl.store(psum + experts, 0, live)
    tl.store(history_counts + SLOT * NUM_EXPERTS + experts, 0, live)
    begin = _global_ns()
    tl.store(history_times + SLOT * 3, begin)
    known = tl.load(seen + sources, allowed, other=0)
    next_order = tl.sum(known, 0)
    for source in tl.static_range(NUM_SOURCES):
        if FIXED_PAIR < 0 or source // 2 == FIXED_PAIR:
            if tl.load(seen + source) == 0:
                if _acquire_generation_uniform(native_ready + source * READY_STRIDE) == tag:
                    ends = tl.load(native_psum + source * PSUM_STRIDE + experts, live, other=0)
                    previous = tl.load(native_psum + source * PSUM_STRIDE + experts - 1,
                                       (experts > 0) & live, other=0)
                    origin = (previous + NATIVE_ALIGNMENT - 1) // NATIVE_ALIGNMENT * NATIVE_ALIGNMENT
                    n = ends - origin
                    if tl.sum(((n < 0) | (ends > LANE_CAPACITY)).to(tl.int32), 0):
                        tl.store(error, 1)
                    if FIXED_PAIR >= 0:
                        tl.store(order + source, source)
                    else:
                        tl.store(order + next_order, source)
                        next_order += 1
                    tl.store(times + source, begin)
                    tl.store(native_starts + source * NUM_EXPERTS + experts, origin, live)
                    tl.store(source_counts + source * NUM_EXPERTS + experts, n, live)
                    tl.store(seen + source, 1)
    tl.debug_barrier()
    known = tl.load(seen + sources, allowed, other=0)
    all_seen = tl.sum(known, 0) == NUM_SOURCES
    total_matrix = tl.load(source_counts + matrix, allowed[:, None] & live[None, :], other=0)
    used_matrix = tl.load(consumed + matrix, allowed[:, None] & live[None, :], other=0)
    pending = tl.sum(total_matrix - used_matrix, 0)
    if SLOT == 0 and FIRST_ROWS > 0 and FIXED_PAIR < 0:
        usable = tl.sum(pending // 64 * 64, 0)
        deadline = _uniform_wave_time() + FIRST_WAIT_NS
        while (not all_seen) & (usable < FIRST_ROWS) & (_uniform_wave_time() < deadline) & (tl.load(error) == 0):
            known = tl.load(seen + sources, allowed, other=0)
            next_order = tl.sum(known, 0)
            for source in tl.static_range(NUM_SOURCES):
                if FIXED_PAIR < 0 or source // 2 == FIXED_PAIR:
                    if tl.load(seen + source) == 0:
                        if _acquire_generation_uniform(native_ready + source * READY_STRIDE) == tag:
                            ends = tl.load(native_psum + source * PSUM_STRIDE + experts, live, other=0)
                            previous = tl.load(native_psum + source * PSUM_STRIDE + experts - 1,
                                               (experts > 0) & live, other=0)
                            origin = (previous + NATIVE_ALIGNMENT - 1) // NATIVE_ALIGNMENT * NATIVE_ALIGNMENT
                            n = ends - origin
                            if tl.sum(((n < 0) | (ends > LANE_CAPACITY)).to(tl.int32), 0):
                                tl.store(error, 1)
                            if FIXED_PAIR >= 0:
                                tl.store(order + source, source)
                            else:
                                tl.store(order + next_order, source)
                                next_order += 1
                            tl.store(times + source, begin)
                            tl.store(native_starts + source * NUM_EXPERTS + experts, origin, live)
                            tl.store(source_counts + source * NUM_EXPERTS + experts, n, live)
                            tl.store(seen + source, 1)
            tl.debug_barrier()
            known = tl.load(seen + sources, allowed, other=0)
            all_seen = tl.sum(known, 0) == NUM_SOURCES
            total_matrix = tl.load(source_counts + matrix, allowed[:, None] & live[None, :], other=0)
            used_matrix = tl.load(consumed + matrix, allowed[:, None] & live[None, :], other=0)
            pending = tl.sum(total_matrix - used_matrix, 0)
            usable = tl.sum(pending // 64 * 64, 0)
    if FIXED_PAIR >= 0:
        if tl.sum(known, 0) != 2:
            tl.store(error, 10)
        selected = pending
    else:
        candidate = tl.where(all_seen, pending, pending // 64 * 64)
        selected = _waterfill_rows(candidate, NUM_EXPERTS * CAP_ROWS // 64)
    padded = (selected + 63) // 64 * 64
    if tl.sum(padded, 0) > NUM_EXPERTS * CAP_ROWS:
        tl.store(error, 4)
    destination = tl.cumsum(padded, 0) - padded
    tl.store(psum + experts, destination + selected, live)
    remaining = selected
    nseen = tl.sum(known, 0)
    for index in range(NUM_SOURCES):
        take_source = index < nseen
        if FIXED_PAIR >= 0:
            take_source = index < 2
        if take_source:
            if FIXED_PAIR >= 0:
                chosen_source = FIXED_PAIR * 2 + index
            else:
                chosen_source = tl.load(order + index)
            offsets = chosen_source * NUM_EXPERTS + experts
            used = tl.load(consumed + offsets, live, other=0)
            n = tl.load(source_counts + offsets, live, other=0)
            take = tl.minimum(remaining, n - used)
            tl.store(starts + offsets, tl.load(native_starts + offsets, live, other=0) + used, live)
            tl.store(counts + offsets, take, live)
            tl.store(destinations + offsets, destination + selected - remaining, live)
            tl.store(consumed + offsets, used + take, live)
            remaining -= take
    # consumed is written by the 32-expert vector above and read below as
    # an 8x32 matrix with a different CTA layout. Join all participating
    # warps before checking leftovers, just as after source metadata stores.
    tl.debug_barrier()
    if (FINAL and FIXED_PAIR < 0) or FIXED_PAIR >= 0:
        left = tl.sum(tl.load(source_counts + matrix, allowed[:, None] & live[None, :], other=0) -
                      tl.load(consumed + matrix, allowed[:, None] & live[None, :], other=0), 0)
        if tl.sum(left, 0) != 0 or (FIXED_PAIR < 0 and not all_seen):
            tl.store(error, 6)
    tl.store(retire_known + sources, known)
    tl.store(retire_totals + sources, tl.sum(total_matrix, 1))
    tl.store(history_counts + SLOT * NUM_EXPERTS + experts, selected, live)
    tl.store(history_times + SLOT * 3 + 1, _global_ns())
    if LOG_DEPTH:
        rec = wave_log + ((tag % LOG_DEPTH) * NUM_SOURCES + SLOT) * 8
        tl.store(rec, tag)
        tl.store(rec + 1, tl.sum(selected, 0))
        tl.store(rec + 2, tl.sum(padded, 0))
        tl.store(rec + 3, tl.sum(known << sources, 0))
        tl.store(rec + 4, begin)
        tl.store(rec + 5, _global_ns())
        tl.store(rec + 6, tl.sum(pending, 0))
        tl.store(rec + 7, tl.sum((selected > 0).to(tl.int32), 0))

    if tl.load(error) != 0:
        tl.device_print('multistream_plan_error',tl.load(error),SLOT,tag)
        tl.inline_asm_elementwise('trap; mov.u32 $0, 0;', constraints='=r',
            args=[], dtype=tl.int32, is_pure=False, pack=1)
    if UPDATE_EMPTY_NODES:
        tl.debug_barrier()
        _update_slot_nodes(node_updates, tl.sum(selected, 0) > 0, node_updates_ready, UPDATE_COUNT)
    if FIXED_PAIR < 0:
        _release_plan_sequence(plan_seq, tl.full((), SLOT + 1, tl.int64))

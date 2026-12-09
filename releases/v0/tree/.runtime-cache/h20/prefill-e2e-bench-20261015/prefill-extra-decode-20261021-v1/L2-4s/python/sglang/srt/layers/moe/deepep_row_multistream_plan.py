"""One finite plan; waterfill sequences only plans, fixed pairs are independent."""
import triton
import triton.language as tl
from .deepep_row_tasks import _global_ns, _acquire_generation_uniform
from .deepep_row_pool_kernels import _waterfill_rows
from .deepep_row_slot_nodes import _update_slot_nodes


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
    CAP_ROWS: tl.constexpr, LANE_CAPACITY: tl.constexpr,
    SLOT: tl.constexpr, FIXED_PAIR: tl.constexpr, FINAL: tl.constexpr,
    node_updates=None, node_updates_ready=None, UPDATE_EMPTY_NODES: tl.constexpr = False):
    tag = tl.load(generation)
    sources, experts = tl.arange(0, 8), tl.arange(0, 32)
    matrix = sources[:, None] * 32 + experts[None, :]
    allowed = tl.full((8,), True, tl.int1)
    if FIXED_PAIR >= 0:
        allowed = sources // 2 == FIXED_PAIR
    else:
        # Hardware stream wait precedes the kernel. The explicit acquire is
        # a validation/read-order edge, never an SM-resident polling loop.
        if _acquire_generation_uniform(plan_seq) < SLOT:
            tl.store(error, 9)
    tl.store(starts + matrix, 0)
    tl.store(counts + matrix, 0)
    tl.store(destinations + matrix, 0)
    tl.store(psum + experts, 0)
    tl.store(history_counts + SLOT * 32 + experts, 0)
    begin = _global_ns()
    tl.store(history_times + SLOT * 3, begin)
    known = tl.load(seen + sources, allowed, other=0)
    next_order = tl.sum(known, 0)
    for source in tl.static_range(8):
        if FIXED_PAIR < 0 or source // 2 == FIXED_PAIR:
            if tl.load(seen + source) == 0:
                if _acquire_generation_uniform(native_ready + source * READY_STRIDE) == tag:
                    ends = tl.load(native_psum + source * PSUM_STRIDE + experts)
                    previous = tl.load(native_psum + source * PSUM_STRIDE + experts - 1,
                                       experts > 0, other=0)
                    origin = (previous + 127) // 128 * 128
                    n = ends - origin
                    if tl.sum(((n < 0) | (ends > LANE_CAPACITY)).to(tl.int32), 0):
                        tl.store(error, 1)
                    if FIXED_PAIR >= 0:
                        tl.store(order + source, source)
                    else:
                        tl.store(order + next_order, source)
                        next_order += 1
                    tl.store(times + source, begin)
                    tl.store(native_starts + source * 32 + experts, origin)
                    tl.store(source_counts + source * 32 + experts, n)
                    tl.store(seen + source, 1)
    tl.debug_barrier()
    known = tl.load(seen + sources, allowed, other=0)
    all_seen = tl.sum(known, 0) == 8
    total_matrix = tl.load(source_counts + matrix, allowed[:, None], other=0)
    used_matrix = tl.load(consumed + matrix, allowed[:, None], other=0)
    pending = tl.sum(total_matrix - used_matrix, 0)
    if FIXED_PAIR >= 0:
        if tl.sum(known, 0) != 2:
            tl.store(error, 10)
        selected = pending
    else:
        candidate = tl.where(all_seen, pending, pending // 64 * 64)
        selected = _waterfill_rows(candidate, 32 * CAP_ROWS // 64)
    padded = (selected + 63) // 64 * 64
    if tl.sum(padded, 0) > 32 * CAP_ROWS:
        tl.store(error, 4)
    destination = tl.cumsum(padded, 0) - padded
    tl.store(psum + experts, destination + selected)
    remaining = selected
    nseen = tl.sum(known, 0)
    for index in range(8):
        take_source = index < nseen
        if FIXED_PAIR >= 0:
            take_source = index < 2
        if take_source:
            if FIXED_PAIR >= 0:
                chosen_source = FIXED_PAIR * 2 + index
            else:
                chosen_source = tl.load(order + index)
            offsets = chosen_source * 32 + experts
            used = tl.load(consumed + offsets)
            n = tl.load(source_counts + offsets)
            take = tl.minimum(remaining, n - used)
            tl.store(starts + offsets, tl.load(native_starts + offsets) + used)
            tl.store(counts + offsets, take)
            tl.store(destinations + offsets, destination + selected - remaining)
            tl.store(consumed + offsets, used + take)
            remaining -= take
    # consumed is written by the 32-expert vector above and read below as
    # an 8x32 matrix with a different CTA layout. Join all participating
    # warps before checking leftovers, just as after source metadata stores.
    tl.debug_barrier()
    if (FINAL and FIXED_PAIR < 0) or FIXED_PAIR >= 0:
        left = tl.sum(tl.load(source_counts + matrix, allowed[:, None], other=0) -
                      tl.load(consumed + matrix, allowed[:, None], other=0), 0)
        if tl.sum(left, 0) != 0 or (FIXED_PAIR < 0 and not all_seen):
            tl.store(error, 6)
    tl.store(retire_known + sources, known)
    tl.store(retire_totals + sources, tl.sum(total_matrix, 1))
    tl.store(history_counts + SLOT * 32 + experts, selected)
    tl.store(history_times + SLOT * 3 + 1, _global_ns())
    if tl.load(error) != 0:
        tl.device_print('multistream_plan_error',tl.load(error),SLOT,tag)
        tl.inline_asm_elementwise('trap; mov.u32 $0, 0;', constraints='=r',
            args=[], dtype=tl.int32, is_pure=False, pack=1)
    if UPDATE_EMPTY_NODES:
        tl.debug_barrier()
        _update_slot_nodes(node_updates, tl.sum(selected, 0) > 0, node_updates_ready)
    if FIXED_PAIR < 0:
        _release_plan_sequence(plan_seq, tl.full((), SLOT + 1, tl.int64))

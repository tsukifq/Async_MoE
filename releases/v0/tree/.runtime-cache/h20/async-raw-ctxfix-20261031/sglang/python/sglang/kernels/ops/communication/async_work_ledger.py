"""System-scope current-work admission and receiver-owned completion.

Counters live for the controller lifetime (epoch 1), spanning all outstanding
native generations of ONE layer. They are never reset at a forward boundary.
Payload leases and native generation fences retain their existing ownership.
A slot descriptor uses (native_generation * 8 + slot) to reject stale phases.
"""

import triton
import triton.language as tl


@triton.jit
def _adjust(address, delta, epoch, NEED_OPEN: tl.constexpr):
    old = tl.atomic_add(address, 0, sem="acquire", scope="sys")
    pending = delta != 0
    success = ~pending
    attempts = 0
    while (attempts < 32) & (tl.sum(pending.to(tl.int32), 0) > 0):
        value = old & 0xFFFFFFFF
        after = value + delta
        legal = ((old >> 33) == epoch) & (after >= 0) & (after <= 0xFFFFFFFF)
        if NEED_OPEN:
            legal &= (old & 0x100000000) != 0
        attempt = pending & legal
        actual = tl.atomic_cas(
            address,
            old,
            tl.where(attempt, old + delta, old),
            sem="acq_rel",
            scope="sys",
        )
        success |= attempt & (actual == old)
        pending = attempt & (actual != old)
        old = actual
        attempts += 1
    return success


@triton.jit(do_not_specialize=["N"])
def _histogram(
    ids,
    counts,
    block_counts,
    invalid,
    N,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    original = tl.load(ids + i, i < N, other=-1)
    valid = (i < N) & (original >= 0) & (original < E)
    x = original.to(tl.int32)
    h = tl.histogram(x, E, mask=valid)
    tl.atomic_add(counts + tl.arange(0, E), h, sem="relaxed")
    tl.store(block_counts + tl.program_id(0) * E + tl.arange(0, E), h)
    bad = tl.sum(((i < N) & ((original < -1) | (original >= E))).to(tl.int32), 0)
    if bad:
        tl.atomic_or(invalid, 1, sem="relaxed")


@triton.jit
def _plan(
    counts,
    mapping,
    work_ptrs,
    lease_ptrs,
    generation,
    control,
    invalid,
    error,
    moves_out,
    receipts_out,
    emit_meta,
    W: tl.constexpr,
    E: tl.constexpr,
    FACTOR: tl.constexpr,
    P: tl.constexpr = 32,
    stats=None,
):
    epoch = tl.load(generation)
    free = epoch << 4
    claimed = tl.atomic_cas(control, free, free | 1, sem="acq_rel", scope="gpu") == free
    if claimed:
        e, c = tl.arange(0, E), tl.arange(0, W)
        work = tl.load(work_ptrs + c).to(tl.pointer_type(tl.int64))
        lease = tl.load(lease_ptrs + c).to(tl.pointer_type(tl.int64))
        snapshot = tl.atomic_add(work, 0, sem="acquire", scope="sys")
        valid = (epoch > 0) & (epoch < (1 << 30)) & (tl.load(invalid) == 0)
        valid &= tl.sum(((snapshot >> 33) == epoch).to(tl.int32), 0) == W
        if valid:
            n = tl.load(counts + e).to(tl.int64)
            entries = tl.load(mapping + e)
            own = tl.sum(tl.reshape(n, (W, P)), 1)
            water = (snapshot & 0xFFFFFFFF) + own * FACTOR
            moved = tl.full((E,), 0, tl.int64)
            keys = tl.sort(tl.where(entries > 0, E - 1 - e, -1), descending=True)
            for j in range(2 * W):
                key = tl.sum(tl.where(e == j, keys, 0), 0)
                if key >= 0:
                    expert = E - 1 - key
                    entry = tl.sum(tl.where(e == expert, entries, 0), 0)
                    owner, dest = expert // P, (entry - 1) // (P + 2)
                    rows = tl.sum(tl.where(e == expert, n, 0), 0)
                    diff = tl.sum(tl.where(c == owner, water, 0), 0) - tl.sum(
                        tl.where(c == dest, water, 0), 0
                    )
                    chunks = tl.maximum(
                        0, (diff + FACTOR * 64 - 1) // (2 * FACTOR * 64)
                    )
                    amount = tl.minimum(rows // 64, chunks) * 64
                    tail = rows - amount
                    amount += tl.where(
                        (tail > 0)
                        & (tail < 64)
                        & (diff - 2 * FACTOR * amount > FACTOR * tail),
                        tail,
                        0,
                    )
                    moved = tl.where(e == expert, amount, moved)
                    water += FACTOR * (
                        tl.where(c == dest, amount, 0) - tl.where(c == owner, amount, 0)
                    )
            dests = (entries - 1) // (P + 2)
            received = tl.sum(
                tl.where(
                    (entries[:, None] > 0) & (dests[:, None] == c[None, :]),
                    moved[:, None],
                    0,
                ),
                0,
            )
            assigned = own - tl.sum(tl.reshape(moved, (W, P)), 1) + received
            # No output can be consumed before BOTH reservations finish.
            lease_ok = _adjust(lease, assigned, epoch, True)
            all_leases = tl.sum(lease_ok.to(tl.int32), 0) == W
            work_ok = _adjust(
                work, tl.where(all_leases, assigned * FACTOR, 0), epoch, True
            )
            success = all_leases & (tl.sum(work_ok.to(tl.int32), 0) == W)
            if success:
                slots = tl.arange(0, 2 * W)
                physical = entries - 1
                slot_ids = physical // (P + 2) * 2 + physical % (P + 2) - P
                binding = (entries[:, None] > 0) & (slot_ids[:, None] == slots[None, :])
                tl.store(moves_out + e, moved)
                tl.store(receipts_out + c, assigned)
                tl.store(
                    emit_meta + slots, tl.max(tl.where(binding, e[:, None], -1), 0)
                )
                tl.store(
                    emit_meta + 2 * W + slots,
                    tl.sum(tl.where(binding, moved[:, None], 0), 0),
                )
                tl.store(
                    emit_meta + 4 * W + slots, slots // 2 * (P + 2) + P + slots % 2
                )
                if stats is not None:
                    tl.store(stats, tl.load(stats) + tl.sum(assigned, 0))
                    tl.store(stats + 1, tl.load(stats + 1) + tl.sum(moved, 0))
                    tl.store(stats + 2, tl.load(stats + 2) + 1)
                tl.atomic_xchg(control, free | 2, sem="release", scope="gpu")
            else:
                undone_work = _adjust(
                    work,
                    tl.where(all_leases & work_ok, -assigned * FACTOR, 0),
                    epoch,
                    False,
                )
                undone_lease = _adjust(
                    lease, tl.where(lease_ok, -assigned, 0), epoch, False
                )
                rollback_ok = tl.sum((undone_work & undone_lease).to(tl.int32), 0) == W
                tl.atomic_or(error, tl.where(rollback_ok, 4, 8), sem="relaxed")
                tl.atomic_xchg(control, free | 3, sem="release", scope="gpu")
        else:
            tl.atomic_or(error, 2, sem="relaxed")
            tl.atomic_xchg(control, free | 3, sem="release", scope="gpu")
    else:
        tl.atomic_or(error, 1, sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def _emit(
    ids,
    block_counts,
    meta,
    output,
    error,
    N,
    E: tl.constexpr,
    W: tl.constexpr,
    NB: tl.constexpr,
    BP: tl.constexpr,
    BLOCK: tl.constexpr,
    P: tl.constexpr = 32,
):
    block = tl.program_id(0)
    p = block * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(ids + p, p < N, other=-1).to(tl.int32)
    if tl.load(error) == 0:
        slots = tl.arange(0, 2 * W)
        experts = tl.load(meta + slots).to(tl.int32)
        quotas = tl.load(meta + 2 * W + slots)
        physical = tl.load(meta + 4 * W + slots)
        prior = tl.arange(0, BP)
        previous = tl.load(
            block_counts + prior[:, None] * E + tl.maximum(experts[None, :], 0),
            (prior[:, None] < block) & (prior[:, None] < NB) & (experts[None, :] >= 0),
            other=0,
        )
        matches = (
            (experts[:, None] >= 0)
            & (logical[None, :] == experts[:, None])
            & (p[None, :] < N)
        )
        ordinal = tl.sum(previous, 0)[:, None] + tl.cumsum(matches.to(tl.int32), 1) - 1
        take = matches & (ordinal < quotas[:, None])
        destination = tl.sum(tl.where(take, physical[:, None], 0), 0)
        result = tl.where(
            tl.sum(take.to(tl.int32), 0) > 0,
            destination,
            logical // P * (P + 2) + logical % P,
        )
        tl.store(output + p, tl.where(logical >= 0, result, -1), p < N)
    else:
        tl.device_print("async_work_ledger_admission_error", tl.load(error))
        tl.inline_asm_elementwise(
            "trap; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def reset_router(counts, control, invalid, error, E: tl.constexpr):
    i = tl.arange(0, E)
    tl.store(counts + i, 0)
    tl.store(control, 16)
    tl.store(invalid, 0)
    tl.store(error, 0)


@triton.jit(do_not_specialize=["N"])
def recover_primary(
    ids,
    inverse,
    logical,
    physical,
    N,
    PHYSICAL: tl.constexpr,
    P: tl.constexpr,
    STATIC: tl.constexpr,
):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    x = tl.load(ids + i, i < N, other=-1)
    valid = (x >= 0) & (x < PHYSICAL)
    e = tl.load(inverse + x, (i < N) & valid, other=-1)
    # Invalid IDs other than padding must fail closed before publication.
    if tl.sum(((i < N) & (x != -1) & ~valid).to(tl.int32), 0):
        tl.device_assert(False, "invalid static physical expert")
        tl.inline_asm_elementwise(
            "trap; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
    tl.store(logical + i, e, i < N)
    if STATIC:
        tl.store(physical + i, tl.where(e >= 0, e // P * (P + 2) + e % P, -1), i < N)


@triton.jit
def bind_slot(
    counts,
    task,
    generation,
    error,
    SLOT: tl.constexpr,
    W: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
):
    c, e = tl.arange(0, W), tl.arange(0, EPAD)
    m = tl.sum(
        tl.sum(
            tl.load(counts + c[:, None] * E + e[None, :], e[None, :] < E, other=0), 1
        ),
        0,
    ).to(tl.int64)
    tag = tl.load(generation) * 8 + SLOT
    old = tl.load(task)
    legal = (old == 0) | (((old & 15) == 7) & ((old >> 32) < tag))
    legal &= (m >= 0) & (m < (1 << 28)) & (tag > 0) & (tag < (1 << 31))
    if legal & (tl.load(error) == 0):
        tl.store(task, (tag << 32) | (m << 4) | 1)
    else:
        tl.device_print("async_work_bind_error", tag, old, m)
        tl.inline_asm_elementwise(
            "trap; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def publish_slot(
    task,
    counters,
    generation,
    SLOT: tl.constexpr,
    PHASE: tl.constexpr,
    STAGE: tl.constexpr,
):
    # One CTA, one immutable local slot descriptor. Counters are accessible to
    # all source ranks, so both local completion and peer admission use .sys.
    i = tl.arange(0, 1)
    old = tl.atomic_add(task + i, 0, sem="acquire", scope="gpu")
    expected = 1 if PHASE == 0 else (3 if PHASE == 1 else (5 if STAGE else 1))
    tag = tl.load(generation) * 8 + SLOT
    legal = ((old >> 32) == tag) & ((old & 15) == expected)
    claimed = (
        tl.atomic_cas(
            task + i,
            old,
            tl.where(legal, (old & ~15) | (expected + 1), old),
            sem="acq_rel",
            scope="gpu",
        )
        == old
    )
    rows = (old >> 4) & 0xFFFFFFF
    ok = legal & claimed
    if PHASE < 2:
        ok &= _adjust(counters + i, tl.where(ok, -(2 - PHASE) * rows, 0), 1, False)
    else:
        if not STAGE:
            ok &= _adjust(counters + i, tl.where(ok, -rows, 0), 1, False)
        ok &= _adjust(counters + 1 + i, tl.where(ok, -rows, 0), 1, False)
    if tl.sum(ok.to(tl.int32), 0) != 1:
        tl.device_print("async_work_phase_error", PHASE, old, tag)
        tl.inline_asm_elementwise(
            "trap; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
    final = 3 if PHASE == 0 else (5 if PHASE == 1 else 7)
    tl.store(task + i, (old & ~15) | final)

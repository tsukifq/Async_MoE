"""Raw-only planner variants; the archived raw/stage kernels stay unchanged."""

import triton
import triton.language as tl

from .async_work_ledger import _adjust


@triton.jit(do_not_specialize=["N"])
def _compact_histogram(
    ids,
    inverse,
    logical,
    block_replicas,
    block_owners,
    replica_ids,
    invalid,
    control,
    error,
    N,
    W: tl.constexpr,
    P: tl.constexpr,
):
    block = tl.program_id(0)
    i = block * 512 + tl.arange(0, 512)
    x = tl.load(ids + i, i < N, other=-1)
    valid = (i < N) & (x >= 0) & (x < W * (P + 2))
    e = tl.load(inverse + x, valid, other=-1).to(tl.int32)
    bad = tl.sum(((i < N) & (x != -1) & ~valid).to(tl.int32), 0)
    tl.store(invalid + block, bad)
    h = tl.histogram(e, 256, mask=valid)
    slots = tl.arange(0, 2 * W)
    experts = tl.load(replica_ids + slots).to(tl.int32)
    tl.store(block_replicas + block * (2 * W) + slots, tl.gather(h, experts, 0))
    tl.store(
        block_owners + block * W + tl.arange(0, W), tl.sum(tl.reshape(h, (W, P)), 1)
    )
    tl.store(logical + i, e, i < N)
    if block == 0:
        tl.store(control, 16)
        tl.store(error, 0)


@triton.jit(do_not_specialize=["NB"])
def _plan_compact(
    block_replicas,
    block_owners,
    ordered,
    work_ptrs,
    lease_ptrs,
    generation,
    control,
    invalid,
    error,
    moves_out,
    receipts_out,
    emit_meta,
    stats,
    W: tl.constexpr,
    NB,
):
    epoch = tl.load(generation)
    free = epoch << 4
    claimed = tl.atomic_cas(control, free, free | 1, sem="acq_rel", scope="gpu") == free
    if claimed:
        c, s, b = tl.arange(0, W), tl.arange(0, 2 * W), tl.arange(0, 64)
        work = tl.load(work_ptrs + c).to(tl.pointer_type(tl.int64))
        lease = tl.load(lease_ptrs + c).to(tl.pointer_type(tl.int64))
        snapshot = tl.atomic_add(work, 0, sem="acquire", scope="sys")
        bad = tl.sum(tl.load(invalid + b, b < NB, other=0), 0)
        valid = (epoch > 0) & (epoch < (1 << 30)) & (bad == 0)
        valid &= tl.sum(((snapshot >> 33) == epoch).to(tl.int32), 0) == W
        if valid:
            own = tl.sum(
                tl.load(
                    block_owners + b[:, None] * W + c[None, :], b[:, None] < NB, other=0
                ),
                0,
            ).to(tl.int64)
            counts = tl.sum(
                tl.load(
                    block_replicas + b[:, None] * (2 * W) + s[None, :],
                    b[:, None] < NB,
                    other=0,
                ),
                0,
            ).to(tl.int64)
            experts = tl.load(ordered + s)
            owners = tl.load(ordered + 2 * W + s)
            dests = tl.load(ordered + 4 * W + s)
            slots = tl.load(ordered + 6 * W + s)
            water = (snapshot & 0xFFFFFFFF) + own
            moved = tl.full((2 * W,), 0, tl.int64)
            for j in range(2 * W):
                owner = tl.sum(tl.where(s == j, owners, 0), 0)
                dest = tl.sum(tl.where(s == j, dests, 0), 0)
                slot = tl.sum(tl.where(s == j, slots, 0), 0)
                rows = tl.sum(tl.where(s == slot, counts, 0), 0)
                diff = tl.sum(tl.where(c == owner, water, 0), 0) - tl.sum(
                    tl.where(c == dest, water, 0), 0
                )
                chunks = tl.maximum(0, (diff + 63) // 128)
                amount = tl.minimum(rows // 64, chunks) * 64
                tail = rows - amount
                amount += tl.where(
                    (tail > 0) & (tail < 64) & (diff - 2 * amount > tail), tail, 0
                )
                moved = tl.where(s == j, amount, moved)
                water += tl.where(c == dest, amount, 0) - tl.where(
                    c == owner, amount, 0
                )
            sent = tl.sum(tl.where(owners[:, None] == c[None, :], moved[:, None], 0), 0)
            received = tl.sum(
                tl.where(dests[:, None] == c[None, :], moved[:, None], 0), 0
            )
            assigned = own - sent + received
            lease_ok = _adjust(lease, assigned, epoch, True)
            all_leases = tl.sum(lease_ok.to(tl.int32), 0) == W
            work_ok = _adjust(work, tl.where(all_leases, assigned, 0), epoch, True)
            success = all_leases & (tl.sum(work_ok.to(tl.int32), 0) == W)
            if success:
                tl.store(moves_out + experts, moved)
                tl.store(receipts_out + c, assigned)
                tl.store(emit_meta + 2 * W + slots, moved)
                tl.store(stats, tl.load(stats) + tl.sum(assigned, 0))
                tl.store(stats + 1, tl.load(stats + 1) + tl.sum(moved, 0))
                tl.store(stats + 2, tl.load(stats + 2) + 1)
                tl.atomic_xchg(control, free | 2, sem="release", scope="gpu")
            else:
                undone_work = _adjust(
                    work, tl.where(all_leases & work_ok, -assigned, 0), epoch, False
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
def _emit_compact(
    ids, block_counts, meta, output, error, N, W: tl.constexpr, P: tl.constexpr
):
    block = tl.program_id(0)
    p = block * 512 + tl.arange(0, 512)
    logical = tl.load(ids + p, p < N, other=-1).to(tl.int32)
    if tl.load(error) == 0:
        slots, prior = tl.arange(0, 2 * W), tl.arange(0, 64)
        experts = tl.load(meta + slots).to(tl.int32)
        quotas = tl.load(meta + 2 * W + slots)
        physical = tl.load(meta + 4 * W + slots)
        previous = tl.load(
            block_counts + prior[:, None] * (2 * W) + slots[None, :],
            prior[:, None] < block,
            other=0,
        )
        matches = (logical[None, :] == experts[:, None]) & (p[None, :] < N)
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
        tl.device_print("async_rawopt_admission_error", tl.load(error))
        tl.inline_asm_elementwise(
            "trap; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _plan_nomove(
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
    move_enable=None,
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
            # Runtime zero preserves the complete greedy computation in this control.
            moved *= tl.load(move_enable)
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

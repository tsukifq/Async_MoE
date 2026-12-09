"""Raw-only planner variants; the archived raw/stage kernels stay unchanged."""

import triton
import triton.language as tl

from .async_work_ledger import _adjust


@triton.jit(do_not_specialize=["N"])
def _compact_histogram(
    ids,
    routing_info,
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
    info = tl.load(routing_info + x, valid, other=0)
    e = tl.where(valid, info & 255, -1)
    dest = (info >> 8) - 1
    # Return combines BF16 partials per destination. Only move a singleton
    # group to a previously unused destination. Break candidate collisions
    # by top-k position, so quota selection cannot merge two singleton groups.
    eligible = valid & (dest >= 0)
    for k in tl.static_range(6):
        peer = tl.load(ids + (i // 6) * 6 + k, i < N, other=-1)
        has_peer = (peer >= 0) & (peer < W * (P + 2)) & (k != i % 6)
        peer_info = tl.load(routing_info + peer, has_peer, other=0)
        peer_owner = (peer_info & 255) // P
        peer_dest = (peer_info >> 8) - 1
        conflict = (peer_owner == e // P) | (peer_owner == dest)
        conflict |= (peer_dest == dest) & (k < i % 6)
        eligible &= ~(has_peer & conflict)
    bad = tl.sum(((i < N) & (x != -1) & ~valid).to(tl.int32), 0)
    tl.store(invalid + block, bad)
    h = tl.histogram(e, 256, mask=valid)
    slots = tl.arange(0, 2 * W)
    experts = tl.load(replica_ids + slots).to(tl.int32)
    tl.store(block_replicas + block * (2 * W) + slots, tl.gather(tl.histogram(e, 256, mask=eligible), experts, 0))
    tl.store(
        block_owners + block * W + tl.arange(0, W), tl.sum(tl.reshape(h, (W, P)), 1)
    )
    tl.store(logical + i, tl.where(valid & ~eligible, e + 256, e), i < N)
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
    tagged = tl.load(ids + p, p < N, other=-1).to(tl.int32)
    logical = tl.where(tagged < 0, -1, tagged & 255)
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
        matches = (tagged[None, :] == experts[:, None]) & (p[None, :] < N)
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

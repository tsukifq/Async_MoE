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


@triton.jit(do_not_specialize=["generation"])
def retire_direct(psum, counters, last_retired, generation, NUM_EXPERTS: tl.constexpr):
    # The single-source graph uses BM64 expert offsets and bypasses slot planning.
    e = tl.arange(0, 128)
    end = tl.load(psum + e, e < NUM_EXPERTS, other=0)
    prev = tl.load(psum + e - 1, (e > 0) & (e < NUM_EXPERTS), other=0)
    rows = tl.sum(end - tl.cdiv(prev, 64) * 64, 0).to(tl.int64)
    i = tl.arange(0, 1)
    old = tl.atomic_max(last_retired+i, generation.to(tl.int64), sem="acq_rel", scope="gpu")
    ok = old < generation
    ok &= _adjust(counters+i, tl.where(ok, -rows, 0), 1, False)
    ok &= _adjust(counters+1+i, tl.where(ok, -rows, 0), 1, False)
    if tl.sum(ok.to(tl.int32), 0) != 1:
        tl.device_assert(False, "duplicate or invalid direct FFN retirement")
        tl.inline_asm_elementwise("trap; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)

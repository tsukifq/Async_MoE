"""Optional Triton diagnostic for bench_feedback. Never used by the service."""

import triton
import triton.language as tl
from sglang.srt.layers.moe.deepep_row_parallel_retire import _retire_parallel


@triton.jit
def _slot_retire_after_write(
    batch_counts,
    completed,
    prefix,
    done,
    totals,
    known,
    eos,
    error,
    completed_sources,
    history_times,
    generation,
    iterations,
    useful,
    feedback,
    arrivals,
    slot_psum,
    signed,
    SLOT: tl.constexpr,
    SOURCES: tl.constexpr,
    EXPERTS: tl.constexpr,
):
    # Read the same arrival flag once for the aggregate and the detail.
    late = tl.load(arrivals, volatile=True) >= SOURCES
    tag = tl.load(generation).to(tl.int64)
    index = ((tag - 1 + 172) % 172) * SOURCES + SLOT
    tiles = (tl.load(slot_psum + EXPERTS - 1) + 63) // 64
    tl.store(feedback + index, (tag << 16) | tl.where(late, tiles, 0).to(tl.int64))
    # The graph has at most 28,288 rows, so a signed int16 fits each count.
    e = tl.arange(0, 64)
    end = tl.load(slot_psum + e, mask=e < EXPERTS, other=0)
    prev = tl.load(slot_psum + e - 1, mask=(e > 0) & (e < EXPERTS), other=0)
    real = end - (prev + 63) // 64 * 64
    tl.store(signed + index * EXPERTS + e, tl.where(late, real, -real), mask=e < EXPERTS)
    _retire_parallel(
        batch_counts,
        completed,
        prefix,
        done,
        totals,
        known,
        eos,
        error,
        completed_sources,
        history_times,
        generation,
        iterations,
        useful,
        SLOT,
        SOURCES,
        EXPERTS,
    )

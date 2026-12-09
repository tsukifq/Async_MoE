"""BM64 scratch redistribution; no change to row eligibility or source order."""
import triton
import triton.language as tl


@triton.jit
def _waterfill_rows(candidate, BUDGET_TILES: tl.constexpr):
    demand = (candidate + 63) // 64
    selected = candidate
    if tl.sum(demand, 0) > BUDGET_TILES:
        # Find the largest equal tile share that fits, then redistribute the
        # remainder among unsatisfied experts in deterministic expert order.
        # Small demands give their unused share back to the same batch.
        low = tl.full((), 0, tl.int32)
        high = tl.full((), BUDGET_TILES + 1, tl.int32)
        while low + 1 < high:
            middle = (low + high) // 2
            fits = tl.sum(tl.minimum(demand, middle), 0) <= BUDGET_TILES
            low = tl.where(fits, middle, low)
            high = tl.where(fits, high, middle)
        allocated = tl.minimum(demand, low)
        left = BUDGET_TILES - tl.sum(allocated, 0)
        unsatisfied = demand > allocated
        position = tl.cumsum(unsatisfied.to(tl.int32), 0)
        allocated += (unsatisfied & (position <= left)).to(tl.int32)
        selected = tl.minimum(candidate, allocated * 64)
    return selected

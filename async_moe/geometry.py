"""Host scheduling bounds for the integrated DeepSeek V4 Flash FFN."""

from functools import lru_cache

GEOMETRIES = ((4, 64), (8, 32), (8, 34))


def slot_budget(
    counts,
    *,
    rank,
    local_tokens,
    capacity,
    topk,
    batch_capacity,
    eager,
    tail_limit=None,
    num_experts=32,
):
    """Return (graphs, early graphs), or None to keep the full schedule."""
    sources = 4 if num_experts == 64 else 8
    if tail_limit is None:
        tail_limit = sources - 1
    if (
        not isinstance(counts, (tuple, list))
        or len(counts) != sources
        or rank not in range(sources)
        or any(type(n) is not int or n < 0 or n > capacity for n in counts)
        or counts[rank] != local_tokens
        or topk != 6
        or batch_capacity % 64
        or batch_capacity < 64
        or not 0 <= eager < sources
        or not 1 <= tail_limit <= sources
    ):
        return None
    total = sum(counts)
    if total == 0:
        return None
    # Even if all six routes land on this GPU, at most 63 extra rows are
    # required per expert. After all sources have arrived, every overflowing
    # waterfill takes exactly batch_capacity / 64 tiles. Preceding early
    # slots can only reduce total demand, so reserving the full bound is safe.
    if (
        sources,
        num_experts,
    ) not in GEOMETRIES or batch_capacity < capacity * topk + num_experts * 63:
        raise ValueError("Unsafe FFN slot geometry")
    upper = total * topk + num_experts * 63
    tail = (upper + batch_capacity - 1) // batch_capacity
    if tail > tail_limit or tail + eager >= sources:
        return None
    return tail + eager, eager


def first_live_gate(counts, target):
    """Choose how many arrivals to wait for before the first early slot."""
    if (
        not isinstance(counts, (list, tuple))
        or len(counts) not in (4, 8)
        or any(type(n) is not int or n < 0 for n in counts)
        or type(target) is not int
        or target < 1
    ):
        raise ValueError("Expected four or eight nonnegative token counts and a positive target")
    if not any(counts):
        return len(counts)
    # A notice from an idle rank can satisfy the transport wait without
    # making any expert rows available. The (idle + 1)-th notice cannot.
    if target == 1:
        return counts.count(0) + 1
    # A count-only bound: even the k shortest inputs must meet the target.
    # Reserve one late source, including when the full batch is small.
    total = 0
    for k, size in enumerate(sorted(counts), 1):
        total += size
        if total >= target or k == len(counts) - 1:
            return k
    raise AssertionError("Expected EP4 or EP8 DP input counts")


def remaining_rows(counts, first, second, experts, capacity):
    """Upper bound on padded BM64 work after each of two early EP8 plans."""
    padding = 63 * experts
    upper = 6 * sum(counts) + padding
    sizes = sorted(counts)
    for threshold in (first, second):
        unseen = 6 * sum(sizes[threshold:])
        # A full slot removed capacity rows. Otherwise all visible complete
        # tiles were taken, leaving partial tiles and one final alignment.
        upper = min(upper, max(upper - capacity, unseen + 2 * padding)) // 64 * 64
    return upper


@lru_cache(maxsize=128)
def second_gate(counts, first, budget, experts, capacity):
    """Advance graph 1 only if an all-arrived suffix can still absorb every route.

    Port of the H20 dev/async-scheduling bounded two-notice experiment.
    The caller checks rank-local counts, FP8 top-6 and the initial token target.
    """
    if (
        not isinstance(counts, tuple)
        or len(counts) != 8
        or counts.count(0) > 6
        or type(first) is not int
        or not 1 <= first < 7
        or experts not in (32, 34)
        or capacity != 832 * experts
        or not budget
        or budget[0] < 3
    ):
        return budget
    original = slot_budget(
        counts,
        rank=0,
        local_tokens=counts[0],
        capacity=4096,
        topk=6,
        batch_capacity=capacity,
        eager=1,
        num_experts=experts,
    )
    if original != budget:
        return budget
    graphs, eager = budget
    for second in (min(first + 2, 7), 7):
        if remaining_rows(counts, first, second, experts, capacity) <= (graphs - 2) * capacity:
            return graphs, eager, second
    return budget

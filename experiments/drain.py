"""Bound an EP8 waterfill drain after the first certified source wait."""

from functools import lru_cache

from async_moe.ep8 import first_live_gate, slot_budget

MODES = ("short", "seven", "short-seven")


def remaining_rows(counts, first, experts, capacity, *later):
    """Upper bound in BM64 rows after each early slot, for validated EP8 inputs."""
    padding = 63 * experts
    upper = 6 * sum(counts) + padding
    ordered = sorted(counts)
    for notices in (first, *later):
        unseen = 6 * sum(ordered[notices:])
        # A full plan removes exactly one slot of padded work. Otherwise
        # it consumes all complete tiles at the arrived sources. Leftovers
        # and the final rounding can each add at most 63 rows per expert.
        bound = min(upper, max(upper - capacity, unseen + 2 * padding))
        upper = bound // 64 * 64
    return upper


@lru_cache(maxsize=128)
def choose_budget(counts, first, budget, experts, capacity, mode="short"):
    """Tighten only existing short schedules. Retain graph 7 and its all-arrived fence.

    The caller already checked source counts on this rank and selected the
    hardware wait. Pass the same immutable CPU counts and actual wait here.
    """
    if mode not in MODES:
        raise ValueError("Unknown EP8 drain mode")
    if (
        not isinstance(counts, tuple)
        or len(counts) != 8
        or counts.count(0) > 6
        or type(first) is not int
        or not 1 <= first <= 7
        or experts not in (32, 33, 34)
        or capacity != 832 * experts
        or budget is None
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
    if original is None or budget != original:
        return budget
    graphs = budget[0]
    if mode != "seven":
        rows = remaining_rows(counts, first, experts, capacity)
        tail = max(1, (rows + capacity - 1) // capacity)
        graphs = min(graphs, 1 + tail)
    if mode != "short" and first < 7 and graphs >= 3:
        rows = remaining_rows(counts, first, experts, capacity, 7)
        if rows <= (graphs - 2) * capacity:
            return graphs, 1, 7
    return graphs, 1


def seven_gate(counts, *, compact=False):
    """Return early waits for 34-expert replay only when both fit the drain."""
    if not isinstance(counts, (list, tuple)) or len(counts) != 8:
        return None
    original = slot_budget(
        counts,
        rank=0,
        local_tokens=counts[0],
        capacity=4096,
        topk=6,
        batch_capacity=28288,
        eager=1,
        num_experts=34,
    )
    if original is None:
        return None
    first = first_live_gate(counts, 3072)
    mode = "short-seven" if compact else "seven"
    plan = choose_budget(tuple(counts), first, original, 34, 28288, mode)
    if len(plan) != 3:
        return None
    return (first, 7) + (8,) * (plan[0] - 2)

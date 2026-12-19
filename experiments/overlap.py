"""Choose the second early EP8 graph from the first wait and the remaining capacity."""

from functools import lru_cache

from .drain import choose_budget, remaining_rows

MODES = ("control", "wait", "empty", "both")


@lru_cache(maxsize=128)
def overlap_budget(counts, first, budget, experts, capacity, mode="both"):
    """Keep the graph count and the last all-arrived graph on both EP8 widths.

    The caller has checked the local token count and provides the actual
    first hardware wait. Try for two more notices than that threshold.
    If that cannot cover the tail, use seven notices where certified.
    Every mode runs the same host proof, including the all-arrived controls.
    """
    if mode not in MODES:
        raise ValueError("Unknown EP8 overlap mode")
    # The existing proof checks the original short queue, capacity, expert
    # count and the seventh notice. If seven is unsafe, fewer notices cannot
    # be safe under the same monotone residual bound.
    certified = choose_budget(counts, first, budget, experts, capacity, "seven")
    if certified == budget:
        return budget
    graphs, eager, second = certified
    candidate = first + 2
    if candidate < second:
        residual = remaining_rows(counts, first, experts, capacity, candidate)
        if residual <= (graphs - 2) * capacity:
            second = candidate
    if mode in ("control", "empty"):
        return budget
    return graphs, eager, second

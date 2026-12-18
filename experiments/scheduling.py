"""CPU references for bounded early FFN launches and BM64 replica routing."""

from functools import lru_cache

from async_moe.ep8 import first_live_gate, slot_budget

CAPACITY = 28288
PAD = 34 * 63


def second_gate(counts, delta=1):
    """Return a candidate tuple of notice counts, or None to keep the EP8 plan.

    The short 32+2 queue reserves one early graph. Try releasing the next
    graph before all eight notices without increasing the total graph count.
    The tuple describes the replay. Only with_second_gate encodes a budget.
    """
    if delta not in (1, 2):
        raise ValueError("Expected one or two additional notices")
    if not isinstance(counts, (list, tuple)) or len(counts) != 8:
        return None
    budget = slot_budget(
        counts,
        rank=0,
        local_tokens=counts[0],
        capacity=4096,
        topk=6,
        batch_capacity=CAPACITY,
        eager=1,
        num_experts=34,
    )
    if budget is None or budget[0] < 3 or not 1 <= counts.count(0) <= 3:
        return None
    first = first_live_gate(counts, 3072)
    second = first + delta
    if second >= 8:
        return None

    upper = 6 * sum(counts) + PAD
    for k in (first, second):
        # Either the launch was full, or the arrived sources have fewer
        # than 64 rows left per expert. Reserve padding again for the tail.
        unseen = 6 * sum(sorted(counts)[k:])
        upper = min(upper, max(upper - CAPACITY, unseen + 2 * PAD))
    if upper > (budget[0] - 2) * CAPACITY:
        return None
    return (first, second) + (8,) * (budget[0] - 2)


@lru_cache(maxsize=128)
def with_second_gate(counts, first, budget, delta):
    """Encode a certified wait for the opt-in submitter, retaining its graph count.

    Called with immutable DP8 counts after the service checks local counts
    and graph geometry. Cache the proof across layers. Delta zero runs the
    same check but keeps the original all-arrived wait as a matched control.
    """
    if type(delta) is not int or delta not in (0, 1, 2):
        raise ValueError("Expected zero, one or two additional notices")
    gates = second_gate(counts, delta or 1)
    if gates is None or first != gates[0] or budget != (len(gates), 1) or not delta:
        return budget
    return (*budget, gates[1])


def _tiles(rows):
    return (rows + 63) // 64


def tile_delta(owner, replica, move):
    """Change in padded tiles for one expert's two *unsubmitted* row pools."""
    if not all(type(x) is int and x >= 0 for x in (owner, replica, move)) or move > owner:
        raise ValueError("Move must fit the pending primary rows")
    return _tiles(owner - move) + _tiles(replica + move) - _tiles(owner) - _tiles(replica)


def wave_quota(rows, eligible, end, full, entered, first_tiles=0):
    """Replay the earlier EP8 current-layer quota for a fresh replica pool.

    end and full hold (primary, replica) rank totals in padded and complete
    tiles respectively. The totals already include all rows at the primary.
    entered marks which receivers have entered this layer. The caller must
    first restrict eligible to legal routes, including any fanout constraints.
    """
    if not 0 <= eligible <= rows <= 4096 or first_tiles < 0:
        raise ValueError("Invalid per-source row count or tile threshold")
    if full[0] < rows // 64 or end[0] < _tiles(rows) or full[1] < 0:
        raise ValueError("Primary totals must include this expert")
    if any(padded < ready for padded, ready in zip(end, full)):
        raise ValueError("Padded totals must cover complete tiles")

    candidates = []
    for move in (*range(0, eligible, 64), eligible):
        freed = _tiles(rows) - _tiles(rows - move)
        peak = max(end[0] - freed, end[1] + _tiles(move))
        if tile_delta(rows, 0, move) > 0 or peak > max(end):
            continue
        primary = (full[0] - rows // 64 + (rows - move) // 64) if entered[0] else 0
        replica = (full[1] + move // 64) if entered[1] else 0
        gates = int(primary >= first_tiles) + int(replica >= first_tiles)
        early = min(primary, first_tiles) + min(replica, first_tiles)
        candidates.append((-gates, -early, peak, move))

    # Prioritize crossing a launch threshold within one tile of the best
    # peak. Without a threshold this minimizes peak, then rows moved.
    best = min(x[2] for x in candidates)
    return min(x for x in candidates if x[2] <= best + 1)[3]

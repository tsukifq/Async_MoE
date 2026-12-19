"""Score EP8 replica changes from *past* unfinished work on each physical expert.

The coverage controller is still the serving policy. This CPU model evaluates
a slower placement loop against recorded arrival and retirement windows.
"""

from dataclasses import dataclass

import numpy as np

from experiments.replay import _copies


def _tiles(rows):
    return (rows + 63) // 64


def _project(rows, late, total):
    # Project the receiver's historical overlap onto incoming real rows.
    # Without observations, assume the entire transfer reaches the tail.
    return np.where(total == 0, rows, (rows * late + total - 1) // np.maximum(1, total))


@dataclass
class Observation:
    benefit: np.ndarray  # [layer, destination, logical expert], in BM64 tiles
    eviction: np.ndarray  # [layer, destination, physical replica]
    copies: np.ndarray
    frames: int


def observe(experts, copies):
    """Estimate peak savings and eviction losses over one stable layout.

    Each candidate moves half a logical expert's *future* traffic. Estimate
    how much unfinished work this would remove from the busiest receiver.
    The runner-up limits possible savings, even for a very hot expert.
    """
    x = np.asarray(experts)
    if x.ndim != 5 or x.shape[2:] not in ((8, 33, 3), (8, 34, 3)) or x.dtype.kind not in "iu":
        raise ValueError("Expected step/layer/rank/expert observations from replay")
    steps, layers = x.shape[:2]
    if not steps or not layers or (x < 0).any() or (x > 32768).any():
        raise ValueError("Invalid EP8 observation range")
    slots = _copies(copies, (layers, 8, x.shape[3] - 32))
    routed, pending, padded = np.moveaxis(x.astype(np.int64), -1, 0)
    if (pending > routed).any() or (padded != _tiles(pending) * 64).any():
        raise ValueError("Expected consistent real and BM64-aligned unfinished rows")
    issued = _tiles(routed).sum(-1)
    late = padded.sum(-1) // 64
    peak_rank = late.argmax(-1)
    top = np.partition(late, -2, axis=-1)[..., -2:]
    peak = top[..., 1]
    unique_gap = peak - top[..., 0]
    t = np.arange(steps)[:, None]
    layer = np.arange(layers)[None, :]
    busy = t, layer, peak_rank
    expert_rows = routed[busy][..., :32]
    backlog = pending[busy][..., :32]
    freed = _tiles(backlog) - _tiles(backlog - backlog // 2)
    # An incoming partial tile costs a whole tile on the new receiver.
    incoming = _project(expert_rows[:, :, None, :] // 2, late[..., None], issued[..., None])
    room = peak[:, :, None, None] - late[..., None] - _tiles(incoming)
    saved = np.minimum(np.minimum(freed, unique_gap[..., None])[:, :, None], room)
    benefit = np.zeros((layers, 8, 8, 32), np.int64)
    np.add.at(benefit, (layer, peak_rank), np.maximum(saved, 0))
    benefit = benefit.transpose(0, 2, 1, 3).reshape(layers, 8, 256)

    # If we evict a copy, its load returns to the primary. Account for
    # partial tiles already at that primary before charging additional work.
    home = slots // 32
    where = t[..., None, None], layer[..., None, None], home[None]
    original = pending[(*where, (slots % 32)[None])]
    returned = _project(routed[..., 32:], late[where], issued[where])
    increase = _tiles(original + returned) - _tiles(original)
    loss = np.maximum(0, late[where] + increase - peak[..., None, None])
    # Direct steps have no asynchronous tail. In particular an unobserved
    # primary must not turn a direct replica hit into an eviction penalty.
    loss *= peak[..., None, None] > 0
    return Observation(benefit, loss.sum(0), slots.copy(), steps)


@dataclass(frozen=True)
class Plan:
    moves: tuple
    saved_tiles: int
    transfer_tiles: int
    publication_tiles: int


def propose(observation, *, horizon=1, transfer=0, publication=0, per_rank=4, budget=32):
    """Admit a bounded transaction only if the estimate pays its fixed cost.

    Transfer and publication are explicit tile-equivalent prices. The caller
    selects a forecast horizon in windows. No latency model is implied.
    """
    if not all(type(v) is int for v in (horizon, transfer, publication, per_rank, budget)):
        raise ValueError("Expected integer budgets, prices and horizon")
    if not (1 <= horizon <= 64 and 1 <= per_rank <= 4 and 1 <= budget <= 32):
        raise ValueError("Invalid EP8 transaction limits")
    if not 0 <= min(transfer, publication) <= max(transfer, publication) < 2**31:
        raise ValueError("Expected nonnegative tile prices")
    value = np.asarray(observation.benefit)
    if value.ndim != 3 or not value.shape[0]:
        raise ValueError("Expected nonempty layer scores")
    layers = len(value)
    sizes = np.shape(observation.copies)
    if len(sizes) != 3 or sizes[-1] not in (1, 2):
        raise ValueError("Expected one or two slots per receiver")
    slots = _copies(observation.copies, (layers, 8, sizes[-1]))
    costs = np.asarray(observation.eviction)
    if value.shape != (layers, 8, 256) or costs.shape != slots.shape:
        raise ValueError("Invalid benefit or eviction table")
    for table in (value, costs):
        if table.dtype.kind not in "iu" or (table < 0).any() or (table > 2**48).any():
            raise ValueError("Expected bounded nonnegative tile counts")
    value = value.astype(np.int64, copy=False)
    costs = costs.astype(np.int64, copy=False)
    victim = costs.argmin(-1)
    loss = np.take_along_axis(costs, victim[..., None], axis=-1)
    net = value - loss
    used = np.zeros((layers, 256), bool)
    used[np.arange(layers)[:, None, None], slots] = True
    foreign = np.arange(8)[:, None] != np.arange(256) // 32
    eligible = (net * horizon > transfer) & foreign & ~used[:, None]
    indices = np.nonzero(eligible)
    tx, rx = [np.zeros(8, dtype=int) for _ in range(2)]
    moves = []
    touched = set()
    savings = 0
    for i in np.argsort(-net[indices], kind="stable"):
        l, d, e = (int(a[i]) for a in indices)
        src = e // 32
        # One change per layer prevents spending the same estimated peak
        # reduction twice, even on different destination ranks.
        if l in touched or max(tx[src], rx[d]) >= per_rank:
            continue
        j = int(victim[l, d])
        moves.append((l, d, 32 + j, int(slots[l, d, j]), e))
        touched.add(l)
        savings += int(net[l, d, e]) * horizon
        tx[src] += 1
        rx[d] += 1
        if len(moves) == budget:
            break
    migration = transfer * len(moves)
    if savings <= migration + publication:
        return Plan((), 0, 0, 0)
    return Plan(tuple(moves), savings, migration, publication)


def window(experts, copies, current):
    """Sum stable segments, without treating a partial incumbent as cold."""
    x = np.asarray(experts)
    if x.ndim != 5 or not len(x):
        raise ValueError("Expected a nonempty replay window")
    steps, layers = x.shape[:2]
    replicas = x.shape[3] - 32
    series = _copies(copies, (steps, layers, 8, replicas))
    current = _copies(current, (layers, 8, replicas))
    changes = np.where((series[1:] != series[:-1]).any(axis=(1, 2, 3)))[0] + 1
    totals = np.zeros((layers, 8, 256), np.int64)
    eviction = np.zeros(current.shape, np.int64)
    start = 0
    for stop in [*changes, steps]:
        item = observe(x[start:stop], series[start])
        totals += item.benefit
        eviction += item.eviction
        start = stop
    # Some observations were collected under a different occupant. Protect
    # this position for a full window before considering its replacement.
    eviction[(series != current).any(axis=0)] = 1 << 45
    return Observation(totals, eviction, current.copy(), steps)


def admit(observation, moves, *, transfer, publication):
    """Keep a complete coverage proposal only if it clears the tile prices.

    Credit at most one peak reduction per layer and charge every eviction.
    This prevents a string of small transfers and retains the original
    controller's entire choice of receivers, experts and transaction size.
    """
    if any(type(v) is not int or not 0 <= v < 2**31 for v in (transfer, publication)):
        raise ValueError("Expected nonnegative integer tile prices")
    best = {}
    price = publication
    for layer, rank, slot, old, new in moves:
        if (
            not 0 <= layer < len(observation.copies)
            or not 0 <= rank < 8
            or not 32 <= slot < 32 + observation.copies.shape[2]
            or not 0 <= new < 256
            or observation.copies[layer, rank, slot - 32] != old
            or new // 32 == rank
        ):
            raise ValueError("Stale or illegal proposed replacement")
        best[layer] = max(best.get(layer, 0), int(observation.benefit[layer, rank, new]))
        price += transfer + int(observation.eviction[layer, rank, slot - 32])
    return tuple(moves) if sum(best.values()) > price else ()

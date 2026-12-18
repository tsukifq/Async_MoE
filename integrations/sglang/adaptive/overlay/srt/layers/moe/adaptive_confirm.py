"""Check for sustained gaps between the owner of an expert and a peer."""

import numpy as np

from .adaptive_budget import migration_limit, update_history
from .adaptive_policy import PRIMARY, E, L, R
from .adaptive_window import Window


def _scores(layout, counts):
    # Normalize the two observations independently. The value unit is one
    # mean expert load of the same layer and observation window.
    w = counts / np.maximum(counts.mean(1, keepdims=True), 1e-12)
    spots = layout[:, :, PRIMARY:]
    layers = np.arange(L)[:, None, None]
    receiver = np.arange(R)[None, :, None]
    owner = np.arange(E) // PRIMARY
    occupied = np.zeros((L, E), bool)
    occupied[layers, spots] = True
    old = w[layers, spots]
    offload = np.zeros((L, R))
    np.add.at(offload, (layers, spots // PRIMARY), 0.5 * old)
    load = w.reshape(L, R, PRIMARY).sum(-1) + 0.5 * old.sum(-1) - offload
    gap = load[:, None, owner] - load[:, :, None]
    score = 0.25 * w[:, None, :] + 0.75 * np.clip(gap, 0, w[:, None, :])
    score[occupied[:, None, :] | (owner == receiver)] = -1
    return score, old


def confirmed_moves(layout, previous, current, *, budget, per_rank, both, minimum=12, history=None):
    """Admit only changes that beat the incumbent in both windows."""
    left, cost_left = _scores(layout, previous)
    right, cost_right = _scores(layout, current)
    cost = np.maximum(cost_left, cost_right)
    # Recheck the eviction choice only when the normal two-window test passes.
    # This can replace a different slot, so repeat the conflict checks.
    options = {"budget": budget, "per_rank": per_rank, "both": both, "minimum": minimum}
    candidate = np.minimum(left, right)
    first = _select(layout, candidate, cost, **options)
    if not first or history is None:
        return first
    spots = layout[:, :, PRIMARY:]
    retention = history[np.arange(L)[:, None, None], spots]
    return _select(layout, candidate, np.maximum(cost, retention), **options)


def _select(layout, candidate, cost, *, budget, per_rank, both, minimum):
    victim = cost.argmin(-1) if both else np.ones((L, R), dtype=np.int64)
    old = np.take_along_axis(cost, victim[:, :, None], axis=-1)
    gain = candidate - old
    indices = np.nonzero(gain > 2.0)
    quality = gain[indices]
    if len(quality) < minimum:
        return []
    tx = np.zeros(R, int)
    rx = np.zeros(R, int)
    changes = []
    destinations = set()
    experts = set()
    for idx in np.argsort(-quality, kind="stable"):
        layer, dst, expert = (int(a[idx]) for a in indices)
        src = expert // PRIMARY
        if (
            max(tx[src], rx[dst]) >= per_rank
            or (layer, dst) in destinations
            or (layer, expert) in experts
        ):
            continue
        slot = int(victim[layer, dst]) + PRIMARY
        changes.append((layer, dst, slot, int(layout[layer, dst, slot]), expert))
        tx[src] += 1
        rx[dst] += 1
        destinations.add((layer, dst))
        experts.add((layer, expert))
        if len(changes) == budget:
            break
    return changes if len(changes) >= minimum else []


class ConfirmedWindow(Window):
    """Accelerate convergence and allow bounded refinement after a real shift."""

    def __init__(self, initial, *, adaptive_budget=False, **settings):
        super().__init__(initial, **settings)
        self.adaptive_budget = adaptive_budget
        self.capacity = self.solver.args["budget"]
        self.history = None
        self.previous = None
        self.refine = False

    def plan(self, layout, counts):
        if counts.shape != (L, E) or counts.dtype.kind not in "iu" or (counts < 0).any():
            raise ValueError("Invalid expert counters")
        current = self.pending + counts
        if self.adaptive_budget:
            self.solver.args["budget"] = migration_limit(self.capacity, self.solver.anchor, current)
        first, second, rec = super().plan(layout, counts)
        if rec["waiting"]:
            return first, second, rec
        if self.adaptive_budget:
            self.history = update_history(self.history, current)
            rec["limit"] = self.solver.args["budget"]
        previous, self.previous = self.previous, current
        # The initial layout is also evaluated on current traffic. This keeps
        # a good starting configuration stable even when individual layers vary.
        self.refine = rec["base"] < self.solver.gate[int(self.refine)]
        rec["refine"] = self.refine
        rec["confirmed"] = False
        if self.refine and not first and previous is not None and rec["coverage"] < 0.85:
            args = self.solver.args
            first = confirmed_moves(
                layout,
                previous,
                current,
                budget=args["budget"],
                per_rank=args["per_rank"],
                both=args["both"],
                history=self.history,
            )
            rec["confirmed"] = bool(first)
        return first, second, rec

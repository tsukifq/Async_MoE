"""Causal EP8 placement. The unit of transfer is one complete expert of one layer."""

import numpy as np

from .adaptive_policy import E, L, apply, coverage, propose, validate
from .adaptive_restore import Resume


class Window:
    """Select one or two bounded waves, retaining history across small batches."""

    def __init__(self, initial, *, min_tokens=65536, burst=True, **settings):
        validate(initial)
        self.solver = Resume(initial, **settings)
        self.min_tokens = min_tokens
        self.burst = burst
        self.pending = np.zeros((L, E), np.int64)

    def plan(self, layout, counts):
        if counts.shape != (L, E) or counts.dtype.kind not in "iu" or (counts < 0).any():
            raise ValueError("Invalid expert counters")
        self.pending += counts
        tokens = int(self.pending.sum()) // (6 * L)
        if not tokens or tokens < self.min_tokens:
            return [], [], {"active": False, "observed_tokens": tokens, "waiting": True}
        first, diag = self.solver.update(layout, self.pending)
        diag.update(observed_tokens=tokens, waiting=False)
        self.pending.fill(0)
        second = []
        if first and self.burst and not diag.get("restoring"):
            interim = apply(layout, first)
            # Escalate only while the post-change mapping still fails the
            # *entry* threshold. Never allocate a second staging area.
            w = self.solver.prior
            if coverage(w, interim[:, :, 32:]) < self.solver.gate[0]:
                second = propose(interim, w, **self.solver.args)
                apply(interim, second)
        return first, second, diag

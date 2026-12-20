"""Causal EP8 placement. The unit of transfer is one complete expert of one layer."""

import numpy as np

from .adaptive_policy import E, L, apply, coverage, propose, validate
from .adaptive_restore import RECOVERY_GAP, Resume


class Window:
    """Select one or two bounded waves, retaining history across small batches."""

    def __init__(self, initial, *, min_tokens=65536, burst=True, burst_restore=False, **settings):
        validate(initial)
        self.solver = Resume(initial, **settings)
        self.min_tokens = min_tokens
        self.burst = burst
        self.burst_restore = burst_restore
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
        restoring = diag.get("restoring", False)
        if first and self.burst and (not restoring or self.burst_restore):
            interim = apply(layout, first)
            # Score the mapping the next wave will actually see. Keep the
            # same counts, update budget and staging area for both waves.
            w = self.solver.prior
            after = coverage(w, interim[:, :, 32:])
            if restoring:
                # Require the stronger entry threshold again. Close calls
                # wait for a new observation before committing more weights.
                if diag["base"] - after > RECOVERY_GAP:
                    second = self.solver.restorations(interim)
            elif after < self.solver.gate[0]:
                second = propose(interim, w, **self.solver.args)
            if second:
                apply(interim, second)
        return first, second, diag

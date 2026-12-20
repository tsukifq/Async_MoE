"""Bring back a known good base mapping only when current traffic warrants it."""

import numpy as np

from .adaptive_policy import E, L, Policy, R, coverage

RECOVERY_GAP = 0.05


class Resume(Policy):
    def __init__(self, p, **kw):
        super().__init__(**kw)
        self.anchor = p.copy()
        self.restoring = False

    def restorations(self, p):
        """Choose one wave against the last observation without consuming it twice."""
        w = self.prior
        changes = []
        seen = np.zeros((L, E), bool)
        seen[np.arange(L)[:, None, None], p[:, :, 32:]] = True
        tx = np.zeros(R, np.int64)
        rx = tx.copy()
        options = []
        for l, d, k in zip(*np.nonzero(p != self.anchor)):
            if not self.args["both"] and k != p.shape[2] - 1:
                continue
            e = int(self.anchor[l, d, k])
            old = int(p[l, d, k])
            if seen[l, e] or w[l, e] <= w[l, old]:
                continue
            options.append((float(w[l, old] - w[l, e]), int(l), int(d), int(k), old, e))
        for score, l, d, k, old, e in sorted(options):
            if max(tx[e // 32], rx[d]) >= self.args["per_rank"]:
                continue
            changes.append((l, d, k, old, e))
            tx[e // 32] += 1
            rx[d] += 1
            if len(changes) >= self.args["budget"]:
                break
        return changes

    def update(self, p, counts):
        moves, rec = super().update(p, counts)
        w = self.prior
        base = coverage(w, self.anchor[:, :, 32:])
        delta = base - rec["coverage"]
        if base >= self.gate[1] and (delta > RECOVERY_GAP or (self.restoring and delta > 0.005)):
            changes = self.restorations(p)
            if changes:
                self.active = False
                self.restoring = True
                return changes, dict(rec, base=base, restoring=True)
        self.restoring = False
        return moves, dict(rec, base=base, restoring=False)

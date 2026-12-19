"""Causal, trace-independent, budgeted placement for EP8. Counts are logical IDs."""

import numpy as np

L, R, E, PRIMARY = 43, 8, 256, 32
OWNERS = np.arange(E) // PRIMARY
LAYERS = np.arange(L)
RANKS = np.arange(R)


def validate(p):
    if p.shape not in ((L, R, 33), (L, R, 34)) or p.dtype.kind not in "iu":
        raise ValueError("invalid physical layout")
    if not np.all(p[:, :, :PRIMARY] == np.arange(E).reshape(R, PRIMARY)):
        raise ValueError("unstable primary partition")
    b = p[:, :, PRIMARY:]
    if b.min() < 0 or b.max() >= E or (b // PRIMARY == RANKS[None, :, None]).any():
        raise ValueError("invalid cross-rank location")
    if (np.diff(np.sort(b.reshape(L, -1), axis=-1), axis=-1) == 0).any():
        raise ValueError("more than one alternative")


def coverage(w, spots):
    # Normalize by the best traffic coverage attainable at this physical width.
    copies = spots.shape[1] * spots.shape[2]
    denom = np.partition(w, -copies, axis=1)[:, -copies:].sum()
    return float(w[LAYERS[:, None, None], spots].sum() / denom) if denom > 0 else 1.0


def victim_slots(cost, both):
    # The last physical slot is always movable. A second can be pinned.
    if both:
        return cost.argmin(axis=-1)
    return np.full((L, R), cost.shape[-1] - 1, dtype=np.int64)


def propose(p, w, budget, both=False, margin=1.0, per_rank=4):
    if not budget:
        return []
    spots = p[:, :, PRIMARY:]
    w = np.asarray(w, dtype=np.float64)
    if not (w.shape == (L, E) and np.isfinite(w).all() and w.min() >= 0):
        raise ValueError("invalid counts")
    used = np.zeros((L, E), bool)
    used[LAYERS[:, None, None], spots] = True
    # Approximate the post-routing load by splitting replicated traffic in half.
    # A new copy is valuable only if its target can help relieve its owner.
    # Retain full credit for existing copies, a conservative migration penalty.
    native = w.reshape(L, R, PRIMARY).sum(-1)
    oldval = w[LAYERS[:, None, None], spots]
    extra = oldval * 0.5
    displaced = np.zeros_like(native)
    np.add.at(displaced, (LAYERS[:, None, None], spots // PRIMARY), extra)
    projected = native + extra.sum(-1) - displaced
    pressure = np.maximum(0.0, projected[:, None, OWNERS] - projected[:, :, None])
    value = 0.25 * w[:, None, :] + 0.75 * np.minimum(w[:, None, :], pressure)
    victim = victim_slots(oldval, both)
    cost = oldval[LAYERS[:, None], RANKS[None, :], victim]
    gain = value - cost[:, :, None] - margin * w.mean(axis=1)[:, None, None]
    gain[used[:, None, :] | (OWNERS == RANKS[:, None])[None, :, :]] = -1.0
    # A layer has at most eight competing proposals for one logical expert.
    # One change per layer and receiving rank in a single transaction.
    offer = np.argsort(-gain, axis=-1, kind="stable")[:, :, :8]
    gg = np.take_along_axis(gain, offer, axis=-1)
    taken = np.zeros((L, R), bool)
    tx = np.zeros(R, int)
    rx = np.zeros(R, int)
    changes = []
    for k in np.argsort(-gg, axis=None, kind="stable"):
        l, d, i = map(int, np.unravel_index(k, gg.shape))
        if gg[l, d, i] <= 0 or len(changes) >= budget:
            break
        e = int(offer[l, d, i])
        src = e // PRIMARY
        if taken[l, d] or used[l, e]:
            continue
        if per_rank and max(tx[src], rx[d]) >= per_rank:
            continue
        taken[l, d] = True
        used[l, e] = True
        tx[src] += 1
        rx[d] += 1
        pos = PRIMARY + int(victim[l, d])
        changes.append((l, d, pos, int(p[l, d, pos]), e))
    return changes


def apply(p, moves):
    result = p.copy()
    destinations = set()
    for l, d, pos, old, new in moves:
        if not 0 <= l < L or not 0 <= d < R or not PRIMARY <= pos < p.shape[2] or not 0 <= new < E:
            raise ValueError("illegal patch index")
        if (l, d, pos) in destinations or result[l, d, pos] != old or new == old:
            raise ValueError("stale replacement")
        destinations.add((l, d, pos))
        result[l, d, pos] = new
    validate(result)
    return result


class Policy:
    def __init__(
        self,
        *,
        budget=16,
        both=False,
        adaptive=True,
        ema=0.5,
        margin=1.0,
        per_rank=4,
        gate=(2 / 3, 3 / 4),
    ):
        if not (
            0 < budget <= 64
            and 0 < per_rank <= budget
            and 0 <= ema < 1
            and 0 <= gate[0] <= gate[1] <= 1
            and margin >= 0
        ):
            raise ValueError("Invalid replica policy parameters")
        self.args = {
            "budget": budget,
            "both": both,
            "margin": margin,
            "per_rank": per_rank,
        }
        self.adaptive = adaptive
        self.ema = ema
        self.gate = gate
        self.active = False
        self.prior = None

    def update(self, p, counts):
        w = np.asarray(counts, np.float64)
        if self.prior is not None and self.ema:
            w = (1.0 - self.ema) * w + self.ema * self.prior
        self.prior = w
        frac = coverage(w, p[:, :, 32:])
        self.active = not self.adaptive or frac < self.gate[int(self.active)]
        moves = propose(p, w, **self.args) if self.active else []
        return moves, {"coverage": frac, "active": self.active}

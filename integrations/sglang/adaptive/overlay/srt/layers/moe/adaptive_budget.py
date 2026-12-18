"""Limit replica turnover using only history collected by the running controller."""

import numpy as np

from .adaptive_policy import PRIMARY, L


def migration_limit(maximum, initial, counts):
    """Allow the full capacity when the initial replicas carry average traffic or less."""
    mean = counts.mean()
    if mean <= 0:
        return maximum
    spots = initial[:, :, PRIMARY:]
    traffic = counts[np.arange(L)[:, None, None], spots].mean()
    ratio = max(1.0, traffic / mean)
    return max((maximum + 1) // 2, round(maximum / ratio))


def update_history(history, counts):
    """Normalize each layer before smoothing so large chunks do not dominate."""
    current = counts / np.maximum(counts.mean(axis=1, keepdims=True), 1e-10)
    if history is None:
        return current
    return 0.875 * history + 0.125 * current

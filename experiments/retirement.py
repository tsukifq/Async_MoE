"""Diagnostic only. Reconstruct per-expert work on one receiver."""

import numpy as np

from experiments.feedback import LAYERS, RANKS


def decode(tags, rows, step):
    """Validate a copied generation and reduce its signed slot counts.

    A positive row count is unfinished at the last notice. A negative
    count has retired. Count zero is unambiguous. The existing per-slot
    tag and tile fields validate skipped graphs and check the row sums.
    """
    if (
        tags.shape != (LAYERS, RANKS)
        or tags.dtype != np.int64
        or rows.shape != (*tags.shape, 34)
        or rows.dtype != np.int16
        or step < 1
    ):
        raise ValueError("Expected a complete EP8 generation of tags and signed rows")
    expected = (step - 1) * LAYERS + np.arange(1, LAYERS + 1)
    valid = (tags >> 16) == expected[:, None]
    if not valid[:, -1].all():
        return None
    signed = np.where(valid[..., None], rows, 0).astype(np.int32)
    absolute = np.abs(signed)
    pending = np.maximum(signed, 0)
    tiles = (pending + 63) // 64
    if (
        (((absolute + 63) // 64).sum(-1) > 442).any()
        or (tiles.sum(-1) != np.where(valid, tags & 65535, 0)).any()
        or ((signed < 0).any(-1) & (signed > 0).any(-1)).any()
    ):
        return None
    real = pending.sum(1, dtype=np.int32)
    padded = tiles.sum(1, dtype=np.int32) * 64
    if (padded != (real + 63) // 64 * 64).any():
        # Only the final drain can retire a partial tile for an expert.
        return None
    return np.stack([absolute.sum(1, dtype=np.int32), real, padded], axis=-1)

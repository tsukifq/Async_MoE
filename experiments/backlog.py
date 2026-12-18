"""Replay same-layer FFN backlog against fixed primary/replica rank pairs."""

import argparse
import json

import numpy as np


def signals(rows, starts):
    """Return the last observation and expanding mean, reset for each scored pass."""
    last = np.zeros(rows.shape, dtype=np.float64)
    past = np.zeros_like(last)
    shares = rows / np.maximum(1, rows.sum(-1, keepdims=True))
    for begin, end in zip(starts, [*starts[1:], len(rows)]):
        # The prediction at t can only use [begin, t). Zero samples contribute
        # no mass. Normalize the sum for each layer independently.
        earlier = shares[begin : end - 1]
        last[begin + 1 : end] = earlier
        total = earlier.cumsum(axis=0)
        past[begin + 1 : end] = total / np.maximum(1, total.sum(-1, keepdims=True))
    return {"last": last, "past": past, "equal": (last + past) / 2}


def evaluate(rows, gap, starts, pairs):
    """Compare each pair's direction on consecutive multi-source observations."""
    rows, gap, starts, pairs = map(np.asarray, (rows, gap, starts, pairs))
    if rows.ndim != 3 or min(rows.shape) < 1 or gap.shape != rows.shape:
        raise ValueError("Expected matching [step, layer, rank] observations")
    if rows.dtype.kind not in "iu" or gap.dtype.kind not in "iuf":
        raise ValueError("Expected integer row counts and real durations")
    if (rows < 0).any() or (gap < 0).any() or not np.isfinite(gap).all():
        raise ValueError("Negative or non-finite observations")
    if (
        starts.ndim != 1
        or starts.dtype.kind not in "iu"
        or not len(starts)
        or starts[0] != 0
        or (starts[1:] <= starts[:-1]).any()
        or starts[-1] >= len(rows)
    ):
        raise ValueError("Pass starts must increase from zero and stay in bounds")
    if (
        pairs.ndim != 3
        or pairs.shape[0] != rows.shape[1]
        or not pairs.shape[1]
        or pairs.shape[2] != 2
        or pairs.dtype.kind not in "iu"
        or (pairs < 0).any()
        or (pairs >= rows.shape[2]).any()
        or (pairs[..., 0] == pairs[..., 1]).any()
    ):
        raise ValueError("Each [layer, copy] needs two distinct valid ranks")

    estimates = signals(rows.astype(np.float64), starts.tolist())
    valid = (rows.max(-1) > 0) & (gap.max(-1) > 0) & (estimates["last"].max(-1) > 0)

    def directions(values):
        primary = np.take_along_axis(values, pairs[None, ..., 0], axis=2)
        replica = np.take_along_axis(values, pairs[None, ..., 1], axis=2)
        return np.sign(primary[valid] - replica[valid])

    predictions = {key: directions(value) for key, value in estimates.items()}
    result = {"steps": int(valid.any(-1).sum()), "points": int(valid.sum())}
    for name, observed in (("rows", rows), ("duration", gap)):
        actual = directions(observed.astype(np.float64))
        used = actual != 0
        scores = {}
        for key, predicted in predictions.items():
            credit = (predicted[used] * actual[used] + 1) / 2
            scores[key] = float(credit.mean()) if len(credit) else None
        result[name] = {"edges": int(used.sum()), **scores}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", help="NPZ arrays: rows, gap, starts, pairs")
    args = parser.parse_args()
    with np.load(args.observations, allow_pickle=False) as data:
        report = evaluate(data["rows"], data["gap"], data["starts"], data["pairs"])
    print(json.dumps(report, indent=2, allow_nan=False))

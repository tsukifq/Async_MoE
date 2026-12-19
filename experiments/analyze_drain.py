"""Count safe graph omissions on a steady-state EP8 control recording."""

import argparse
import json
from pathlib import Path

import numpy as np

from async_moe.ep8 import first_live_gate, slot_budget
from experiments.drain import choose_budget, remaining_rows
from experiments.replay import _array

BITS = np.array([i.bit_count() for i in range(256)])


def _plans(counts, experts):
    if experts not in (32, 33, 34):
        raise ValueError("Expected 32, 33 or 34 local experts")
    size = 832 * experts
    q = _array(counts, (len(counts), 8), 0, 4096, "DP counts")
    if not len(q) or not q.any(axis=1).all():
        raise ValueError("Missing nonempty steps")
    multi = (q > 0).sum(1) > 1
    selected = q[multi]
    plans = []
    for tokens in map(tuple, selected.tolist()):
        original = slot_budget(
            tokens,
            rank=0,
            local_tokens=tokens[0],
            capacity=4096,
            topk=6,
            batch_capacity=size,
            eager=1,
            num_experts=experts,
        )
        n, eager = (8, 6) if original is None else original
        first = first_live_gate(tokens, 3072)
        new, _ = choose_budget(tokens, first, original, experts, size) or (8, 6)
        plans.append((tokens, n, eager, first, new))
    return multi, plans


def _summary(plans):
    return {
        "multi_forwards": len(plans),
        "shortened_forwards": sum(n != new for _, n, _, _, new in plans),
        "old_graphs": 43 * 8 * sum(n for _, n, *_ in plans),
        "omitted_graphs": 43 * 8 * sum(n - new for _, n, _, _, new in plans),
        "new_graphs": 43 * 8 * sum(new for *_, new in plans),
    }


def estimate(counts, experts):
    """Count graph reservations when only the per-source lengths are available."""
    return _summary(_plans(counts, experts)[1])


def analyze(counts, masks, rows, padded, experts):
    """Check original one-early schedules, excluding single-source forwards."""
    multi, plans = _plans(counts, experts)
    size = 832 * experts
    shape = (len(multi), 43, 8, 8)
    masks = _array(masks, shape, 0, 255, "source masks", np.uint8)
    rows = _array(rows, shape, 0, size, "valid rows")
    padded = _array(padded, shape, 0, size, "aligned rows")
    masks, rows, padded = masks[multi], rows[multi], padded[multi]
    diff = padded - rows
    if (
        (diff < 0).any()
        or (diff > 63 * experts).any()
        or (padded % 64).any()
        or ((masks != 255) & (diff != 0)).any()
        or ((masks == 0) & (rows != 0)).any()
        or not (
            rows.sum((2, 3)) == 6 * np.asarray(counts, dtype=np.int64)[multi].sum(1)[:, None]
        ).all()
    ):
        raise ValueError("Invalid issued rows or padding")
    for i, (tokens, n, eager, first, new) in enumerate(plans):
        launched = (np.arange(8) < n - 1) | (np.arange(8) == 7)
        active = masks[i][..., launched]
        if not ((masks[i] > 0) == launched).all() or not (active[..., eager:] == 255).all():
            raise ValueError("Expected the original graph sequence with a complete drain")
        if n == 8:
            continue
        if (BITS[active[..., 0]] < first).any():
            raise ValueError("First graph ran before its gate")
        if (padded[i, ..., 1:].sum(-1) > remaining_rows(tokens, first, experts, size)).any():
            raise ValueError("Recorded residual exceeds the proof")
        if padded[i][..., launched][..., new:].any():
            raise ValueError("Work outside the shorter schedule")
    return {
        **_summary(plans),
        "old_empty": int(np.count_nonzero((masks != 0) & (rows == 0))),
        "rows": int(rows.sum()),
        "padded": int(padded.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--experts", type=int, choices=(32, 33, 34), required=True)
    parser.add_argument(
        "--counts-only", action="store_true", help="Estimate from DP8 lengths without a graph log"
    )
    args = parser.parse_args()
    with np.load(args.recording, allow_pickle=False) as data:
        if args.counts_only:
            report = estimate(data["counts"], args.experts)
        else:
            report = analyze(
                data["counts"], data["masks"], data["rows"], data["padded"], args.experts
            )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

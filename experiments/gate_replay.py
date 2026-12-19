"""Estimate which FFN rows could start early on a recorded EP8 timeline."""

import argparse
import json
from pathlib import Path

import numpy as np

from async_moe.ep8 import first_live_gate, slot_budget
from experiments.drain import seven_gate
from experiments.overlap import overlap_budget
from experiments.replay import _array, recording, run
from experiments.scheduling import second_gate

POPCOUNT = np.array([i.bit_count() for i in range(256)])


def _overlap_gates(tokens):
    # Replay recordings use 34 physical experts. The service also supports 32.
    budget = slot_budget(
        tokens,
        rank=0,
        local_tokens=tokens[0],
        capacity=4096,
        topk=6,
        batch_capacity=28288,
        eager=1,
        num_experts=34,
    )
    if budget is None:
        return None
    first = first_live_gate(tokens, 3072)
    selected = overlap_budget(tuple(tokens), first, budget, 34, 28288)
    return (first, selected[2]) if len(selected) == 3 else None


def opportunity(
    data, arrivals, plan_end, *, delta=1, overhead_us=0, fresh=False, wait_seven=None, overlap=False
):
    """Replan graph 1 only. The first graph and all later waits stay fixed.

    Use signed nanoseconds relative to the receiver's last active source.
    The recorded graph-1 wait must be all-arrived on affected forwards.
    This estimates work available at release, without predicting completion.
    """
    if type(delta) is not int or delta not in (1, 2) or type(fresh) is not bool:
        raise ValueError("Expected a notice delta of one or two and a boolean fresh flag")
    if (
        type(overlap) is not bool
        or wait_seven not in (None, "seven", "short-seven")
        or (overlap and wait_seven)
        or ((overlap or wait_seven) and (fresh or delta != 1))
    ):
        raise ValueError("Choose a single second wait for replay")
    if type(overhead_us) is not int or not 0 <= overhead_us <= 1_000_000:
        raise ValueError("Expected a delay between zero and one second in microseconds")
    if "copies" in data:
        raise ValueError("Keep the recorded physical placement fixed")
    q = _array(data["counts"], (len(data["counts"]), 8), 0, 4096, "DP counts")
    shape = (len(q), len(data["layout"]), 8)
    arrivals = _array(arrivals, (*shape, 8), -(2**60), 2**60, "arrival times", np.int64)
    plan_end = _array(plan_end, shape, -(2**60), 2**60, "first plan end", np.int64)
    masks = _array(data["masks"], (*shape, 8), 0, 255, "masks", np.uint8).copy()
    if overlap:
        choices = [_overlap_gates(row) for row in q.tolist()]
    elif wait_seven:
        choices = [seven_gate(row, compact=wait_seven == "short-seven") for row in q.tolist()]
    else:
        choices = [second_gate(row, delta) for row in q.tolist()]
    selected = np.array([g is not None for g in choices], dtype=bool)
    multi = np.count_nonzero(q, axis=1) > 1
    if not selected.any():
        return {"eligible_forwards": 0, "multi_forwards": int(multi.sum())}
    notice = arrivals[selected]
    last = np.where(q[selected, None, None, :] > 0, notice, -(2**61)).max(-1)
    if (last != 0).any():
        raise ValueError("Set the receiver's last active source notice to time zero")
    first = masks[selected, ..., 0]
    seen = POPCOUNT[first]
    if not first.all() or (masks[selected, ..., 1] != 255).any():
        raise ValueError("Expected a first plan and an all-arrived second wait")
    lower = np.array([g[1] for g in choices if g])[:, None, None]
    want = np.broadcast_to(lower, seen.shape)
    if fresh:
        # Match the packed device-side wait even when the first graph
        # discovered sources whose callbacks have not run yet.
        want = np.minimum(8, np.maximum(want, seen + 1))
    threshold = np.take_along_axis(np.sort(notice), want[..., None] - 1, axis=-1)[..., 0]
    release = np.maximum(plan_end[selected], threshold) + 1000 * overhead_us
    arrived = ((notice <= release[..., None]) * (1 << np.arange(8))).sum(-1)
    visible = first | arrived.astype(np.uint8)
    masks[selected, ..., 1] = visible
    control = run(**data)
    trial = run(**{**data, "masks": masks})
    # Only work assignment is measurable. Discard the unmodified recording's
    # retirement flags when interpreting the new graph schedule.
    if control.metrics[..., 1].any() or trial.metrics[..., 1].any():
        raise ValueError("First match the recorded physical route IDs with the control")
    if not np.array_equal(control.waves[..., 0, :], trial.waves[..., 0, :]):
        raise RuntimeError("Graph 0 changed")
    if not np.array_equal(control.waves[..., :2].sum(-2), trial.waves[..., :2].sum(-2)):
        raise RuntimeError("Real or padded work changed")
    rows = trial.waves[selected, ..., 1, 0]
    useful = (release < 0) & (visible != 255) & (rows > 0)
    total = int(q[multi].sum()) * 6 * shape[1]
    return {
        "eligible_forwards": int(selected.sum()),
        "multi_forwards": int(multi.sum()),
        "eligible_receiver_layers": int(rows.size),
        "already_at_threshold_pct": float(100 * (seen >= lower).mean()),
        "no_new_notices_pct": float(100 * (first == visible).mean()),
        "empty_pct": float(100 * (rows == 0).mean()),
        "nonempty_early_pct": float(100 * useful.mean()),
        "early_rows": int(rows[useful].sum()),
        "multi_rows": total,
        "early_share_pct": float(100 * rows[useful].sum() / total),
        "median_head_start_ms": float(np.median(-release[useful]) / 1e6) if useful.any() else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--delta", type=int, choices=(1, 2), default=1)
    group.add_argument("--wait-seven", choices=("seven", "short-seven"))
    group.add_argument("--overlap", action="store_true", help="Use the bounded two-notice policy")
    parser.add_argument("--overhead-us", type=int, default=0)
    parser.add_argument("--fresh", action="store_true", help="Also require a new source notice")
    args = vars(parser.parse_args())
    path = args.pop("observations")
    with np.load(path, allow_pickle=False) as f:
        result = opportunity(recording(path), f["arrivals"], f["plan_end"], **args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

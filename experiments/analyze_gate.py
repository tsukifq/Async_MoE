"""Summarize complete, interleaved EP8 gate measurements on a CPU."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def measure(records):
    """All CUDA intervals are local to a rank, including its synthetic delay."""
    keys = {(r["live"], r["skew"], r["group"], r["delta"]) for r in records}
    if len(keys) != 1 or [r["rank"] for r in records] != list(range(8)):
        raise ValueError("Expected the eight ranks of one measurement")
    key = keys.pop()
    live, skew, group, delta = key
    tokens = tuple(r["source_tokens"] for r in records)
    if (
        live not in (5, 6, 7)
        or not 0 <= min(tokens) <= max(tokens) <= 4096
        or sum(n > 0 for n in tokens) != live
        or delta not in (0, 1, 2)
        or min(skew, group) < 0
    ):
        raise ValueError("Invalid gate settings or source counts")
    rows, padded, elapsed = [
        np.array([r[name] for r in records]) for name in ("rows", "padded", "post_plan_us")
    ]
    if (
        rows.ndim != 2
        or not 2 <= rows.shape[1] <= 8
        or rows.shape != padded.shape
        or rows.shape != elapsed.shape
        or rows.dtype.kind not in "iu"
        or padded.dtype.kind not in "iu"
        or (rows < 0).any()
        or (rows > padded).any()
        or (padded > 28288).any()
        or (padded % 64).any()
        or ((rows == 0) != (padded == 0)).any()
        or rows.sum() != 6 * sum(tokens)
        or (elapsed < 0).any()
        or not np.isfinite(elapsed).all()
    ):
        raise ValueError("Inconsistent rows, timing or BM64 padding")
    active = [r for r in records if r["source_tokens"]]
    delays = [r["source_start_ms"] for r in active]
    values = {
        "spread_ms": max(delays) - min(delays),
        "ready_ms": max(r["ready_ms"] for r in active),
        "drain_ms": max(r["drain_ms"] for r in records),
        "first_ms": active[0]["ready_ms"],
        "last_post_ms": active[-1]["since_dispatch_ms"],
        "graphs": rows.shape[1],
        "empty_pct": 100 * (rows == 0).mean(),
        "second_empty_pct": 100 * (rows[:, 1] == 0).mean(),
        "second_rows": rows[:, 1].mean(),
        "staged_rows": int(rows.sum()),
        "padded_rows": int(padded.sum()),
        "post_plan_us_per_tile": elapsed[rows > 0].sum() * 64 / padded.sum(),
    }
    if not all(np.isfinite(x) and x >= 0 for x in values.values()) or not values["ready_ms"]:
        raise ValueError("Expected finite measurements and a positive ready time")
    # Routing is fixed for all three arms. A schedule can change where the
    # work falls but cannot add padding or a new graph on any receiver.
    invariant = (tokens, rows.shape[1], tuple(rows.sum(1)), tuple(padded.sum(1)))
    return key, invariant, values


def summarize(samples):
    groups = defaultdict(dict)
    for sample in samples:
        (live, skew, group, delta), invariant, values = measure(sample)
        arms = groups[live, skew, group]
        if delta in arms:
            raise ValueError("Repeated gate arm in the same group")
        arms[delta] = (invariant, values)
    if not groups:
        raise ValueError("Empty measurement file")
    cases = defaultdict(list)
    for (live, skew, _), arms in sorted(groups.items()):
        if set(arms) != {0, 1, 2}:
            raise ValueError("Every group needs all three gate arms")
        control, base = arms[0]
        for delta, (invariant, row) in arms.items():
            if invariant != control:
                raise ValueError("Source counts, graph count or per-rank work changed")
            row["paired_ready_pct"] = 100 * (row["ready_ms"] / base["ready_ms"] - 1)
            cases[live, skew, delta].append(row)
    output = []
    for (live, skew, delta), rows in sorted(cases.items()):
        report = {"live": live, "skew": skew, "delta": delta, "groups": len(rows)}
        for field in rows[0]:
            values = [r[field] for r in rows]
            stat = "median" if field.endswith(("_ms", "ready_pct")) else "mean"
            report[f"{stat}_{field}"] = float(getattr(np, stat)(values))
            if field == "ready_ms":
                report["p95_ready_ms"] = float(np.quantile(values, 0.95))
        output.append(report)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    args = parser.parse_args()
    with args.measurements.open() as stream:
        print(json.dumps(summarize(map(json.loads, stream)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

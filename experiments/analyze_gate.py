"""Summarize complete, interleaved EP8 gate measurements on a CPU."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def measure(records, *, first_wave=False):
    """All CUDA intervals are local to a rank, including its synthetic delay."""
    keys = {(r["live"], r["skew"], r["group"], r["delta"]) for r in records}
    if len(keys) != 1 or [r["rank"] for r in records] != list(range(8)):
        raise ValueError("Expected the eight ranks of one measurement")
    key = keys.pop()
    live, skew, group, delta = key
    tokens = tuple(r["source_tokens"] for r in records)
    if (
        live not in (range(2, 8) if first_wave else (5, 6, 7))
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
    metadata = ("fresh", "seen", "first_gate", "arrival_word")
    if any(k in r for k in metadata for r in records):
        if not all(k in r for k in metadata for r in records):
            raise ValueError("Missing gate metadata")
        fresh, first = records[0]["fresh"], records[0]["first_gate"]
        if type(fresh) is not bool or type(first) is not int or not 1 <= first <= 7:
            raise ValueError("Invalid gate metadata")
        if any(r["fresh"] is not fresh or r["first_gate"] != first for r in records):
            raise ValueError("Ranks disagree on the gate")
        cluster = records[0].get("first_group", 1)
        if type(cluster) is not int or not 1 <= cluster <= 4:
            raise ValueError("Invalid first group size")
        if any(r.get("first_group", 1) != cluster for r in records):
            raise ValueError("Ranks disagree on the source schedule")
        seen = np.array([r["seen"] for r in records])
        if seen.shape != (8, 2) or seen.dtype.kind not in "iu":
            raise ValueError("Expected two notice counts per receiver")
        a, b = seen.T
        goal = first + delta if delta else 8
        expected = np.minimum(8, np.maximum(goal, a + 1)) if fresh else goal
        word = np.array([r["arrival_word"] for r in records])
        final = 17 * 8 + 7 - np.minimum(7, a) if fresh else 8
        if (a < first).any() or (b < a).any() or (b > 8).any() or (b < expected).any():
            raise ValueError("Observed sources do not satisfy the gate")
        if (word != final).any():
            raise ValueError("Unexpected final arrival counter")
        values.update(
            first_seen=a.mean(),
            second_seen=b.mean(),
            repeated_partial_pct=100 * ((a == b) & (a < 8)).mean(),
            second_early_pct=100 * (b < 8).mean(),
        )
    if not all(np.isfinite(x) and x >= 0 for x in values.values()) or not values["ready_ms"]:
        raise ValueError("Expected finite measurements and a positive ready time")
    # Routing is fixed for all three arms. A schedule can change where the
    # work falls but cannot add padding or a new graph on any receiver.
    invariant = (tokens, rows.shape[1], tuple(rows.sum(1)), tuple(padded.sum(1)))
    return key, invariant, values


def summarize(samples):
    groups = defaultdict(dict)
    modes = set()
    for sample in samples:
        (live, skew, group, delta), invariant, values = measure(sample)
        skip = sample[0].get("skip_empty", False)
        if type(skip) is not bool or any(r.get("skip_empty", False) is not skip for r in sample):
            raise ValueError("Ranks disagree on empty-slot updates")
        if any(r.get("first_rows", 3072) != 3072 for r in sample):
            raise ValueError("Use analyze_poll for local polling experiments")
        modes.add((sample[0].get("fresh"), sample[0].get("first_group", 1), skip))
        if len(modes) > 1:
            raise ValueError("Analyze different gates and source schedules separately")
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
        fresh, cluster, skip = next(iter(modes))
        if fresh is not None:
            report.update(fresh=fresh, first_group=cluster, skip_empty=skip)
        for field in rows[0]:
            values = [r[field] for r in rows]
            stat = "median" if field.endswith(("_ms", "ready_pct")) else "mean"
            report[f"{stat}_{field}"] = float(getattr(np, stat)(values))
            if field == "ready_ms":
                report["p95_ready_ms"] = float(np.quantile(values, 0.95))
        output.append(report)
    return output


def compare_empty(baseline, updates):
    """Compare independent runs by matching every case and the per-rank work."""
    before, after = summarize(baseline), summarize(updates)

    def collect(samples, enabled):
        work = {}
        empty = defaultdict(list)
        for records in samples:
            if any(r.get("skip_empty") is not enabled for r in records):
                raise ValueError("Expected explicit empty-slot settings for both runs")
            key, invariant, _ = measure(records)
            r = records[0]
            work[key] = (invariant, r.get("first_group", 1), r.get("fresh"))
            for rank in records:
                for n, elapsed in zip(rank["rows"], rank["post_plan_us"], strict=True):
                    if not n:
                        empty[r["skew"]].append(elapsed)
        return work, empty

    left, a = collect(baseline, False)
    right, b = collect(updates, True)
    if not left or left != right:
        raise ValueError("Different cases, source schedules or receiver work")
    by_skew = defaultdict(list)
    for x, y in zip(before, after, strict=True):
        by_skew[x["skew"]].append(100 * (y["median_ready_ms"] / x["median_ready_ms"] - 1))

    def median(times):
        return float(np.median(times)) if times else None

    return [
        {
            "skew": skew,
            "cases": len(changes),
            "baseline_empty_post_plan_us": median(a[skew]),
            "updates_empty_post_plan_us": median(b[skew]),
            "case_ready_pct_min_median_max": np.quantile(changes, [0, 0.5, 1]).tolist(),
        }
        for skew, changes in sorted(by_skew.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--compare-empty", type=Path, help="Second file recorded with --skip-empty")
    args = parser.parse_args()
    with args.measurements.open() as stream:
        rows = map(json.loads, stream)
        if args.compare_empty:
            with args.compare_empty.open() as updated:
                result = compare_empty(list(rows), list(map(json.loads, updated)))
        else:
            result = summarize(rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

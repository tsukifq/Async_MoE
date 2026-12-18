"""Compare repeated EP8 services that vary only the first planner's polling threshold."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from async_moe.ep8 import first_live_gate, slot_budget
from experiments.analyze_gate import measure
from experiments.bench_gate import POLL_CASES
from experiments.scheduling import CAPACITY


def read_trial(samples):
    """One complete sweep, with uniform source counts and known delay groups."""
    entries = {}
    targets, skews, groups = set(), set(), set()
    for records in samples:
        (live, skew, group, delta), invariant, timing = measure(records, first_wave=True)
        counts, graphs, *_ = invariant
        size = max(counts)
        shape = (live, size)
        expected = (0,) * (8 - live) + (size,) * live
        if shape not in POLL_CASES or counts != expected or delta != 0:
            raise ValueError("Unexpected first-wave shape or second gate")
        budget = slot_budget(
            counts,
            rank=0,
            local_tokens=counts[0],
            capacity=4096,
            topk=6,
            batch_capacity=CAPACITY,
            eager=1,
            num_experts=34,
        )
        if not budget or graphs != budget[0]:
            raise ValueError("Incorrect drain size")
        first = first_live_gate(counts, 3072)
        for row in records:
            if (
                row.get("fresh") is not False
                or row.get("skip_empty", False) is not False
                or row.get("first_gate") != first
                or row.get("first_group") != 1
            ):
                raise ValueError("Different notice or empty-slot policy")
            target = row.get("first_rows")
            if type(target) is not int or target not in (0, 64, 3072):
                raise ValueError("Invalid usable row count")
            targets.add(target)
        plans = np.asarray([r["plan_us"] for r in records])
        if plans.shape != (8, graphs) or (plans <= 0).any() or not np.isfinite(plans).all():
            raise ValueError("Invalid planner timing")
        key = (live, size, skew, group)
        if key in entries:
            raise ValueError("Repeated first-wave group")
        entries[key] = (
            invariant,
            {
                "spread_ms": timing["spread_ms"],
                "first_ms": timing["first_ms"],
                "ready_ms": timing["ready_ms"],
                "drain_ms": timing["drain_ms"],
                "plan_us": float(plans[:, 0].mean()),
                "first_rows_issued": sum(r["rows"][0] for r in records),
            },
        )
        skews.add(skew)
        groups.add(group)
    if len(targets) != 1:
        raise ValueError("Expected exactly one polling threshold per process")
    if (
        len(skews) != 3
        or not {0, 160000} <= skews
        or max(skews) <= 160000
        or groups != set(range(len(groups)))
        or len(entries) != len(POLL_CASES) * 3 * len(groups)
    ):
        raise ValueError("Incomplete sweep")
    return targets.pop(), entries


def compare(trials):
    """Pair service starts by occurrence within each threshold before pooling."""
    arms = defaultdict(list)
    expected = None
    for samples in trials:
        target, entries = read_trial(samples)
        checks = {k: v[0] for k, v in entries.items()}
        if expected is None:
            expected = checks
        elif checks != expected:
            raise ValueError("Different shapes, work or repeats across trials")
        by_case = defaultdict(list)
        for (*case, _), (_, stats) in entries.items():
            by_case[tuple(case)].append(stats)
        arms[target].append(by_case)
    if 3072 not in arms or len(arms) < 2 or len({len(v) for v in arms.values()}) != 1:
        raise ValueError("Include the 3072-row control and equal trial counts")

    def pool(rows):
        return {k: float(np.median([r[k] for r in rows])) for k in rows[0]}

    def change(a, b):
        return {k + "_pct": 100 * (b[k] / a[k] - 1) for k in ("first_ms", "ready_ms", "drain_ms")}

    cases = []
    for case in sorted(arms[3072][0]):
        starts = {k: [pool(t[case]) for t in v] for k, v in arms.items()}
        pooled = {k: pool([r for trial in v for r in trial[case]]) for k, v in arms.items()}
        for k in sorted(arms.keys() - {3072}):
            cases.append(
                {
                    "live": case[0],
                    "tokens_per_source": case[1],
                    "cycles": case[2],
                    "first_rows": k,
                    "control": pooled[3072],
                    "variant": pooled[k],
                    "pooled_change": change(pooled[3072], pooled[k]),
                    "per_start": [
                        change(a, b) for a, b in zip(starts[3072], starts[k], strict=True)
                    ],
                }
            )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if len({p.resolve() for p in args.files}) != len(args.files):
        parser.error("Use an independent file per start")

    def trials():
        for path in args.files:
            with path.open() as f:
                yield map(json.loads, f)

    print(json.dumps(compare(trials()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

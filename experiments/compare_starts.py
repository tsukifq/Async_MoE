"""Recompute throughput from the published H20 service aggregates."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

MEASUREMENTS = Path(__file__).with_name("h20.csv")
HISTORY = MEASUREMENTS.with_name("h20-replica-history.csv")
STARTS = ("a", "b")


def paired_rows(rows):
    """Group starts without mixing workloads, experiments or reference policies."""
    runs = defaultdict(dict)
    signatures = set()
    for row in rows:
        variant, start = row["variant"], row["start"]
        if not variant or start not in STARTS or start in runs[variant]:
            raise ValueError(f"Unexpected or duplicate start {variant!r} {start!r}")
        signatures.add(
            (
                row["workload"],
                row["experiment"],
                row["requests"],
                row["prompt"],
                row["warm_requests"],
            )
        )
        seconds, fresh = float(row["seconds"]), int(row["fresh"])
        if not (0 < seconds < math.inf and 0 < fresh <= int(row["prompt"])):
            raise ValueError(f"Invalid counts or span for {variant} {start}")
        # Published seconds and rates are rounded to six and three decimal places.
        if not math.isclose(fresh / seconds, float(row["fresh_tokens_s"]), abs_tol=0.001):
            raise ValueError(f"Inconsistent rate for {variant} {start}")
        runs[variant][start] = row
    if not runs or len(signatures) != 1:
        raise ValueError("Select one nonempty workload and experiment with matching requests")
    for variant, pair in runs.items():
        if set(pair) != set(STARTS):
            raise ValueError(f"Missing paired start for {variant}")
        ref = pair["a"]["reference"]
        if ref not in runs or ref != pair["b"]["reference"]:
            raise ValueError(f"Missing or inconsistent control for {variant}")
    return runs


def rates(pair, include_warmup, *, requests=False):
    """Pool identical offered requests when different KV pools change fresh work."""
    unit = "requests" if requests else "fresh"
    work, spans = [], []
    for start in STARTS:
        row = pair[start]
        n, seconds = int(row[unit]), float(row["seconds"])
        if n <= 0:
            raise ValueError(f"Invalid {unit} for {row['variant']} {start}")
        if include_warmup:
            warm, duration = int(row[f"warm_{unit}"]), float(row["warm_s"])
            if warm <= 0 or not 0 < duration < math.inf:
                raise ValueError(f"Invalid warmup for {row['variant']} {start}")
            n, seconds = n + warm, seconds + duration
        work.append(n)
        spans.append(seconds)
    return (sum(work) / sum(spans), *(n / s for n, s in zip(work, spans)))


def compare(rows, reference=None, *, include_warmup=False, requests=False):
    """Return pooled rates and the pooled, first and second start changes in percent."""
    runs = paired_rows(rows)
    if reference is not None and reference not in runs:
        raise ValueError(f"Unknown reference {reference!r} for this selection")
    values = {name: rates(pair, include_warmup, requests=requests) for name, pair in runs.items()}
    summary = []
    for name, current in values.items():
        ref = reference or runs[name]["a"]["reference"]
        delta = [100 * (v / u - 1) for v, u in zip(current, values[ref])]
        summary.append((name, ref, current[0], *delta))
    return summary


def read_block(experiment, workload):
    """Keep earlier matched starts separate from the later online measurements."""
    path = HISTORY if experiment == "matched" else MEASUREMENTS
    with path.open(newline="") as stream:
        return [
            r
            for r in csv.DictReader(stream)
            if r["experiment"] == experiment and r["workload"] == workload
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Experiment column, e.g. online")
    parser.add_argument("workload", help="Workload column, e.g. agentx-heldout")
    parser.add_argument("--reference", help="Override the control within the selected block")
    parser.add_argument(
        "--include-warmup", action="store_true", help="Count client warmup work and time"
    )
    parser.add_argument(
        "--requests", action="store_true", help="Measure completed requests per second"
    )
    args = parser.parse_args()
    try:
        rows = read_block(args.experiment, args.workload)
        results = compare(
            rows, args.reference, include_warmup=args.include_warmup, requests=args.requests
        )
    except ValueError as error:
        parser.error(str(error))
    unit = "requests/s" if args.requests else "fresh tok/s"
    print(f"{'variant':20} {'control':16} {unit:>12} {'pooled':>9} {'a':>9} {'b':>9}")
    for name, control, rate, pooled, first, second in results:
        print(
            f"{name:20} {control:16} {rate:12,.2f} {pooled:+8.2f}% {first:+8.2f}% {second:+8.2f}%"
        )


if __name__ == "__main__":
    main()

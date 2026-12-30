"""Recompute H100 EP8 measurements from the published aggregate records."""

import csv
from pathlib import Path
from statistics import geometric_mean, median


def rates(rows):
    return (
        geometric_mean(int(r["requests"]) / float(r["span_s"]) for r in rows),
        geometric_mean(int(r["fresh_tokens"]) / float(r["span_s"]) for r in rows),
        geometric_mean(float(r["span_s"]) for r in rows),
        median(float(r["median_peak_gib"]) for r in rows),
    )


def synthetic():
    with Path(__file__).with_name("long-h100-ep8.csv").open() as f:
        rows = list(csv.DictReader(f))
    print("Synthetic long prefill, three pairs per candidate")
    for candidate in ("async", "rawopt"):
        group = [r for r in rows if r["candidate"] == candidate]
        runs = {(r["pair"], r["mode"]): r for r in group}
        keys = {(str(i), mode) for i in (1, 2, 3) for mode in ("public", candidate)}
        if len(group) != 6 or set(runs) != keys:
            raise ValueError(f"Incomplete pairs for {candidate}")
        print(candidate)
        for metric in ("requests_s", "fresh_tokens_s", "wall_s", "p95_s", "median_peak_gib"):
            left = [float(runs[str(i), "public"][metric]) for i in (1, 2, 3)]
            right = [float(runs[str(i), candidate][metric]) for i in (1, 2, 3)]
            ratio = geometric_mean(b / a for a, b in zip(left, right))
            print(f"  {metric:16} {median(left):10.3f} → {median(right):10.3f} {ratio-1:+.2%}")


def main():
    synthetic()
    print("\nHistorical AgentX S-M6, six starts per mode")
    with Path(__file__).with_name("agentx-h100-ep8.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {(str(b), f"score-{n}") for b in range(1, 7) for n in (1, 2)}
    baseline = None
    print("mode    req/s  vs public  fresh tok/s  seconds  peak GiB")
    for mode in ("public", "async", "rawopt"):
        group = [r for r in rows if r["mode"] == mode]
        if len(group) != 12 or {(r["block"], r["name"]) for r in group} != expected:
            raise ValueError(f"Expected six complete pairs of windows for {mode}")
        req, fresh, span, memory = rates(group)
        if baseline is None:
            baseline = req
        change = req / baseline - 1
        print(f"{mode:6} {req:6.3f} {change:+9.2%} {fresh:12,.0f} {span:8.2f} {memory:9.2f}")


if __name__ == "__main__":
    main()

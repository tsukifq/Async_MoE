"""Recompute historical H100 EP8 throughput from the released window totals."""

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


def main():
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

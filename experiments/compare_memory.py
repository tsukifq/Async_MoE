"""Compare the same AgentX requests under a common per-GPU memory ceiling."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

MEASUREMENTS = Path(__file__).with_name("h20-memory.csv")


def compare(rows, reference="async", limit_mib=54_784):
    """Read one audited service per policy. Each service scores two equal passes."""
    if not (0 < limit_mib < math.inf):
        raise ValueError("Expected a positive finite per-GPU memory limit")
    services = {}
    workload = None
    for row in rows:
        key = row["variant"]
        if not key or key in services:
            raise ValueError(f"Missing or duplicate variant {key!r}")
        n, prompt, fresh = (int(row[k]) for k in ("requests", "prompt", "fresh"))
        if not (0 < n <= prompt and 0 < fresh <= prompt and n % 2 == 0 and prompt % 2 == 0):
            raise ValueError(f"Invalid workload for {key}")
        if int(row["limit_mib"]) != limit_mib:
            raise ValueError(f"Unexpected memory budget for {key}")
        warm_n = int(row["warm_requests"])
        context = int(row["context"])
        if warm_n <= 0 or not 0 < context <= int(row["kv_tokens"]):
            raise ValueError(f"Invalid warmup or capacity for {key}")
        signature = (warm_n, n, prompt, context)
        if workload is not None and workload != signature:
            raise ValueError("Mismatched workload or context length")
        workload = signature
        peak, scored = int(row["peak_mib"]), int(row["score_peak_mib"])
        if not 0 < scored <= peak <= limit_mib:
            raise ValueError(f"Invalid peak or exceeded memory limit for {key}")
        seconds, warm, p95, first, second = (
            float(row[k]) for k in ("seconds", "warm_s", "p95", "first_s", "second_s")
        )
        if not all(0 < x < math.inf for x in (seconds, warm, p95, first, second)):
            raise ValueError(f"Invalid duration for {key}")
        if not math.isclose(first + second, seconds, abs_tol=2e-6):
            raise ValueError(f"Pass durations disagree for {key}")
        counts = [int(row[k]) for k in ("first_fresh", "second_fresh")]
        if sum(counts) != fresh or any(not 0 < c <= prompt // 2 for c in counts):
            raise ValueError(f"Pass token counts disagree for {key}")
        services[key] = {
            "req_s": n / seconds,
            "with_warmup_s": seconds + warm,
            "hit_pct": 100 * (1 - fresh / prompt),
            "fresh": fresh,
            "fresh_tokens_s": fresh / seconds,
            "p95_s": p95,
        }

    if len(services) < 2 or reference not in services:
        raise ValueError("Include the reference and at least one other service")
    base = services[reference]
    for data in services.values():
        for field in ("req_s", "fresh", "fresh_tokens_s", "p95_s"):
            data[field + "_pct"] = 100 * (data[field] / base[field] - 1)
        data["warm_inclusive_rate_pct"] = 100 * (base["with_warmup_s"] / data["with_warmup_s"] - 1)
    return services


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="async")
    parser.add_argument("--limit-mib", type=int, default=54_784)
    parser.add_argument("--csv", type=Path, default=MEASUREMENTS)
    args = parser.parse_args()
    with args.csv.open(newline="") as stream:
        rows = (row for row in csv.DictReader(stream) if int(row["limit_mib"]) == args.limit_mib)
        results = compare(rows, args.reference, args.limit_mib)
    print(f"Reference {args.reference}   Sampled peak limit {args.limit_mib} MiB/GPU")
    print("Policy       Hit     Req/s    Req/s Δ   Fresh Δ   Fresh/s Δ   P95 Δ    Incl. warmup Δ")
    for name, data in results.items():
        print(
            f"{name:9} {data['hit_pct']:6.2f}%  {data['req_s']:7.3f}  "
            f"{data['req_s_pct']:+8.2f}% {data['fresh_pct']:+8.2f}% "
            f"{data['fresh_tokens_s_pct']:+9.2f}% {data['p95_s_pct']:+7.2f}% "
            f"{data['warm_inclusive_rate_pct']:+12.2f}%"
        )


if __name__ == "__main__":
    main()

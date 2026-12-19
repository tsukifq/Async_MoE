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


def compare_repeats(blocks, reference="async", limit_mib=54_784):
    """Pool matching policies over independent, complete service starts.

    Each block has its own reference. Only policies present in every
    block are paired. A pooled rate uses total requests over total time.
    """
    blocks = [list(rows) for rows in blocks]
    if len(blocks) < 2:
        raise ValueError("Supply at least two independent blocks")
    checked = [compare(rows, reference, limit_mib) for rows in blocks]
    indexed = [{row["variant"]: row for row in rows} for rows in blocks]
    shared = set.intersection(*(set(group) for group in indexed))
    if len(shared) < 2:
        raise ValueError("Need at least one shared policy alongside the reference")
    signature = ("context", "warm_requests", "requests", "prompt")
    if len({tuple(int(rows[reference][k]) for k in signature) for rows in indexed}) != 1:
        raise ValueError("Workload or context changed across starts")
    ref_s = math.fsum(float(rows[reference]["seconds"]) for rows in indexed)
    ref_total = math.fsum(data[reference]["with_warmup_s"] for data in checked)
    ref_fresh = sum(data[reference]["fresh"] for data in checked)
    results = {}
    for name in indexed[0]:
        if name not in shared:
            continue
        group = [rows[name] for rows in indexed]
        if len({int(row["kv_tokens"]) for row in group}) != 1:
            raise ValueError(f"KV capacity changed between starts of {name}")
        seconds = math.fsum(float(row["seconds"]) for row in group)
        total = math.fsum(data[name]["with_warmup_s"] for data in checked)
        fresh = sum(data[name]["fresh"] for data in checked)
        prompt = sum(int(row["prompt"]) for row in group)
        results[name] = {
            "req_s": sum(int(row["requests"]) for row in group) / seconds,
            "req_s_pct": 100 * (ref_s / seconds - 1),
            "hit_pct": 100 * (1 - fresh / prompt),
            "fresh_pct": 100 * (fresh / ref_fresh - 1),
            "fresh_tokens_s_pct": 100 * ((fresh / seconds) / (ref_fresh / ref_s) - 1),
            "warm_inclusive_rate_pct": 100 * (ref_total / total - 1),
            "per_start_pct": [data[name]["req_s_pct"] for data in checked],
        }
    return results


def _rows(path, limit):
    with path.open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if int(row["limit_mib"]) == limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="async")
    parser.add_argument("--limit-mib", type=int, default=54_784)
    parser.add_argument("--csv", type=Path, default=MEASUREMENTS)
    parser.add_argument(
        "--repeat",
        action="append",
        type=Path,
        default=[],
        help="Pool only policies shared with this additional block, repeatable",
    )
    args = parser.parse_args()
    paths = [args.csv, *args.repeat]
    if len({p.resolve() for p in paths}) != len(paths):
        parser.error("Use a separate file for each independent block")
    blocks = [_rows(p, args.limit_mib) for p in paths]
    if args.repeat:
        results = compare_repeats(blocks, args.reference, args.limit_mib)
        print(f"Reference {args.reference}   Sampled peak limit {args.limit_mib} MiB/GPU")
        print("Common policy   Req/s   Req/s Δ    Each start vs its own reference")
        for key, data in results.items():
            pairs = "  ".join(f"{delta:+.2f}%" for delta in data["per_start_pct"])
            print(f"{key:13} {data['req_s']:7.3f}  {data['req_s_pct']:+7.2f}%   {pairs}")
        print("Common policy    Hit      Fresh Δ   Fresh/s Δ   Req/s incl. warmup Δ")
        for name, data in results.items():
            print(
                f"{name:13} {data['hit_pct']:6.2f}% {data['fresh_pct']:+9.2f}% "
                f"{data['fresh_tokens_s_pct']:+9.2f}% {data['warm_inclusive_rate_pct']:+20.2f}%"
            )
        return
    results = compare(blocks[0], args.reference, args.limit_mib)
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

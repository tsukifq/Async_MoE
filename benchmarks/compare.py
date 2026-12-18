"""Compare paired runs of agent_sessions or check_tokens. All output is JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median


def read_run(path):
    header, *rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    # Ports and the presence of optional per-request details can differ.
    settings = {
        "server": {k: v for k, v in header["server"].items() if k != "ep_num_redundant_experts"},
        "workload": {
            k: v for k, v in header["workload"].items() if k not in ("port", "per_request")
        },
        "cases": header["cases"],
    }
    cases = {}
    for case in header["cases"]:
        name = case["name"]
        n = case["sessions"] * case["turns"]
        group = [r for r in rows if r["case"] == name]
        if [r["warmup"] for r in group] != [True] * settings["workload"]["warmup"] + [False]:
            raise ValueError(f"Missing or duplicate passes for {name} in {path}")
        for row in group:
            if (
                row["requests"] != n
                or row["wall_s"] <= 0
                or not row["fresh_tokens"] > 0
                or row["fresh_tokens"] != row["input_tokens"] - row["cached_tokens"]
                or not math.isclose(row["fresh_tokens"] / row["wall_s"], row["fresh_tokens_s"])
            ):
                raise ValueError(f"Bad accounting for {name} in {path}")
        cases[name] = group[-1]
    if (
        not cases
        or len(cases) != len(header["cases"])
        or len(rows) != len(cases) * (settings["workload"]["warmup"] + 1)
    ):
        raise ValueError(f"Unexpected cases in {path}")
    return settings, cases, header["server"].get("ep_num_redundant_experts")


def per_request_counts(row):
    return [[(s["tokens"], s["cached"]) for s in group] for group in row["samples"]]


def compare_runs(baseline, candidate):
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("Pair one candidate per independent baseline restart")
    paths = [p.resolve() for p in baseline + candidate]
    if len(set(paths)) != len(paths):
        raise ValueError("Each measurement must come from a separate run file")
    groups = {}
    reference = None
    replicas = None
    for left, right in zip(baseline, candidate):
        a_settings, a, left_copies = read_run(left)
        b_settings, b, right_copies = read_run(right)
        if replicas is not None and replicas != (left_copies, right_copies):
            raise ValueError("Replica count changed between restarts in an arm")
        replicas = left_copies, right_copies
        if a_settings != b_settings or (reference and reference != a_settings):
            raise ValueError("Mismatched server settings or workloads")
        reference = a_settings
        for name, base in a.items():
            other = b[name]
            if any(base[k] != other[k] for k in ("requests", "input_tokens", "cached_tokens")):
                raise ValueError(
                    f"Different measured cache counts for {name} in {left} and {right}"
                )
            if (
                "samples" in base
                and "samples" in other
                and per_request_counts(base) != per_request_counts(other)
            ):
                raise ValueError(
                    f"Different per-request cache counts for {name} in {left} and {right}"
                )
            for key in ("fresh_tokens_s", "p50_s", "p95_s"):
                group = groups.setdefault((name, key), ([], []))
                group[0].append(base[key])
                group[1].append(other[key])
    for (name, key), (a, b) in groups.items():
        pct = [100 * (y / x - 1) for x, y in zip(a, b)]
        yield {
            "case": name,
            "metric": key,
            "pairs": len(a),
            "baseline_median": median(a),
            "candidate_median": median(b),
            "paired_change_pct": pct,
            "median_change_pct": median(pct),
        }


def compare_choices(left, right):
    if not left or [(s["length"], s["rank"]) for s in left] != [
        (s["length"], s["rank"]) for s in right
    ]:
        raise ValueError("Expected the same token probes in the same DP rank order")
    differences = []
    for a, b in zip(left, right):
        if a["token"] != b["token"]:
            differences.append(
                {
                    "length": a["length"],
                    "rank": a["rank"],
                    "baseline": a["token"],
                    "candidate": b["token"],
                    "baseline_gap": a["gap"],
                    "candidate_gap": b["gap"],
                }
            )
    report = {"probes": len(left), "changed": len(differences), "differences": differences}
    if all("top" in row for row in left + right):
        report["top_records_changed"] = sum(a["top"] != b["top"] for a, b in zip(left, right))
        deltas = []
        for a, b in zip(left, right):
            previous, current = dict(a["top"]), dict(b["top"])
            deltas.extend(abs(previous[k] - current[k]) for k in previous.keys() & current.keys())
        report["shared_scores"] = len(deltas)
        report["max_abs_shared_logprob_delta"] = max(deltas, default=None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--tokens", action="store_true", help="compare one pair of check_tokens results"
    )
    args = parser.parse_args()
    try:
        if args.tokens:
            if len(args.baseline) != 1 or len(args.candidate) != 1:
                parser.error("Provide one file per side for token probes")
            result = compare_choices(
                json.loads(args.baseline[0].read_text()), json.loads(args.candidate[0].read_text())
            )
            print(json.dumps(result, allow_nan=False))
        else:
            for result in compare_runs(args.baseline, args.candidate):
                print(json.dumps(result, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError, ZeroDivisionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

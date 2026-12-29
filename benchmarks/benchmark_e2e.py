"""Compare fixed DeepEP 2.6 direct configurations on independent, alternating restarts."""

import argparse
import json
from statistics import geometric_mean, median

from .compare import per_request_counts, read_run
from .serving import Campaign, add_options, main_guard, save

METRICS = ("requests_s", "fresh_tokens_s", "wall_s", "p50_s", "p95_s", "p99_s")


def summarize(pairs, cache_matches):
    summary = {}
    for key in METRICS:
        baseline = [p["public"][key] for p in pairs]
        candidate = [p["candidate"][key] for p in pairs]
        ratios = [b / a for a, b in zip(baseline, candidate)]
        summary[key] = {
            "public_median": median(baseline),
            "candidate_median": median(candidate),
            "paired_change_pct": [100 * (v - 1) for v in ratios],
            "geometric_change_pct": 100 * (geometric_mean(ratios) - 1),
        }
    return {
        "metrics": summary,
        "matched_cache_by_pair": cache_matches,
        "fresh_work_matched": all(cache_matches),
        "pairs": pairs,
    }


def execute(args):
    if args.pairs < 1:
        raise ValueError("At least one pair is required")
    campaign = Campaign(args, ["public", args.candidate])
    plan = [campaign.modes if i % 2 == 0 else campaign.modes[::-1] for i in range(args.pairs)]
    description = {
        "profile": campaign.name,
        "candidate": args.candidate,
        "order": plan,
        "metadata": campaign.metadata,
        "client": campaign.client,
        "configs": {m: p.params for m, p in campaign.base.items()},
        "sources": {m: p.source for m, p in campaign.base.items()},
    }
    if args.dry_run:
        print(json.dumps(description, indent=2))
        return
    save(campaign.output / "plan.json", description)
    pairs, matches = [], []
    for i, modes in enumerate(plan, 1):
        results, counts = {}, []
        for mode in modes:
            label = f"pair-{i:02}-{mode}"
            key = "public" if mode == "public" else "candidate"
            results[key] = campaign.run(label, campaign.base[mode])
            _, cases, _ = read_run(campaign.output / label / "sessions.jsonl")
            counts.append(per_request_counts(cases["custom"]))
        matches.append(counts[0] == counts[1])
        pairs.append(results)
    report = description | summarize(pairs, matches)
    if not report["fresh_work_matched"]:
        report["warning"] = "Cache counts differ. Use requests/s for the fixed request workload."
    save(campaign.output / "report.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--candidate", choices=("async", "rawopt"), default="async")
    parser.add_argument("--pairs", type=int, default=3)
    main_guard(parser, execute)


if __name__ == "__main__":
    main()

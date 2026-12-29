"""Select separate public/async/rawopt profiles with fresh, closed-loop service starts."""

import argparse
import json
from statistics import geometric_mean, median

from .serving import MODES, Campaign, add_options, main_guard, save


def candidates(campaign, mode, overlap=False):
    """Initial grid. Rebase policy trials on the best resource budget during the run."""
    base = campaign.base[mode]
    changes = [{}]
    if mode == "public":
        changes += [{"comm_sms": n} for n in (0, 16, 32, 64, 96, 132) if n <= base.limit]
        changes += [
            {"prefill_expand": 1 - base.params["prefill_expand"]},
            {"pdl": 1 - base.params["pdl"]},
        ]
    else:
        changes += [{"gemm_sms": n} for n in (48, 64, 78, 96, 112, base.limit) if n <= base.limit]
        changes += [{"comm_sms": n} for n in (0, 16, 32) if n <= base.limit]
        changes += [
            {"first_wait_us": wait, "first_rows": rows}
            for wait, rows in ((0, 0), (64, 2048), (96, 3072))
        ]
        if not base.params.get("second_wait"):
            changes.append({"first_tokens": 0})
        changes += [{"return_ctas": 128}, {"reduce_blocks": base.limit}]
        if overlap:
            changes += [
                {"first_tokens": 3072, "second_wait": wait, "skip_empty": empty}
                for wait, empty in ((0, 0), (1, 0), (0, 1), (1, 1))
            ]
    seen = set()
    for change in changes:
        profile = campaign.profile(mode, **(base.params | change))
        key = tuple(sorted(profile.params.items()))
        if key not in seen:
            seen.add(key)
            yield profile


def rank(runs):
    # A fixed request set avoids rewarding extra cache misses as fresh work.
    return (
        -geometric_mean(row["requests_s"] for row in runs),
        median(row["p95_s"] for row in runs),
    )


def tune(campaign, mode, choices, finalists):
    records = []
    base = choices[0]
    budget = "comm_sms" if mode == "public" else "gemm_sms"
    best_budget = None
    for i, profile in enumerate(choices):
        if any(v != base.params[k] for k, v in profile.params.items() if k != budget):
            if best_budget is None:
                leader = min(records, key=lambda item: rank(item["runs"]))
                best_budget = leader["params"][budget]
            profile = campaign.profile(mode, **(profile.params | {budget: best_budget}))
            choices[i] = profile
        label = f"{mode}-{i:02}"
        row = campaign.run(label + "-screen", profile)
        records.append({"index": i, "params": profile.params, "runs": [row]})
    selected = sorted(records, key=lambda item: rank(item["runs"]))[:finalists]
    for record in reversed(selected):
        i = record["index"]
        row = campaign.run(f"{mode}-{i:02}-repeat", choices[i])
        record["runs"].append(row)
    best = min(selected, key=lambda item: rank(item["runs"]))
    return {"selected": best["index"], "params": best["params"], "trials": records}


def execute(args):
    campaign = Campaign(args, args.modes)
    if args.finalists < 1:
        raise ValueError("Use at least one finalist")
    if args.overlap and (campaign.base[args.modes[0]].ranks != 8 or args.modes == ["public"]):
        raise ValueError("--overlap requires an EP8 async or rawopt arm")
    plan = {m: list(candidates(campaign, m, args.overlap)) for m in args.modes}
    preview = {
        "search": "budget first, policy trials use winning budget, then reverse retest",
        "profile": campaign.name,
        "metadata": campaign.metadata,
        "client": campaign.client,
        "starts": sum(len(v) + min(args.finalists, len(v)) for v in plan.values()),
        "candidates": {m: [p.params for p in values] for m, values in plan.items()},
    }
    if args.dry_run:
        print(json.dumps(preview, indent=2))
        return
    save(campaign.output / "plan.json", preview)
    winners = {}
    for mode, choices in plan.items():
        result = tune(campaign, mode, choices, args.finalists)
        save(campaign.output / f"{mode}.json", result)
        winners[mode] = result["params"]
    config = {
        "schema": 1,
        "profile": campaign.name,
        "metadata": campaign.metadata,
        "modes": winners,
    }
    save(campaign.output / f"{campaign.name}.json", config)
    print(json.dumps(config, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["public", "async"])
    parser.add_argument(
        "--finalists", type=int, default=2, help="retest the top K in reverse order"
    )
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="EP8 only: include the experimental second wait and empty-node controls",
    )
    main_guard(parser, execute)


if __name__ == "__main__":
    main()

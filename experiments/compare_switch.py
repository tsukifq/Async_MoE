"""Compare continued placement updates against reusing the same AgentX snapshot."""

import argparse
import csv
import math
from pathlib import Path

MEASUREMENTS = Path(__file__).with_name("h20-switch.csv")
PHASES = ("before", "switch", "return")
POLICIES = ("frozen", "adaptive")


def matched_phases(rows, policies=POLICIES):
    """Check per-phase pairs before pooling any spans across service starts."""
    if len(policies) != 2 or not all(policies) or len(set(policies)) != 2:
        raise ValueError("Select a distinct reference and candidate")
    trials, capacities, sampling = {}, {}, {}
    budgets = set()
    for row in rows:
        variant = row["variant"]
        if variant not in policies:
            continue
        start, phase = row["start"], row["phase"]
        trial = trials.setdefault(start, {})
        key = variant, phase
        if not start or phase not in PHASES or key in trial:
            raise ValueError(f"Bad start or duplicate phase for {variant} {start} {phase}")
        n, prompt, fresh = (int(row[k]) for k in ("requests", "prompt", "fresh"))
        seconds = float(row["seconds"])
        if not (0 < n <= prompt and 0 < fresh <= prompt and 0 < seconds < math.inf):
            raise ValueError(f"Bad counts or time for {variant} {start} {phase}")
        if not math.isclose(fresh / seconds, float(row["fresh_tokens_s"]), abs_tol=0.001):
            raise ValueError(f"Inconsistent rate for {variant} {start} {phase}")
        if "limit_mib" in row:
            limit, context, kv = (int(row[k]) for k in ("limit_mib", "context", "kv_tokens"))
            peak = float(row["peak_service_gib"]) * 1024
            gap = float(row["gap_s"])
            if not (0 < context <= kv and 0 < peak <= limit and 0 < gap < math.inf):
                raise ValueError(f"Invalid KV capacity or memory samples for {variant} {start}")
            if capacities.setdefault(variant, kv) != kv:
                raise ValueError(f"KV capacity changed for {variant}")
            if sampling.setdefault((variant, start), (peak, gap)) != (peak, gap):
                raise ValueError(f"Inconsistent service samples for {variant} {start}")
            budgets.add((limit, context))
        else:
            budgets.add(None)
        trial[key] = (n, prompt, fresh, seconds)

    if len(budgets) > 1:
        raise ValueError("Memory budget or context changed between phases or starts")
    signatures = set()
    for start, trial in trials.items():
        if len(trial) != len(PHASES) * len(policies):
            raise ValueError(f"Incomplete switch pair {start}")
        for variant in policies:
            signatures.add(tuple(trial[variant, p][:2] for p in PHASES))
    if len(signatures) != 1:
        raise ValueError("Expected matching switch workloads")
    return trials


def compare(trials, starts, phases, policies=POLICIES, *, requests=False):
    """Return the pooled throughput change, paired changes and mean time saved."""
    if not starts or len(set(starts)) != len(starts) or not set(starts) <= trials.keys():
        raise ValueError("Select unique, paired starts")
    if not phases or len(set(phases)) != len(phases) or not set(phases) <= set(PHASES):
        raise ValueError("Select unique phases")

    if (
        len(policies) != 2
        or len(set(policies)) != 2
        or any(
            (policy, phase) not in trials[key]
            for key in starts
            for policy in policies
            for phase in phases
        )
    ):
        raise ValueError("Select two policies from the matched trials")

    def totals(variant, keys):
        rows = [trials[k][variant, phase] for k in keys for phase in phases]
        seconds = math.fsum(row[3] for row in rows)
        work = sum(row[0 if requests else 2] for row in rows)
        return work / seconds, seconds

    def change(keys):
        (base, old), (current, new) = (totals(v, keys) for v in policies)
        return 100 * (current / base - 1), (old - new) / len(keys)

    pooled, saved = change(starts)
    return pooled, [change([key])[0] for key in starts], saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=MEASUREMENTS)
    parser.add_argument("--reference", default=POLICIES[0])
    parser.add_argument("--candidate", default=POLICIES[1])
    parser.add_argument(
        "--requests",
        action="store_true",
        help="Compare requests per second when cache hits change fresh work",
    )
    args = parser.parse_args()
    policies = (args.reference, args.candidate)
    with args.csv.open(newline="") as stream:
        trials = matched_phases(csv.DictReader(stream), policies)
    unit = "requests/s" if args.requests else "fresh tokens/s"
    print(f"{args.candidate} compared with {args.reference} in {unit}")
    selections = {"full": PHASES, **{p: (p,) for p in PHASES}, "switch+return": PHASES[1:]}
    print("Starts   Phase             Rate   Seconds saved/start   Paired rate changes")
    starts = sorted(trials)
    for label, phases in selections.items():
        pooled, pairs, saved = compare(trials, starts, phases, policies, requests=args.requests)
        changes = " ".join(f"{x:+.2f}%" for x in pairs)
        print(f"{','.join(starts):8} {label:14} {pooled:+7.2f}% {saved:18.3f}    {changes}")


if __name__ == "__main__":
    main()

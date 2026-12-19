"""Compare continued placement updates against reusing the same AgentX snapshot."""

import csv
import math
from pathlib import Path

MEASUREMENTS = Path(__file__).with_name("h20-switch.csv")
PHASES = ("before", "switch", "return")
POLICIES = ("frozen", "adaptive")


def matched_phases(rows):
    """Check per-phase pairs before pooling any spans across service starts."""
    trials = {}
    for row in rows:
        variant = row["variant"]
        if variant not in POLICIES:
            continue
        start, phase = row["start"], row["phase"]
        trial = trials.setdefault(start, {})
        key = variant, phase
        if not start or phase not in PHASES or key in trial:
            raise ValueError(f"Bad start or duplicate phase for {variant} {start} {phase}")
        n, prompt, fresh = (int(row[k]) for k in ("requests", "prompt", "fresh"))
        seconds = float(row["seconds"])
        if not (n > 0 and 0 < fresh <= prompt and 0 < seconds < math.inf):
            raise ValueError(f"Bad counts or time for {variant} {start} {phase}")
        if not math.isclose(fresh / seconds, float(row["fresh_tokens_s"]), abs_tol=0.001):
            raise ValueError(f"Inconsistent rate for {variant} {start} {phase}")
        trial[key] = (n, prompt, fresh, seconds)

    signatures = set()
    for start, trial in trials.items():
        if len(trial) != len(PHASES) * len(POLICIES):
            raise ValueError(f"Incomplete switch pair {start}")
        for variant in POLICIES:
            signatures.add(tuple(trial[variant, p][:2] for p in PHASES))
    if len(signatures) != 1:
        raise ValueError("Expected matching switch workloads")
    return trials


def compare(trials, starts, phases):
    """Return the pooled throughput change, paired changes and mean time saved."""
    if not starts or len(set(starts)) != len(starts) or not set(starts) <= trials.keys():
        raise ValueError("Select unique, paired starts")
    if not phases or len(set(phases)) != len(phases) or not set(phases) <= set(PHASES):
        raise ValueError("Select unique phases")

    def totals(variant, keys):
        rows = [trials[k][variant, phase] for k in keys for phase in phases]
        seconds = math.fsum(row[3] for row in rows)
        return sum(row[2] for row in rows) / seconds, seconds

    def change(keys):
        (base, old), (current, new) = (totals(v, keys) for v in POLICIES)
        return 100 * (current / base - 1), (old - new) / len(keys)

    pooled, saved = change(starts)
    return pooled, [change([key])[0] for key in starts], saved


def main():
    with MEASUREMENTS.open(newline="") as stream:
        trials = matched_phases(csv.DictReader(stream))
    selections = {"full": PHASES, **{p: (p,) for p in PHASES}, "switch+return": PHASES[1:]}
    print("Starts   Phase             Rate   Seconds saved/start   Paired rate changes")
    starts = sorted(trials)
    for label, phases in selections.items():
        pooled, pairs, saved = compare(trials, starts, phases)
        changes = " ".join(f"{x:+.2f}%" for x in pairs)
        print(f"{','.join(starts):8} {label:14} {pooled:+7.2f}% {saved:18.3f}    {changes}")


if __name__ == "__main__":
    main()

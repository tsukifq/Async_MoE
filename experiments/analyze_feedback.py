"""Measure how often EP8 dispatch could use an FFN sample in one service log."""

import argparse
import json
import re
from itertools import pairwise
from pathlib import Path

LINE = re.compile(
    r"\bDP(\d+)\b.*?EP8 feedback gain=(\d+) lag=(\d+) queries=(\d+) "
    r"latest_ready=(\d+) accepted=(\d+) multi=(\d+) matched_multi=(\d+)"
)
FIELDS = ("queries", "latest_ready", "accepted", "multi", "matched_multi")


def _validate(counters):
    queries, ready, accepted, multi, matched = counters
    if not (
        queries > 0
        and 0 <= ready <= queries
        and 0 <= matched <= min(accepted, multi)
        and max(accepted, multi) <= queries
        and accepted - matched <= queries - multi
    ):
        raise ValueError("Inconsistent or decreasing EP8 feedback counters")


def summarize(lines, *, after=None):
    """Use the difference of two complete, all-rank cumulative snapshots.

    A line for one rank may be missing at either boundary. Never use a
    partially reported generation as a baseline or an endpoint.
    """
    points = {}
    config = None
    enabled = after is None
    for line in lines:
        if after and after in line:
            points.clear()
            config = None
            enabled = True
            continue
        if not enabled or "EP8 feedback gain=" not in line:
            continue
        match = LINE.search(line)
        if match is None:
            raise ValueError("Expected a DP rank and all five EP8 feedback counters")
        rank, gain, lag, *counters = map(int, match.groups())
        if rank >= 8 or (config is not None and config != (gain, lag)):
            raise ValueError("Expected DP8 and one feedback configuration per log")
        config = gain, lag
        _validate(counters)
        ranks = points.setdefault(counters[0], {})
        if rank in ranks:
            raise ValueError("Duplicate DP rank at a milestone. Split logs by service start")
        if ranks and next(iter(ranks.values())) != counters:
            raise ValueError("DP ranks disagree on feedback counters")
        ranks[rank] = counters
    if not enabled:
        raise ValueError("Requested start marker missing from the log")
    complete = [ranks[0] for _, ranks in sorted(points.items()) if len(ranks) == 8]
    if len(complete) < 2:
        raise ValueError("Need at least two complete DP8 milestones")
    for left, right in pairwise(complete):
        _validate([b - a for a, b in zip(left, right)])
    first, last = complete[0], complete[-1]
    change = {k: b - a for k, a, b in zip(FIELDS, first, last)}
    multi = change["multi"]
    return {
        "gain": config[0],
        "lag": config[1],
        "start_queries": first[0],
        "end_queries": last[0],
        "complete_milestones": len(complete),
        "partial_milestones": len(points) - len(complete),
        **change,
        "latest_ready_pct": 100 * change["latest_ready"] / change["queries"],
        "matched_multi_pct": 100 * change["matched_multi"] / multi if multi else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--after", help="Only inspect logs after the final occurrence of this text")
    args = parser.parse_args()
    with args.log.open(errors="replace") as lines:
        print(json.dumps(summarize(lines, after=args.after), indent=2))


if __name__ == "__main__":
    main()

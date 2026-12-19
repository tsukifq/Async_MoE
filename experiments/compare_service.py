"""Pair prefill service starts with the same requests, including cache and token drift."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Run:
    protocol: str
    variant: str
    name: str
    # The pair (pass, request ID) is unique within a service start.
    requests: dict[tuple[str, str], tuple[int, int]]
    cache: dict[tuple[str, str], int]
    outputs: dict[tuple[str, str], int]
    latency: list[float]
    seconds: float
    pass_seconds: dict[str, float] = field(default_factory=dict)
    memory: dict | None = None
    activity: dict[str, dict] = field(default_factory=dict)

    def split(self):
        """Keep each pass's client interval and the original request pairing."""
        grouped = defaultdict(list)
        for key, dt in zip(self.requests, self.latency, strict=True):
            grouped[key[0]].append((key, dt))
        if grouped.keys() != self.pass_seconds.keys():
            raise ValueError("Missing pass intervals")
        parts = {}
        for part, rows in grouped.items():
            requests = {k: self.requests[k] for k, _ in rows}
            cache = {k: self.cache[k] for k in requests}
            if all(n == cache[k] for k, (n, _) in requests.items()):
                raise ValueError("Each reported pass must process some fresh tokens")
            parts[part] = Run(
                self.protocol,
                self.variant,
                self.name,
                requests,
                cache,
                {k: self.outputs[k] for k in requests},
                [dt for _, dt in rows],
                self.pass_seconds[part],
                {part: self.pass_seconds[part]},
                activity={part: self.activity[part]} if self.activity else {},
            )
        return parts


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _memory(header):
    settings = header.get("settings")
    if not isinstance(settings, dict) or "memory_budget" not in settings:
        return None
    budget, observed = settings["memory_budget"], header.get("memory")
    if not isinstance(budget, dict) or not isinstance(observed, dict):
        raise TypeError("Missing device budget or samples")
    if header["protocol"] != digest(settings):
        raise ValueError("Memory budget differs from the recorded protocol")
    limit, gap = budget.get("limit_mib"), observed.get("gap_s")
    keys = ("kv_tokens", "peak_mib", "samples")
    if (
        type(limit) is not int
        or not all(type(observed.get(k)) is int and observed[k] > 0 for k in keys)
        or observed["peak_mib"] > limit
        or observed["samples"] < 2
        or type(gap) not in (float, int)
        or not 0 <= gap < math.inf
    ):
        raise ValueError("Incomplete memory samples or exceeded budget")
    return {"limit_mib": limit, **{k: observed[k] for k in keys}, "gap_s": gap}


def _pass_activity(intervals):
    """Count outstanding DP ranks on half-open client intervals in one pass."""
    events = [(a, r, 1) for a, _, r in intervals]
    events.extend((b, r, -1) for _, b, r in intervals)
    events.sort()
    live, seconds, solo, longest = Counter(), Counter(), Counter(), Counter()
    previous = events[0][0]
    last = None
    streak = 0.0
    for now, rank, delta in events:
        if now > previous:
            duration = now - previous
            seconds[len(live)] += duration
            current = next(iter(live)) if len(live) == 1 else None
            if current is None or current != last:
                streak = 0.0
            if current is not None:
                solo[current] += duration
                streak += duration
                longest[current] = max(longest[current], streak)
            last = current
        live[rank] += delta
        if not live[rank]:
            del live[rank]
        previous = now
    return {
        "ranks_s": dict(sorted(seconds.items())),
        "solo_s": dict(sorted(solo.items())),
        "longest_s": dict(sorted(longest.items())),
        "final_s": streak,
    }


def _pooled_activity(runs):
    """Sum durations, keeping the longest unbroken interval inside a single pass."""
    counts, solo, longest = Counter(), Counter(), Counter()
    final = 0.0
    for run in runs:
        for part in run.activity.values():
            counts.update(part["ranks_s"])
            solo.update(part["solo_s"])
            for rank, duration in part["longest_s"].items():
                longest[rank] = max(longest[rank], duration)
            final += part["final_s"]
    return {
        "ranks_s": dict(sorted(counts.items())),
        "solo_s": dict(sorted(solo.items())),
        "longest_s": dict(sorted(longest.items())),
        "final_s": final,
    }


def read_run(path: Path) -> Run:
    """Read a header followed by scored requests. Each pass uses its own clock."""
    requests, cache, outputs, latency = {}, {}, {}, []
    spans = defaultdict(list)
    with path.open() as stream:
        header = json.loads(next(stream, "{}"))
        if not isinstance(header, dict) or not all(
            type(header.get(k)) is str and header[k].strip() for k in ("protocol", "variant", "run")
        ):
            raise ValueError("Expected protocol, variant and run in the header")
        for number, line in enumerate(stream, 2):
            row = json.loads(line)
            if not isinstance(row, dict) or not all(
                type(row.get(k)) is str and row[k].strip() for k in ("pass", "id")
            ):
                raise ValueError(f"Missing pass or request ID on line {number}")
            key = row["pass"], row["id"]
            if key in requests:
                raise ValueError(f"Repeated request on line {number}")
            if (
                not all(
                    type(row.get(k)) is int and row[k] >= 0
                    for k in ("prompt", "rank", "cached", "output")
                )
                or row["prompt"] == 0
                or row["cached"] > row["prompt"]
            ):
                raise ValueError(f"Invalid token counts, rank or output on line {number}")
            if not all(
                type(row.get(k)) in (float, int) and math.isfinite(row[k])
                for k in ("sent_s", "finished_s")
            ):
                raise ValueError(f"Invalid timestamps on line {number}")
            a, b = row["sent_s"], row["finished_s"]
            if not (a < b and math.isfinite(b - a)):
                raise ValueError(f"Invalid request interval on line {number}")
            requests[key] = row["prompt"], row["rank"]
            cache[key], outputs[key] = row["cached"], row["output"]
            latency.append(b - a)
            spans[key[0]].append((a, b, row["rank"]))
    intervals = {
        key: max(b for _, b, _ in times) - min(a for a, _, _ in times)
        for key, times in spans.items()
    }
    seconds = sum(intervals.values())
    if not requests or not math.isfinite(seconds):
        raise ValueError("Missing scored requests or invalid pass spans")
    if sum(n for n, _ in requests.values()) == sum(cache.values()):
        raise ValueError("A service start must process some fresh tokens")
    return Run(
        header["protocol"],
        header["variant"],
        header["run"],
        requests,
        cache,
        outputs,
        latency,
        seconds,
        intervals,
        _memory(header),
        {label: _pass_activity(times) for label, times in spans.items()},
    )


def pool(runs):
    """Sum scored intervals and pool request latencies, weighting each request equally."""
    prompt = sum(n for run in runs for n, _ in run.requests.values())
    fresh = prompt - sum(sum(run.cache.values()) for run in runs)
    seconds = sum(run.seconds for run in runs)
    durations = [dt for run in runs for dt in run.latency]
    p50, p95 = np.quantile(durations, [0.5, 0.95])
    return {
        "starts": len(runs),
        "requests": len(durations),
        "prompt": prompt,
        "fresh": fresh,
        "seconds": seconds,
        "fresh_tokens_s": fresh / seconds,
        "requests_s": len(durations) / seconds,
        "hit_pct": 100 * (1 - fresh / prompt),
        "p50_s": float(p50),
        "p95_s": float(p95),
    }


def differences(left, right):
    """Compare observed greedy tokens, also on the subset with equal cache lengths."""
    same = changed = both = total = 0
    for a, b in zip(left, right, strict=True):
        if a.protocol != b.protocol or a.requests != b.requests:
            raise ValueError("Different protocol, request IDs, prompt lengths or DP ranks")
        for k in a.requests:
            match = a.cache[k] == b.cache[k]
            diff = a.outputs[k] != b.outputs[k]
            same += match
            changed += diff
            both += match and diff
            total += 1
    return {"requests": total, "changed": changed, "same_cache": same, "same_cache_changed": both}


def _rank_work(left, right):
    """Account for shorter and longer cached prefixes on already paired requests."""
    ranks = {}
    for a, b in zip(left, right, strict=True):
        for key, (prompt, rank) in a.requests.items():
            if rank not in ranks:
                ranks[rank] = {
                    "rank": rank,
                    "requests": 0,
                    "left_fresh": 0,
                    "right_fresh": 0,
                    "lost_cached": 0,
                    "gained_cached": 0,
                    "shorter": 0,
                    "longer": 0,
                }
            row = ranks[rank]
            delta = a.cache[key] - b.cache[key]
            row["requests"] += 1
            row["left_fresh"] += prompt - a.cache[key]
            row["right_fresh"] += prompt - b.cache[key]
            row["lost_cached"] += max(delta, 0)
            row["gained_cached"] += max(-delta, 0)
            row["shorter"] += delta > 0
            row["longer"] += delta < 0
    return [ranks[r] for r in sorted(ranks)]


def _latency_tail(left, right, threshold):
    """Compare both arms at one client latency threshold on matched requests."""
    ranks = {}
    equal_cache = []
    for a, b in zip(left, right, strict=True):
        # Completions can be recorded in a different order on each service.
        right_times = dict(zip(b.requests, b.latency, strict=True))
        for key, seconds in zip(a.requests, a.latency, strict=True):
            rank = a.requests[key][1]
            if rank not in ranks:
                ranks[rank] = {"rank": rank, "left": 0, "right": 0, "both": 0}
            counts = ranks[rank]
            old = seconds >= threshold
            new = right_times[key] >= threshold
            counts["left"] += old
            counts["right"] += new
            counts["both"] += old and new
            if a.cache[key] == b.cache[key]:
                equal_cache.append((seconds, right_times[key]))
    matched_p95 = None
    if equal_cache:
        before, after = np.quantile(equal_cache, 0.95, axis=0)
        matched_p95 = {
            "left_s": float(before),
            "right_s": float(after),
            "change_pct": float(100 * (after / before - 1)),
        }
    return {
        "left_p95_s": threshold,
        "at_or_above_by_rank": [ranks[k] for k in sorted(ranks)],
        "same_cache_p95": matched_p95,
    }


def paired(left, right):
    diff = differences(left, right)
    a, b = pool(left), pool(right)
    changes = {
        k + "_pct": 100 * (b[k] / a[k] - 1)
        for k in ("fresh_tokens_s", "requests_s", "fresh", "seconds", "p95_s")
    }
    return {
        **changes,
        "hit_change_pp": b["hit_pct"] - a["hit_pct"],
        "by_rank": _rank_work(left, right),
        "latency_tail": _latency_tail(left, right, a["p95_s"]),
        **diff,
    }


def _repeated_choices(baseline, eplb, candidate):
    """Count each (pass, request) once, keeping a common prefix across all starts."""
    runs = [*baseline, *eplb, *candidate]
    columns = ("unchanged", "sometimes_changed", "same_alternative", "different_alternatives")
    policies = {"eplb": eplb, "candidate": candidate}
    choices = {name: dict.fromkeys(columns, 0) for name in policies}
    same_cache = stable = 0
    for key, token in baseline[0].outputs.items():
        if len({r.cache[key] for r in runs}) != 1:
            continue
        same_cache += 1
        if any(r.outputs[key] != token for r in baseline[1:]):
            continue
        stable += 1
        for name, group in policies.items():
            observed = {r.outputs[key] for r in group}
            if token in observed:
                column = "unchanged" if len(observed) == 1 else "sometimes_changed"
            else:
                column = "same_alternative" if len(observed) == 1 else "different_alternatives"
            choices[name][column] += 1

    return {
        "starts_per_policy": len(baseline),
        "positions": len(baseline[0].outputs),
        "same_cache": same_cache,
        "stable_baseline": stable,
        **choices,
    }


def shared_reference(baseline, eplb, candidate):
    """Compare all three tokens on identical requests and on one common cache subset."""
    counts = dict.fromkeys(
        ("all_equal", "eplb_only", "candidate_only", "same_change", "all_different"), 0
    )
    same_cache = counts.copy()
    for ref, ep, alt in zip(baseline, eplb, candidate, strict=True):
        for k, token in ref.outputs.items():
            e, c = ep.outputs[k], alt.outputs[k]
            if e == c:
                key = "all_equal" if e == token else "same_change"
            elif token == c:
                key = "eplb_only"
            elif token == e:
                key = "candidate_only"
            else:
                key = "all_different"
            counts[key] += 1
            if ref.cache[k] == ep.cache[k] == alt.cache[k]:
                same_cache[key] += 1
    result = {"all": counts, "same_cache": same_cache}
    if len(baseline) > 1:
        result["across_starts"] = _repeated_choices(baseline, eplb, candidate)
    return result


def summarize(arms, *, by_pass=False):
    """Pair starts by position. Report both restarts and pooled effects."""
    if len(arms) < 2 or len({len(v) for v in arms.values()}) != 1 or not all(arms.values()):
        raise ValueError("Pair at least two arms with equal nonzero start counts")
    starts = [run for arm in arms.values() for run in arm]
    if len({run.name for run in starts}) != len(starts):
        raise ValueError("Every independent start must have a unique run ID")
    if any(len({run.variant for run in group}) != 1 for group in arms.values()):
        raise ValueError("A variant changed across restarts")
    result = {}
    for name, group in arms.items():
        result[name] = {
            "pooled": pool(group),
            "runs": [pool([r]) for r in group],
            "vs_first_start": [differences(group[:1], [r]) for r in group[1:]],
        }
        if all(r.activity for r in group):
            result[name]["client_activity"] = {
                "pooled": _pooled_activity(group),
                "runs": [_pooled_activity([r]) for r in group],
            }
        if any(r.memory is not None for r in group):
            result[name]["memory"] = {r.name: r.memory for r in group}
    pairs = {}
    for (a, left), (b, right) in combinations(arms.items(), 2):
        pairs[f"{a}_to_{b}"] = {
            "pooled": paired(left, right),
            "runs": [paired([x], [y]) for x, y in zip(left, right, strict=True)],
        }
    report = {"arms": result, "pairs": pairs}
    if {"baseline", "eplb", "candidate"} <= arms.keys():
        report["tokens"] = shared_reference(arms["baseline"], arms["eplb"], arms["candidate"])
    if by_pass:
        # Check the full set of requests above before slicing on pass labels.
        parts = {name: [r.split() for r in group] for name, group in arms.items()}
        report["passes"] = {
            label: summarize({name: [r[label] for r in group] for name, group in parts.items()})
            for label in starts[0].pass_seconds
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    labels = ("baseline", "eplb", "candidate")
    for key in labels:
        parser.add_argument("--" + key, nargs="+", type=Path, required=key != "eplb")
    parser.add_argument(
        "--by-pass", action="store_true", help="Also report aggregate results for each pass label"
    )
    args = parser.parse_args()
    arms = {
        label: [read_run(path) for path in getattr(args, label)]
        for label in labels
        if getattr(args, label)
    }
    print(json.dumps(summarize(arms, by_pass=args.by_pass), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

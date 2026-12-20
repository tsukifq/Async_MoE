"""Attribute published EP8 replica changes to client phases on one host."""

import json
import math
from bisect import bisect_right
from pathlib import Path

from async_moe.ep8 import replica_width
from async_moe.snapshot import iter_snapshots, read_events, replica_overlap


def _number(value):
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError("Expected a finite nonnegative time")
    return value


def _intervals(phases):
    if not phases:
        raise ValueError("Include the warmup and all scored phases")
    starts, ends = [], []
    for label, (start, end) in phases.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Expected a nonempty phase label")
        if _number(start) >= _number(end) or (ends and start < ends[-1]):
            raise ValueError("Expected ordered, nonoverlapping phases")
        starts.append(start)
        ends.append(end)
    return starts, ends


def _phase(initial, before, after, start, decisions, publications, timings):
    overlap = replica_overlap(after.layout, initial)
    times = [pub["clock"] - start for pub, _ in publications]
    measurements = [timings[p["generation"]] for p, _ in publications if p["generation"] in timings]
    width = replica_width(initial)
    restored = displaced = 0
    first_restore = None
    for pub, decision in publications:
        for layer, rank, slot, old, new in decision["changes"]:
            original = initial[layer][rank * width + slot]
            if new == original:
                restored += 1
                if first_restore is None:
                    first_restore = pub["clock"] - start
            elif old == original:
                displaced += 1
    return {
        "decisions": len(decisions),
        "waiting": sum(bool(x.get("waiting")) for x in decisions),
        "control_ms": sum(_number(x["control_ms"]) for x in decisions),
        "waves": len(publications),
        "recovery_followups": sum(d["recovery_followup"] for _, d in publications),
        "copies": after.copies - before.copies,
        "restored": restored,
        "displaced": displaced,
        "first_restoration_s": first_restore,
        "changed_from_loaded": overlap["replicas"] - overlap["same_slot"],
        "pending_before": before.pending,
        "pending_after": after.pending,
        "first_publication_s": times[0] if times else None,
        "last_publication_s": times[-1] if times else None,
        "timed_waves": len(measurements),
        "transfer_ms": sum(_number(x["transfer_ms"]) for x in measurements),
        "commit_ms": sum(_number(x["commit_ms"]) for x in measurements),
    }


def summarize(initial, events, phases):
    """Use Unix seconds and half-open intervals. Include every decision and publication.

    A decision belongs to its submission phase. Count copies when published.
    Attribute a delayed CUDA timing record to its original publication.
    """
    starts, ends = _intervals(phases)
    decisions = [[] for _ in phases]
    publications = [[] for _ in phases]
    final = [None] * len(phases)
    timings = {}
    last = 0
    loaded = staged = previous = None
    for row, state in iter_snapshots(initial, events):
        now = _number(row["clock"])
        if now < last:
            raise ValueError("Controller clock moved backwards")
        last = now
        if row["kind"] == "loaded":
            if now > starts[0]:
                raise ValueError("Placement loaded after client start")
            loaded = state
        elif row["kind"] == "durations":
            gen = row["measured_generation"]
            if type(gen) is not int or not 1 <= gen <= state.generation or gen in timings:
                raise ValueError("Invalid or repeated timing generation")
            timings[gen] = row
        else:
            index = bisect_right(starts, now) - 1
            if index < 0 or now >= ends[index]:
                raise ValueError("Decision or publication outside recorded phases")
            final[index] = state
            if row["kind"] == "decision":
                follow = row.get("follow", False)
                if type(follow) is not bool or type(row.get("restoring", False)) is not bool:
                    raise ValueError("Invalid placement flags")
                if follow and (
                    previous is None
                    or previous.get("follow")
                    or not previous["changes"]
                    or not row["changes"]
                    or row["step"] != previous["step"] + 2
                    or row["generation"] != previous["generation"] + 1
                ):
                    raise ValueError("No matching first wave for follow-up")
                decisions[index].append(row)
                staged = {**row, "recovery_followup": follow and previous.get("restoring", False)}
                previous = row
            else:
                publications[index].append((row, staged))
                staged = None

    if loaded is None:
        raise ValueError("Empty placement log")
    results = {}
    before = loaded
    # Pending decisions can cross a phase boundary without changing the map.
    for i, label in enumerate(phases):
        after = final[i] or before
        results[label] = _phase(
            initial, before, after, starts[i], decisions[i], publications[i], timings
        )
        before = after
    return results


def analyze(directory, phases, *, replicas_per_layer=None):
    """Read the launcher's placement log after a successful, drained run."""
    root = Path(directory)
    initial = json.loads((root / "initial.json").read_text())["physical_to_logical_map"]
    if replicas_per_layer is not None and 8 * (replica_width(initial) - 32) != replicas_per_layer:
        raise ValueError("Placement width differs from server configuration")
    with (root / "plan.jsonl").open() as stream:
        return summarize(initial, read_events(stream), phases)

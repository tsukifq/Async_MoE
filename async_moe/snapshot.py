"""Recover a validated EP8 layout from a placement log, without loading weights."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .ep8 import replica_width, validate_layout


@dataclass(frozen=True)
class Snapshot:
    layout: list[list[int]]
    generation: int
    copies: int
    pending: int


def replica_overlap(layout, reference):
    """Count shared (layer, logical expert) replicas, destinations and local slots.

    The primary map is fixed. A move between two slots on the same GPU
    preserves the destination, but changes the physical weight location.
    """
    left = validate_layout(layout, 8)
    right = validate_layout(reference, 8)
    width, other = replica_width(layout), replica_width(reference)
    shared = same_rank = same_slot = 0
    for a, b in zip(left, right, strict=True):
        # Each inverse map uses a one-based physical ID, or zero for no replica.
        for i, j in zip(a, b, strict=True):
            if not i or not j:
                continue
            shared += 1
            rank, slot = divmod(i - 1, width)
            ref_rank, ref_slot = divmod(j - 1, other)
            if rank == ref_rank:
                same_rank += 1
                same_slot += slot == ref_slot
    return {
        "replicas": len(left) * 8 * (width - 32),
        "reference_replicas": len(right) * 8 * (other - 32),
        "same_expert": shared,
        "same_rank": same_rank,
        "same_slot": same_slot,
    }


def _move(layout, changes, both):
    """Validate the entire candidate before accepting a publication."""
    width = replica_width(layout)
    candidate = [row.copy() for row in layout]
    seen = set()
    for row in changes:
        if not isinstance(row, list) or len(row) != 5 or any(type(x) is not int for x in row):
            raise ValueError("Invalid replacement record")
        layer, rank, slot, old, new = row
        if not (0 <= layer < 43 and 0 <= rank < 8 and 32 <= slot < width):
            raise ValueError("Replacement outside replica slots")
        if not both and slot != width - 1:
            raise ValueError("Pinned slot changed")
        index = rank * width + slot
        if (layer, index) in seen or layout[layer][index] != old or new == old:
            raise ValueError("Repeated or stale replacement")
        seen.add((layer, index))
        candidate[layer][index] = new
    validate_layout(candidate, 8)
    return candidate


def iter_snapshots(initial, events: Iterable[dict]) -> Iterator[tuple[dict, Snapshot]]:
    """Yield each validated event and the published state immediately after it.

    Treat layouts as read-only. Events between publications share the same table.
    """
    validate_layout(initial, 8)
    layout = [list(row) for row in initial]
    gen = copies = pending = 0
    last = -1
    for event in events:
        if not isinstance(event, dict):
            raise TypeError("Expected a placement event")
        kind, step, version = (event.get(k) for k in ("kind", "step", "generation"))
        if type(step) is not int or step < last or type(version) is not int:
            raise ValueError("Invalid step or generation")
        if version != gen + int(kind == "published"):
            raise ValueError("Unexpected placement generation")
        if last == -1:
            policy = event.get("policy")
            if kind != "loaded" or step != 0 or not isinstance(policy, dict):
                raise ValueError("Missing initial placement record")
            both = policy.get("both")
            if type(both) is not bool:
                raise ValueError("Unknown movable slots")
        elif kind == "decision":
            changes = event.get("changes")
            if pending or not isinstance(changes, list):
                raise ValueError("Invalid decision sequence")
            if changes:
                candidate = _move(layout, changes, both)
                pending, staged = len(changes), step
        elif kind == "published":
            count = event.get("n")
            if not pending or type(count) is not int or count != pending or step != staged + 1:
                raise ValueError("No matching staged transfer")
            layout = candidate
            gen += 1
            copies += pending
            pending = 0
        elif kind != "durations":
            raise ValueError("Unexpected placement event")
        last = step
        yield event, Snapshot(layout, gen, copies, pending)


def recover(initial, events: Iterable[dict], *, through_generation: int | None = None) -> Snapshot:
    """Return the last published layout, or the layout at a requested generation.

    An uncommitted trailing decision is reported and excluded. A requested
    generation must exist. Events after that generation are not consumed.
    """
    if through_generation is not None and (
        type(through_generation) is not int or through_generation < 0
    ):
        raise ValueError("Generation must be a nonnegative integer")
    result = None
    for _, result in iter_snapshots(initial, events):
        if result.generation == through_generation:
            break
    if result is None or (
        through_generation is not None and through_generation != result.generation
    ):
        raise ValueError("Requested placement unavailable")
    return result


def read_events(stream):
    """Read complete JSON Lines from the controller's placement journal."""
    for line in stream:
        if not line.endswith("\n"):
            raise ValueError("Incomplete log line. Retry when logging is idle")
        yield json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="placement log directory from the launcher")
    parser.add_argument("output", type=Path, help="new layout file for --layout")
    parser.add_argument("--through-generation", type=int, help="stop at this publication number")
    parser.add_argument(
        "--compare-layout", type=Path, help="compare the export with another EP8 map"
    )
    args = parser.parse_args(argv)
    try:
        initial = json.loads((args.directory / "initial.json").read_text())
        with (args.directory / "plan.jsonl").open() as stream:
            result = recover(
                initial["physical_to_logical_map"],
                read_events(stream),
                through_generation=args.through_generation,
            )
        overlap = None
        if args.compare_layout:
            reference = json.loads(args.compare_layout.read_text())["physical_to_logical_map"]
            overlap = replica_overlap(result.layout, reference)
        with args.output.open("x") as f:
            json.dump({"physical_to_logical_map": result.layout}, f)
            f.write("\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved generation {result.generation}, {result.copies} published copies")
    if overlap is not None:
        print(json.dumps(overlap))
    if result.pending:
        print(f"Skipped {result.pending} copies awaiting publication")


if __name__ == "__main__":
    main()

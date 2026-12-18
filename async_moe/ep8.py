"""Pure host decisions shared by the H20 EP8 adapter and CPU tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def slot_budget(
    counts,
    *,
    rank,
    local_tokens,
    capacity,
    topk,
    batch_capacity,
    eager,
    tail_limit=7,
    num_experts=32,
):
    """Return (graphs, early graphs), or None to keep the full eight graphs."""
    if (
        not isinstance(counts, (tuple, list))
        or len(counts) != 8
        or rank not in range(8)
        or any(type(n) is not int or n < 0 or n > capacity for n in counts)
        or counts[rank] != local_tokens
        or topk != 6
        or batch_capacity % 64
        or batch_capacity < 64
        or not 0 <= eager < 8
        or not 1 <= tail_limit <= 8
    ):
        return None
    total = sum(counts)
    if total == 0:
        return None
    # Even if all six routes land on this GPU, at most 63 extra rows are
    # required per expert. After all sources have arrived, every overflowing
    # waterfill takes exactly batch_capacity / 64 tiles. Preceding early
    # slots can only reduce total demand, so reserving the full bound is safe.
    if num_experts not in (32, 34) or batch_capacity < capacity * topk + num_experts * 63:
        raise ValueError("Unsafe EP8 slot geometry")
    upper = total * topk + num_experts * 63
    tail = (upper + batch_capacity - 1) // batch_capacity
    if tail > tail_limit or tail + eager >= 8:
        return None
    return tail + eager, eager


def first_live_gate(counts, target):
    """Choose how many arrivals to wait for before the first early slot."""
    if (
        not isinstance(counts, (list, tuple))
        or len(counts) != 8
        or any(type(n) is not int or n < 0 for n in counts)
        or type(target) is not int
        or target < 1
    ):
        raise ValueError("Expected eight nonnegative token counts and a positive target")
    if not any(counts):
        return 8
    # A notice from an idle rank can satisfy the transport wait without
    # making any expert rows available. The (idle + 1)-th notice cannot.
    if target == 1:
        return counts.count(0) + 1
    # A count-only bound: even the k shortest inputs must meet the target.
    # Reserve one late source, including when the full batch is small.
    total = 0
    for k, size in enumerate(sorted(counts), 1):
        total += size
        if total >= target or k == 7:
            return k
    raise AssertionError("Expected eight DP input counts")


def validate_layout(layout, world):
    if world != 8 or not isinstance(layout, (tuple, list)) or len(layout) != 43:
        raise ValueError("The EP8 R2 layout requires eight ranks and 43 layers")
    maps = []
    for row in layout:
        if (
            not isinstance(row, (tuple, list))
            or len(row) != 272
            or any(type(e) is not int for e in row)
        ):
            raise ValueError("Expected 272 integral physical expert slots")
        mapping = [0] * 256
        for rank in range(world):
            start = rank * 34
            if row[start : start + 32] != list(range(rank * 32, rank * 32 + 32)):
                raise ValueError("Primary partition differs from the EP8 router")
            for slot in (32, 33):
                expert = row[start + slot]
                if not 0 <= expert < 256 or expert // 32 == rank or mapping[expert]:
                    raise ValueError("Expected a unique foreign expert in each replica slot")
                mapping[expert] = start + slot + 1
        maps.append(mapping)
    return maps


def replica_layout(counts=None):
    """Make 32+2 per rank with two different foreign owners per receiver.

    Without histograms, rotate the selected experts across layers. With
    [43,256] counts, duplicate the two most used experts per owner, distributing
    the copies over two peers. This is a baseline layout, independent of input
    traces. More elaborate placements can use the same validation contract.
    """
    if counts is not None and (
        not isinstance(counts, list)
        or len(counts) != 43
        or any(
            not isinstance(row, list)
            or len(row) != 256
            or any(type(n) is not int or n < 0 for n in row)
            for row in counts
        )
    ):
        raise ValueError("Expected 43 rows of 256 nonnegative integer route counts")
    layers = []
    for layer in range(43):
        primaries = [list(range(rank * 32, rank * 32 + 32)) for rank in range(8)]
        selected = []
        for row in primaries:
            if counts is None:
                selected.append([row[(2 * layer + i) % 32] for i in range(2)])
            else:
                selected.append(sorted(row, key=lambda e: -counts[layer][e])[:2])
        layout = []
        for rank, row in enumerate(primaries):
            layout.extend(row)
            layout.extend((selected[(rank + 1) % 8][0], selected[(rank + 4) % 8][1]))
        layers.append(layout)
    validate_layout(layers, 8)
    return {"physical_to_logical_map": layers}


def main():
    parser = argparse.ArgumentParser(description="Create an EP8 physical expert layout")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--counts",
        type=Path,
        help="optional JSON array [43, 256] of logical route counts",
    )
    args = parser.parse_args()
    counts = json.loads(args.counts.read_text()) if args.counts else None
    layout = replica_layout(counts)
    with args.output.open("x") as file:
        json.dump(layout, file)
        file.write("\n")


if __name__ == "__main__":
    main()

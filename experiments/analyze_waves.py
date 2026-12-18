"""Validate receiver-local EP8 plans collected at idle cache flushes."""

import argparse
import json
from pathlib import Path

import numpy as np

from async_moe.ep8 import first_live_gate, slot_budget
from experiments.drain import MODES, choose_budget, remaining_rows, seven_gate
from experiments.scheduling import CAPACITY, PAD, second_gate
from experiments.wave_capture import DEPTH

BITS = np.array([i.bit_count() for i in range(256)])
RANK_BIT = 1 << np.arange(8)
MEMBERS = (np.arange(256)[:, None] & RANK_BIT) != 0


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def check_metadata(meta, delta, drain):
    n = len(meta)
    require(0 < n <= DEPTH and n % 43 == 0, "Expected complete EP8 forwards")
    require(meta.shape == (n, 8, 8) and meta.dtype == np.int64, "Bad EP8 metadata")
    start = int(meta[0, 0, 0])
    require(start > 0 and (start - 1) % 43 == 0, "Invalid first generation")
    require(meta[:, :, 0] == np.arange(start, start + n)[:, None], "Noncontiguous generations")
    require(meta[:, :, 1] == np.arange(8), "Missing or swapped rank")
    require(meta[:, :, 3:] == meta[:, :1, 3:], "Different schedules across ranks")
    tokens = meta[:, :, 2]
    require((tokens >= 0) & (tokens <= 4096), "Invalid input length")
    require(tokens == np.repeat(tokens[::43], 43, axis=0), "Input changed during forward")
    live = (tokens > 0).sum(1)
    require(live > 0, "Empty forward")
    direct, graphs, eager, first, second = meta[:, 0, 3:].T
    require((direct == 0) | ((direct == 1) & (live == 1)), "Invalid single-source path")
    require((first >= 1) & (first <= 8), "Invalid first threshold")
    # Missing metadata and the cold path may take the original full drain.
    full = graphs == 8
    require((eager == np.where(full, 6, 1)) & (~full | (second == 0)), "Bad drain")
    eligible = np.zeros(n, dtype=bool)
    original = graphs.copy()
    limits = np.full((n, 2), 8 * CAPACITY, dtype=np.int64)
    for i in range(0, n, 43):
        counts = tuple(map(int, tokens[i]))
        short = slot_budget(
            counts,
            rank=0,
            local_tokens=counts[0],
            capacity=4096,
            topk=6,
            batch_capacity=CAPACITY,
            eager=1,
            num_experts=34,
        )
        wave = slice(i, i + 43)
        normal = ~full[wave]
        if normal.any():
            require(short is not None, "Short drain without capacity proof")
            graph_count = short[0]
            gate = first_live_gate(counts, 3072)
            original[wave] = np.where(normal, graph_count, 8)
            if live[i] > 1:
                require(first[wave][normal] == gate, "Bad first wait")
            if drain:
                graph_count = choose_budget(counts, gate, short, 34, CAPACITY, drain)[0]
                candidate = seven_gate(counts, compact=drain != "seven")
                enabled = drain != "short"
            else:
                candidate = second_gate(counts, delta or 1)
                enabled = bool(delta)
            require(graphs[wave][normal] == graph_count, "Incorrect graph count")
            eligible[wave] = normal & (candidate is not None)
            target = candidate[1] if enabled and candidate else 0
            require(second[wave][normal] == target, "Bad second wait")
            if live[i] > 1:
                limits[wave, 0] = np.where(
                    normal, remaining_rows(counts, gate, 34, CAPACITY), 8 * CAPACITY
                )
                if target:
                    limits[wave, 1] = np.where(
                        normal, remaining_rows(counts, gate, 34, CAPACITY, target), 8 * CAPACITY
                    )
    return tokens, live, eligible, original, limits


def summarize(meta, waves, *, delta, fresh, drain=None):
    """One complete interval between two cache flushes, in generation order."""
    require(type(delta) is int and delta in (0, 1, 2) and type(fresh) is bool, "Bad variant")
    require(drain is None or (drain in MODES and not delta and not fresh), "Bad drain mode")
    tokens, live, eligible, original, limits = check_metadata(meta, delta, drain)
    n = len(meta)
    require(waves.shape == (n, 8, 8, 8) and waves.dtype == np.int64, "Bad log shape or type")
    direct, graphs, eager, first, second = meta[:, 0, 3:].T
    index = np.arange(8)
    launched = ((index < graphs[:, None] - 1) | (index == 7)) & (direct[:, None] == 0)
    valid = launched[:, None, :]
    tag, rows, padded, mask, begin, end, usable, initial = np.moveaxis(waves, -1, 0)
    require(tag == np.where(valid, meta[:, :, 0:1], 0), "Missing or extra graph")
    require(valid | (waves == 0).all(-1), "Stale graph")
    require((begin > 0) == valid, "Missing planner time")
    require(end >= begin, "Invalid time interval")
    prior = np.maximum.accumulate(end, axis=2)[:, :, :-1]
    require(~valid[:, :, 1:] | (begin[:, :, 1:] >= prior), "Overlapping planners")
    require((rows >= 0) & (rows <= padded) & (padded <= CAPACITY), "Row bounds")
    require((padded % 64 == 0) & (padded - rows <= PAD), "Bad BM64 alignment")
    expected = np.where(direct, 0, 6 * tokens.sum(1))
    require(rows.sum((1, 2)) == expected, "Missing or duplicated rows")
    require((usable >= 0) & (usable % 64 == 0) & (usable <= expected[:, None, None]), "Bad tiles")
    require((mask >= 0) & (mask < 256) & ((initial & mask) == initial), "Invalid source mask")
    # Notices from zero-token ranks satisfy hardware waits. They cannot
    # contribute rows or extend the useful window for an early launch.
    active = (tokens > 0) @ RANK_BIT
    waiting = (mask & active[:, None, None]) != active[:, None, None]
    available = 6 * (tokens[::43] @ MEMBERS.T)
    limit = available[(np.arange(n) // 43)[:, None, None], mask]
    require(~valid | (rows.cumsum(2) <= limit), "More rows than the seen sources can send")
    previous = np.bitwise_or.accumulate(mask, axis=2)[:, :, :-1]
    require(~valid[:, :, 1:] | ((previous & initial[:, :, 1:]) == previous), "Source lost")
    require(initial[:, :, 1:] == mask[:, :, 1:], "Unexpected polling outside graph zero")
    require((mask == 255) | (rows == padded), "Issued a partial tile before drain")
    seen = BITS[mask]
    require(
        (direct[:, None] != 0) | (BITS[initial[:, :, 0]] >= first[:, None]), "First wait missed"
    )
    early = np.where(second, 2, eager)
    require(~valid | (index < early[:, None, None]) | (mask == 255), "Missing drain")
    require(~valid | (index >= early[:, None, None]) | (seen >= index + 1), "Insufficient notices")
    minimum = second[:, None]
    if fresh:
        minimum = np.minimum(8, np.maximum(minimum, seen[:, :, 0] + 1))
    require((second[:, None] == 0) | (seen[:, :, 1] >= minimum), "Second wait missed")
    for i in (0, 1):
        require(
            padded[:, :, i + 1 :].sum(2) <= limits[:, None, i],
            "Recorded residual exceeds the drain bound",
        )

    def first_plan(which):
        before = initial[which, :, 0]
        after = mask[which, :, 0]
        early_tiles = usable[which, :, 0]
        polling = (before != 255) & (early_tiles < 3072)
        new_input = ((after ^ before) & active[which, None]) != 0
        elapsed = end[which, :, 0] - begin[which, :, 0]
        return {
            "receiver_layers": before.size,
            "poll_candidates": int(polling.sum()),
            "poll_saw_new": int((polling & (before != after)).sum()),
            "poll_saw_new_active": int((polling & new_input).sum()),
            "poll_saw_all": int((polling & (after == 255)).sum()),
            "poll_no_new_ge90us": int((polling & (after == before) & (elapsed >= 90_000)).sum()),
            "poll_rows_added": int((rows[which, :, 0] - early_tiles)[polling].sum()),
            "poll_median_plan_us": float(np.median(elapsed[polling]) / 1000)
            if polling.any()
            else None,
        }

    a, b = mask[eligible, :, 0], mask[eligible, :, 1]
    work = rows[eligible, :, 1]
    multi = live > 1
    # Classify empty launches by their position on this receiver. An
    # unfinished queue can still need the last graph's all-arrived fence.
    empty = valid & (rows == 0) & multi[:, None, None]
    last_work = np.where(rows > 0, index, -1).max(2, keepdims=True)
    trailing = empty & (last_work >= 0) & (index > last_work)
    return {
        "delta": delta,
        "fresh": fresh,
        "drain": drain,
        "first_generation": int(meta[0, 0, 0]),
        "forwards": n // 43,
        "tokens": int(tokens[::43].sum()),
        "direct_layers": int(direct.sum()),
        "multi_layers": int(multi.sum()),
        "multi_rows": int(expected[multi].sum()),
        "multi_graphs": int(8 * launched[multi].sum()),
        "multi_omitted": int(8 * (original[multi] - graphs[multi]).sum()),
        "multi_empty": int(empty.sum()),
        "empty_before_last_work": int((empty & (index < last_work)).sum()),
        "empty_after_last_work": int(trailing.sum()),
        "trailing_plan_ns": int((end - begin)[trailing].sum()),
        "multi_plan_ns": int((end - begin)[multi].sum()),
        "empty_no_local_work": int((empty & (last_work == -1)).sum()),
        "empty_final_graph": int(empty[:, :, 7].sum()),
        "empty_full_schedule": int(empty[graphs == 8].sum()),
        "full_schedule_graphs": int((multi & (graphs == 8)).sum()) * 8 * 8,
        "multi_first_partial_rows": int(rows[multi, :, 0][mask[multi, :, 0] != 255].sum()),
        "multi_partial_rows": int(rows[multi][mask[multi] != 255].sum()),
        "multi_first_early_rows": int(rows[multi, :, 0][waiting[multi, :, 0]].sum()),
        "multi_early_rows": int(rows[multi][waiting[multi]].sum()),
        "first": {
            "two_to_four": first_plan(multi & (live <= 4)),
            "five_to_eight": first_plan(live >= 5),
        },
        "second": {
            "eligible_layers": int(eligible.sum()),
            "receiver_layers": a.size,
            "first_saw_all": int((a == 255).sum()),
            "first_saw_all_active": int((~waiting[eligible, :, 0]).sum()),
            "repeated_partial": int(((a != 255) & (a == b)).sum()),
            "empty": int((work == 0).sum()),
            "nonempty_partial": int(((work > 0) & (b != 255)).sum()),
            "partial_rows": int(work[b != 255].sum()),
            "early_rows": int(work[waiting[eligible, :, 1]].sum()),
            "total_rows": int(work.sum()),
        },
    }


def analyze(directory, tokens=None):
    """Reject gaps across passes and mixed configurations within a service."""
    starts = sorted(directory.glob("ep8-*-r0.npz"))
    if not starts:
        raise ValueError("No wave captures")
    files = set(directory.glob("ep8-*.npz"))
    reports = []
    expected = 1
    modes = set()
    for _ in starts:
        data, records = [], []
        for rank in range(8):
            source = directory / f"ep8-{expected:07d}-r{rank}.npz"
            if source not in files:
                raise ValueError("Missing generation or rank file")
            files.remove(source)
            with np.load(source, allow_pickle=False) as group:
                delta, fresh = group["delta"].item(), group["fresh"].item()
                drain = group["drain"].item() if "drain" in group else None
                modes.add((delta, fresh, drain))
                data.append(group["meta"])
                records.append(group["waves"])
        require(len(modes) == 1, "Mixed wave modes")
        report = summarize(
            np.stack(data, 1), np.stack(records, 1), delta=delta, fresh=fresh, drain=drain
        )
        require(report["first_generation"] == expected, "Mislabeled generation")
        reports.append(report)
        expected += 43 * report["forwards"]
    require(not files, "Extra wave files")
    if tokens is not None:
        require([v["tokens"] for v in reports] == tokens, "Missing tokens or passes")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--tokens", type=int, nargs="+", help="Expected fresh tokens per pass in order"
    )
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.tokens), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Offline test of one three-way expert per layer at fixed EP8 capacity.

Observe a prefix, pay for evicting the selected slot, publish once, then
reroute the suffix. The live loader and placement protocol are unchanged.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from async_moe.ep8 import replica_layout
from experiments.placement import _tiles
from experiments.policy_replay import logical_counts
from experiments.replay import _array, _copies, recording, run


def split_cost(experts, table):
    """Minimize peak BM64 tiles with ideal splits of *pending* work.

    Axes are forward, layer, beneficiary, evicted slot. Both slot axes are
    in rank-major order. Unrelated experts keep their unfinished work.
    """
    steps, layers = experts.shape[:2]
    copies = table.reshape(layers, 16)
    src = copies // 32
    dst = np.arange(16) // 2
    home = experts[:, np.arange(layers)[:, None], src, copies % 32, 1]
    other = experts[..., 32:, 1].reshape(steps, layers, 16)
    tiles = _tiles(home + other)
    ranks = np.arange(8)
    primary = src[..., None] == ranks
    replica = dst[:, None] == ranks
    current = experts[..., 2].sum(-1, dtype=np.int32) // 64

    # Remove both parts of the candidate expert. A split can reach the
    # larger of the unaffected peak and the rounded-up pooled average.
    rest = current[:, :, None, :] - primary * _tiles(home)[..., None]
    rest -= replica * _tiles(other)[..., None]
    pair = primary | replica
    pool = (rest * pair).sum(-1, dtype=np.int32) + tiles
    two = np.maximum(rest.max(-1), (pool + 1) // 2)

    # Return the victim's pending rows to its own primary. Charge just the
    # extra aligned tiles after merging with its existing partial tile.
    delta = primary * (tiles - _tiles(home))[..., None] - replica * _tiles(other)[..., None]
    after = rest[:, :, :, None, :] + delta[:, :, None, :, :]
    triple = pair[:, :, None, :] | replica
    pool = (after * triple).sum(-1, dtype=np.int32) + tiles[..., None]
    three = np.maximum(after.max(-1), (pool + 2) // 3)
    # The new receiver must differ from both existing ranks. This also
    # excludes evicting the very expert whose coverage would increase.
    valid = (src[..., None] != dst) & (dst[:, None] != dst)
    return two, np.where(valid, three, current.max(-1)[..., None, None])


def propose(experts, table, *, transfer=4, publication=80):
    """Select one bounded transaction using only completed prefix samples."""
    if any(type(v) is not int or v < 0 for v in (transfer, publication)):
        raise ValueError("Expected nonnegative integer tile prices")
    steps, layers = experts.shape[:2]
    table = _copies(table, (layers, 8, 2))
    if experts.shape != (steps, layers, 8, 34, 3) or not layers:
        raise ValueError("Expected per-expert observations in 32+2 format")
    scores = np.zeros((layers, 16, 16), np.int64)
    for left in range(0, steps, 16):
        two, three = split_cost(experts[left : left + 16], table)
        # Charge against the best single two-way redistribution available
        # at each step, even if a different expert would benefit most.
        scores += (two.min(-1)[..., None, None] - three).sum(0)
    tx = np.zeros(8, int)
    rx = np.zeros(8, int)
    used, moves, profit = set(), [], 0
    for flat in np.argsort(-scores, axis=None, kind="stable"):
        layer, candidate, victim = map(int, np.unravel_index(flat, scores.shape))
        net = int(scores[layer, candidate, victim]) - transfer
        if net <= 0 or len(moves) == 32:
            break
        dest, col = divmod(victim, 2)
        new = int(table[layer, candidate // 2, candidate % 2])
        source = new // 32
        if layer in used or tx[source] >= 4 or rx[dest] >= 4:
            continue
        moves.append((layer, dest, 32 + col, int(table[layer, dest, col]), new))
        used.add(layer)
        tx[source] += 1
        rx[dest] += 1
        profit += net
    return tuple(moves) if profit > publication else ()


def compare(data, table, *, prefix=32, delay=2, gain=32, lag=2, transfer=4, publication=80):
    """Measure the actual block router on matched suffixes, including no-op passes."""
    if type(prefix) is not int or prefix <= 0 or type(delay) is not int or delay < 0:
        raise ValueError("Expected a positive prefix and nonnegative publication delay")
    if "copies" in data:
        raise ValueError("Use a fixed input layout without precomputed copies")
    steps, layers = len(data["counts"]), len(data["layout"])
    table = _copies(table, (layers, 8, 2))
    base = np.broadcast_to(table, (steps, layers, 8, 2))
    control = run(**data, copies=base, gain=gain, lag=lag)
    copies = base.copy()
    suffix = np.zeros(steps, bool)
    plans = []
    starts = _array(data["starts"], (len(data["starts"]),), 0, steps - 1, "starts")
    for begin, end in zip(starts.tolist(), [*starts.tolist()[1:], steps]):
        read_until = begin + prefix
        visible = read_until + delay
        if visible >= end:
            continue
        moves = propose(
            control.experts[begin:read_until], table, transfer=transfer, publication=publication
        )
        plans.append((visible, moves))
        for layer, dest, slot, _, new in moves:
            copies[visible:end, layer, dest, slot - 32] = new
        suffix[visible:end] = True
    trial = run(**data, copies=copies, gain=gain, lag=lag, third=True)
    if not np.array_equal(
        logical_counts(control.experts, base), logical_counts(trial.experts, copies)
    ):
        raise RuntimeError("Logical hits changed")
    for name, ref in vars(control).items():
        if not np.array_equal(ref[~suffix], getattr(trial, name)[~suffix]):
            raise RuntimeError(f"{name} changed before publication")
    active = suffix & (np.count_nonzero(data["counts"], axis=1) > 1)
    direct = suffix & ~active
    moves = sum(len(changes) for _, changes in plans)
    return {
        "plans": plans,
        "transfers": moves,
        "weight_bytes": moves * 3 * (4096 * 2048 + 32 * 16 * 4),
        "scored_multi": int(active.sum()),
        "two": control.totals(active),
        "three": trial.totals(active),
        "scored_direct": int(direct.sum()),
        "direct_two": control.totals(direct),
        "direct_three": trial.totals(direct),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--neutral", action="store_true", help="Use the public seed layout")
    parser.add_argument("--prefix", type=int, default=32)
    parser.add_argument("--delay", type=int, default=2)
    parser.add_argument("--gain", type=int, default=32)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--transfer", type=int, default=4)
    parser.add_argument("--publication", type=int, default=80)
    options = vars(parser.parse_args())
    data = recording(options.pop("observations"))
    layout = data["layout"]
    if options.pop("neutral"):
        layout = np.array(replica_layout()["physical_to_logical_map"]).reshape(43, 8, 34)
    print(json.dumps(compare(data, layout[..., 32:], **options), indent=2))


if __name__ == "__main__":
    main()

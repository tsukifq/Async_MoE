"""Couple the real CPU placement controller to the EP8 routing replay."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from async_moe.ep8 import replica_layout, validate_layout
from experiments.placement import admit, propose, window
from experiments.replay import ReplayState, Result, _array, recording, run, volume_pressure
from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_confirm import ConfirmedWindow
from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_policy import apply, validate

POLICIES = ("fixed", "adaptive", "peak", "guarded", "burst-restore")


@dataclass
class Trial:
    result: Result
    copies: np.ndarray
    # A publication is (first forward observing the update, tuple of moves).
    publications: list

    def summary(self, counts):
        selected = np.count_nonzero(counts, axis=1) > 1
        moves = sum(len(x) for _, x in self.publications)
        return {
            "replicas_per_rank": self.copies.shape[-1],
            "multi": self.result.totals(selected),
            "direct": self.result.totals(~selected),
            "publications": len(self.publications),
            "moves": moves,
            # Three FP8 4096 x 2048 matrices and their 128 x 128 FP32 scales.
            "weight_bytes": moves * 3 * (4096 * 2048 + 32 * 16 * 4),
        }


def logical_counts(experts, copies):
    """Restore all primary and replica hits to logical order, per step and layer."""
    steps, layers = copies.shape[:2]
    hits = experts[..., :32, 0].reshape(steps, layers, 256).astype(np.int64)
    t = np.arange(steps)[:, None, None, None]
    l = np.arange(layers)[None, :, None, None]
    # Accumulate both foreign hits when evaluating a third physical copy.
    np.add.at(hits, (t, l, copies), experts[..., 32:, 0])
    return hits


def _publish(layout, moves, step, ledger):
    if not moves:
        return layout
    tx = np.bincount([e // 32 for _, _, _, _, e in moves], minlength=8)
    rx = np.bincount([d for _, d, _, _, _ in moves], minlength=8)
    if len(moves) > 32 or max(tx.max(), rx.max()) > 4:
        raise ValueError("Proposal exceeds the EP8 migration budget")
    updated = apply(layout, moves)
    ledger.append((step, tuple(moves)))
    return updated


def simulate(
    data,
    initial,
    *,
    policy="adaptive",
    gain=0,
    lag=2,
    transfer=4,
    publication=80,
    eligible=False,
    local_price=48,
):
    """Plan every four forwards, with publication delays of two and four.

    The first transaction becomes visible midway through the next group.
    An optional burst becomes visible at its end. Every pass starts with
    fresh histories, the same initial layout and no pending changes.
    """
    if policy not in POLICIES or "copies" in data:
        raise ValueError("Choose a supported policy and omit precomputed layouts")
    if any(type(v) is not int or not 0 <= v < 2**31 for v in (transfer, publication)):
        raise ValueError("Expected nonnegative integer tile prices")
    initial = np.asarray(initial)
    if initial.shape == (43, 8, 32):
        primaries = np.arange(256).reshape(8, 32)
        if policy != "fixed" or initial.dtype.kind not in "iu" or (initial != primaries).any():
            raise ValueError("Use the fixed policy and contiguous primaries for zero replicas")
    else:
        validate(initial)
    replicas = initial.shape[-1] - 32
    if np.shape(data["layout"]) not in ((43, 8, 32), (43, 8, 33), (43, 8, 34)):
        raise ValueError("The live placement controller expects 43 EP8 layers")
    steps = len(data["counts"])
    counts = _array(data["counts"], (steps, 8), 0, 4096, "DP counts")
    starts = _array(data["starts"], (len(data["starts"]),), 0, steps - 1, "pass starts")
    if not len(starts) or starts[0] or (np.diff(starts) <= 0).any():
        raise ValueError("Pass starts must increase from zero")
    offsets = np.vstack([np.zeros(8, np.int64), counts.cumsum(0) * 43])
    routes = data["routes"]
    if len(routes) != 8 or any(len(r) != n for r, n in zip(routes, offsets[-1])):
        raise ValueError("Route length does not match the recording")
    fields = ("pressure", "masks", "retired") + (("ready",) if "ready" in data else ())
    if any(len(data[k]) != steps for k in fields):
        raise ValueError("Incomplete per-forward observations")
    snapshots = np.empty((steps, 43, 8, replicas), np.int32)
    ledger = []
    combined = None
    for begin, end in zip(starts.tolist(), [*starts.tolist()[1:], steps]):
        if policy != "fixed":
            controller = ConfirmedWindow(
                initial,
                budget=32,
                per_rank=4,
                both=replicas == 2,
                adaptive_budget=True,
                burst_restore=policy == "burst-restore",
                adaptive=True,
                ema=0.5,
                margin=1.0,
            )
        layout = initial.copy()
        history = ReplayState()
        first = second = ()
        since = begin
        for left in range(begin, end, 4):
            right = min(end, left + 4)
            snapshots[left:right] = layout[..., 32:]
            if first and left + 2 < end:
                layout = _publish(layout, first, left + 2, ledger)
                snapshots[left + 2 : right] = layout[..., 32:]
            copies = snapshots[left:right]
            chunk = run(
                routes=[r[a:b] for r, a, b in zip(routes, offsets[left], offsets[right])],
                counts=counts[left:right],
                layout=data["layout"],
                starts=[0] if left == begin else [],
                copies=copies,
                state=history,
                gain=gain,
                lag=lag,
                eligible=eligible,
                local_price=local_price,
                **{k: data[k][left:right] for k in fields},
            )
            if combined is None:
                combined = Result(
                    **{
                        name: np.empty((steps, *values.shape[1:]), values.dtype)
                        for name, values in vars(chunk).items()
                    }
                )
            for name, values in vars(chunk).items():
                getattr(combined, name)[left:right] = values
            if right == end or policy == "fixed":
                continue
            # Decisions can inspect only the completed prefix, including the
            # exact physical layout that served each token in that prefix.
            layout = _publish(layout, second, right, ledger)
            hits = logical_counts(chunk.experts, copies)
            if (hits.sum(-1) != 6 * counts[left:right].sum(1)[:, None]).any():
                raise RuntimeError("Logical row conservation failed")
            first, second, info = controller.plan(layout, hits.sum(0))
            if info["waiting"]:
                continue
            if policy == "peak" or (policy == "guarded" and info["confirmed"]):
                signals = window(
                    combined.experts[since:right], snapshots[since:right], layout[..., 32:]
                )
                if policy == "peak":
                    plan = propose(
                        signals, budget=info["limit"], transfer=transfer, publication=publication
                    )
                    first, second = plan.moves, ()
                else:
                    first = admit(signals, first, transfer=transfer, publication=publication)
            since = right
    return Trial(combined, snapshots, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--policy", choices=POLICIES, default="adaptive")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--neutral", action="store_true", help="Start with the public seed layout")
    source.add_argument("--layout", type=Path, help="Start from a saved one- or two-replica layout")
    parser.add_argument(
        "--replicas",
        choices=(0, 1, 2),
        type=int,
        help="Override physical replicas per GPU with --neutral (zero requires --policy fixed)",
    )
    parser.add_argument(
        "--volume-only", action="store_true", help="Omit the recorded attention correction"
    )
    parser.add_argument("--gain", type=int, default=0)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--eligible", action="store_true", help="Count only downhill competitors")
    parser.add_argument("--local-price", type=int, default=48, help="Local visit price, 0 to 48")
    parser.add_argument("--transfer", type=int, default=4, help="Tile price per expert")
    parser.add_argument("--publication", type=int, default=80, help="Tile price per wave")
    args = vars(parser.parse_args())
    data = recording(args.pop("observations"))
    initial = data["layout"]
    if args.pop("volume_only"):
        data["pressure"] = volume_pressure(data["counts"], len(initial))
    layout = args.pop("layout")
    replicas = args.pop("replicas")
    if args.pop("neutral"):
        if replicas is None:
            replicas = initial.shape[-1] - 32
        if replicas == 0:
            if args["policy"] != "fixed":
                parser.error("--replicas 0 requires --policy fixed")
            initial = np.broadcast_to(np.arange(256).reshape(8, 32), (43, 8, 32))
        else:
            raw = replica_layout(replicas=replicas)["physical_to_logical_map"]
            initial = np.array(raw).reshape(43, 8, 32 + replicas)
    elif replicas is not None:
        parser.error("--replicas requires --neutral")
    elif layout is not None:
        raw = json.loads(layout.read_text())["physical_to_logical_map"]
        validate_layout(raw, 8)
        initial = np.array(raw).reshape(43, 8, -1)
    trial = simulate(data, initial, **args)
    print(json.dumps(trial.summary(data["counts"]), indent=2))


if __name__ == "__main__":
    main()

"""Replay block dispatch with causal backlog, slot retirement and tile accounting.

The C++17 engine is compiled in a private temporary directory on first use.
All arrays have the same forward/layer order. No distributed runtime is needed.
"""

import ctypes as ct
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


@lru_cache(maxsize=1)
def _engine():
    with TemporaryDirectory() as tmp:
        library = Path(tmp) / "replay.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                "-fopenmp",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        replay = ct.CDLL(str(library)).replay
        replay.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 14
        replay.restype = ct.c_int
        return replay


def _array(values, shape, low, high, name, dtype=np.int32):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "iub" or (a < low).any() or (a > high).any():
        raise ValueError(f"Expected {name} in [{low}, {high}] with shape {shape}")
    return np.require(a, dtype=dtype, requirements=["C", "A"])


def _copies(values, shape):
    copies = _array(values, shape, 0, 255, "replica IDs")
    if (copies // 32 == np.arange(8)[:, None]).any():
        raise ValueError("Replica on its primary rank")
    ordered = np.sort(copies.reshape(*shape[:-2], 16), axis=-1)
    if (np.diff(ordered, axis=-1) == 0).any():
        raise ValueError("Only one foreign replica per logical expert is supported")
    return copies


@dataclass
class Result:
    # Per [step, layer, receiver, expert] with final axis [routed,
    # unfinished real rows, unfinished padded rows].
    experts: np.ndarray
    # Per [step, layer, receiver, slot] with [rows, padded, pending, experts].
    waves: np.ndarray
    # Per [step, layer] with [replica rows, ID changes vs record, remote
    # visits, all visits, tile corrections in rows, source tiles saved].
    metrics: np.ndarray
    # Per [step, layer, receiver] additive pressure in rows per block.
    bias: np.ndarray

    def totals(self, active):
        """Sum per-layer peaks over the caller's selected forwards."""
        active = np.asarray(active)
        if active.shape != self.metrics.shape[:1] or active.dtype.kind != "b":
            raise ValueError("Expected a boolean selector per forward")
        padded = ((self.experts[active, ..., 0] + 63) // 64 * 64).sum(-1)
        remaining = self.experts[active, ..., 2].sum(-1)
        names = ("moved", "changed", "remote", "visits", "adjusted", "local_tiles_saved")
        values = self.metrics[active].sum((0, 1)).tolist()
        return dict(
            zip(names, values),
            peak=int(padded.max(-1).sum()),
            total=int(padded.sum()),
            remaining_peak=int(remaining.max(-1).sum()),
            remaining_total=int(remaining.sum()),
        )


def run(
    routes,
    counts,
    layout,
    pressure,
    masks,
    retired,
    starts,
    *,
    lag=1,
    gain=0,
    compact=False,
    remote_price=False,
    ready=None,
    copies=None,
):
    """Replay recorded physical top-6 IDs. One array per source, in step/layer order.

    'ready[t,l]' means that the sample from t-lag has already arrived. A
    missed sample has no effect. No waiting, carry-over or future lookup.
    'copies' optionally replaces the replica slots at each dispatch.
    """
    if type(lag) is not int or lag <= 0 or type(gain) is not int or not 0 <= gain <= 64:
        raise ValueError("Expected a positive lag and a pressure gain in [0, 64]")
    if type(compact) is not bool or type(remote_price) is not bool:
        raise ValueError("Expected boolean routing settings")
    steps, layers = len(counts), len(layout)
    if not 0 < steps * layers <= (2**31 - 1) // 272:
        raise ValueError("Invalid recording length")
    q = _array(counts, (steps, 8), 0, 4096, "DP counts")
    if not q.any(-1).all() or len(routes) != 8:
        raise ValueError("Need eight source arrays and some work each step")
    shape = (steps, layers)
    table = _array(layout, (layers, 8, 34), 0, 255, "physical layout")
    if (table[..., :32] != np.arange(256).reshape(8, 32)).any():
        raise ValueError("Expected 32 contiguous primaries per rank")
    baseline = _copies(table[..., 32:], (layers, 8, 2))
    target = _copies(
        np.broadcast_to(baseline, (*shape, 8, 2)) if copies is None else copies, (*shape, 8, 2)
    )
    load = _array(pressure, (*shape, 8, 8), 0, 62, "block pressure")
    seen = _array(masks, (*shape, 8, 8), 0, 255, "visibility masks", np.uint8)
    done = _array(retired, seen.shape, 0, 1, "slot retirement", np.uint8)
    direct = (q > 0).sum(-1) == 1
    if (
        seen[direct].any()
        or (seen[~direct, ..., -1] != 255).any()
        or ((seen > 0) & (np.bitwise_or.accumulate(seen, -1) != seen)).any()
        or ((seen == 0) & (done > 0)).any()
    ):
        raise ValueError("Require monotone masks, a full drain and empty direct steps")
    reset = np.zeros(steps, np.uint8)
    starts = _array(starts, (len(starts),), 0, steps - 1, "pass boundaries")
    if len(starts) == 0 or starts[0] != 0 or (np.diff(starts) <= 0).any():
        raise ValueError("Pass boundaries must increase from zero")
    reset[starts] = 1
    if ready is None:
        ready = np.ones(shape, np.uint8)
    ready = _array(ready, shape, 0, 1, "feedback availability", np.uint8)

    # Avoid a multi-GB copy of valid memory maps. Individual physical IDs are
    # checked by the engine before it indexes the observed layout.
    buffers = []
    for src, arr in enumerate(routes):
        arr = np.asarray(arr)
        if arr.shape != (int(q[:, src].sum()) * layers, 6) or arr.dtype != np.int16:
            raise ValueError(f"Expected packed int16 physical top-6 routes for source {src}")
        buffers.append(np.require(arr, requirements=["C", "A"]))
    pointers = np.array([b.ctypes.data for b in buffers], np.uintp)
    offsets = np.broadcast_to(q[:, None], (*shape, 8)).reshape(-1, 8)
    offsets = np.ascontiguousarray(offsets.cumsum(0, dtype=np.int64) - offsets)
    result = Result(
        np.zeros((*shape, 8, 34, 3), np.int32),
        np.zeros((*shape, 8, 8, 4), np.int32),
        np.zeros((*shape, 6), np.int32),
        np.zeros((*shape, 8), np.int32),
    )
    arrays = (
        pointers,
        offsets,
        q,
        table,
        target,
        load,
        seen,
        done,
        reset,
        ready,
        result.experts,
        result.waves,
        result.metrics,
        result.bias,
    )
    errors = _engine()(
        steps,
        layers,
        min(lag, steps),
        gain,
        compact,
        remote_price,
        *(a.ctypes.data for a in arrays),
    )
    if errors:
        raise ValueError("Invalid route IDs, duplicate compactable choices or incomplete drain")
    return result


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, help="EP8 NPZ, see experiments/replay.md")
    parser.add_argument("--gain", type=int, default=0)
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--remote-price", action="store_true")
    options = vars(parser.parse_args())
    with np.load(options.pop("observations"), allow_pickle=False) as data:
        inputs = {
            name: data[name]
            for name in ("counts", "layout", "pressure", "masks", "retired", "starts")
        }
        inputs.update({name: data[name] for name in ("ready", "copies") if name in data})
        routes = [data[f"routes{i}"] for i in range(8)]
    live = (inputs["counts"] > 0).sum(axis=1)
    result = run(routes, **inputs, **options)
    print(
        json.dumps({"multi": result.totals(live > 1), "single": result.totals(live == 1)}, indent=2)
    )


if __name__ == "__main__":
    main()

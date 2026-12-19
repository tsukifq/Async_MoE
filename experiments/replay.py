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


@lru_cache(maxsize=3)
def _engine(width):
    if type(width) is not int or width not in (32, 33, 34):
        raise ValueError("Expected 32, 33 or 34 local experts")
    with TemporaryDirectory() as tmp:
        library = Path(tmp) / "replay.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                f"-DASYNC_MOE_REPLAY_EXPERTS={width}",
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
        replay.argtypes = [ct.c_int] * 8 + [ct.c_void_p] * 16
        replay.restype = ct.c_int
        return replay


def _array(values, shape, low, high, name, dtype=np.int32):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "iub" or (a < low).any() or (a > high).any():
        raise ValueError(f"Expected {name} in [{low}, {high}] with shape {shape}")
    return np.require(a, dtype=dtype, requirements=["C", "A"])


def _copies(values, shape, *, third=False):
    if shape[-1] not in (0, 1, 2) or (third and shape[-1] != 2):
        raise ValueError("Expected zero to two replicas per GPU, two for the three-way trial")
    copies = _array(values, shape, 0, 255, "replica IDs")
    if (copies // 32 == np.arange(8)[:, None]).any():
        raise ValueError("Replica on its primary rank")
    ordered = np.sort(copies.reshape(*shape[:-2], 8 * shape[-1]), axis=-1)
    repeated = (np.diff(ordered, axis=-1) == 0).sum(-1)
    if third:
        if (repeated > 1).any() or (copies[..., 0] == copies[..., 1]).any():
            raise ValueError("Allow one third copy per layer on a distinct receiver")
    elif repeated.any():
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


class ReplayState:
    """Bounded EP8 pressure history for successive placement windows.

    Start the first window at [0]. Pass starts=[] to continue an existing
    pass. Starts in later windows are indices relative to those windows.
    """

    def __init__(self):
        self._key = self._previous = self._stats = None

    def _read(self, key):
        layers, lag, _, _ = key
        if not 1 <= lag <= 4:
            raise ValueError("Streaming replay supports a lag of one to four forwards")
        if self._key is None:
            return np.zeros((lag, layers, 8), np.int32), np.zeros((layers, 9))
        if self._key != key:
            raise ValueError("Use a new history when changing layers, lag, gain or width")
        return self._previous, self._stats.copy()

    def _commit(self, key, previous, stats, starts, result):
        lag = key[1]
        # Drop all samples from earlier passes, including when a reset was
        # less than one feedback lag before the end of this window.
        if len(starts):
            previous = np.zeros_like(previous)
        recent = result.experts[(starts[-1] if len(starts) else 0) :][-lag:]
        pending = recent[..., 2].sum(-1, dtype=np.int32)
        self._previous = np.concatenate((previous[len(pending) :], pending))
        self._key, self._stats = key, stats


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
    local_price=None,
    eligible=False,
    ready=None,
    copies=None,
    state=None,
    third=False,
):
    """Replay recorded physical top-6 IDs. One array per source, in step/layer order.

    'ready[t,l]' means that the sample from t-lag has already arrived. A
    missed sample has no effect. No waiting, carry-over or future lookup.
    'copies' optionally replaces the replica slots at each dispatch. Its
    last dimension (0, 1 or 2) controls the replay width. Decode physical IDs
    using the recording's own width. Visibility and retirement remain fixed.
    'third' permits a second foreign receiver for one expert per layer in
    the proposed layout. Recorded layouts retain the usual constraint.
    'eligible' counts only candidates above the usual score margin.
    'local_price' discounts local visits relative to the remote price of 48.
    Pass the same ReplayState to continue routing across layout updates.
    """
    if type(lag) is not int or lag <= 0 or type(gain) is not int or not 0 <= gain <= 64:
        raise ValueError("Expected a positive lag and a pressure gain in [0, 64]")
    if any(type(flag) is not bool for flag in (compact, remote_price, eligible, third)):
        raise ValueError("Expected boolean routing settings")
    if local_price is None:
        local_price = 0 if remote_price else 48
    elif remote_price or type(local_price) is not int or not 0 <= local_price <= 48:
        raise ValueError("Choose remote pricing or a local price in [0, 48]")
    if compact and third:
        raise ValueError("The compact correction requires two-way routing")
    steps, layers = len(counts), len(layout)
    if not 0 < steps * layers <= (2**31 - 1) // 272:
        raise ValueError("Invalid recording length")
    q = _array(counts, (steps, 8), 0, 4096, "DP counts")
    if not q.any(-1).all() or len(routes) != 8:
        raise ValueError("Need eight source arrays and some work each step")
    shape = (steps, layers)
    recorded = np.shape(layout)
    if len(recorded) != 3 or recorded[-1] not in (32, 33, 34):
        raise ValueError("Expected a recording with 32, 33 or 34 experts per GPU")
    stride = recorded[-1]
    table = _array(layout, (layers, 8, stride), 0, 255, "physical layout")
    if (table[..., :32] != np.arange(256).reshape(8, 32)).any():
        raise ValueError("Expected 32 contiguous primaries per rank")
    baseline = _copies(table[..., 32:], (layers, 8, stride - 32))
    if copies is None:
        copies = np.broadcast_to(baseline, (steps, *baseline.shape))
    if np.ndim(copies) != 4:
        raise ValueError("Expected replicas by step, layer, rank and slot")
    replicas = np.shape(copies)[-1]
    target = _copies(copies, (*shape, 8, replicas), third=third)
    width = 32 + replicas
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
    if state is not None and not isinstance(state, ReplayState):
        raise ValueError("Expected a ReplayState")
    if not len(starts):
        starts = np.empty(0, np.int32)
    starts = _array(starts, (len(starts),), 0, steps - 1, "pass boundaries")
    if (np.diff(starts) <= 0).any():
        raise ValueError("Pass boundaries must increase")
    if (state is None or state._key is None) and (not len(starts) or starts[0]):
        raise ValueError("Start the first pass at zero")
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
        np.zeros((*shape, 8, width, 3), np.int32),
        np.zeros((*shape, 8, 8, 4), np.int32),
        np.zeros((*shape, 6), np.int32),
        np.zeros((*shape, 8), np.int32),
    )
    if state is None:
        # The mandatory reset at zero prevents any access before this pass.
        previous, stats = np.empty(0, np.int32), np.zeros((layers, 9))
        lag = min(lag, steps)
    else:
        previous, stats = state._read((layers, lag, gain, width))
        previous = np.require(previous, dtype=np.int32, requirements=["C", "A"])
        stats = np.require(stats, dtype=np.float64, requirements=["C", "A", "W"])
        if previous.shape != (lag, layers, 8) or stats.shape != (layers, 9):
            raise ValueError("Invalid replay history")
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
        previous,
        stats,
    )
    errors = _engine(width)(
        steps,
        layers,
        lag,
        gain,
        compact,
        local_price,
        eligible,
        stride,
        *(a.ctypes.data for a in arrays),
    )
    if errors:
        raise ValueError("Invalid route IDs, duplicate compactable choices or incomplete drain")
    if state is not None:
        state._commit((layers, lag, gain, width), previous, stats, starts, result)
    return result


def recording(path):
    """Load the shared fixed-layout recording format for CPU experiments."""
    with np.load(path, allow_pickle=False) as data:
        inputs = {
            name: data[name]
            for name in ("counts", "layout", "pressure", "masks", "retired", "starts")
        }
        inputs.update({name: data[name] for name in ("ready", "copies") if name in data})
        inputs["routes"] = [data[f"routes{i}"] for i in range(8)]
    return inputs


def volume_pressure(counts, layers):
    """Build EP8's volume-only pressure for every layer and sending rank."""
    if type(layers) is not int or not 1 <= layers <= 43:
        raise ValueError("Expected 1 to 43 EP8 layers")
    q = _array(counts, (len(counts), 8), 0, 4096, "DP counts")
    if not len(q) or not q.any(axis=1).all():
        raise ValueError("Expected nonempty forwards")
    # The packed codes have five bits per rank. The uncorrected score
    # uses 0..15 and the integrated block policy scales its delta by two.
    base = 2 * np.minimum(15, (q + 255) // 256)
    return np.broadcast_to(base[:, None, None, :], (len(q), layers, 8, 8)).copy()


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, help="EP8 NPZ, see experiments/replay.md")
    parser.add_argument("--gain", type=int, default=0)
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument(
        "--volume-only", action="store_true", help="Replace attention corrections with DP volume"
    )
    price = parser.add_mutually_exclusive_group()
    price.add_argument("--remote-price", action="store_true", help="Equivalent to --local-price 0")
    price.add_argument("--local-price", type=int, help="Local visit price, 0 to 48 (default 48)")
    parser.add_argument("--eligible", action="store_true", help="Count only downhill competitors")
    parser.add_argument(
        "--third", action="store_true", help="Allow one three-way proposal per layer"
    )
    options = vars(parser.parse_args())
    inputs = recording(options.pop("observations"))
    if options.pop("volume_only"):
        inputs["pressure"] = volume_pressure(inputs["counts"], len(inputs["layout"]))
    live = (inputs["counts"] > 0).sum(axis=1)
    result = run(**inputs, **options)
    print(
        json.dumps({"multi": result.totals(live > 1), "single": result.totals(live == 1)}, indent=2)
    )


if __name__ == "__main__":
    main()

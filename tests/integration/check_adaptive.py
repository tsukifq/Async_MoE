"""Offline schedule checks. Run from the project root with NumPy installed."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from async_moe.ep8 import replica_layout, validate_layout
from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_confirm import (
    ConfirmedWindow,
    confirmed_moves,
)
from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_policy import (
    apply,
    validate,
)


def must_reject(operation, *args):
    try:
        operation(*args)
    except ValueError:
        return
    raise AssertionError("invalid input accepted")


def check_transactions(p, moves, both):
    assert len(moves) <= 32
    tx = np.zeros(8, int)
    rx = np.zeros(8, int)
    for l, d, k, old, new in moves:
        assert 32 <= k < p.shape[2] and (both or k == p.shape[2] - 1)
        assert p[l, d, k] == old and d != new // 32
        tx[new // 32] += 1
        rx[d] += 1
    assert max(tx.max(), rx.max()) <= 4
    result = apply(p, moves)
    validate_layout(result.reshape(43, -1).tolist(), 8)
    np.testing.assert_array_equal(result[:, :, :32], p[:, :, :32])
    if moves:
        must_reject(apply, result, moves)
        must_reject(apply, p, moves + moves)
    return result


def test_window(replicas=2):
    entry = np.array(replica_layout(replicas=replicas)["physical_to_logical_map"]).reshape(
        43, 8, -1
    )
    validate(entry)
    l, d, k = 0, 0, entry.shape[2] - 1
    for wrong in (-1, 4, 256, int(entry[0, 1, 32])):
        must_reject(apply, entry, [(l, d, k, int(entry[l, d, k]), wrong)])
    must_reject(apply, entry, [(0, 0, 0, 0, 32)])
    w = ConfirmedWindow(entry, budget=32)
    must_reject(w.plan, entry, np.ones((43, 255), np.int32))
    must_reject(w.plan, entry, -np.ones((43, 256), np.int32))
    small = np.full((43, 256), 128, np.int32)
    for _ in range(11):
        a, b, record = w.plan(entry, small)
        assert not a and not b and record["waiting"]
    a, b, record = w.plan(entry, small)
    assert not a and not b and not record["waiting"]
    rng = np.random.default_rng(19531)
    hist = []
    for _ in range(8):
        weight = np.full((43, 256), 100, np.int32)
        for layer in range(43):
            weight[layer, rng.choice(256, 20, replace=False)] = 25000
        hist.extend([weight] * 4)
    for both in [False, True]:
        runs = []
        for _ in range(2):
            w = ConfirmedWindow(entry, both=both, budget=32)
            p = entry.copy()
            events = []
            second = 0
            for counts in hist:
                first, follow, r = w.plan(p, counts)
                assert not follow or first
                p = check_transactions(p, first, both)
                p = check_transactions(p, follow, both)
                events.append((first, follow, r))
                second += bool(follow)
            assert second
            runs.append(events)
        assert runs[0] == runs[1]


def test_sustained(replicas=2):
    layout = np.array(replica_layout(replicas=replicas)["physical_to_logical_map"]).reshape(
        43, 8, -1
    )
    idle = np.zeros((43, 256), np.int32)
    first = np.ones_like(idle)
    other = np.ones_like(idle)
    for layer in range(43):
        for rank in range(8):
            free = [e for e in range(rank * 32, rank * 32 + 32) if e not in layout[layer, :, 32:]]
            first[layer, free[0]] = 10000
            other[layer, free[1]] = 10000
    for both in (False, True):
        options = {"both": both, "per_rank": 4, "budget": 32}
        assert not confirmed_moves(layout, first, other, **options)
        assert not confirmed_moves(layout, first, idle, **options)
        moves = confirmed_moves(layout, first, 2 * first, **options)
        assert len(moves) == 32
        assert moves == confirmed_moves(layout, first, first, **options)
        assert not confirmed_moves(layout, first, first, **dict(options, budget=8))
        check_transactions(layout, moves, both)
        control = ConfirmedWindow(layout, **options)
        a, b, rec = control.plan(layout, idle)
        assert not a and not b and rec["waiting"]
        uniform = np.full_like(idle, 4096)
        a, b, rec = control.plan(layout, uniform)
        assert not a and not b and not rec["refine"]
        snapshot = control.previous.copy()
        uniform.fill(0)
        np.testing.assert_array_equal(control.previous, snapshot)
        assert control.plan(layout, idle)[2]["waiting"]
        np.testing.assert_array_equal(control.previous, snapshot)


def test_migration_limit(replicas=2):
    from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_budget import (
        migration_limit,
        update_history,
    )

    layout = np.array(replica_layout(replicas=replicas)["physical_to_logical_map"]).reshape(
        43, 8, -1
    )
    uniform = np.full((43, 256), 2_048, dtype=np.int64)
    demand = uniform.copy()
    spots = layout[:, :, 32:]
    layers = np.arange(43)[:, None, None]
    assert migration_limit(32, layout, uniform) == 32
    assert migration_limit(32, layout, 0 * uniform) == 32
    demand[layers, spots] = 3_072
    assert migration_limit(32, layout, demand) == 22
    assert migration_limit(32, layout, demand * 17) == 22
    demand[layers, spots] = 10_240
    assert migration_limit(32, layout, demand) == 16
    assert migration_limit(7, layout, demand) == 4
    a = update_history(None, uniform)
    b = update_history(a, demand)
    np.testing.assert_allclose(b.mean(1), 1)
    np.testing.assert_allclose(b, update_history(a, 3 * demand))
    np.testing.assert_array_equal(a, np.ones_like(a))
    for both in (False, True):
        solver = ConfirmedWindow(layout, adaptive_budget=True, budget=32, both=both, per_rank=4)
        p = layout.copy()
        _, _, info = solver.plan(p, uniform // 4)
        assert info["waiting"] and solver.history is None
        _, _, info = solver.plan(p, 3 * uniform // 4)
        assert info["limit"] == 32
        np.testing.assert_allclose(solver.history, 1)
        _, _, info = solver.plan(p, demand)
        assert info["limit"] == 16
        np.testing.assert_allclose(solver.history, b)
        rng = np.random.default_rng(557)
        total = 0
        for _ in range(32):
            counts = rng.integers(0, 128, (43, 256), dtype=np.int64)
            hot = rng.integers(0, 256, (43, 16))
            counts[np.arange(43)[:, None], hot] += 24_576
            x, y, info = solver.plan(p, counts)
            assert info["limit"] == migration_limit(32, layout, counts)
            assert max(len(x), len(y)) <= info["limit"]
            assert not y or x
            for wave in (x, y):
                p = check_transactions(p, wave, both)
                total += len(wave)
        assert total > 0
    high_cost = np.full_like(demand, 1e6, dtype=np.float64)
    counts = uniform.copy()
    for layer in range(43):
        for rank in range(8):
            key = next(e for e in range(rank * 32, rank * 32 + 32) if e not in spots[layer])
            counts[layer, key] = 3_000_000
    options = {"budget": 32, "both": True, "per_rank": 4}
    assert confirmed_moves(layout, counts, counts, **options)
    assert not confirmed_moves(layout, counts, counts, history=high_cost, **options)


if __name__ == "__main__":
    for replicas in (1, 2):
        test_migration_limit(replicas)
        test_window(replicas)
        test_sustained(replicas)
    print("Adaptive placement checks passed")

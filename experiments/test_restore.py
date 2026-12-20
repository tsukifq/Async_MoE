"""Recovery can reuse the existing staging buffer twice on a strong return signal."""

import pytest

np = pytest.importorskip("numpy")

from async_moe.ep8 import replica_layout
from experiments.policy_replay import _publish
from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_confirm import ConfirmedWindow
from integrations.sglang.adaptive.overlay.srt.layers.moe.adaptive_policy import validate


def returning(width):
    raw = replica_layout(replicas=width - 32)["physical_to_logical_map"]
    anchor = np.asarray(raw).reshape(43, 8, width)
    displaced = anchor.copy()
    displaced[..., 32:] ^= 16
    validate(displaced)
    counts = np.full((43, 256), 128, dtype=np.int64)
    np.put_along_axis(counts, anchor[..., 32:].reshape(43, -1), 65536, axis=1)
    return anchor, displaced, counts


@pytest.mark.parametrize(("width", "both"), [(33, False), (34, False), (34, True)])
def test_two_restorations_share_one_observation_and_obey_per_wave_limits(width, both):
    anchor, layout, counts = returning(width)
    options = {"budget": 32, "per_rank": 4, "both": both, "adaptive_budget": True}
    original = ConfirmedWindow(anchor, **options)
    split = ConfirmedWindow(anchor, burst_restore=True, **options)
    initial = layout.copy()
    old, no_moves, before = original.plan(layout, counts)
    first, second, after = split.plan(layout, counts)
    assert before == after and after["restoring"] and after["limit"] == 16
    assert first == old and not no_moves
    assert len(first) == len(second) == 16
    np.testing.assert_array_equal(layout, initial)
    np.testing.assert_array_equal(split.solver.prior, original.solver.prior)
    np.testing.assert_array_equal(split.history, original.history)
    ledger = []
    between = _publish(layout, first, 6, ledger)
    final = _publish(between, second, 8, ledger)
    assert np.count_nonzero(final != layout) == 32
    for layer, dest, slot, old, new in first + second:
        assert layout[layer, dest, slot] == old
        assert final[layer, dest, slot] == anchor[layer, dest, slot] == new
        assert both or slot == width - 1


def test_small_residual_waits_for_a_new_window():
    anchor, displaced, counts = returning(33)
    # 24 missing out of 344 copies activate recovery. Restoring 16
    # leaves a gap below five points, but above the continuation limit.
    layout = anchor.copy()
    layout[:3] = displaced[:3]
    policy = ConfirmedWindow(anchor, budget=32, adaptive_budget=True, burst_restore=True)
    first, second, info = policy.plan(layout, counts)
    assert info["restoring"] and info["base"] - info["coverage"] > 0.05
    assert len(first) == 16 and not second
    updated = _publish(layout, first, 6, [])
    next_wave, extra, info = policy.plan(updated, counts)
    assert info["restoring"] and 0.005 < info["base"] - info["coverage"] < 0.05
    assert len(next_wave) == 8 and not extra
    np.testing.assert_array_equal(_publish(updated, next_wave, 10, []), anchor)


def test_disabled_burst_and_incomplete_sample():
    anchor, displaced, counts = returning(33)
    policy = ConfirmedWindow(anchor, burst_restore=True, burst=False)
    first, second, info = policy.plan(displaced, np.zeros_like(counts))
    assert info["waiting"] and not first and not second
    first, second, info = policy.plan(displaced, counts)
    assert info["restoring"] and first and not second

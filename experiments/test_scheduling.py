"""Offline experiments only. No model, checkpoint or distributed runtime."""

import pytest

from experiments.scheduling import second_gate, tile_delta, wave_quota


def test_extra_notice_preserves_graph_count():
    counts = [0, 0, 0, 2048, 2048, 2048, 2048, 2048]
    assert second_gate(counts) == (5, 6, 8, 8)
    assert second_gate(counts[::-1], 2) == (5, 7, 8, 8)
    assert second_gate([0] * 3 + [1024] * 5, 2) is None  # already at the last notice


@pytest.mark.parametrize(
    "counts",
    [
        [0] * 8,
        [0] * 4 + [4096] * 4,
        [0] + [4096] * 7,  # full queue
        [0] + [4097] * 7,
        [2048] * 8,
    ],
)
def test_keep_original_plan(counts):
    assert second_gate(counts) is None


def test_tile_cost_depends_on_both_remainders():
    assert tile_delta(70, 58, 6) == -1
    assert tile_delta(64, 64, 6) == 1
    assert tile_delta(128, 64, 64) == 0
    with pytest.raises(ValueError):
        tile_delta(63, 0, 64)


def test_threshold_and_partial_eligibility():
    assert wave_quota(192, 192, (3, 0), (3, 0), (0, 1)) == 64
    assert wave_quota(192, 192, (3, 0), (3, 0), (0, 1), first_tiles=2) == 128
    assert wave_quota(65, 1, (2, 0), (1, 0), (1, 1)) == 1
    assert wave_quota(64, 1, (1, 0), (1, 0), (1, 1)) == 0

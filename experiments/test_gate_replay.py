"""Separate earlier graph release, a new source, and launchable work."""

import shutil

import pytest

np = pytest.importorskip("numpy")

from experiments.gate_replay import opportunity
from experiments.test_replay import example

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="C++17 required")


def timeline():
    data = example([[2048] * 5 + [0] * 3])
    # Pick six unreplicated primary experts. Three idle ranks plus the
    # first three sources already satisfy the second threshold of six.
    for route in data["routes"]:
        route[:] = np.arange(6) * 34 + 2
    data["masks"][..., 0] = 0b11100111
    data["masks"][..., 1:3] = 255
    times = np.array([-600, -500, -400, -200, 0, -900, -800, -700], np.int64) * 1000
    arrival = np.broadcast_to(times, data["masks"].shape)
    end = np.full(arrival.shape[:-1], -350000, np.int64)
    return data, arrival, end


def test_releasing_immediately_can_leave_an_empty_second_graph():
    data, arrival, end = timeline()
    original = data["masks"].copy()
    default = opportunity(data, arrival, end)
    assert default["empty_pct"] == default["already_at_threshold_pct"] == 100
    assert default["early_rows"] == 0 and default["median_head_start_ms"] is None
    extra = opportunity(data, arrival, end, delta=2)
    assert extra["early_rows"] == 2048 * 6
    assert extra["early_share_pct"] == 20
    assert extra["median_head_start_ms"] == 0.2
    updated = opportunity(data, arrival, end, fresh=True)
    assert updated["early_rows"] == extra["early_rows"]
    assert opportunity(data, arrival, end, fresh=True, overhead_us=200)["early_rows"] == 0
    np.testing.assert_array_equal(data["masks"], original)


def test_a_saturated_first_graph_leaves_work_without_another_notice():
    data, arrival, end = timeline()
    for route in data["routes"]:
        route[:] = np.arange(2, 8)
    outcome = opportunity(data, arrival, end)
    assert outcome["no_new_notices_pct"] == 100
    assert outcome["empty_pct"] == 87.5
    assert outcome["early_rows"] == 3 * 2048 * 6 - 28288


def test_require_receiver_local_times_and_the_unmodified_second_wait():
    data, arrival, end = timeline()
    with pytest.raises(ValueError, match="time zero"):
        opportunity(data, arrival + 1, end)
    data["masks"][..., 1] = 239
    with pytest.raises(ValueError, match="second wait"):
        opportunity(data, arrival, end)
    other = example([[8] * 8])
    assert opportunity(other, arrival, end) == {"eligible_forwards": 0, "multi_forwards": 1}


def test_seventh_notice_replay():
    data, arrival, end = timeline()
    fixed = opportunity(data, arrival, end, wait_seven="seven")
    assert fixed["early_rows"] == 2048 * 6
    shorter = opportunity(data, arrival, end, wait_seven="short-seven")
    assert shorter == fixed
    with pytest.raises(ValueError, match="single second"):
        opportunity(data, arrival, end, fresh=True, wait_seven="seven")


def test_bounded_two_notice_replay():
    data, arrival, end = timeline()
    assert opportunity(data, arrival, end, overlap=True) == opportunity(data, arrival, end, delta=2)
    for other in ({"delta": 2}, {"fresh": True}, {"wait_seven": "seven"}):
        with pytest.raises(ValueError, match="single second"):
            opportunity(data, arrival, end, overlap=True, **other)

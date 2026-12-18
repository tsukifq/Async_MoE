"""Check pairing and work conservation without GPU runs."""

import pytest

pytest.importorskip("numpy")

from experiments.analyze_gate import summarize
from experiments.bench_gate import dispatch_delay


def test_dispatch_group_preserves_spread():
    assert [dispatch_delay(60, 5, r, 1) for r in range(8)] == [0, 0, 0, 0, 15, 30, 45, 60]
    assert [dispatch_delay(60, 5, r, 3) for r in range(8)] == [0, 0, 0, 0, 0, 0, 30, 60]
    assert [dispatch_delay(60, 7, r, 3) for r in range(8)] == [0, 0, 0, 0, 15, 30, 45, 60]
    with pytest.raises(ValueError):
        dispatch_delay(60, 5, 0, 5)


def sample(delta, group=0):
    return [
        {
            "live": 5,
            "group": group,
            "delta": delta,
            "skew": 20,
            "rank": r,
            "source_tokens": 64 if r >= 3 else 0,
            "source_start_ms": max(0, r - 3) * 0.4,
            "ready_ms": 9 if r < 3 else 2 + group - 0.1 * delta,
            "drain_ms": 10,
            "since_dispatch_ms": 0.4,
            "rows": [192, 0, 48] if delta == 0 else [128, 64, 48],
            "padded": [192, 0, 64] if delta == 0 else [128, 64, 64],
            "post_plan_us": [100, 10, 50],
        }
        for r in range(8)
    ]


def test_pair_by_group_even_when_out_of_order():
    records = [sample(d, g) for d in (1, 2, 0) for g in (0, 1)]
    records[1], records[0] = records[0], records[1]
    base, one, two = summarize(records)
    assert one["median_paired_ready_pct"] == pytest.approx(-100 * (0.1 / 2 + 0.1 / 3) / 2)
    assert two["median_ready_ms"] == 2.3
    assert base["mean_second_empty_pct"] == 100
    assert base["mean_post_plan_us_per_tile"] == 37.5
    assert one["mean_second_rows"] == 64
    assert two["groups"] == 2


def test_incomplete_or_inconsistent_measurements_are_rejected():
    for group in ([], [sample(0)], [sample(0), sample(0)]):
        with pytest.raises(ValueError):
            summarize(group)
    for field, value in [
        ("padded", [128, 64, 128]),
        ("rows", [128, 63, 48]),
        ("source_tokens", 42),
        ("ready_ms", float("inf")),
        ("rank", 7),
        ("delta", 0),
    ]:
        samples = [sample(d) for d in (0, 1, 2)]
        samples[1][4][field] = value
        with pytest.raises(ValueError):
            summarize(samples)


def observations(fresh):
    samples = [sample(d) for d in range(3)]
    for d, records in enumerate(samples):
        for r in records:
            after = 8 if d == 0 else max(5 + d, 7 if fresh else 6)
            r.update(fresh=fresh, first_gate=5, seen=[6, after], arrival_word=137 if fresh else 8)
    return samples


def test_fresh_counter_and_progress():
    fixed = summarize(observations(False))
    packed = summarize(observations(True))
    assert fixed[1]["mean_repeated_partial_pct"] == 100
    assert packed[1]["mean_repeated_partial_pct"] == 0
    assert packed[1]["mean_second_seen"] == 7
    assert packed[1]["fresh"] is True
    assert packed[0]["mean_second_early_pct"] == 0
    records = observations(True)
    for r in records[1]:
        r.update(seen=[8, 8], arrival_word=136)
    assert summarize(records)[1]["mean_repeated_partial_pct"] == 0


@pytest.mark.parametrize(
    "field,value",
    [("seen", [6, 6]), ("seen", [7, 6]), ("seen", [5]), ("arrival_word", 136), ("fresh", False)],
)
def test_reject_bad_progress(field, value):
    records = observations(True)
    records[1][3][field] = value
    with pytest.raises(ValueError):
        summarize(records)


def test_no_pooled_modes():
    records = observations(True)
    records[1] = observations(False)[1]
    with pytest.raises(ValueError, match="separately"):
        summarize(records)
    records = observations(True)
    for r in records[2]:
        r["first_group"] = 3
    with pytest.raises(ValueError, match="separately"):
        summarize(records)


def test_empty_node_modes_must_match():
    cases = [sample(d) for d in (0, 1, 2)]
    cases[0][0]["skip_empty"] = True
    with pytest.raises(ValueError, match="empty-slot"):
        summarize(cases)
    for row in cases[0]:
        row["skip_empty"] = True
    with pytest.raises(ValueError, match="separately"):
        summarize(cases)


def test_isolate_empty_post_plan_time():
    from experiments.analyze_gate import compare_empty

    before, after = observations(False), observations(False)
    for base, current in zip(before, after, strict=True):
        for a, b in zip(base, current, strict=True):
            a["skip_empty"] = False
            b["skip_empty"] = True
            b["post_plan_us"][1] *= 0.5
    (row,) = compare_empty(before, after)
    assert row["baseline_empty_post_plan_us"] == 10
    assert row["updates_empty_post_plan_us"] == 5
    assert row["case_ready_pct_min_median_max"] == [0, 0, 0]
    with pytest.raises(ValueError, match="explicit"):
        compare_empty(after, before)
    for case in after:
        for rank in case:
            rank["first_group"] = 2
    with pytest.raises(ValueError, match="schedules"):
        compare_empty(before, after)

"""Check pairing and work conservation without GPU runs."""

import pytest

pytest.importorskip("numpy")

from experiments.analyze_gate import summarize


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

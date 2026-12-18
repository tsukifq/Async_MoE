"""Recompute public throughput and catch accidental cross-block comparisons."""

import csv
from collections import defaultdict

import pytest

from experiments.compare_starts import MEASUREMENTS, compare


def rows():
    return [
        {
            "variant": variant,
            "start": start,
            "reference": "base",
            "experiment": "trial",
            "workload": "example",
            "warm_requests": "2",
            "warm_fresh": "40",
            "warm_s": "2.5",
            "requests": "10",
            "prompt": "200",
            "fresh": "100",
            "seconds": str(seconds),
            "fresh_tokens_s": str(100 / seconds),
        }
        for variant, start, seconds in (
            ("base", "a", 1),
            ("base", "b", 9),
            ("test", "b", 3),
            ("test", "a", 2),
        )
    ]


def test_score_by_matching_starts_and_summed_intervals():
    data = rows()
    test = compare(data)[1]
    assert test[:2] == ("test", "base")
    assert test[2:] == pytest.approx((40, 100, -50, 200))
    assert compare(data, reference="test")[0][:4] == ("base", "test", 20, -50)
    both = compare(data, include_warmup=True)[1]
    assert both[:3] == ("test", "base", 28)
    assert both[3] == pytest.approx(50)


@pytest.mark.parametrize(
    "update",
    [
        {"workload": "another"},
        {"experiment": "another"},
        {"requests": "9"},
        {"reference": "test"},
        {"fresh_tokens_s": "101"},
        {"seconds": "nan"},
        {"fresh": "201"},
        {"start": "c"},
    ],
)
def test_invalid_or_mixed_pairs(update):
    data = rows()
    data[0].update(update)
    with pytest.raises(ValueError):
        compare(data)


def test_incomplete_or_duplicate_starts():
    data = rows()
    for bad in ([], data[:-1], data + data[:1], data[2:]):
        with pytest.raises(ValueError):
            compare(bad)
    with pytest.raises(ValueError):
        compare(data, "absent")


def test_all_published_blocks():
    blocks = defaultdict(list)
    with MEASUREMENTS.open(newline="") as stream:
        for row in csv.DictReader(stream):
            blocks[row["experiment"], row["workload"]].append(row)
    assert blocks
    for block in blocks.values():
        for warmup in (False, True):
            assert len(compare(block, include_warmup=warmup)) * 2 == len(block)
    held = compare(blocks["online", "agentx-heldout"], reference="async")
    gain = next(r[3] for r in held if r[0] == "time")
    assert round(gain, 2) == 3.66

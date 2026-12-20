"""Recompute public throughput and catch accidental cross-block comparisons."""

import csv
from collections import defaultdict

import pytest

from experiments.compare_starts import MEASUREMENTS, compare, factorial, read_block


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


def test_two_changes_report_conditional_rates_and_interaction_in_seconds():
    data = rows()
    # (off, first, second, both) times are (1, 2, 2, 1) and (9, 3, 6, 1).
    # Extra savings are +2 and -1 seconds. Only both gets a longer warmup.
    for i, row in enumerate(data[:2]):
        for name, span in [("other", (2, 6)[i]), ("both", 1)]:
            data.append(
                {
                    **row,
                    "variant": name,
                    "seconds": str(span),
                    "fresh_tokens_s": str(100 / span),
                    "warm_s": "3.5" if name == "both" else "2.5",
                }
            )
    policies = ("base", "test", "other", "both")
    rates, extra = factorial(data, policies, requests=True)
    assert [(a, b) for a, b, *_ in rates] == [
        ("test", "base"),
        ("both", "other"),
        ("other", "base"),
        ("both", "test"),
        ("both", "base"),
    ]
    assert [r[3] for r in rates] == pytest.approx([100, 300, 25, 150, 400])
    assert extra == pytest.approx((0.5, 2, -1))
    assert factorial(data, policies, include_warmup=True)[1] == pytest.approx((-0.5, 1, -2))
    for invalid in (policies[:3], (*policies[:3], "base"), (*policies[:3], "absent")):
        with pytest.raises(ValueError, match="distinct"):
            factorial(data, invalid)


def test_request_mode_counts_warmup_and_exposes_extra_prefill_work():
    data = rows()
    for row in data:
        if row["variant"] == "test":
            row["fresh"] = "150"
            row["fresh_tokens_s"] = str(150 / float(row["seconds"]))
    assert compare(data)[1][3] == pytest.approx(200)
    assert compare(data, requests=True)[1][2:] == pytest.approx((4, 100, -50, 200))
    both = compare(data, requests=True, include_warmup=True)[1]
    assert both[2:4] == pytest.approx((24 / 10, 50))
    for key in ("requests", "warm_requests"):
        with pytest.raises(ValueError):
            compare([dict(r, **{key: 0}) for r in data], requests=True, include_warmup=True)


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


@pytest.mark.parametrize(
    ("workload", "learned", "online"),
    [
        ("agentx-heldout", 4.09, -0.56),
        ("openswe", 1.07, 0.16),
        ("swe-rebench", -0.65, 0.18),
    ],
)
def test_matched_placement_cohort(workload, learned, online):
    block = read_block("matched", workload)
    assert len(block) == 8
    vs_generic = {r[0]: r[3] for r in compare(block, reference="generic")}
    vs_frozen = {r[0]: r[3] for r in compare(block, reference="frozen")}
    assert round(vs_generic["frozen"], 2) == learned
    assert round(vs_frozen["adaptive"], 2) == online
    assert len(compare(block, include_warmup=True)) == 4
    with pytest.raises(ValueError):
        compare(block + read_block("online", workload))


@pytest.mark.parametrize(
    "workload,experiment,rate,requests,warmup",
    [
        ("agentx-heldout", "overlap32", 0.17, 0.12, 0.18),
        ("openswe", "overlap32", 0.00, 0.00, -0.06),
        ("agentx-heldout", "overlap33", 0.14, 0.13, 0.37),
        ("openswe", "overlap33", -0.22, -0.22, -0.06),
        ("agentx-heldout", "overlap34", 0.26, 0.28, -0.75),
        ("openswe", "overlap34", 0.08, 0.08, 0.19),
    ],
)
def test_combined_schedule_against_stock(workload, experiment, rate, requests, warmup):
    data = read_block(experiment, workload)
    assert {r["variant"] for r in data} == {"stock", "both"}
    assert all(r["reference"] == "stock" for r in data)
    assert all(not r["score_replacements"] for r in data)
    for count, include, expected in (
        (False, False, rate),
        (True, False, requests),
        (True, True, warmup),
    ):
        values = compare(data, requests=count, include_warmup=include)
        assert round(next(r[3] for r in values if r[0] == "both"), 2) == expected


def test_openswe_single_replica_starts_match_cache_and_fresh_work():
    data = read_block("oneroute", "openswe")
    assert len(data) == 12
    assert all(r["requests"] == r["equal_cache"] == "1312" for r in data)
    assert all(r["fresh"] == "5420430" and r["warm_requests"] == "16" for r in data)
    assert all(r["changed"] == "0" for r in data if r["variant"] == "async")
    assert all(r["eplb_rebalances"] == "5" for r in data if r["variant"] == "eplb1")
    assert {r["score_replacements"] for r in data if r["variant"] == "peer1"} == {"136", "137"}
    scores = {r[0]: round(r[3], 2) for r in compare(data)}
    assert scores["async"] == 7.47 and scores["frozen1"] == 7.93 and scores["peer1"] == 7.86
    requests = {r[0]: round(r[3], 2) for r in compare(data, requests=True)}
    assert scores == requests
    warm = {r[0]: r[3] for r in compare(data, "async", include_warmup=True, requests=True)}
    assert round(warm["frozen1"], 2) == -0.15
    assert round(warm["peer1"], 2) == -0.05


def test_swe_breakdown_compares_the_same_fresh_work():
    block = read_block("breakdown", "swe-rebench")
    assert len(block) == 10
    assert {row["fresh"] for row in block} == {"2793294"}
    assert all(row["requests"] == row["equal_cache"] == "2615" for row in block)
    primary = [row for row in block if row["variant"] == "primary"]
    assert len(primary) == 2 and all(row["changed"] == "0" for row in primary)
    rates = {row[0]: row[3:] for row in compare(block)}
    assert round(rates["primary"][0], 2) == -2.80
    assert round(rates["time"][0], 2) == -2.06

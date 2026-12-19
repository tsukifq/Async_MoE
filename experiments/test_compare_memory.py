import csv
import sys

import pytest

from experiments.compare_memory import MEASUREMENTS, compare, compare_repeats, main


def sample(variant, **changes):
    return dict(
        {
            "variant": variant,
            "limit_mib": "54784",
            "context": "245760",
            "kv_tokens": "393216",
            "warm_requests": "10",
            "requests": "20",
            "prompt": "1000",
            "fresh": "200",
            "seconds": "10",
            "first_s": "5",
            "second_s": "5",
            "first_fresh": "100",
            "second_fresh": "100",
            "p95": "2",
            "warm_s": "2",
            "peak_mib": "54784",
            "score_peak_mib": "54600",
        },
        **changes,
    )


@pytest.mark.parametrize("budget", [54_784, 68_608])
def test_published_runs(budget):
    with MEASUREMENTS.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["limit_mib"]) == budget]
    results = compare(rows, "direct", budget)
    assert set(results) == {"direct", "eplb", "async", "frozen", "adaptive", "frozen1", "adaptive1"}
    policies = {row["variant"]: row for row in rows}
    for name in ("adaptive", "adaptive1"):
        assert policies[name]["warm_replacements"] == policies[name]["score_replacements"] == "0"
    for name in ("adaptive", "frozen"):
        assert int(policies[name + "1"]["kv_tokens"]) > int(policies[name]["kv_tokens"])
    for row in rows:
        assert (int(row["requests"]), int(row["prompt"])) == (768, 48_601_818)
        counts = (int(row[field]) for field in ("changed", "same_cache", "same_cache_changed"))
        changed, same, both = counts
        assert 0 <= both <= min(changed, same) and same + changed - both <= 768
        assert 0 < float(row["gap_s"]) < 6
        data = results[row["variant"]]
        request_ratio = 1 + data["req_s_pct"] / 100
        fresh_ratio = 1 + data["fresh_pct"] / 100
        assert request_ratio * fresh_ratio == pytest.approx(1 + data["fresh_tokens_s_pct"] / 100)


@pytest.mark.parametrize("budget,swaps", [(54_784, 251), (68_608, 246)])
def test_peer_staging_and_independent_warmup(budget, swaps):
    with MEASUREMENTS.with_name("h20-memory-repeat.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["limit_mib"]) == budget]
    with MEASUREMENTS.open(newline="") as stream:
        old = [r for r in csv.DictReader(stream) if int(r["limit_mib"]) == budget]
    current = {r["variant"]: r for r in rows}
    previous = {r["variant"]: r for r in old}
    shared = compare_repeats([old, rows], "direct", budget)
    assert set(shared) == {"async", "direct", "frozen1"} | (
        {"frozen"} if budget == 68_608 else set()
    )
    assert current["eplb1"]["eplb_events"] == "3"
    assert current["peer1"]["warm_replacements"] == "0"
    assert int(current["neutral1"]["warm_replacements"]) == swaps
    assert int(current["peer1"]["kv_tokens"]) > int(previous["adaptive1"]["kv_tokens"])
    assert current["neutral1"]["kv_tokens"] == current["peer1"]["kv_tokens"]
    assert (
        current["neutral1"]["score_replacements"] == current["peer1"]["score_replacements"] == "0"
    )
    for row in rows:
        assert 0 < float(row["gap_s"]) < 6
        n, changed, same, overlap = (
            int(row[k]) for k in ("requests", "changed", "same_cache", "same_cache_changed")
        )
        assert 0 <= overlap <= min(changed, same) and same + changed - overlap <= n == 768


@pytest.mark.parametrize(
    "budget,copies,fixed,online,vs_eplb,with_warmup",
    [(54_784, 248, 8.29, 7.61, 6.88, 6.02), (68_608, 262, 13.44, 12.66, 6.91, 11.04)],
)
def test_single_replicas_in_both_launch_orders(budget, copies, fixed, online, vs_eplb, with_warmup):
    blocks = []
    for suffix in ("repeat", "reverse"):
        with MEASUREMENTS.with_name(f"h20-memory-{suffix}.csv").open(newline="") as f:
            blocks.append([r for r in csv.DictReader(f) if int(r["limit_mib"]) == budget])
    second = {r["variant"]: r for r in blocks[-1]}
    assert set(second) == {"direct", "eplb1", "async", "frozen1", "peer1", "neutral1"}
    assert all(0 < float(r["gap_s"]) < 6 for r in blocks[-1])
    assert second["eplb1"]["eplb_events"] == "3"
    assert second["peer1"]["kv_tokens"] == second["neutral1"]["kv_tokens"]
    assert second["peer1"]["warm_replacements"] == "0"
    assert second["peer1"]["score_replacements"] == second["neutral1"]["score_replacements"] == "0"
    assert int(second["neutral1"]["warm_replacements"]) == copies
    results = compare_repeats(blocks, "direct", budget)
    assert round(results["frozen1"]["req_s_pct"], 2) == fixed
    assert round(results["peer1"]["req_s_pct"], 2) == online
    assert round(results["frozen1"]["warm_inclusive_rate_pct"], 2) == with_warmup
    assert round(compare_repeats(blocks, "eplb1", budget)["frozen1"]["req_s_pct"], 2) == vs_eplb
    assert max(compare_repeats(blocks, "frozen1", budget)["peer1"]["per_start_pct"]) < 0


def test_repeat_pools_elapsed_time_and_preserves_paired_directions():
    slow = {"first_s": "10", "second_s": "10", "seconds": "20"}
    a = [sample("async"), sample("one", **slow), sample("unique")]
    b = [sample("one"), sample("async", **slow)]
    out = compare_repeats([a, b])
    assert list(out) == ["async", "one"]
    assert out["one"]["per_start_pct"] == [-50, 100]
    assert out["one"]["req_s_pct"] == 0
    assert out["one"]["req_s"] == pytest.approx(40 / 30)
    with pytest.raises(ValueError, match="shared"):
        compare_repeats([a, [sample("async"), sample("other")]])
    with pytest.raises(ValueError, match="KV capacity"):
        compare_repeats([a, [sample("async"), sample("one", kv_tokens=300000)]])
    with pytest.raises(ValueError, match="across starts"):
        compare_repeats([a, [sample("async", context=200000), sample("one", context=200000)]])
    with pytest.raises(ValueError, match="at least two"):
        compare_repeats([a])


def test_repeats_pool_work_and_warmup_before_dividing():
    # The second service does more fresh work and has a slower warmup.
    blocks = [
        [sample("async"), sample("other")],
        [
            sample("async"),
            sample("other", seconds=15, second_s=10, warm_s=5, fresh=400, second_fresh=300),
        ],
    ]
    result = compare_repeats(blocks)["other"]
    assert result["hit_pct"] == pytest.approx(70)
    assert result["req_s_pct"] == pytest.approx(-20)
    assert result["fresh_pct"] == pytest.approx(50)
    assert result["fresh_tokens_s_pct"] == pytest.approx(20)
    assert result["warm_inclusive_rate_pct"] == pytest.approx(-25)


def test_repeat_cli_requires_separate_blocks(monkeypatch, tmp_path, capsys):
    first, second = (tmp_path / name for name in ("first.csv", "second.csv"))
    for path, seconds in [(first, 6), (second, 4)]:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sample("async"))
            writer.writeheader()
            writer.writerow(sample("async"))
            writer.writerow(sample("one", seconds=5 + seconds, second_s=seconds))
    args = ["compare", "--csv", str(first), "--repeat"]
    monkeypatch.setattr(sys, "argv", [*args, str(second)])
    main()
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("one "))
    assert line.split()[1:] == ["2.000", "+0.00%", "-9.09%", "+11.11%"]
    monkeypatch.setattr(sys, "argv", [*args, str(first)])
    with pytest.raises(SystemExit):
        main()


def test_more_fresh_work_can_hide_a_slowdown():
    rows = [
        sample("async"),
        sample(
            "adaptive",
            kv_tokens="262144",
            fresh="300",
            first_fresh="200",
            seconds="12",
            second_s="7",
        ),
    ]
    result = compare(rows)["adaptive"]
    assert result["hit_pct"] == 70
    assert result["fresh_pct"] == 50
    assert result["fresh_tokens_s_pct"] == 25
    assert result["req_s_pct"] == pytest.approx(100 * (10 / 12 - 1))
    assert result["warm_inclusive_rate_pct"] == pytest.approx(100 * (12 / 14 - 1))
    assert compare(rows, "adaptive")["async"]["req_s_pct"] == pytest.approx(20)


@pytest.mark.parametrize(
    "changes",
    [
        {"peak_mib": "54785"},
        {"limit_mib": "68608"},
        {"context": "131072"},
        {"kv_tokens": "131072"},
        {"warm_requests": "9"},
        {"score_peak_mib": "54785"},
        {"peak_mib": "54000"},
        {"requests": "22"},
        {"prompt": "1100"},
        {"fresh": "201"},
        {"second_s": "6"},
        {"p95": "nan"},
        {"warm_s": "0"},
    ],
)
def test_reject_inconsistent_services(changes):
    with pytest.raises(ValueError):
        compare([sample("async"), sample("adaptive", **changes)])


def test_reject_invalid_reference_or_repeated_services():
    with pytest.raises(ValueError):
        compare([sample("direct"), sample("adaptive")])
    with pytest.raises(ValueError):
        compare([sample("async"), sample("async")])
    with pytest.raises(ValueError):
        compare([sample("async")])

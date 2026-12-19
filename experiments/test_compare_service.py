"""Exercise the paired service accounting without a running server."""

import json
import sys

import pytest

pytest.importorskip("numpy")
from experiments.compare_service import _pass_activity, main, read_run, summarize


def write(tmp_path, name, *, protocol="p", scale=1, update=None, variant="a", repeat=False):
    path = tmp_path / name
    header = {"protocol": protocol, "run": name, "variant": variant}
    rows = []
    for part, index, start, end in [("one", "x", 1, 4), ("one", "y", 2, 6), ("two", "x", 90, 92)]:
        rows.append(
            {
                "pass": part,
                "id": index,
                "prompt": 300,
                "rank": int(index == "y"),
                "cached": 20,
                "output": 12345,
                "sent_s": start * scale,
                "finished_s": end * scale,
            }
        )
    rows[0].update(update or {})
    if repeat:
        rows.append(rows[0])
    path.write_text("".join(json.dumps(r) + "\n" for r in [header, *reversed(rows)]))
    return path


def run(*args, **kwargs):
    return read_run(write(*args, **kwargs))


def test_pool_per_request_and_per_pass(tmp_path):
    a = run(tmp_path, "a")
    b = run(tmp_path, "b", scale=2, update={"output": 2})
    c = run(tmp_path, "c", update={"cached": 21, "output": 3})
    d = run(tmp_path, "d", update={"output": 4})
    result = summarize({"fixed": [a, b], "alt": [c, d]})
    base = result["arms"]["fixed"]
    assert base["pooled"]["seconds"] == 21
    assert base["pooled"]["requests_s"] == pytest.approx(6 / 21)
    assert base["pooled"]["hit_pct"] == pytest.approx(100 * 120 / 1800)
    assert base["pooled"]["fresh_tokens_s"] == 80
    assert base["pooled"]["p95_s"] == 7.5
    assert base["vs_first_start"][0]["changed"] == 1
    pair = result["pairs"]["fixed_to_alt"]
    assert pair["pooled"]["fresh_tokens_s_pct"] == pytest.approx(100 * (1679 / 14 / 80 - 1))
    assert pair["pooled"]["requests_s_pct"] == pytest.approx(50)
    assert pair["pooled"]["hit_change_pp"] == pytest.approx(100 / 1800)
    assert pair["pooled"]["changed"] == 2
    assert pair["pooled"]["same_cache"] == 5
    assert pair["pooled"]["same_cache_changed"] == 1
    assert pair["runs"][1]["fresh_tokens_s_pct"] == 100


def test_workload_switch_keeps_intervals_and_token_subsets(tmp_path):
    # File rows are reversed. Pass "two" repeats an ID with a new local clock.
    arms = {
        "baseline": [run(tmp_path, "ref1"), run(tmp_path, "ref2", scale=2)],
        "eplb": [run(tmp_path, "ep1", update={"output": 7}), run(tmp_path, "ep2")],
        "candidate": [
            run(tmp_path, "alt1", update={"output": 7}),
            run(tmp_path, "alt2", update={"cached": 0, "output": 9}),
        ],
    }
    report = summarize(arms, by_pass=True)
    parts = report.pop("passes")
    assert report == summarize(arms)
    first, last = parts["one"], parts["two"]
    assert first["arms"]["baseline"]["pooled"]["seconds"] == 15
    assert last["arms"]["baseline"]["pooled"]["seconds"] == 6
    assert first["arms"]["baseline"]["pooled"]["p95_s"] == pytest.approx(7.7)
    assert last["arms"]["baseline"]["pooled"]["p95_s"] == pytest.approx(3.9)
    assert first["tokens"]["all"]["same_change"] == 1
    assert first["tokens"]["all"]["candidate_only"] == 1
    assert first["tokens"]["same_cache"]["candidate_only"] == 0
    assert last["tokens"]["all"]["all_equal"] == 2
    assert last["pairs"]["baseline_to_candidate"]["pooled"]["changed"] == 0
    assert "passes" not in first


def test_client_activity_respects_same_rank_intervals_idle_gaps_and_ties():
    # Back-to-back requests on rank 4 stay continuous. At t=4 the single
    # outstanding rank changes. The final two requests end simultaneously.
    times = [(4, 5, 2), (7, 10, 5), (0, 2, 4), (8, 10, 2), (1, 3, 4), (3, 4, 4)]
    result = _pass_activity(times)
    assert result == {
        "ranks_s": {0: 2, 1: 6, 2: 2},
        "solo_s": {2: 1, 4: 4, 5: 1},
        "longest_s": {2: 1, 4: 4, 5: 1},
        "final_s": 0,
    }


def test_single_rank_streaks_never_cross_pass_or_start_boundaries(tmp_path):
    runs = {
        "a": [run(tmp_path, "a1"), run(tmp_path, "a2", scale=2)],
        "b": [run(tmp_path, "b1"), run(tmp_path, "b2")],
    }
    report = summarize(runs, by_pass=True)
    activity = report["arms"]["a"]["client_activity"]
    assert activity["pooled"] == {
        "ranks_s": {1: 15, 2: 6},
        "solo_s": {0: 9, 1: 6},
        "longest_s": {0: 4, 1: 4},
        "final_s": 12,
    }
    assert activity["runs"][0]["final_s"] == 4
    second = report["passes"]["two"]["arms"]["a"]["client_activity"]["pooled"]
    assert second["ranks_s"] == {1: 6}
    assert second["longest_s"] == {0: 4}


def test_rank_work_preserves_offsetting_cache_hits(tmp_path):
    # The two requests for x are different passes. Equal aggregate hit rates
    # would obscure both the cache loss and the gain on the same DP rank.
    first = run(tmp_path, "first")
    other = write(tmp_path, "other", update={"cached": 8})
    rows = [json.loads(line) for line in other.read_text().splitlines()]
    rows[1]["cached"] = 32
    other.write_text("".join(json.dumps(row) + "\n" for row in rows))
    names = {"a": [first], "b": [read_run(other)]}
    report = summarize(names, by_pass=True)

    def by_rank(out):
        return out["pairs"]["a_to_b"]["pooled"]["by_rank"]

    zero, one = by_rank(report)
    assert zero == {
        "rank": 0,
        "requests": 2,
        "left_fresh": 560,
        "right_fresh": 560,
        "shorter": 1,
        "longer": 1,
        "lost_cached": 12,
        "gained_cached": 12,
    }
    assert one["rank"] == 1 and one["requests"] == 1
    assert one["lost_cached"] == one["gained_cached"] == 0
    assert by_rank(report["passes"]["one"])[0]["right_fresh"] == 292
    assert by_rank(report["passes"]["two"])[0]["right_fresh"] == 268
    repeated = summarize(
        {
            "a": [first, run(tmp_path, "first2")],
            "b": [read_run(other), run(tmp_path, "other2", update={"cached": 8})],
        }
    )
    assert by_rank(repeated)[0]["lost_cached"] == 24


def test_tail_matches_request_keys_and_uses_the_left_threshold(tmp_path):
    a = run(tmp_path, "a")
    path = write(tmp_path, "b", update={"finished_s": 7, "cached": 50})
    header, *rows = path.read_text().splitlines()
    path.write_text("\n".join([header, *reversed(rows)]) + "\n")
    b = read_run(path)
    out = summarize({"a": [a], "b": [b]}, by_pass=True)

    def tail(group):
        return group["pairs"]["a_to_b"]["pooled"]["latency_tail"]

    sample = tail(out)
    assert sample["left_p95_s"] == pytest.approx(3.9)
    assert sample["at_or_above_by_rank"] == [
        {"rank": 0, "left": 0, "right": 1, "both": 0},
        {"rank": 1, "left": 1, "right": 1, "both": 1},
    ]
    assert sample["same_cache_p95"] == {"left_s": 3.9, "right_s": 3.9, "change_pct": 0}
    one = tail(out["passes"]["one"])
    assert one["left_p95_s"] == pytest.approx(3.95)
    two = tail(out["passes"]["two"])
    assert two["at_or_above_by_rank"][0]["both"] == 1
    assert two["same_cache_p95"]["right_s"] == 2


def test_tail_with_no_equal_cache_returns_null(tmp_path):
    a = run(tmp_path, "a")
    path = write(tmp_path, "b")
    header, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("\n".join(json.dumps(r) for r in [header, *[dict(r, cached=21) for r in rows]]))
    pair = summarize({"a": [a], "b": [read_run(path)]})["pairs"]["a_to_b"]["pooled"]
    assert pair["same_cache"] == 0
    assert pair["latency_tail"]["same_cache_p95"] is None


def test_pass_zero_fresh_is_explicit(tmp_path):
    file = write(tmp_path, "ref")
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    rows[1]["cached"] = rows[1]["prompt"]
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    arms = {"a": [read_run(file)], "b": [run(tmp_path, "alt")]}
    assert summarize(arms)["arms"]["a"]["pooled"]["fresh"] == 560
    with pytest.raises(ValueError, match="pass must process"):
        summarize(arms, by_pass=True)


@pytest.mark.parametrize(
    "key,value",
    [
        ("sent_s", float("nan")),
        ("finished_s", 1),
        ("finished_s", float("inf")),
        ("cached", 301),
        ("prompt", 0),
        ("rank", False),
        ("id", ""),
        ("pass", 2),
        ("output", [0, 1]),
    ],
)
def test_invalid_record(tmp_path, key, value):
    with pytest.raises(ValueError):
        run(tmp_path, "bad", update={key: value})


def test_reject_misalignment_and_pooling_different_warmups(tmp_path):
    a, b = run(tmp_path, "a"), run(tmp_path, "b")
    with pytest.raises(ValueError, match="Repeated"):
        run(tmp_path, "repeat", repeat=True)
    for change in ({"rank": 3}, {"prompt": 301}, {"id": "z"}, {"pass": "test"}):
        with pytest.raises(ValueError, match="Different protocol"):
            summarize({"one": [a], "two": [run(tmp_path, "b", update=change)]})
    for groups in [
        {},
        {"one": [], "two": []},
        {"one": [a, b], "two": [a]},
        {"one": [a], "two": [a]},
        {"one": [a], "two": [run(tmp_path, "b", protocol="different")]},
        {"one": [a, b], "two": [run(tmp_path, "c"), run(tmp_path, "d", variant="changed")]},
    ]:
        with pytest.raises(ValueError):
            summarize(groups)


def test_cli_has_separate_eplb_reference_and_only_aggregate_outputs(tmp_path, capsys, monkeypatch):
    args = ["compare"]
    for option in ("baseline", "eplb", "candidate"):
        args += ["--" + option, str(write(tmp_path, option + "-run"))]
    monkeypatch.setattr(sys, "argv", args)
    main()
    output = capsys.readouterr().out
    assert set(json.loads(output)["pairs"]) == {
        "baseline_to_eplb",
        "baseline_to_candidate",
        "eplb_to_candidate",
    }
    assert "12345" not in output and "baseline-run" not in output
    args.append("--by-pass")
    main()
    output = capsys.readouterr().out
    assert set(json.loads(output)["passes"]) == {"one", "two"}
    assert "12345" not in output and "baseline-run" not in output


def test_repeated_alternatives_require_a_stable_reference_and_cache_across_starts(tmp_path):
    arms = {
        "baseline": [run(tmp_path, "r0"), run(tmp_path, "r1")],
        "eplb": [run(tmp_path, "e0", update={"output": 5}), run(tmp_path, "e1")],
        "candidate": [run(tmp_path, f"c{i}", update={"output": 7}) for i in range(2)],
    }
    result = summarize(arms, by_pass=True)
    counts = result["tokens"]["across_starts"]
    assert counts["positions"] == counts["same_cache"] == counts["stable_baseline"] == 3
    assert counts["eplb"]["sometimes_changed"] == 1
    assert counts["candidate"]["same_alternative"] == 1
    assert result["passes"]["two"]["tokens"]["across_starts"]["candidate"]["unchanged"] == 1
    arms["candidate"][1] = run(tmp_path, "c2", update={"output": 8})
    assert summarize(arms)["tokens"]["across_starts"]["candidate"]["different_alternatives"] == 1
    arms["baseline"][1] = run(tmp_path, "r2", update={"output": 5})
    counts = summarize(arms)["tokens"]["across_starts"]
    assert counts["same_cache"] == 3 and counts["stable_baseline"] == 2
    assert counts["candidate"]["unchanged"] == sum(counts["candidate"].values()) == 2
    arms["baseline"][1] = run(tmp_path, "r3", update={"cached": 21})
    for name in ("eplb", "candidate"):
        arms[name][1] = run(tmp_path, name, update={"cached": 21})
    tokens = summarize(arms)["tokens"]
    assert sum(tokens["same_cache"].values()) == 6
    assert tokens["across_starts"]["same_cache"] == 2
    single = summarize({name: group[:1] for name, group in arms.items()})
    assert "across_starts" not in single["tokens"]


def test_same_cache_intersection(tmp_path):
    trials = [(1, 12345), (12345, 2), (3, 3), (4, 5)]
    arms = {"baseline": [], "eplb": [], "candidate": []}
    for i, (e, c) in enumerate(trials):
        arms["baseline"].append(run(tmp_path, f"ref{i}"))
        arms["eplb"].append(run(tmp_path, f"ep{i}", update={"output": e, "cached": 20 + (i == 0)}))
        arms["candidate"].append(
            run(tmp_path, f"alt{i}", update={"output": c, "cached": 20 + (i == 3)})
        )
    counts = summarize(arms)["tokens"]
    assert counts["all"] == {
        "all_equal": 8,
        "candidate_only": 1,
        "eplb_only": 1,
        "same_change": 1,
        "all_different": 1,
    }
    assert counts["same_cache"] == {**counts["all"], "eplb_only": 0, "all_different": 0}

"""Check matched switch measurements against independently scored service totals."""

import csv
from collections import defaultdict

import pytest

from experiments.compare_starts import read_block
from experiments.compare_switch import MEASUREMENTS, PHASES, compare, matched_phases


def rows():
    with MEASUREMENTS.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_first_two_pairs_match_the_whole_services():
    data = rows()
    parts = defaultdict(list)
    for row in data:
        if row["start"] in ("a", "b"):
            parts[row["start"], row["variant"]].append(row)
    whole = read_block("switch", "agentx-openswe-agentx")
    assert len(parts) == len(whole) == 12
    for start in whole:
        pieces = parts[start["start"], start["variant"]]
        assert tuple(r["phase"] for r in pieces) == PHASES
        assert all(p["reference"] == start["reference"] == "direct" for p in pieces)
        for key in ("requests", "prompt", "fresh", "changed", "equal_cache", "changed_equal_cache"):
            assert sum(int(r[key]) for r in pieces) == int(start[key])
        assert sum(float(r["seconds"]) for r in pieces) == pytest.approx(
            float(start["seconds"]), abs=0.000003
        )
        assert sum(int(p["phase_replacements"] or 0) for p in pieces) == int(
            start["score_replacements"] or 0
        )
    trials = matched_phases(data)
    rate, changes, saved = compare(trials, "ab", PHASES)
    assert round(rate, 2) == 0.59
    assert [round(x, 2) for x in changes] == [0.60, 0.59]
    assert round(saved, 2) == 3.43
    assert round(compare(trials, "ab", PHASES[1:])[0], 2) == 0.64


def test_reject_invalid_or_mixed_start_data():
    data = [row for row in rows() if row["variant"] == "frozen" or row["variant"] == "adaptive"]
    for invalid in ([], data[1:], data + data[:1]):
        with pytest.raises(ValueError):
            matched_phases(invalid)
    for key, value in (("phase", "lost"), ("seconds", "inf"), ("fresh", "0"), ("requests", "100")):
        with pytest.raises(ValueError):
            matched_phases([{**data[0], key: value}, *data[1:]])
    trials = matched_phases(data)
    for starts, phases in (("aa", PHASES), ("ab", ("before",) * 2), ("", PHASES), ("ab", ())):
        with pytest.raises(ValueError):
            compare(trials, starts, phases)

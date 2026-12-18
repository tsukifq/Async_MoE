"""Check feedback coverage across rank boundaries and incomplete log fragments."""

import pytest

from experiments.analyze_feedback import summarize


def group(q, r, a, m, h):
    return [
        f"[DP{i} TP{i} EP{i}] EP8 feedback gain=32 lag=2 queries={q} "
        f"latest_ready={r} accepted={a} multi={m} matched_multi={h}"
        for i in reversed(range(8))
    ]


def test_scored_coverage_uses_complete_milestones_and_handles_single_source_samples():
    first = group(64, 1, 52, 50, 48)
    second = group(128, 3, 110, 109, 103)
    lines = [*first, "warmup complete", *first, *second, *group(192, 3, 160, 162, 151)[:7]]
    summary = summarize(lines, after="warmup complete")
    assert summary["queries"] == 64
    assert summary["partial_milestones"] == 1
    assert summary["accepted"] == 58
    assert summary["matched_multi"] == 55
    assert summary["matched_multi_pct"] == pytest.approx(100 * 55 / 59)
    assert summary["latest_ready_pct"] == pytest.approx(100 * 2 / 64)
    assert summarize(first + group(128, 1, 53, 50, 48))["matched_multi_pct"] is None


def test_inconsistent_or_mixed_logs_are_rejected():
    first = group(64, 1, 52, 50, 48)
    second = group(128, 3, 110, 109, 103)
    for bad in (
        first + second[1:],
        first + first,
        first + [second[0].replace("gain=32", "gain=0")],
        first + second[1:] + group(128, 2, 110, 109, 103)[:1],
        first + group(128, 0, 110, 109, 103),
        first + group(128, 1, 111, 109, 99),
        first + ["EP8 feedback gain=32"],
    ):
        with pytest.raises(ValueError):
            summarize(bad)
    with pytest.raises(ValueError, match="marker"):
        summarize(first + second, after="warmup complete")

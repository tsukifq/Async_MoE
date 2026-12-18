"""Small complete local-wait sweeps with deterministic timing."""

import pytest

pytest.importorskip("numpy")

from async_moe.ep8 import first_live_gate, slot_budget
from experiments.analyze_poll import compare, read_trial
from experiments.bench_gate import POLL_CASES


def trial(target, time=2):
    result = []
    for live, n in POLL_CASES:
        counts = (0,) * (8 - live) + (n,) * live
        graphs, _ = slot_budget(
            counts,
            rank=0,
            local_tokens=counts[0],
            capacity=4096,
            topk=6,
            batch_capacity=28288,
            eager=1,
            num_experts=34,
        )
        demand = 6 * sum(counts) // 8
        rows = [0] * (graphs - 1) + [demand]
        first = first_live_gate(counts, 3072)
        for delay in (0, 160000, 4000000):
            records = []
            for rank in range(8):
                records.append(
                    {
                        "rank": rank,
                        "live": live,
                        "skew": delay,
                        "delta": 0,
                        "group": 0,
                        "source_tokens": counts[rank],
                        "source_start_ms": 0,
                        "ready_ms": time,
                        "drain_ms": time + 1,
                        "since_dispatch_ms": time,
                        "rows": rows,
                        "padded": [(r + 63) // 64 * 64 for r in rows],
                        "post_plan_us": [10] * graphs,
                        "plan_us": [4] * graphs,
                        "first_group": 1,
                        "first_rows": target,
                        "first_gate": first,
                        "fresh": False,
                        "seen": [first, 8],
                        "arrival_word": 8,
                        "skip_empty": False,
                    }
                )
            result.append(records)
    return result


def test_counterbalanced_pairs():
    rows = compare([trial(3072, 4), trial(64, 3), trial(64, 4), trial(3072, 6)])
    assert len(rows) == 30
    assert rows[0]["pooled_change"]["ready_ms_pct"] == pytest.approx(-30)
    assert [s["ready_ms_pct"] for s in rows[0]["per_start"]] == pytest.approx([-25, -100 / 3])


def test_missing_control_or_repetition():
    with pytest.raises(ValueError, match="control"):
        compare([trial(0), trial(64)])
    with pytest.raises(ValueError, match="trial counts"):
        compare([trial(0), trial(3072), trial(3072)])
    with pytest.raises(ValueError, match="Incomplete"):
        read_trial(trial(64)[1:])


@pytest.mark.parametrize(
    "field,value",
    [
        ("first_rows", 64),
        ("first_gate", 8),
        ("skip_empty", True),
        ("source_tokens", 99),
        ("plan_us", [0, 0]),
        ("first_group", 2),
        ("delta", 1),
        ("fresh", True),
    ],
)
def test_mixed_runtime_or_invalid_data(field, value):
    samples = trial(0)
    samples[0][0][field] = value
    with pytest.raises(ValueError):
        read_trial(samples)

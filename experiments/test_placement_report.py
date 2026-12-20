"""Carry a staged copy over two phase boundaries and attribute late GPU events."""

import json

import pytest

from async_moe.ep8 import replica_layout
from async_moe.snapshot import iter_snapshots
from experiments.placement_report import analyze, summarize


def trace(replicas=1):
    initial = replica_layout(replicas=replicas)["physical_to_logical_map"]
    slot = 31 + replicas
    old = initial[0][slot]
    events = [
        {"kind": "loaded", "step": 0, "generation": 0, "policy": {"both": False}, "clock": 1},
        {
            "kind": "decision",
            "step": 5,
            "generation": 0,
            "clock": 3,
            "control_ms": 2.0,
            "changes": [[0, 0, slot, old, 44]],
        },
        {"kind": "published", "step": 6, "generation": 1, "clock": 6, "n": 1},
        {
            "kind": "decision",
            "step": 9,
            "generation": 1,
            "clock": 7,
            "control_ms": 0.5,
            "changes": [],
            "waiting": True,
        },
        {
            "kind": "durations",
            "step": 10,
            "generation": 1,
            "clock": 9,
            "measured_generation": 1,
            "transfer_ms": 0.8,
            "commit_ms": 0.3,
        },
        {
            "kind": "decision",
            "step": 13,
            "generation": 1,
            "clock": 10,
            "control_ms": 1.5,
            "changes": [[0, 0, slot, 44, old]],
        },
        {"kind": "published", "step": 14, "generation": 2, "clock": 11, "n": 1},
    ]
    return initial, events


PHASES = {"warmup": (2, 4), "before": (4, 5), "switch": (6, 8), "return": (10, 12)}


@pytest.mark.parametrize("replicas", [1, 2])
def test_timeline_keeps_pending_distinct_from_publications(replicas):
    initial, events = trace(replicas)
    result = summarize(initial, iter(events), PHASES)
    a, b, c, d = result.values()
    assert a["pending_before"] == 0
    assert (
        a["pending_after"] == b["pending_before"] == b["pending_after"] == c["pending_before"] == 1
    )
    assert a["copies"] == a["changed_from_loaded"] == b["waves"] == 0
    assert a["first_publication_s"] is b["last_publication_s"] is None
    assert b["decisions"] == 0 and a["control_ms"] == 2
    assert c["decisions"] == c["waiting"] == c["copies"] == c["waves"] == c["timed_waves"] == 1
    assert c["changed_from_loaded"] == c["displaced"] == 1 and c["restored"] == 0
    assert c["first_restoration_s"] is None
    assert d["displaced"] == 0 and d["first_restoration_s"] == 1
    assert c["first_publication_s"] == c["last_publication_s"] == 0
    assert c["transfer_ms"] == 0.8 and c["commit_ms"] == 0.3
    assert d["copies"] == d["restored"] == d["first_publication_s"] == 1
    assert d["timed_waves"] == d["changed_from_loaded"] == d["pending_after"] == 0
    states = list(iter_snapshots(initial, events))
    assert states[0][1].layout == states[-1][1].layout == initial
    assert states[2][1].layout[0][31 + replicas] == 44


def test_second_recovery_wave_counts_on_publication():
    initial, events = trace()
    # Move two experts out, then restore them in two waves separated by two steps.
    events[1]["changes"].append([1, 0, 32, initial[1][32], 44])
    events[2]["n"] = 2
    events[5]["restoring"] = True
    events.extend(
        [
            {
                **events[5],
                "generation": 2,
                "step": 15,
                "clock": 11.5,
                "restoring": False,
                "follow": True,
                "changes": [[1, 0, 32, 44, initial[1][32]]],
            },
            {**events[6], "generation": 3, "step": 16, "clock": 13},
        ]
    )
    phases = {**PHASES, "last": (12, 15)}
    data = summarize(initial, events, phases)
    assert data["return"]["pending_after"] == 1
    assert data["return"]["recovery_followups"] == 0
    assert data["last"]["restored"] == data["last"]["recovery_followups"] == 1
    assert data["last"]["changed_from_loaded"] == 0
    events[5]["restoring"] = False
    assert summarize(initial, events, phases)["last"]["recovery_followups"] == 0
    events[7]["step"] = 16
    with pytest.raises(ValueError, match="first wave"):
        summarize(initial, events, phases)


def test_refinement_can_precede_a_return_to_the_loaded_slot():
    initial, events = trace()
    # First replace one non-original weight with another, then restore.
    events[5]["changes"][0][4] = 45
    events.append(
        {
            **events[5],
            "generation": 2,
            "step": 17,
            "clock": 13,
            "changes": [[0, 0, 32, 45, initial[0][32]]],
        }
    )
    events.append({**events[6], "generation": 3, "step": 18, "clock": 14})
    row = summarize(initial, events, {**PHASES, "return": (10, 15)})["return"]
    assert row["copies"] == 2
    assert row["displaced"] == row["changed_from_loaded"] == 0
    assert row["restored"] == 1
    assert row["first_publication_s"] == 1 and row["first_restoration_s"] == 4


def test_round_trip_moves_do_not_disappear():
    initial, events = trace()
    whole = summarize(initial, events, {"all": (2, 20)})["all"]
    assert whole["waves"] == whole["copies"] == 2
    assert whole["changed_from_loaded"] == 0 and whole["restored"] == whole["displaced"] == 1
    assert whole["first_restoration_s"] == 9
    assert whole["first_publication_s"] == 4 and whole["last_publication_s"] == 9
    pending = summarize(initial, events[:-1], PHASES)["return"]
    assert pending["copies"] == pending["restored"] == 0
    assert pending["pending_after"] == pending["changed_from_loaded"] == 1


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {"clock": 2.5}),
        (1, {"clock": 5.5}),
        (1, {"clock": float("nan")}),
        (1, {"control_ms": -1}),
        (1, {"follow": True}),
        (1, {"restoring": 1}),
        (2, {"clock": 0}),
        (2, {"n": 2}),
        (3, {"clock": 8}),
        (4, {"commit_ms": float("inf")}),
        (4, {"measured_generation": 2}),
        (4, {"measured_generation": True}),
    ],
)
def test_validate_timing_and_generations(index, change):
    initial, events = trace()
    events[index].update(change)
    with pytest.raises(ValueError):
        summarize(initial, events, PHASES)


def test_missing_or_duplicate_events_and_wrong_interval_order():
    initial, events = trace()
    for phases in ({}, {"": (1, 3)}, {"a": (2, 2)}, {"a": (2, 11), "b": (5, 15)}):
        with pytest.raises(ValueError):
            summarize(initial, events, phases)
    with pytest.raises(ValueError, match="repeated timing"):
        summarize(initial, events[:5] + events[4:], PHASES)
    with pytest.raises(ValueError, match="Empty"):
        summarize(initial, [], PHASES)


def test_local_journal_must_be_complete_and_match_width(tmp_path):
    initial, events = trace()
    (tmp_path / "initial.json").write_text(json.dumps({"physical_to_logical_map": initial}))
    text = "\n".join(map(json.dumps, events))
    (tmp_path / "plan.jsonl").write_text(text)
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(tmp_path, PHASES)
    (tmp_path / "plan.jsonl").write_text(text + "\n")
    with pytest.raises(ValueError, match="width"):
        analyze(tmp_path, PHASES, replicas_per_layer=16)
    assert analyze(tmp_path, PHASES, replicas_per_layer=8) == summarize(initial, events, PHASES)

import json

import pytest

from async_moe.ep8 import replica_layout
from async_moe.snapshot import main, recover


def _events():
    return [
        {"kind": "loaded", "generation": 0, "step": 0, "policy": {"both": True}},
        {"kind": "decision", "generation": 0, "step": 5, "changes": [[0, 0, 32, 32, 38]]},
        {"kind": "published", "generation": 1, "step": 6, "n": 1},
        {"kind": "durations", "generation": 1, "step": 7, "measured_generation": 1},
        {"kind": "decision", "generation": 1, "step": 9, "changes": []},
        {"kind": "decision", "generation": 1, "step": 13, "changes": [[0, 0, 32, 38, 32]]},
        {"kind": "published", "generation": 2, "step": 14, "n": 1},
    ]


def test_one_slot_moves_the_last_physical_entry_without_changing_the_stride():
    initial = replica_layout(replicas=1)["physical_to_logical_map"]
    start = {"kind": "loaded", "generation": 0, "step": 0, "policy": {"both": False}}
    change = {"kind": "decision", "generation": 0, "step": 5, "changes": [[0, 7, 32, 0, 3]]}
    commit = {"kind": "published", "generation": 1, "step": 6, "n": 1}
    done = recover(initial, [start, change, commit])
    assert done.layout[0] == initial[0][:-1] + [3]
    assert done.generation == done.copies == 1
    for slot in (31, 33):
        with pytest.raises(ValueError, match="outside replica"):
            recover(initial, [start, dict(change, changes=[[0, 7, slot, 0, 3]])])


def test_published_only():
    initial = replica_layout()["physical_to_logical_map"]
    events = _events()
    first = recover(initial, iter(events), through_generation=1)
    assert first.layout[0][32] == 38 and initial[0][32] == 32
    assert first.copies == 1 and first.pending == 0
    busy = recover(initial, events[:-1])
    assert busy.pending == 1 and busy.layout == first.layout
    final = recover(initial, events)
    assert final.generation == final.copies == 2 and final.layout == initial
    assert recover(initial, events, through_generation=0).layout == initial
    for version in (-1, True, 3):
        with pytest.raises(ValueError):
            recover(initial, events, through_generation=version)


@pytest.mark.parametrize(
    "event,change",
    [
        (0, {"kind": "published"}),
        (0, {"policy": {"both": False}}),
        (1, {"changes": [[0, 0, 32, 32, 38], [0, 0, 32, 32, 44]]}),
        (1, {"changes": [[0, 0, 32, 33, 38]]}),
        (1, {"changes": [[0, 0, 32, 32, 33]]}),
        (1, {"changes": [[0, 0, 32, 32, 31]]}),
        (1, {"changes": [[0, 0, 1, 1, 38]]}),
        (1, {"changes": [[0, -1, 32, 32, 38]]}),
        (1, {"changes": [[0, 0, 32, 32, False]]}),
        (2, {"n": 2}),
        (2, {"step": 7}),
        (2, {"generation": 2}),
        (3, {"kind": "loaded"}),
        (4, {"step": 3}),
        (5, {"generation": 0}),
    ],
)
def test_invalid_transitions(event, change):
    records = _events()
    records[event].update(change)
    with pytest.raises(ValueError):
        recover(replica_layout()["physical_to_logical_map"], records)


def test_export_cli(tmp_path):
    src = tmp_path / "initial.json"
    log = tmp_path / "plan.jsonl"
    out = tmp_path / "learned.json"
    src.write_text(json.dumps(replica_layout()))
    log.write_text("".join(json.dumps(e) + "\n" for e in _events()) + "{")
    with pytest.raises(SystemExit):
        main([str(tmp_path), str(out)])
    assert not out.exists()
    cmd = [str(tmp_path), str(out), "--through-generation", "1"]
    main(cmd)
    data = out.read_bytes()
    assert json.loads(data)["physical_to_logical_map"][0][32] == 38
    with pytest.raises(SystemExit):
        main(cmd)
    assert out.read_bytes() == data

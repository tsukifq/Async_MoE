"""Check both slot geometries and the packaged experiment without GPUs."""

import importlib.util
import random
import shutil
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import pytest

from async_moe.ep8 import first_live_gate, slot_budget
from async_moe.schedule import SlotPlanner
from experiments.drain import remaining_rows
from experiments.overlap import MODES, overlap_budget
from experiments.prepare_overlap import install_overlap


def original(tokens, width):
    return slot_budget(
        tokens,
        rank=0,
        local_tokens=tokens[0],
        capacity=4096,
        topk=6,
        batch_capacity=832 * width,
        eager=1,
        num_experts=width,
    )


@pytest.mark.parametrize("width", [32, 33, 34])
def test_controls_keep_the_graph_count_and_first_gate(width):
    cap = 832 * width
    waits = set()
    # Include tails around tile, input and first-wait boundaries.
    for q in combinations_with_replacement((0, 1, 63, 64, 3071, 3072, 4096), 8):
        if not any(q):
            continue
        first = first_live_gate(q, 3072)
        old = original(q, width)
        args = (q, first, old, width, cap)
        assert overlap_budget(*args, "control") == overlap_budget(*args, "empty") == old
        new = overlap_budget(*args)
        assert new == overlap_budget(*args, "wait")
        if new == old:
            continue
        assert new[:2] == old and 3 <= new[0] <= 7
        second = new[2]
        assert first < second < 8
        assert second in (first + 2, 7)
        waits.add(second)
        tail = (new[0] - 2) * cap
        assert remaining_rows(q, first, width, cap, second) <= tail
        if second > first + 2:
            assert remaining_rows(q, first, width, cap, first + 2) > tail
    assert waits == set(range(3, 8))


@pytest.mark.parametrize(
    "width,counts",
    [
        (32, (768,) * 7 + (3072,)),
        (33, (640, 768, 832, 832, 832, 832, 896, 3072)),
        (34, (512, 768, 896, 896, 896, 896, 1024, 3072)),
    ],
)
def test_exactly_one_drain_left(width, counts):
    cap = 832 * width
    assert first_live_gate(counts, 3072) == 4
    assert original(counts, width) == (3, 1)
    assert remaining_rows(counts, 4, width, cap, 6) > cap
    assert remaining_rows(counts, 4, width, cap, 7) <= cap
    assert overlap_budget(counts, 4, (3, 1), width, cap) == (3, 1, 7)
    for stale in (None, (3, 0), (3, 1, 6), (4, 1)):
        assert overlap_budget(counts, 4, stale, width, cap) == stale
    assert overlap_budget(counts, 4, (3, 1), width, cap + 64) == (3, 1)
    with pytest.raises(ValueError):
        overlap_budget(counts, 4, (3, 1), width, cap, "unknown")


@pytest.mark.parametrize("width", [32, 33, 34])
def test_nonuniform_arrivals_drain_real_rows(width):
    rng = random.Random(976)
    cap = 832 * width
    runs = 0
    for index in range(384):
        q = tuple(rng.randint(1, 4096) if rng.random() > 0.25 else 0 for _ in range(8))
        if not any(q):
            continue
        first = first_live_gate(q, 3072)
        budget = overlap_budget(q, first, original(q, width), width, cap)
        if not budget or len(budget) != 3:
            continue
        count, _, second = budget
        order = list(range(8))
        rng.shuffle(order)
        first_seen = rng.randint(first, 8)
        second_seen = rng.randint(max(first_seen, second), 8)
        # Concentrate six experts or spread a full top-6 budget over many
        # small remainders. Either graph may already see all eight notices.
        planner = SlotPlanner(8, width, cap)
        slots = []
        for i, src in enumerate(order, 1):
            rows = (
                [q[src]] * 6 + [0] * (width - 6)
                if index % 2
                else [(q[src] * 6 + j) // width for j in range(width)]
            )
            planner.arrive(src, rows)
            if i == first_seen:
                slots.append(planner.take())
            if i == second_seen:
                slots.append(planner.take())
        slots.extend(planner.take() for _ in range(count - 2))
        assert planner.done
        assert sum(s.rows for s in slots if s) == sum(q) * 6
        assert sum(s.occupied for s in slots[2:] if s) <= remaining_rows(
            q, first, width, cap, second
        )
        runs += 1
    assert runs > 200


@pytest.mark.parametrize("mode", MODES)
def test_runtime_installation(tmp_path, monkeypatch, mode):
    if not shutil.which("patch"):
        pytest.skip("requires patch")
    source = Path(__file__).resolve().parents[1] / "integrations/sglang/overlay"
    shutil.copytree(source, tmp_path / "sglang")
    install_overlap(tmp_path, mode)
    moe = tmp_path / "sglang/srt/layers/moe"
    for file in ("deepep_row_service.py", "deepep_row_multistream.py", "deepep_row_submit_ep8.py"):
        compile((moe / file).read_text(), file, "exec")
    spec = importlib.util.spec_from_file_location("ep8_overlap", moe / "ep8_overlap/__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    try:
        spec.loader.exec_module(module)
        assert module.OVERLAP_MODE == mode
        q = (2048,) * 8
        actual = module.overlap_budget(q, 2, (5, 1), 32, 832 * 32, mode)
        assert actual == ((5, 1, 4) if mode in ("wait", "both") else (5, 1))
    finally:
        sys.modules.pop("ep8_overlap.overlap", None)
        sys.modules.pop("ep8_overlap.drain", None)
    enabled = "self.empty_node_update = True" in (moe / "deepep_row_multistream.py").read_text()
    assert enabled == (mode in ("empty", "both"))
    assert "submit_two_gates" in (moe / "deepep_row_submit_ep8.py").read_text()
    with pytest.raises(FileExistsError):
        install_overlap(tmp_path)

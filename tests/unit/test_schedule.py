"""Exercise the public CPU reference without importing PyTorch or SGLang."""

import random

import pytest

from async_moe.ep8 import first_live_gate, replica_layout, slot_budget, validate_layout
from async_moe.schedule import Fragment, SlotPlanner


def test_merge_before_last_source_and_fill_tail():
    plan = SlotPlanner(3, 2, capacity=128)
    plan.arrive(2, [24, 0])
    assert plan.take() is None
    plan.arrive(0, [40, 72])
    slot = plan.take()
    assert slot.fragments == (
        Fragment(2, 0, 0, 24, 0),
        Fragment(0, 0, 0, 40, 24),
        Fragment(0, 1, 0, 64, 64),
    )
    assert slot.occupied == slot.rows == 128 and slot.last_for == (2,)
    assert plan.take() is None
    plan.arrive(1, [1, 0])
    slot = plan.take()
    assert slot.expert_ends == (1, 72) and slot.occupied == 128
    assert slot.fragments[-1] == Fragment(0, 1, 64, 8, 64)
    assert plan.done and plan.take() is None


def test_empty_source_and_errors():
    plan = SlotPlanner(2, 1, capacity=64)
    for s, counts in ((0, [0, 1]), (-1, [1]), (2, [1]), (0, [True]), (0, [-1])):
        with pytest.raises(ValueError):
            plan.arrive(s, counts)
    plan.arrive(0, [0])
    with pytest.raises(ValueError):
        plan.arrive(0, [0])
    assert plan.take().last_for == (0,)
    plan.arrive(1, [0])
    assert plan.take().last_for == (1,)
    assert plan.done
    with pytest.raises(ValueError):
        SlotPlanner(2, 2, 63)


def test_partial_slot_fairness():
    plan = SlotPlanner(1, 4, capacity=6 * 64)
    plan.arrive(0, [5, 6 * 64, 6 * 64, 6 * 64])
    assert [f.rows for f in plan.take().fragments] == [5, 128, 128, 64]


def test_random_schedules_preserve_coverage_and_order():
    rng = random.Random(142)
    for _ in range(240):
        sources = rng.randint(1, 8)
        experts = rng.choice([1, 2, 5, 32, 33, 34])
        tile = rng.choice([1, 4, 16, 64])
        capacity = tile * rng.randint(1, 2 * experts)
        plan = SlotPlanner(sources, experts, capacity, tile)
        seen, consumed, retired = {}, {}, set()
        for rank in rng.sample(range(sources), sources):
            counts = [rng.randint(0, 3 * tile) if rng.random() < 0.6 else 0 for _ in range(experts)]
            plan.arrive(rank, counts)
            seen[rank], consumed[rank] = counts, [0] * experts
            if len(seen) < sources and rng.random() < 0.5:
                continue
            while (slot := plan.take()) is not None:
                assert 0 <= slot.rows <= slot.occupied <= capacity
                assert slot.occupied % tile == 0
                cursor = 0
                for part in slot.fragments:
                    assert part.source in seen and part.source not in retired
                    assert part.rows > 0 and cursor <= part.dst
                    assert consumed[part.source][part.expert] == part.start
                    consumed[part.source][part.expert] += part.rows
                    cursor = part.dst + part.rows
                    assert cursor <= slot.expert_ends[part.expert] <= slot.occupied
                if len(seen) < sources:
                    assert all(end % tile == 0 for end in slot.expert_ends)
                assert not retired.intersection(slot.last_for)
                retired.update(slot.last_for)
                assert retired == {r for r in seen if seen[r] == consumed[r]}
        assert plan.done and seen == consumed


@pytest.mark.parametrize("experts,rows", [(32, 26624), (33, 27456), (34, 28288)])
def test_graph_budget_worst_case_and_fallback(experts, rows):
    def budget(counts, local=0, capacity=rows):
        return slot_budget(
            counts,
            rank=0,
            local_tokens=local,
            capacity=4096,
            topk=6,
            batch_capacity=capacity,
            eager=1,
            num_experts=experts,
        )

    assert budget([0] * 8) is None
    assert budget([1] * 8) is None  # local mismatch
    assert budget(None) is None
    assert budget([0] * 7 + [1]) == (2, 1)
    assert budget([4096] * 8, 4096) is None
    with pytest.raises(ValueError):
        budget([0] * 7 + [2048], capacity=64)
    for total in range(1, 8 * 4096 + 1):
        counts = [min(4096, max(0, total - i * 4096)) for i in range(8)]
        chosen = budget(counts, counts[0])
        tail = (6 * total + 63 * experts + rows - 1) // rows
        if tail + 1 < 8:
            assert chosen == (tail + 1, 1)
        else:
            assert chosen is None


def test_threshold_counts_notifications_including_idle_ranks():
    assert first_live_gate([0] * 5 + [1024, 2048, 4096], 3072) == 7
    assert first_live_gate([0] * 5 + [1024, 2048, 4096], 1) == 6
    assert first_live_gate([4096] * 8, 3072) == 1
    assert first_live_gate([0] * 8, 1) == 8
    with pytest.raises(ValueError):
        first_live_gate([1] * 7, 3072)


@pytest.mark.parametrize("replicas", [1, 2])
def test_layout_and_histogram(replicas):
    width = 32 + replicas
    rows = replica_layout(replicas=replicas)["physical_to_logical_map"]
    mapped = validate_layout(rows, 8)
    for layout, inverse in zip(rows, mapped):
        assert len(layout) == 8 * width and len(set(layout)) == 256
        assert sum(bool(n) for n in inverse) == 8 * replicas
        for expert, replica in enumerate(inverse):
            if replica:
                assert expert == layout[replica - 1] and expert // 32 != (replica - 1) // width
    counts = [[0] * 256 for _ in range(43)]
    counts[0][31] = 100
    assert validate_layout(replica_layout(counts, replicas=replicas)["physical_to_logical_map"], 8)[
        0
    ][31]
    rows[0][32] = rows[0][width + 32]
    with pytest.raises(ValueError):
        validate_layout(rows, 8)
    for bad in ([0], [[-1] * 256] * 43, [[True] * 256] * 43):
        with pytest.raises(ValueError):
            replica_layout(bad)


def test_replica_count_and_uniform_stride():
    for n in (0, True, 1.0, 3):
        with pytest.raises(ValueError):
            replica_layout(replicas=n)
    layout = replica_layout(replicas=1)["physical_to_logical_map"]
    layout[-1] = replica_layout()["physical_to_logical_map"][-1]
    with pytest.raises(ValueError):
        validate_layout(layout, 8)

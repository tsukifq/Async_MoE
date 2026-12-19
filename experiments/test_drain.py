"""Capacity checks for a shortened all-arrived suffix."""

import random
import shutil
from itertools import combinations
from pathlib import Path

import pytest

from async_moe.ep8 import first_live_gate, slot_budget
from async_moe.schedule import SlotPlanner
from experiments.drain import choose_budget, remaining_rows
from experiments.prepare_drain import install_drain


def plan(q, experts, gate=None):
    size = 832 * experts
    budget = slot_budget(
        q,
        rank=0,
        local_tokens=q[0],
        capacity=4096,
        topk=6,
        batch_capacity=size,
        eager=1,
        num_experts=experts,
    )
    first = first_live_gate(q, 3072) if gate is None else gate
    return budget, choose_budget(q, first, budget, experts, size)


@pytest.mark.parametrize("width", [32, 33, 34])
def test_shortened_and_original_queues(width):
    for live, tokens, old, new in (
        (2, 3072, 3, 2),
        (2, 4096, 3, 3),
        (3, 4096, 4, 3),
        (5, 2048, 4, 3),
        (6, 4096, 7, 6),
    ):
        q = (0,) * (8 - live) + (tokens,) * live
        assert plan(q, width) == ((old, 1), (new, 1))
    assert plan((4096,) * 8, width) == (None, None)
    q = (4096,) * 3 + (0,) * 5
    # An idle notice by itself does not guarantee any useful work.
    assert plan(q, width, 1) == ((4, 1), (4, 1))
    for budget in (None, (5, 1), (4, 0), (4, 1, 7)):
        assert choose_budget(q, 6, budget, width, 832 * width) == budget
    for first in (0, 8):
        assert choose_budget(q, first, (4, 1), width, 832 * width) == (4, 1)
    assert choose_budget(q, 6, (4, 1), width, 896 * width) == (4, 1)


@pytest.mark.parametrize("width", [32, 33, 34])
def test_two_rounding_allowances_are_necessary(width):
    q = (0,) * 6 + (4096,) * 2
    cap = 832 * width
    p = SlotPlanner(8, width, cap)
    for rank in range(6):
        p.arrive(rank, [0] * width)
    # 63 rows at every expert. The other routes can land on different GPUs.
    p.arrive(6, [63] * width)
    assert p.take().rows == 0
    tiles = (6 * 4096 - 2 * width) // 64
    last = [2 + 64 * ((tiles + i) // width) for i in range(width)]
    assert sum(last) <= 6 * 4096 and max(last) <= 4096
    p.arrive(7, last)
    a = p.take()
    assert a.occupied == cap and not p.done
    b = p.take()
    assert p.done and a.occupied + b.occupied == remaining_rows(q, 7, width, cap)
    assert plan(q, width)[1] == (3, 1)


@pytest.mark.parametrize("width", [32, 33, 34])
def test_every_source_subset(width):
    # Enumerate the visibility masks, including extra arrivals during polling.
    q = (4000, 0, 71, 2721, 0, 1888, 4020, 32)
    cap = 832 * width
    for gate in range(1, 8):
        old, budget = plan(q, width, gate)
        assert 2 <= budget[0] <= old[0] <= 7
        for size in range(gate, 9):
            for seen in combinations(range(8), size):
                unseen = sum(q[i] for i in range(8) if i not in seen)
                total = 6 * sum(q) + 63 * width
                residual = min(total, max(total - cap, 6 * unseen + 126 * width))
                assert residual // 64 <= (budget[0] - 1) * (cap // 64)


@pytest.mark.parametrize("width", [32, 33, 34])
@pytest.mark.parametrize("mode", ["short", "seven", "short-seven"])
def test_waterfill_under_skew(width, mode):
    rng = random.Random(17)
    cap = width * 832
    shortened = second = 0
    for index in range(256):
        live = rng.randrange(2, 9)
        q = (0,) * (8 - live) + tuple(rng.randrange(1, 4097) for _ in range(live))
        first = first_live_gate(q, 3072)
        old, budget = plan(q, width, first)
        if old is None:
            continue
        budget = choose_budget(q, first, old, width, cap, mode)
        second += int(len(budget) == 3)
        shortened += int(old[0] > budget[0])
        order = rng.sample(range(8), 8)
        p = SlotPlanner(8, width, cap)
        total = 0
        work = []
        seen = rng.randint(first, 8)
        for i, rank in enumerate(order, 1):
            n = q[rank]
            rows = [0] * width
            if index % 3 == 0:
                rows[:6] = [n] * 6
            elif index % 3 == 1:
                # Use nearly the whole input budget and many distinct tails.
                rows = [(6 * n + j) // width for j in range(width)]
            else:
                left = 6 * n
                for j in rng.sample(range(width), width):
                    rows[j] = rng.randint(0, min(left, n))
                    left -= rows[j]
            total += sum(rows)
            p.arrive(rank, rows)
            if i == seen:
                work.append(p.take())
            if len(budget) == 3 and i == max(seen, budget[2]):
                work.append(p.take())
        for _ in range(budget[0] - len(work)):
            work.append(p.take())
        assert p.done
        assert sum(s.rows for s in work if s) == total
        assert sum(s.occupied for s in work[1:] if s) <= remaining_rows(q, first, width, cap)
        if len(budget) == 3:
            assert budget[2] == 7 and first < budget[2] and budget[0] >= 3
            assert sum(s.occupied for s in work[2:] if s) <= remaining_rows(q, first, width, cap, 7)
    assert shortened > 50 if mode != "seven" else shortened == 0
    assert second > 25 if mode != "short" else second == 0


@pytest.mark.parametrize("mode", ["short", "seven", "short-seven"])
def test_patch(tmp_path, mode):
    if not shutil.which("patch"):
        pytest.skip("requires patch")
    base = Path(__file__).resolve().parents[1] / "integrations/sglang/overlay"
    root = tmp_path / "sglang"
    shutil.copytree(base, root)
    install_drain(tmp_path, mode)
    moe = root / "srt/layers/moe"
    for name in ("ep8_drain.py", "deepep_row_service.py"):
        compile((moe / name).read_text(), name, "exec")
    assert f"DRAIN_MODE = {mode!r}" in (moe / "ep8_drain.py").read_text()
    assert ("submit_two_gates" in (moe / "deepep_row_submit_ep8.py").read_text()) == (
        mode != "short"
    )
    assert "slot_budget = choose_budget(" in (moe / "deepep_row_service.py").read_text()
    with pytest.raises(FileExistsError):
        install_drain(tmp_path)


@pytest.mark.parametrize("experts", [32, 33, 34])
def test_compare_with_recorded_work(experts):
    np = pytest.importorskip("numpy")
    from experiments.analyze_drain import analyze

    q = np.array([[0] * 6 + [3072, 3072]])
    masks = np.zeros((1, 43, 8, 8), dtype=int)
    rows = np.zeros_like(masks)
    masks[..., [0, 1, 7]] = [127, 255, 255]
    rows[..., 0] = rows[..., 1] = 2304
    summary = analyze(q, masks, rows, rows, experts)
    assert summary["old_graphs"] == 3 * 43 * 8
    assert summary["omitted_graphs"] == summary["old_empty"] == 43 * 8
    masks[0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="gate"):
        analyze(q, masks, rows, rows, experts)
    masks[..., 0] = 127
    rows[..., 1] = 2240
    rows[..., 7] = 64
    with pytest.raises(ValueError, match="shorter"):
        analyze(q, masks, rows, rows, experts)
    masks[..., 1] = 127
    with pytest.raises(ValueError, match="drain"):
        analyze(q, masks, rows, rows, experts)


@pytest.mark.parametrize("experts, n", [(32, 2847), (33, 2936), (34, 3025)])
def test_rounding_can_remove_two_graphs(experts, n):
    np = pytest.importorskip("numpy")
    from experiments.analyze_drain import analyze

    q = (0,) * 5 + (n,) * 3
    assert plan(q, experts) == ((4, 1), (2, 1))
    assert remaining_rows(q, 7, experts, experts * 832) == experts * 832
    masks = np.zeros((1, 43, 8, 8), dtype=int)
    masks[..., [0, 1, 2, 7]] = [127, 255, 255, 255]
    rows = np.zeros_like(masks)
    rows[:, :, 0, 0] = experts * 832
    rows[:, :, 0, 1] = 18 * n - experts * 832
    report = analyze([q], masks, rows, (rows + 63) // 64 * 64, experts)
    assert report["shortened_forwards"] == 1
    assert report["omitted_graphs"] == 2 * 43 * 8


def test_counts_only():
    pytest.importorskip("numpy")
    from experiments.analyze_drain import estimate

    q = [[0] * 6 + [3072] * 2, [0] * 7 + [4096], [4096] * 8]
    assert estimate(q, 32) == {
        "multi_forwards": 2,
        "shortened_forwards": 1,
        "old_graphs": 11 * 43 * 8,
        "new_graphs": 10 * 43 * 8,
        "omitted_graphs": 43 * 8,
    }
    with pytest.raises(ValueError):
        estimate([[0] * 8], 34)
    with pytest.raises(ValueError):
        estimate([[4097] * 8], 34)


def test_seven_wait_and_shortening_interact():
    from experiments.drain import seven_gate

    assert seven_gate([4096] * 8) is None
    assert seven_gate([0] * 6 + [3072] * 2) is None
    assert seven_gate([0] * 5 + [4096] * 3) == (6, 7, 8, 8)
    assert seven_gate([0] * 5 + [4096] * 3, compact=True) is None
    assert seven_gate([2048] * 8, compact=True) == (2, 7, 8, 8)
    with pytest.raises(ValueError):
        choose_budget((4096,) * 8, 1, None, 34, 28288, "invalid")

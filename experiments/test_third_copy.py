"""Independent split, eviction, publication and routing checks for CPU replay."""

import shutil

import pytest

np = pytest.importorskip("numpy")

from experiments import third_copy
from experiments.policy_replay import logical_counts
from experiments.replay import run
from experiments.test_placement import setup_experts
from experiments.test_replay import example

compiler = pytest.mark.skipif(shutil.which("c++") is None, reason="C++17 required")


def pending(experts, rank, slot, n):
    experts[..., rank, slot, :] = [n, n, ((n + 63) // 64) * 64]


def test_ideal_splits_match_brute_force_and_round_eviction_after_merge():
    x, table = setup_experts()
    pending(x, 0, 0, 89)
    pending(x, 1, 32, 52)
    pending(x, 0, 5, 1)
    pending(x, 1, 1, 34)
    pending(x, 2, 32, 30)  # victim 32, 30 + 34 fits in one tile on rank 1
    two, three = third_copy.split_cost(x, table)

    def tiles(n):
        return (n + 63) // 64

    ab = min(max(1 + tiles(i), 1 + tiles(141 - i), 1) for i in range(142))
    abc = min(
        max(1 + tiles(i), 1 + tiles(j), tiles(141 - i - j))
        for i in range(142)
        for j in range(142 - i)
    )
    assert two[0, 0, 2] == ab == 3
    assert three[0, 0, 2, 4] == abc == 2
    pending(x, 2, 32, 31)  # eviction now pushes rank 1 over the tile boundary
    _, three = third_copy.split_cost(x, table)
    assert three[0, 0, 2, 4] == 2
    pending(x, 2, 32, 95)
    _, three = third_copy.split_cost(x, table)
    assert three[0, 0, 2, 4] == 3


def test_do_not_pay_for_a_better_two_way_split_and_bound_transactions():
    x, table = setup_experts(layers=43)
    pending(x, 0, 0, 128)
    assert not third_copy.propose(x, table, transfer=0, publication=0)
    pending(x, 0, 0, 64 * 60)
    # The sending rank can transfer four weights. Ideal 30 -> 20 tiles.
    moves = third_copy.propose(x, table, transfer=4, publication=23)
    assert len(moves) == len({m[0] for m in moves}) == 4
    for layer, dest, slot, old, new in moves:
        assert new == 0 and dest not in (0, 1)
        assert old == table[layer, dest, slot - 32]
    assert not third_copy.propose(x, table, transfer=4, publication=24)
    assert not third_copy.propose(x, table, transfer=10, publication=0)


def test_publication_uses_all_eight_budgets_without_exceeding_them():
    x, table = setup_experts(layers=43)
    for layer in range(43):
        source = layer % 8
        pending(x[:, layer], source, 0, 64 * 60)
        # Give each owner a different unique best third receiver. Under
        # ties the greedy selector is allowed to leave slots unfilled.
        for offset in range(3, 8):
            pending(x[:, layer], (source + offset) % 8, 3, 64 * 10)
    moves = third_copy.propose(x, table)
    assert len(moves) == 32
    for col in ([m[1] for m in moves], [m[-1] // 32 for m in moves]):
        assert np.bincount(col, minlength=8).tolist() == [4] * 8


@compiler
def test_three_way_permutation_is_opt_in_and_preserves_logical_hits():
    data = example([[128, 2] + [0] * 6])
    copies = data["layout"][None, ..., 32:].copy()
    base = run(**data)
    replay = run(**data, copies=copies, third=True)
    for name, values in vars(base).items():
        np.testing.assert_array_equal(values, getattr(replay, name))
    hits = logical_counts(base.experts, copies)
    copies[0, 0, 2, 0] = 0
    with pytest.raises(ValueError, match="Only one"):
        run(**data, copies=copies)
    with pytest.raises(ValueError, match="two-way"):
        run(**data, copies=copies, third=True, compact=True)
    trial = run(**data, copies=copies, third=True)
    assert trial.experts[0, 0, 1:3, 32, 0].tolist() == [51, 79]
    np.testing.assert_array_equal(hits, logical_counts(trial.experts, copies))
    assert hits[0, 0, 0] == 130
    for rank, col, value in [(3, 0, 0), (3, 1, 1), (2, 1, 0), (0, 1, 0)]:
        invalid = copies.copy()
        invalid[0, 0, rank, col] = value
        with pytest.raises(ValueError):
            run(**data, copies=invalid, third=True)
    data["layout"][..., 32:] = copies[0]
    with pytest.raises(ValueError, match="Only one"):
        run(**data, third=True)


@compiler
def test_prefix_only_decision_with_publication_delay_and_pass_reset(monkeypatch):
    data = example([[32, 2] + [0] * 6] * 11)
    data["starts"] = [0, 5, 10]
    seen = []

    def choose(experts, table, **kwargs):
        seen.append(experts.copy())
        return ((0, 2, 32, 32, 0),)

    monkeypatch.setattr(third_copy, "propose", choose)
    out = third_copy.compare(data, data["layout"][..., 32:], prefix=2, delay=1)
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0], seen[1])
    assert seen[0].shape[0] == 2
    assert [t for t, moves in out["plans"] if moves] == [3, 8]
    assert out["scored_multi"] == 4
    assert out["scored_direct"] == 0
    assert out["transfers"] == 2 and out["weight_bytes"] == 2 * 25171968
    assert out["two"]["moved"] == out["three"]["moved"]
    assert out["two"]["visits"] < out["three"]["visits"]


@compiler
def test_no_moves_still_scores_matched_suffix_and_direct_work():
    data = example([[8, 2] + [0] * 6] * 5 + [[8] + [0] * 7])
    out = third_copy.compare(data, data["layout"][..., 32:], prefix=2)
    assert out["plans"] == [(4, ())]
    assert out["scored_direct"] == out["scored_multi"] == 1
    assert out["direct_three"] == out["direct_two"]
    assert out["three"] == out["two"]
    assert out["direct_three"]["remaining_peak"] == 0

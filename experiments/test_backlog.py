import pytest

np = pytest.importorskip("numpy")

from experiments.backlog import evaluate, signals


def test_history_is_causal_and_resets():
    rows = np.array([[[64, 0]], [[0, 128]], [[64, 64]], [[0, 64]]])
    result = signals(rows, [0, 3])
    np.testing.assert_array_equal(result["equal"][:, 0], [[0, 0], [1, 0], [0.25, 0.75], [0, 0]])
    rows[2] = 0
    np.testing.assert_array_equal(result["equal"], signals(rows, [0, 3])["equal"])


def test_score_ties_and_pass_boundaries():
    rows = [[[64, 64]], [[0, 128]], [[64, 0]], [[64, 0]]]
    gap = [[[2, 0]], [[1, 2]], [[0, 1]], [[1, 1]]]
    score = evaluate(rows, gap, [0, 2], [[[0, 1]]])
    assert score["steps"] == score["points"] == 2
    assert score["duration"]["edges"] == 1
    assert score["duration"]["equal"] == 0.5
    assert score["rows"]["equal"] == 0.75


def test_skip_unobserved_steps_and_invalid_pairs():
    rows = [[[0, 64]], [[0, 0]], [[64, 0]]]
    score = evaluate(rows, rows, [0], [[[0, 1]]])
    assert score["points"] == 0
    assert score["duration"]["equal"] is None
    with pytest.raises(ValueError):
        evaluate(rows, rows, [0, 0], [[[0, 1]]])
    with pytest.raises(ValueError):
        evaluate(rows, rows, [0], [[[-1, 1]]])

"""Retirement details must agree with the current graph tags and tile fields."""

import pytest

np = pytest.importorskip("numpy")

from experiments.retirement import decode


def sample():
    tags = np.zeros((43, 8), np.int64)
    tags[:] = np.arange(1, 44)[:, None] << 16
    rows = np.zeros((43, 8, 34), np.int16)
    rows[:, 0, 0] = -64
    rows[:, 1, 0] = 64
    rows[:, 7, 0] = 1
    rows[:, 7, 33] = 130
    tags[:, 1] += 1
    tags[:, 7] += 4
    return tags, rows


def test_skipped_or_early_rows_cannot_leak_into_late_expert_counts():
    tags, rows = sample()
    tags[:, 3] = 0
    rows[:, 3] = -32768  # stale memory must be ignored
    values = decode(tags, rows, 1)
    assert values.shape == (43, 34, 3)
    assert values[0, 0].tolist() == [129, 65, 128]
    assert values[-1, -1].tolist() == [130, 130, 192]
    assert not values[:, 1:33].any()
    assert decode(tags, rows, 2) is None
    with pytest.raises(ValueError):
        decode(tags, rows.astype(np.int32), 1)


def test_reject_corrupt_sign_alignment_capacity_or_totals():
    tags, rows = sample()
    rows[0, 7, 2] = -1
    assert decode(tags, rows, 1) is None
    tags, rows = sample()
    rows[0, 1, 0] = 63
    assert decode(tags, rows, 1) is None
    tags, rows = sample()
    rows[0, 0, 0] = -28289
    assert decode(tags, rows, 1) is None
    rows[0, 0, 0] = -28288
    assert decode(tags, rows, 1) is not None
    tags[-1, -1] -= 1
    assert decode(tags, rows, 1) is None

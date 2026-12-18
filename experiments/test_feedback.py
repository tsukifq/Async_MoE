"""Feedback generation, masking, timing and fallback without a GPU."""

import pytest

np = pytest.importorskip("numpy")

from experiments import feedback as fb


def entries(step):
    generation = (step - 1) * 43 + np.arange(1, 44)
    slots = (generation[:, None] << 16) + np.arange(8)
    return slots


def messages(submitted=3, lag=2):
    return [[submitted, 1, submitted - lag + 1, *([r] * 43)] for r in range(8)]


def test_retirement_ignores_old_slots_and_checks_the_last_graph():
    slots = entries(3)
    slots[0, 2:7] = entries(1)[0, 2:7]
    assert fb.unpack(slots, 3) == (8, *([28] * 42))
    assert fb.unpack(slots, 4) is None
    slots[4, 7] += 1 << 16
    assert fb.unpack(slots, 3) is None
    slots = entries(1)
    slots[4, 7] += 443
    assert fb.unpack(slots, 1) is None


def test_no_partial_feedback_or_cross_forward_merge():
    history = fb.History()
    for index, value in [(0, 2), (2, 0), (2, 1), (3, -1), (3, 4096)]:
        msg = messages()
        msg[2][index] = value
        assert history.update(msg, 32, 2) == fb.NO_BIAS
    assert history.update(messages()[:-1], 32, 2) == fb.NO_BIAS
    assert history.update(messages(), 32, 1) == fb.NO_BIAS
    assert history.accepted == 0
    assert not history.seen.any()
    assert history.update(messages(), 32, 2) != fb.NO_BIAS
    assert history.update(messages(), 32, 2) == fb.NO_BIAS
    assert history.accepted == 1


def test_bias_uses_equal_weight_and_keeps_empty_layers_neutral():
    h = fb.History()
    first = [[1, 1, 1, 0, *([int(r == 0)] * 42)] for r in range(8)]
    result = h.update(first, 32, 1)
    assert result[0] == fb.SENTINEL
    assert result[1] & 127 == 64
    assert result[1] >> 7 & 127 == 0
    second = [[2, 1, 2, 0, *([1] * 42)] for _ in range(8)]
    word = h.update(second, 32, 1)[1]
    # 0.5 * (1/8 + 1/16) maps to -8 for the last rank.
    assert word >> 49 & 127 == 24
    assert word & 127 == 64
    assert h.seen[0, 0] == 0
    assert h.seen[1, 0] == 2
    assert fb.History().update(first, 0, 1) == fb.NO_BIAS


def test_observer_only_reads_ready_cpu_memory_and_can_use_an_older_forward():
    class Event:
        def __init__(self, ready):
            self.ready = ready

        def query(self):
            return self.ready

    observer = fb.Observer.__new__(fb.Observer)
    observer.events = [Event(True), Event(False), Event(False), Event(False)]
    observer.tags = [1, 2, 0, 0]
    observer.submitted = 2
    observer.array = [entries(1)]  # no host view is available yet for step 2
    assert observer.message(1) == (2, 0, 0, *([0] * 43))
    assert observer.message(2) == (2, 0, 1, *([28] * 43))
    observer.tags[0] = 5
    assert observer.message(2)[2] == 0


def test_delayed_history_counts_only_matched_samples(monkeypatch):
    history = fb.History()
    monkeypatch.setattr(fb, "_history", history)
    monkeypatch.setattr(fb, "GAIN", 32)
    msg = messages()
    msg[5][1] = 0
    assert fb.collect(msg, [0] * 8) == fb.NO_BIAS
    assert fb.collect(msg, [1, -1] * 4) == fb.NO_BIAS
    assert history.queries == 0
    assert fb.collect(msg, [1] + [0] * 7) == fb.NO_BIAS
    assert (history.queries, history.available, history.accepted) == (1, 0, 1)
    assert fb.collect(msg, [1] * 8) == fb.NO_BIAS
    assert history.queries == 1
    assert fb.collect(messages(4), [1] * 8) != fb.NO_BIAS
    assert (history.queries, history.available, history.accepted) == (2, 1, 2)
    assert (history.multi, history.matched_multi) == (1, 1)
    lost = messages(5)
    lost[-1][2] = 0
    assert fb.collect(lost, [1] * 8) == fb.NO_BIAS
    assert fb.collect(messages(5), [1] * 8) == fb.NO_BIAS
    assert fb.collect(messages(4), [1] * 8) == fb.NO_BIAS
    assert (history.multi, history.matched_multi) == (2, 1)
    assert history.accepted == 2

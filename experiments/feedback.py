"""Optional EP8 feedback data path for a single 43-layer prefill service.

All ranks use the same fixed-width DP metadata. No polling loop, additional
collective or synchronization on the dispatch stream. SGLang imports a private
copy with the chosen constants in the experimental runtime only.
"""

import logging

import numpy as np

LAYERS = 43
RANKS = 8
DEPTH = 4
# A message contains the submitted forward number, whether its copy is
# ready, the selected sample number, then 43 tile counts.
WIDTH = 3 + LAYERS
EMPTY = (0,) * WIDTH
SENTINEL = 1 << 60
NO_BIAS = (SENTINEL,) * LAYERS
SHIFTS = np.arange(RANKS, dtype=np.int64) * 7
_LOG = logging.getLogger(__name__)


def unpack(slots, step):
    """Discard old, skipped or mismatched slots. Graph 7 certifies each layer."""
    tags = np.arange((step - 1) * LAYERS + 1, step * LAYERS + 1, dtype=np.int64)
    matches = (slots >> 16) == tags[:, None]
    if not matches[:, -1].all():
        return None
    counts = np.where(matches, slots & 65535, 0)
    if (counts > 442).any():
        return None
    return tuple(counts.sum(-1).tolist())


class Observer:
    """One pinned asynchronous copy per forward on the existing drain stream."""

    def __init__(self, device):
        import torch

        self.device = torch.zeros((DEPTH, LAYERS, RANKS), dtype=torch.int64, device=device)
        self.host = torch.empty_like(self.device, device="cpu", pin_memory=True)
        self.array = self.host.numpy()
        self.events = [torch.cuda.Event() for _ in range(DEPTH)]
        self.tags = [0] * DEPTH
        self.submitted = 0

    def stage(self, generation, drain, direct):
        import torch

        if generation < LAYERS or generation % LAYERS:
            return
        step = self.submitted = generation // LAYERS
        i = (step - 1) % DEPTH
        # Never recycle a pinned destination that is still in use.
        if direct or (self.tags[i] and not self.events[i].query()):
            return
        # Called after epoch_drained is recorded on this same stream. The
        # next bank reuse is ordered through later drain events. Four full
        # forwards separate two writes of the same device slot.
        with torch.cuda.stream(drain):
            self.host[i].copy_(self.device[i], non_blocking=True)
            self.events[i].record(drain)
        self.tags[i] = step

    def available(self, step):
        i = (step - 1) % DEPTH
        return step > 0 and self.tags[i] == step and self.events[i].query()

    def message(self, lag):
        last = self.submitted
        fresh = int(self.available(last))
        step = last - lag + 1
        if self.available(step):
            rows = unpack(self.array[(step - 1) % DEPTH], step)
            if rows is not None:
                return (last, fresh, step, *rows)
        return (last, fresh, 0, *EMPTY[3:])


class History:
    """Fold complete, unique samples only. Never join different generations."""

    def __init__(self):
        self.running = np.zeros((LAYERS, RANKS))
        self.seen = np.zeros((LAYERS, 1), np.int64)
        self.previous = 0
        self.last_observed = 0
        self.queries = self.available = self.accepted = 0
        self.multi = self.matched_multi = 0

    def update(self, messages, gain, lag):
        if len(messages) != RANKS or any(len(row) != WIDTH for row in messages):
            return NO_BIAS
        submitted, _, step = messages[0][:3]
        if submitted < lag or any(row[0] != submitted for row in messages):
            return NO_BIAS
        if self.last_observed != submitted:
            self.last_observed = submitted
            self.queries += 1
            self.available += int(all(row[1] == 1 for row in messages))
        if (
            step != submitted - lag + 1
            or step <= self.previous
            or any(row[2] != step for row in messages)
        ):
            return NO_BIAS
        samples = np.asarray(messages, np.int64)[:, 3:].T
        if (samples < 0).any() or (samples > 8 * 442).any():
            return NO_BIAS
        self.previous = step
        self.accepted += 1
        mass = samples.sum(1, keepdims=True)
        shares = samples / np.maximum(1, mass)
        self.seen += mass > 0
        self.running += shares
        estimate = (shares + self.running / np.maximum(1, self.seen)) * 0.5
        values = gain * np.clip(RANKS * estimate - 1, -1, 1)
        bias = (np.sign(values) * np.floor(np.abs(values) + 0.5)).astype(np.int64)
        # Negative and positive biases fit in 7 bits after adding gain.
        # A constant offset cancels between the two candidate receivers.
        packed = np.where(mass > 0, bias + gain, 0)
        return tuple(((packed << SHIFTS).sum(1) | SENTINEL).tolist())


_observer = None
_history = History()


def attach(device):
    global _observer, _history
    _observer = Observer(device)
    _history = History()
    return _observer


def local_message():
    return EMPTY if _observer is None else _observer.message(LAG)


def collect(messages, counts):
    if len(counts) != RANKS or any(n < 0 for n in counts) or not any(counts):
        return NO_BIAS
    # A multi-source sample can arrive during a single-source forward.
    # Include it in the history for future steps, keeping this one direct.
    if len(messages) and len(messages[0]) and messages[0][0] <= _history.last_observed:
        return NO_BIAS
    before = _history.queries
    accepted = _history.accepted
    result = _history.update(messages, GAIN, LAG)
    multi = sum(n > 0 for n in counts) > 1
    if before == _history.queries:
        return NO_BIAS
    if multi:
        _history.multi += 1
        _history.matched_multi += int(_history.accepted != accepted)
    if _history.queries % 64 == 0:
        _LOG.info(
            "EP8 feedback gain=%d lag=%d queries=%d latest_ready=%d accepted=%d "
            "multi=%d matched_multi=%d",
            GAIN,
            LAG,
            _history.queries,
            _history.available,
            _history.accepted,
            _history.multi,
            _history.matched_multi,
        )
    return result if multi else NO_BIAS


# The preparation command replaces these constants in its private copy.
GAIN = 0
LAG = 2


def detach(observer):
    global _observer
    if _observer is observer:
        _observer = None

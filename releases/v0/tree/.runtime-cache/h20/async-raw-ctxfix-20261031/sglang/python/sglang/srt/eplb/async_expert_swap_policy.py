"""Pure deterministic, no-replica placement policy for async attention tails."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SwapPair:
    source: int
    source_slot: int
    target: int
    target_slot: int


def validate_layout(layout):
    if len(layout) != 43 or any(sorted(row) != list(range(256)) for row in layout):
        raise ValueError("Expected 43 permutations of 256 experts (EP8, 32 per rank)")


def attention_proxy_twice(mode, query_lens, prefix_lens):
    if mode == "IDLE":
        return -1
    if mode != "EXTEND":
        return -2
    if query_lens is None or prefix_lens is None or len(query_lens) != len(prefix_lens):
        raise ValueError("Missing pre-padding CPU attention lengths")
    if any(q < 0 or p < 0 for q, p in zip(query_lens, prefix_lens)):
        raise ValueError("Negative attention length")
    return sum(int(q) * (2 * int(p) + int(q)) for q, p in zip(query_lens, prefix_lens))


class SwapPolicy:
    def __init__(self, base, weights, k):
        validate_layout(base)
        if k not in (1, 2, 4):
            raise ValueError("Swap K must be 1, 2, or 4")
        if len(weights) != 43 or any(len(row) != 256 for row in weights):
            raise ValueError("Training weights must be 43 x 256 logical-expert tiles")
        if any(not math.isfinite(w) or w < 0 for row in weights for w in row):
            raise ValueError("Training weights must be finite and nonnegative")
        self.base = tuple(tuple(row) for row in base)
        self.weights = weights
        self.k = k
        self.straggler = None
        self.targets = ()
        self.layout = self.base
        self.pairs = tuple(() for _ in range(43))
        self.epoch = 0

    def propose(self, proxies):
        if len(proxies) != 8:
            raise ValueError("All eight DP proxies are required")
        if max(proxies) < 0:
            return None
        source = max(range(8), key=lambda rank: (proxies[rank], -rank))
        if source == self.straggler:
            return None  # Targets are fixed for this entire straggler segment.
        targets = tuple(r for r in sorted(range(8), key=lambda r: (proxies[r], r))
                        if r != source)[:self.k]
        layout = [list(row) for row in self.base]
        pairs = []
        for layer, (row, weights) in enumerate(zip(self.base, self.weights)):
            hot_slots = sorted(range(32), key=lambda i: -weights[row[source * 32 + i]])[:self.k]
            layer_pairs = []
            for i, target in zip(hot_slots, targets):
                j = min(range(32), key=lambda slot: weights[row[target * 32 + slot]])
                a, b = source * 32 + i, target * 32 + j
                layout[layer][a], layout[layer][b] = row[b], row[a]
                layer_pairs.append(SwapPair(source, i, target, j))
            pairs.append(tuple(layer_pairs))
        validate_layout(layout)
        return source, targets, tuple(tuple(row) for row in layout), tuple(pairs)

    def commit(self, proposal):
        self.straggler, self.targets, self.layout, self.pairs = proposal
        self.epoch += 1

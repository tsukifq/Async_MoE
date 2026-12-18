"""CPU reference for planning on one receiver, given only visible sources.

The EP8 fast path runs the equivalent selection in Triton. It never copies
per-expert counts to the host to execute this reference.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fragment:
    source: int
    expert: int
    start: int  # within the source's rows for this expert
    rows: int
    dst: int  # within the slot's expert-major GEMM input


@dataclass(frozen=True)
class Slot:
    fragments: tuple[Fragment, ...]
    expert_ends: tuple[int, ...]  # exclusive ends before alignment padding
    occupied: int  # rows including padding
    last_for: tuple[int, ...]  # sources with no work left after this slot

    @property
    def rows(self) -> int:
        return sum(part.rows for part in self.fragments)


def _waterfill(tiles: list[int], budget: int) -> list[int]:
    """Maximize the common tile allowance, then use expert order for ties."""
    if sum(tiles) <= budget:
        return tiles
    low, high = 0, budget + 1
    while low + 1 < high:
        mid = (low + high) // 2
        if sum(min(n, mid) for n in tiles) <= budget:
            low = mid
        else:
            high = mid
    taken = [min(n, low) for n in tiles]
    left = budget - sum(taken)
    for i, n in enumerate(tiles):
        if left and n > taken[i]:
            taken[i] += 1
            left -= 1
    return taken


class SlotPlanner:
    """Feed arrivals one at a time and choose when to request a bounded slot.

    Before the last source, each selected expert has only complete tiles.
    After it, partial tiles are allowed. Subsequent calls drain overflow.
    'last_for' describes a dependency, not a GPU completion notification.
    """

    def __init__(self, sources: int, experts: int, capacity: int, tile: int = 64):
        if any(type(v) is not int or v <= 0 for v in (sources, experts, capacity, tile)):
            raise ValueError("All dimensions must be positive integers")
        if capacity % tile:
            raise ValueError("Slot capacity must be a multiple of the tile size")
        self.sources, self.experts = sources, experts
        self.capacity, self.tile = capacity, tile
        self._counts: dict[int, tuple[int, ...]] = {}
        self._used: dict[int, list[int]] = {}
        self._retired: set[int] = set()

    def arrive(self, source: int, counts) -> None:
        """Publish this source's row counts in local expert order, even if empty."""
        if type(source) is not int or not 0 <= source < self.sources or source in self._counts:
            raise ValueError("Invalid or duplicate source")
        counts = tuple(counts)
        if len(counts) != self.experts or any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("Expected a nonnegative integer per local expert")
        self._counts[source] = counts
        self._used[source] = [0] * self.experts

    @property
    def done(self) -> bool:
        return len(self._retired) == self.sources

    def take(self) -> Slot | None:
        """Plan one slot, or return None if no rows or completions are available."""
        tail = len(self._counts) == self.sources
        pending = [
            sum(c[e] - self._used[s][e] for s, c in self._counts.items())
            for e in range(self.experts)
        ]
        pad = self.tile - 1 if tail else 0
        limits = _waterfill([(n + pad) // self.tile for n in pending], self.capacity // self.tile)
        fragments, ends = [], []
        dst = 0
        for e, tiles in enumerate(limits):
            remaining = min(pending[e], tiles * self.tile)
            start = dst
            for s, counts in self._counts.items():
                if not remaining:
                    break
                offset = self._used[s][e]
                rows = min(counts[e] - offset, remaining)
                if rows:
                    fragments.append(Fragment(s, e, offset, rows, dst))
                    self._used[s][e] += rows
                    dst += rows
                    remaining -= rows
            ends.append(dst)
            dst = start + tiles * self.tile
        last = tuple(
            s
            for s, counts in self._counts.items()
            if s not in self._retired and tuple(self._used[s]) == counts
        )
        self._retired.update(last)
        if not fragments and not last:
            return None
        return Slot(tuple(fragments), tuple(ends), dst, last)

"""Reference contract for source-local streaming generation reuse.

The CUDA implementation owns one dispatch ingress slot per
``(source, destination)`` lane.  Reusing that slot is safe only after the
matching destination has acknowledged the previous generation.  Credits are
therefore tracked per lane: an unrelated slow source must not hold back a
source whose own destination acknowledgements have arrived.

This module is CPU-only.  It makes the generation and ABA rules executable so
the device protocol can be tested without pretending that ordering tests are
GPU performance measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .layer import LayerLaneTimeline
from .protocol import ProtocolError


class IngressAckPolicy(str, Enum):
    """When a destination publishes dispatch-ingress reuse credit."""

    DESTINATION_DRAIN = "destination_drain"
    PER_SOURCE_LANE = "per_source_lane"
    PER_SOURCE_PACK = "per_source_pack"


class CrossGenerationPackPolicy(str, Enum):
    """How destination packing work from consecutive generations is queued."""

    SHARED_GENERATION_GRID = "shared_generation_grid"
    PER_SOURCE_STREAM = "per_source_stream"


@dataclass(frozen=True, slots=True)
class IngressReuseTimeline:
    """Safe ingress-reuse time for one source after one generation."""

    source_rank: int
    destination_ack_us: tuple[int, ...]
    source_reuse_ready_us: int


@dataclass(frozen=True, slots=True)
class GenerationLanePackWork:
    source_rank: int
    generation: int
    payload_ready_us: int
    pack_duration_us: int

    def __post_init__(self) -> None:
        if self.source_rank < 0 or self.generation <= 0:
            raise ValueError(
                "source rank must be non-negative and generation positive"
            )
        if self.payload_ready_us < 0 or self.pack_duration_us < 0:
            raise ValueError("pack timestamps and durations must be non-negative")


@dataclass(frozen=True, slots=True)
class GenerationLanePackTimeline:
    source_rank: int
    generation: int
    payload_ready_us: int
    pack_start_us: int
    pack_done_us: int


def simulate_cross_generation_pack(
    work: Iterable[GenerationLanePackWork],
    policy: CrossGenerationPackPolicy,
) -> tuple[GenerationLanePackTimeline, ...]:
    """Model the grid-completion head-of-line boundary between generations.

    A shared CUDA stream submits one multi-CTA grid per generation. Every CTA
    may independently wait for its source payload, but generation ``g+1``
    cannot launch until every CTA in grid ``g`` exits. Per-source streams keep
    only the necessary same-source FIFO dependency.
    """

    items = list(work)
    if not items:
        raise ValueError("at least one generation lane is required")
    keys = {(item.source_rank, item.generation) for item in items}
    if len(keys) != len(items):
        raise ValueError("source/generation pack work must be unique")
    sources = sorted({item.source_rank for item in items})
    generations = sorted({item.generation for item in items})
    expected = {
        (source, generation)
        for source in sources
        for generation in generations
    }
    if keys != expected:
        raise ValueError("pack work must form a complete source/generation matrix")
    if generations != list(range(generations[0], generations[-1] + 1)):
        raise ValueError("pack generations must be contiguous")

    result: dict[tuple[int, int], GenerationLanePackTimeline] = {}
    if policy is CrossGenerationPackPolicy.SHARED_GENERATION_GRID:
        grid_cursor = 0
        for generation in generations:
            generation_done = grid_cursor
            for item in items:
                if item.generation != generation:
                    continue
                start = max(grid_cursor, item.payload_ready_us)
                done = start + item.pack_duration_us
                result[(item.source_rank, generation)] = GenerationLanePackTimeline(
                    item.source_rank, generation, item.payload_ready_us, start, done
                )
                generation_done = max(generation_done, done)
            grid_cursor = generation_done
    elif policy is CrossGenerationPackPolicy.PER_SOURCE_STREAM:
        for source in sources:
            source_cursor = 0
            for item in sorted(
                (item for item in items if item.source_rank == source),
                key=lambda item: item.generation,
            ):
                start = max(source_cursor, item.payload_ready_us)
                done = start + item.pack_duration_us
                result[(source, item.generation)] = GenerationLanePackTimeline(
                    source, item.generation, item.payload_ready_us, start, done
                )
                source_cursor = done
    else:  # pragma: no cover - Enum construction normally rejects this.
        raise ValueError(f"unsupported cross-generation pack policy {policy!r}")
    return tuple(result[(item.source_rank, item.generation)] for item in items)


def ingress_reuse_timeline(
    timelines: Iterable[LayerLaneTimeline],
    policy: IngressAckPolicy,
) -> tuple[IngressReuseTimeline, ...]:
    """Calculate reuse readiness under batched or per-source acknowledgements.

    ``PER_SOURCE_LANE`` models the first safe CUDA milestone, which publishes
    after the lane return. ``PER_SOURCE_PACK`` models generation-owned packed
    control: once packing has snapshotted every later input, the single-slot
    ingress can be reused before GEMM and return. ``DESTINATION_DRAIN`` models
    the older behavior where a destination withheld every ACK until all source
    lanes returned.
    """

    items = list(timelines)
    if not items:
        raise ValueError("at least one source/destination timeline is required")
    keys = {(item.source_rank, item.destination_rank) for item in items}
    if len(keys) != len(items):
        raise ValueError("source/destination timelines must be unique")

    sources = sorted({item.source_rank for item in items})
    destinations = sorted({item.destination_rank for item in items})
    expected = {
        (source, destination)
        for source in sources
        for destination in destinations
    }
    if keys != expected:
        raise ValueError("timelines must form a complete source/destination matrix")

    return_done = {
        (item.source_rank, item.destination_rank): item.return_done_us
        for item in items
    }
    pack_done = {
        (item.source_rank, item.destination_rank): item.pack_done_us
        for item in items
    }
    destination_drain = {
        destination: max(
            return_done[(source, destination)] for source in sources
        )
        for destination in destinations
    }

    results = []
    for source in sources:
        if policy is IngressAckPolicy.PER_SOURCE_LANE:
            ack_times = tuple(
                return_done[(source, destination)] for destination in destinations
            )
        elif policy is IngressAckPolicy.PER_SOURCE_PACK:
            ack_times = tuple(
                pack_done[(source, destination)]
                for destination in destinations
            )
        elif policy is IngressAckPolicy.DESTINATION_DRAIN:
            ack_times = tuple(
                destination_drain[destination] for destination in destinations
            )
        else:  # pragma: no cover - Enum construction normally rejects this.
            raise ValueError(f"unsupported ingress ACK policy {policy!r}")
        results.append(
            IngressReuseTimeline(
                source_rank=source,
                destination_ack_us=ack_times,
                source_reuse_ready_us=max(ack_times),
            )
        )
    return tuple(results)


class IngressGenerationCredits:
    """Generation-tagged per-lane credit tracker with stale-ACK rejection."""

    def __init__(self, num_sources: int, num_destinations: int) -> None:
        if num_sources <= 0 or num_destinations <= 0:
            raise ValueError("source and destination counts must be positive")
        self.num_sources = num_sources
        self.num_destinations = num_destinations
        self._issued_generation = [0] * num_sources
        self._ack_generation = [
            [0] * num_destinations for _ in range(num_sources)
        ]

    def _check_source(self, source_rank: int) -> None:
        if not 0 <= source_rank < self.num_sources:
            raise ValueError("source rank is out of range")

    def _check_destination(self, destination_rank: int) -> None:
        if not 0 <= destination_rank < self.num_destinations:
            raise ValueError("destination rank is out of range")

    def can_issue(self, source_rank: int, generation: int) -> bool:
        """Return whether ``source_rank`` may reserve its next ingress epoch."""

        self._check_source(source_rank)
        if generation != self._issued_generation[source_rank] + 1:
            return False
        previous = generation - 1
        return previous == 0 or all(
            ack == previous for ack in self._ack_generation[source_rank]
        )

    def issue(self, source_rank: int, generation: int) -> None:
        """Reserve the next generation after all matching lane credits arrive."""

        self._check_source(source_rank)
        expected = self._issued_generation[source_rank] + 1
        if generation != expected:
            raise ProtocolError(
                f"source {source_rank} expected generation {expected}, got {generation}"
            )
        if not self.can_issue(source_rank, generation):
            previous = generation - 1
            missing = [
                destination
                for destination, ack in enumerate(
                    self._ack_generation[source_rank]
                )
                if ack != previous
            ]
            raise ProtocolError(
                f"source {source_rank} cannot reuse generation {previous}; "
                f"missing destination ACKs {missing}"
            )
        self._issued_generation[source_rank] = generation

    def acknowledge(
        self, source_rank: int, destination_rank: int, generation: int
    ) -> None:
        """Publish exactly the next ACK for one source/destination lane."""

        self._check_source(source_rank)
        self._check_destination(destination_rank)
        issued = self._issued_generation[source_rank]
        current = self._ack_generation[source_rank][destination_rank]
        if generation > issued:
            raise ProtocolError(
                f"future ACK generation {generation} exceeds issued {issued}"
            )
        if generation != current + 1:
            raise ProtocolError(
                f"lane {source_rank}->{destination_rank} expected ACK "
                f"generation {current + 1}, got {generation}"
            )
        self._ack_generation[source_rank][destination_rank] = generation

    def acknowledged_generation(
        self, source_rank: int, destination_rank: int
    ) -> int:
        self._check_source(source_rank)
        self._check_destination(destination_rank)
        return self._ack_generation[source_rank][destination_rank]

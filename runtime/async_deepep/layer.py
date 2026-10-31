"""Reference contract for one fully asynchronous inference MoE layer.

The CUDA data plane is allowed to complete source ranks independently.  A
source may leave the layer after all routes originating from that source have
returned and been combined.  Reusing the epoch slot is a separate operation:
it requires every source/destination lane to be acknowledged.

This module is CPU-only and intentionally contains no scheduler policy.  It is
the executable lifetime and ordering contract for the DeepEP kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Sequence

from .protocol import EpochId, ProtocolError


class RouteState(IntEnum):
    """State of one ``(source, destination)`` route batch."""

    WAIT_ATTENTION = 0
    DISPATCH_READY = 1
    GEMM_DONE = 2
    RETURN_READY = 3
    COMBINED = 4
    ACKED = 5


@dataclass(frozen=True, slots=True)
class RouteId:
    epoch: EpochId
    source_rank: int
    destination_rank: int


class RouteControl:
    """Generation-tagged lifetime for one route batch."""

    def __init__(self, identity: RouteId, expected_routes: int) -> None:
        if expected_routes < 0:
            raise ValueError("expected route count must be non-negative")
        self.identity = identity
        self.expected_routes = expected_routes
        self.state = RouteState.WAIT_ATTENTION
        self.dispatch_done_seq = 0
        self.gemm_done_seq = 0
        self.return_done_seq = 0
        self.combine_done_seq = 0
        self.ack_seq = 0

    @property
    def generation(self) -> int:
        return self.identity.epoch.generation

    def _transition(
        self,
        expected: RouteState,
        target: RouteState,
        generation: int,
        completed_routes: int,
        sequence_field: str,
    ) -> None:
        if self.state != expected:
            raise ProtocolError(
                f"route {self.identity.source_rank}->{self.identity.destination_rank}: "
                f"expected {expected.name}, observed {self.state.name}"
            )
        if generation != self.generation:
            raise ProtocolError(
                f"route generation {generation} does not match {self.generation}"
            )
        if completed_routes != self.expected_routes:
            raise ProtocolError(
                f"completed {completed_routes} routes, expected {self.expected_routes}"
            )
        setattr(self, sequence_field, generation)
        self.state = target

    def publish_dispatch(self, generation: int, routes: int) -> None:
        self._transition(
            RouteState.WAIT_ATTENTION,
            RouteState.DISPATCH_READY,
            generation,
            routes,
            "dispatch_done_seq",
        )

    def complete_gemm(self, generation: int, routes: int) -> None:
        self._transition(
            RouteState.DISPATCH_READY,
            RouteState.GEMM_DONE,
            generation,
            routes,
            "gemm_done_seq",
        )

    def publish_return(self, generation: int, routes: int) -> None:
        self._transition(
            RouteState.GEMM_DONE,
            RouteState.RETURN_READY,
            generation,
            routes,
            "return_done_seq",
        )

    def complete_combine(self, generation: int, routes: int) -> None:
        self._transition(
            RouteState.RETURN_READY,
            RouteState.COMBINED,
            generation,
            routes,
            "combine_done_seq",
        )

    def acknowledge(self, generation: int) -> None:
        self._transition(
            RouteState.COMBINED,
            RouteState.ACKED,
            generation,
            self.expected_routes,
            "ack_seq",
        )


class AsyncLayerEpoch:
    """Progress tracker with rank-local completion and epoch-wide drain."""

    def __init__(
        self,
        epoch: EpochId,
        expected_routes: Sequence[Sequence[int]],
    ) -> None:
        if not expected_routes:
            raise ValueError("at least one source rank is required")
        width = len(expected_routes[0])
        if width == 0 or any(len(row) != width for row in expected_routes):
            raise ValueError("expected_routes must be a non-empty rectangular matrix")
        self.epoch = epoch
        self.num_sources = len(expected_routes)
        self.num_destinations = width
        self.attention_done_seq = [0] * self.num_sources
        self.source_done_seq = [0] * self.num_sources
        self.routes = tuple(
            tuple(
                RouteControl(RouteId(epoch, source, destination), int(count))
                for destination, count in enumerate(row)
            )
            for source, row in enumerate(expected_routes)
        )

    def _check_generation(self, generation: int) -> None:
        if generation != self.epoch.generation:
            raise ProtocolError(
                f"layer generation {generation} does not match {self.epoch.generation}"
            )

    def _route(self, source_rank: int, destination_rank: int) -> RouteControl:
        if not 0 <= source_rank < self.num_sources:
            raise ValueError("source rank is out of range")
        if not 0 <= destination_rank < self.num_destinations:
            raise ValueError("destination rank is out of range")
        try:
            return self.routes[source_rank][destination_rank]
        except IndexError as error:
            raise ValueError("source or destination rank is out of range") from error

    def publish_attention_done(self, source_rank: int, generation: int) -> None:
        self._check_generation(generation)
        if not 0 <= source_rank < self.num_sources:
            raise ValueError("source rank is out of range")
        if self.attention_done_seq[source_rank] != 0:
            raise ProtocolError(f"source {source_rank} attention was already published")
        self.attention_done_seq[source_rank] = generation
        self._maybe_publish_source_done(source_rank)

    def publish_dispatch(
        self, source_rank: int, destination_rank: int, generation: int, routes: int
    ) -> None:
        if self.attention_done_seq[source_rank] != generation:
            raise ProtocolError("dispatch did not acquire source attention completion")
        self._route(source_rank, destination_rank).publish_dispatch(
            generation, routes
        )

    def complete_gemm(
        self, source_rank: int, destination_rank: int, generation: int, routes: int
    ) -> None:
        self._route(source_rank, destination_rank).complete_gemm(generation, routes)

    def publish_return(
        self, source_rank: int, destination_rank: int, generation: int, routes: int
    ) -> None:
        self._route(source_rank, destination_rank).publish_return(generation, routes)

    def complete_combine(
        self, source_rank: int, destination_rank: int, generation: int, routes: int
    ) -> None:
        self._route(source_rank, destination_rank).complete_combine(
            generation, routes
        )
        self._maybe_publish_source_done(source_rank)

    def _maybe_publish_source_done(self, source_rank: int) -> None:
        generation = self.epoch.generation
        if self.attention_done_seq[source_rank] != generation:
            return
        if all(
            route.state >= RouteState.COMBINED
            for route in self.routes[source_rank]
        ):
            self.source_done_seq[source_rank] = generation

    def source_done(self, source_rank: int, generation: int) -> bool:
        self._check_generation(generation)
        if not 0 <= source_rank < self.num_sources:
            raise ValueError("source rank is out of range")
        return self.source_done_seq[source_rank] == generation

    def acknowledge(
        self, source_rank: int, destination_rank: int, generation: int
    ) -> None:
        self._route(source_rank, destination_rank).acknowledge(generation)

    def epoch_drained(self, generation: int) -> bool:
        self._check_generation(generation)
        return all(
            route.state == RouteState.ACKED
            for source_routes in self.routes
            for route in source_routes
        )


@dataclass(frozen=True, slots=True)
class LayerLaneWork:
    source_rank: int
    destination_rank: int
    routes: int
    attention_done_us: int
    dispatch_duration_us: int
    pack_duration_us: int
    gemm_duration_us: int
    return_duration_us: int
    combine_duration_us: int

    def __post_init__(self) -> None:
        if self.source_rank < 0 or self.destination_rank < 0 or self.routes < 0:
            raise ValueError("rank indices and route count must be non-negative")
        if min(
            self.attention_done_us,
            self.dispatch_duration_us,
            self.pack_duration_us,
            self.gemm_duration_us,
            self.return_duration_us,
            self.combine_duration_us,
        ) < 0:
            raise ValueError("timestamps and durations must be non-negative")


@dataclass(frozen=True, slots=True)
class LayerLaneTimeline:
    source_rank: int
    destination_rank: int
    attention_done_us: int
    dispatch_start_us: int
    dispatch_done_us: int
    pack_start_us: int
    pack_done_us: int
    gemm_start_us: int
    gemm_done_us: int
    return_done_us: int
    combine_start_us: int
    combine_done_us: int


@dataclass(frozen=True, slots=True)
class InterLayerAttentionTimeline:
    """Source-local handoff from one MoE layer into the next attention."""

    source_rank: int
    source_done_us: int
    attention_start_us: int
    attention_done_us: int


def _validate_layer_work(work: Iterable[LayerLaneWork]) -> list[LayerLaneWork]:
    items = list(work)
    if not items:
        raise ValueError("at least one route lane is required")
    keys = [(item.source_rank, item.destination_rank) for item in items]
    if len(keys) != len(set(keys)):
        raise ValueError("source/destination route lanes must be unique")
    return items


def simulate_async_layer(work: Iterable[LayerLaneWork]) -> list[LayerLaneTimeline]:
    """Schedule a layer without an all-rank stage boundary.

    Pack and GEMM are serialized per destination to model a bounded device
    scheduler.  Combine is serialized per source.  Different destinations and
    different sources progress independently.
    """

    items = _validate_layer_work(work)
    dispatch_done = {
        (item.source_rank, item.destination_rank):
            item.attention_done_us + item.dispatch_duration_us
        for item in items
    }
    partial: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for destination in sorted({item.destination_rank for item in items}):
        destination_items = sorted(
            (item for item in items if item.destination_rank == destination),
            key=lambda item: (
                dispatch_done[(item.source_rank, item.destination_rank)],
                item.source_rank,
            ),
        )
        pack_cursor = 0
        gemm_cursor = 0
        return_cursor = 0
        for item in destination_items:
            key = (item.source_rank, item.destination_rank)
            pack_start = max(dispatch_done[key], pack_cursor)
            pack_done = pack_start + item.pack_duration_us
            pack_cursor = pack_done
            gemm_start = max(pack_done, gemm_cursor)
            gemm_done = gemm_start + item.gemm_duration_us
            gemm_cursor = gemm_done
            return_start = max(gemm_done, return_cursor)
            return_done = return_start + item.return_duration_us
            return_cursor = return_done
            partial[key] = (pack_start, gemm_start, gemm_done, return_done)

    timelines: dict[tuple[int, int], LayerLaneTimeline] = {}
    for source in sorted({item.source_rank for item in items}):
        source_items = sorted(
            (item for item in items if item.source_rank == source),
            key=lambda item: (
                partial[(item.source_rank, item.destination_rank)][3],
                item.destination_rank,
            ),
        )
        combine_cursor = 0
        for item in source_items:
            key = (item.source_rank, item.destination_rank)
            pack_start, gemm_start, gemm_done, return_done = partial[key]
            combine_start = max(return_done, combine_cursor)
            combine_done = combine_start + item.combine_duration_us
            combine_cursor = combine_done
            timelines[key] = LayerLaneTimeline(
                source_rank=item.source_rank,
                destination_rank=item.destination_rank,
                attention_done_us=item.attention_done_us,
                dispatch_start_us=item.attention_done_us,
                dispatch_done_us=dispatch_done[key],
                pack_start_us=pack_start,
                pack_done_us=pack_start + item.pack_duration_us,
                gemm_start_us=gemm_start,
                gemm_done_us=gemm_done,
                return_done_us=return_done,
                combine_start_us=combine_start,
                combine_done_us=combine_done,
            )
    return [timelines[(item.source_rank, item.destination_rank)] for item in items]


def simulate_bulk_layer(work: Iterable[LayerLaneWork]) -> list[LayerLaneTimeline]:
    """Schedule the same work with global attention/dispatch/combine gates."""

    items = _validate_layer_work(work)
    attention_gate = max(item.attention_done_us for item in items)
    dispatch_done = {
        (item.source_rank, item.destination_rank):
            attention_gate + item.dispatch_duration_us
        for item in items
    }
    dispatch_gate = max(dispatch_done.values())
    partial: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for destination in sorted({item.destination_rank for item in items}):
        pack_cursor = dispatch_gate
        gemm_cursor = dispatch_gate
        return_cursor = dispatch_gate
        for item in sorted(
            (item for item in items if item.destination_rank == destination),
            key=lambda item: item.source_rank,
        ):
            key = (item.source_rank, item.destination_rank)
            pack_start = pack_cursor
            pack_done = pack_start + item.pack_duration_us
            pack_cursor = pack_done
            gemm_start = max(pack_done, gemm_cursor)
            gemm_done = gemm_start + item.gemm_duration_us
            gemm_cursor = gemm_done
            return_start = max(gemm_done, return_cursor)
            return_done = return_start + item.return_duration_us
            return_cursor = return_done
            partial[key] = (pack_start, gemm_start, gemm_done, return_done)

    combine_gate = max(value[3] for value in partial.values())
    timelines: dict[tuple[int, int], LayerLaneTimeline] = {}
    for source in sorted({item.source_rank for item in items}):
        combine_cursor = combine_gate
        for item in sorted(
            (item for item in items if item.source_rank == source),
            key=lambda item: item.destination_rank,
        ):
            key = (item.source_rank, item.destination_rank)
            pack_start, gemm_start, gemm_done, return_done = partial[key]
            combine_start = combine_cursor
            combine_done = combine_start + item.combine_duration_us
            combine_cursor = combine_done
            timelines[key] = LayerLaneTimeline(
                source_rank=item.source_rank,
                destination_rank=item.destination_rank,
                attention_done_us=item.attention_done_us,
                dispatch_start_us=attention_gate,
                dispatch_done_us=dispatch_done[key],
                pack_start_us=pack_start,
                pack_done_us=pack_start + item.pack_duration_us,
                gemm_start_us=gemm_start,
                gemm_done_us=gemm_done,
                return_done_us=return_done,
                combine_start_us=combine_start,
                combine_done_us=combine_done,
            )
    return [timelines[(item.source_rank, item.destination_rank)] for item in items]


def source_completion_us(
    timelines: Iterable[LayerLaneTimeline], source_rank: int
) -> int:
    source = [
        item.combine_done_us
        for item in timelines
        if item.source_rank == source_rank
    ]
    if not source:
        raise ValueError(f"source rank {source_rank} has no route lanes")
    return max(source)


def simulate_next_attention(
    timelines: Iterable[LayerLaneTimeline],
    attention_duration_us: int,
    *,
    synchronize_sources: bool,
) -> list[InterLayerAttentionTimeline]:
    """Schedule the next layer's attention at a combine-to-attention boundary.

    With ``synchronize_sources=False``, each DP rank starts as soon as its own
    combined activation is complete.  ``True`` models the legacy all-rank
    combine completion gate.  Both modes preserve the unavoidable local data
    dependency from source combine to the next attention.
    """

    if attention_duration_us < 0:
        raise ValueError("attention duration must be non-negative")
    items = list(timelines)
    if not items:
        raise ValueError("at least one route lane is required")
    sources = sorted({item.source_rank for item in items})
    source_done = {
        source: source_completion_us(items, source) for source in sources
    }
    global_gate = max(source_done.values())
    return [
        InterLayerAttentionTimeline(
            source_rank=source,
            source_done_us=source_done[source],
            attention_start_us=(
                global_gate if synchronize_sources else source_done[source]
            ),
            attention_done_us=(
                global_gate if synchronize_sources else source_done[source]
            )
            + attention_duration_us,
        )
        for source in sources
    ]

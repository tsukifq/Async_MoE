"""Executable reference model for the per-source streaming dispatch protocol.

This module is deliberately CPU-only.  It freezes the state transitions and
the timing semantics that the CUDA lane-control implementation must preserve.
It is not a performance model and is never used on the serving data path.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable


class ProtocolError(RuntimeError):
    """A fail-closed lane protocol invariant was violated."""


class LaneState(IntEnum):
    FREE = 0
    RESERVED = 1
    DESC_READY = 2
    PAYLOAD_WRITING = 3
    PAYLOAD_READY = 4
    PACKING = 5
    GEMM_READY = 6
    GEMM_RUNNING = 7
    GEMM_DONE = 8
    ACKED = 9


@dataclass(frozen=True, slots=True)
class EpochId:
    boot_epoch: int
    layer_id: int
    slot: int
    generation: int

    def __post_init__(self) -> None:
        if self.boot_epoch < 0 or self.layer_id < 0 or self.slot < 0:
            raise ValueError("epoch fields must be non-negative")
        if self.generation <= 0:
            raise ValueError("generation must be positive")


@dataclass(frozen=True, slots=True)
class LaneId:
    epoch: EpochId
    source_rank: int
    destination_rank: int

    def __post_init__(self) -> None:
        if self.source_rank < 0 or self.destination_rank < 0:
            raise ValueError("rank indices must be non-negative")


class LaneControl:
    """Host reference for one reusable ``(source, destination)`` lane."""

    def __init__(
        self, source_rank: int, destination_rank: int, num_local_experts: int
    ) -> None:
        if source_rank < 0 or destination_rank < 0:
            raise ValueError("rank indices must be non-negative")
        if num_local_experts <= 0:
            raise ValueError("num_local_experts must be positive")
        self.source_rank = source_rank
        self.destination_rank = destination_rank
        self.num_local_experts = num_local_experts
        self.state = LaneState.FREE
        self.identity: LaneId | None = None
        self.num_unique_tokens = 0
        self.routes_per_expert: tuple[int, ...] = ()
        self.payload_done_seq = 0
        self.pack_done_seq = 0
        self.gemm_done_seq = 0

    @property
    def generation(self) -> int:
        return 0 if self.identity is None else self.identity.epoch.generation

    @property
    def num_routes(self) -> int:
        return sum(self.routes_per_expert)

    def _require(self, expected: LaneState) -> None:
        if self.state != expected:
            raise ProtocolError(
                f"lane {self.source_rank}->{self.destination_rank}: "
                f"expected {expected.name}, observed {self.state.name}"
            )

    def reserve(self, epoch: EpochId) -> LaneId:
        self._require(LaneState.FREE)
        self.identity = LaneId(epoch, self.source_rank, self.destination_rank)
        self.num_unique_tokens = 0
        self.routes_per_expert = ()
        self.state = LaneState.RESERVED
        return self.identity

    def publish_descriptor(
        self, num_unique_tokens: int, routes_per_expert: Iterable[int]
    ) -> None:
        self._require(LaneState.RESERVED)
        counts = tuple(routes_per_expert)
        if len(counts) != self.num_local_experts:
            raise ProtocolError(
                f"expected {self.num_local_experts} expert counts, got {len(counts)}"
            )
        if num_unique_tokens < 0 or any(count < 0 for count in counts):
            raise ProtocolError("token and route counts must be non-negative")
        if num_unique_tokens == 0 and sum(counts) != 0:
            raise ProtocolError("a zero-token lane cannot contain routes")
        self.num_unique_tokens = num_unique_tokens
        self.routes_per_expert = counts
        self.state = LaneState.DESC_READY

    def begin_payload(self) -> None:
        self._require(LaneState.DESC_READY)
        self.state = LaneState.PAYLOAD_WRITING

    def publish_payload(self, generation: int) -> None:
        self._require(LaneState.PAYLOAD_WRITING)
        if generation != self.generation:
            raise ProtocolError(
                f"payload generation {generation} does not match {self.generation}"
            )
        self.payload_done_seq = generation
        self.state = LaneState.PAYLOAD_READY

    def begin_pack(self, acquired_generation: int) -> None:
        self._require(LaneState.PAYLOAD_READY)
        if acquired_generation != self.payload_done_seq:
            raise ProtocolError(
                "consumer did not acquire the current payload generation"
            )
        self.state = LaneState.PACKING

    def publish_pack(self, generation: int, packed_routes: int) -> None:
        self._require(LaneState.PACKING)
        if generation != self.generation:
            raise ProtocolError("pack generation mismatch")
        if packed_routes != self.num_routes:
            raise ProtocolError(
                f"packed {packed_routes} routes, expected {self.num_routes}"
            )
        self.pack_done_seq = generation
        self.state = LaneState.GEMM_READY

    def begin_gemm(self, acquired_generation: int) -> None:
        self._require(LaneState.GEMM_READY)
        if acquired_generation != self.pack_done_seq:
            raise ProtocolError("GEMM did not acquire the current packed generation")
        self.state = LaneState.GEMM_RUNNING

    def complete_gemm(self, generation: int, completed_routes: int) -> None:
        self._require(LaneState.GEMM_RUNNING)
        if generation != self.generation:
            raise ProtocolError("GEMM generation mismatch")
        if completed_routes != self.num_routes:
            raise ProtocolError(
                f"completed {completed_routes} routes, expected {self.num_routes}"
            )
        self.gemm_done_seq = generation
        self.state = LaneState.GEMM_DONE

    def acknowledge(self, acquired_generation: int) -> None:
        self._require(LaneState.GEMM_DONE)
        if acquired_generation != self.gemm_done_seq:
            raise ProtocolError("acknowledgement generation mismatch")
        self.state = LaneState.ACKED

    def recycle(self) -> None:
        self._require(LaneState.ACKED)
        self.identity = None
        self.num_unique_tokens = 0
        self.routes_per_expert = ()
        self.state = LaneState.FREE


@dataclass(frozen=True, slots=True)
class SourceWork:
    source_rank: int
    dispatch_enter_us: int
    payload_duration_us: int
    pack_duration_us: int
    gemm_duration_us: int

    def __post_init__(self) -> None:
        if self.source_rank < 0 or self.dispatch_enter_us < 0:
            raise ValueError("rank and dispatch time must be non-negative")
        if min(
            self.payload_duration_us,
            self.pack_duration_us,
            self.gemm_duration_us,
        ) < 0:
            raise ValueError("durations must be non-negative")


@dataclass(frozen=True, slots=True)
class LaneTimeline:
    source_rank: int
    dispatch_start_us: int
    payload_done_us: int
    pack_start_us: int
    pack_done_us: int
    gemm_start_us: int
    gemm_done_us: int


def _validate_work(work: Iterable[SourceWork]) -> list[SourceWork]:
    items = list(work)
    if not items:
        raise ValueError("at least one source is required")
    ranks = [item.source_rank for item in items]
    if len(ranks) != len(set(ranks)):
        raise ValueError("source ranks must be unique")
    return items


def simulate_bulk(
    work: Iterable[SourceWork], destination_dispatch_enter_us: int
) -> list[LaneTimeline]:
    """Model the existing all-rank dispatch/copy handoff."""

    items = _validate_work(work)
    barrier_release = max(item.dispatch_enter_us for item in items)
    payload_done = {
        item.source_rank: barrier_release + item.payload_duration_us for item in items
    }
    copy_release = max(payload_done.values())
    pack_cursor = max(copy_release, destination_dispatch_enter_us)
    gemm_cursor = pack_cursor + sum(item.pack_duration_us for item in items)
    timelines: list[LaneTimeline] = []
    for item in sorted(items, key=lambda value: value.source_rank):
        pack_start = pack_cursor
        pack_done = pack_start + item.pack_duration_us
        pack_cursor = pack_done
        gemm_start = gemm_cursor
        gemm_done = gemm_start + item.gemm_duration_us
        gemm_cursor = gemm_done
        timelines.append(
            LaneTimeline(
                source_rank=item.source_rank,
                dispatch_start_us=barrier_release,
                payload_done_us=payload_done[item.source_rank],
                pack_start_us=pack_start,
                pack_done_us=pack_done,
                gemm_start_us=gemm_start,
                gemm_done_us=gemm_done,
            )
        )
    return timelines


def simulate_streaming(
    work: Iterable[SourceWork], destination_dispatch_enter_us: int
) -> list[LaneTimeline]:
    """Model one pack engine and one GEMM engine consuming ready source lanes."""

    items = _validate_work(work)
    payload_done = {
        item.source_rank: item.dispatch_enter_us + item.payload_duration_us
        for item in items
    }
    ready_order = sorted(
        items,
        key=lambda item: (
            max(payload_done[item.source_rank], destination_dispatch_enter_us),
            item.source_rank,
        ),
    )
    pack_cursor = destination_dispatch_enter_us
    gemm_cursor = destination_dispatch_enter_us
    timelines: dict[int, LaneTimeline] = {}
    for item in ready_order:
        pack_start = max(
            payload_done[item.source_rank],
            destination_dispatch_enter_us,
            pack_cursor,
        )
        pack_done = pack_start + item.pack_duration_us
        pack_cursor = pack_done
        gemm_start = max(pack_done, gemm_cursor)
        gemm_done = gemm_start + item.gemm_duration_us
        gemm_cursor = gemm_done
        timelines[item.source_rank] = LaneTimeline(
            source_rank=item.source_rank,
            dispatch_start_us=item.dispatch_enter_us,
            payload_done_us=payload_done[item.source_rank],
            pack_start_us=pack_start,
            pack_done_us=pack_done,
            gemm_start_us=gemm_start,
            gemm_done_us=gemm_done,
        )
    return [timelines[item.source_rank] for item in items]

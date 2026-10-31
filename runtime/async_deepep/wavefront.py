"""CPU reference model for serving-level MoE request wavefronts.

The production TBO integration assigns its two child sub-batches to two
independent streaming-buffer slots.  This model isolates why that namespace
split matters: a delayed request must not occupy another request's per-source
FIFO merely because their layer work was submitted in an interleaved order.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class MultiRequestPackPolicy(str, Enum):
    """How source-copy FIFO state is shared between serving requests."""

    SHARED_SOURCE_FIFO = "shared_source_fifo"
    REQUEST_SLOT_POOL = "request_slot_pool"


@dataclass(frozen=True, slots=True)
class RequestLanePackWork:
    request_slot: int
    source_rank: int
    layer: int
    payload_ready_us: int
    pack_duration_us: int

    def __post_init__(self) -> None:
        if self.request_slot < 0 or self.source_rank < 0 or self.layer < 0:
            raise ValueError(
                "request slot, source rank, and layer must be non-negative"
            )
        if self.payload_ready_us < 0 or self.pack_duration_us < 0:
            raise ValueError("pack timestamps and durations must be non-negative")


@dataclass(frozen=True, slots=True)
class RequestLanePackTimeline:
    request_slot: int
    source_rank: int
    layer: int
    payload_ready_us: int
    pack_start_us: int
    pack_done_us: int


def simulate_request_wavefront_pack(
    work: Iterable[RequestLanePackWork],
    policy: MultiRequestPackPolicy,
) -> tuple[RequestLanePackTimeline, ...]:
    """Schedule interleaved request work on shared or slot-local source FIFOs.

    Input order is CUDA submission order.  Layer numbers must increase within
    each ``(request_slot, source_rank)`` lane, but requests may be interleaved.
    ``SHARED_SOURCE_FIFO`` models one source stream shared by every request;
    ``REQUEST_SLOT_POOL`` models the TBO integration's independent buffer and
    source-stream namespace for each child request slot.
    """

    items = list(work)
    if not items:
        raise ValueError("at least one request lane is required")
    identities = {
        (item.request_slot, item.source_rank, item.layer) for item in items
    }
    if len(identities) != len(items):
        raise ValueError("request/source/layer pack work must be unique")

    last_layer: dict[tuple[int, int], int] = {}
    for item in items:
        lane = (item.request_slot, item.source_rank)
        previous = last_layer.get(lane, -1)
        if item.layer <= previous:
            raise ValueError(
                "layers must be submitted in increasing order within each request lane"
            )
        last_layer[lane] = item.layer

    cursor: dict[int | tuple[int, int], int] = {}
    result = []
    for item in items:
        if policy is MultiRequestPackPolicy.SHARED_SOURCE_FIFO:
            fifo: int | tuple[int, int] = item.source_rank
        elif policy is MultiRequestPackPolicy.REQUEST_SLOT_POOL:
            fifo = (item.request_slot, item.source_rank)
        else:  # pragma: no cover - Enum construction normally rejects this.
            raise ValueError(f"unsupported multi-request pack policy {policy!r}")
        start = max(cursor.get(fifo, 0), item.payload_ready_us)
        done = start + item.pack_duration_us
        cursor[fifo] = done
        result.append(
            RequestLanePackTimeline(
                request_slot=item.request_slot,
                source_rank=item.source_rank,
                layer=item.layer,
                payload_ready_us=item.payload_ready_us,
                pack_start_us=start,
                pack_done_us=done,
            )
        )
    return tuple(result)

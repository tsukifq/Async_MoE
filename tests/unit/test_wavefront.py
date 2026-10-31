from __future__ import annotations

import pytest

from runtime.async_deepep.wavefront import (
    MultiRequestPackPolicy,
    RequestLanePackWork,
    simulate_request_wavefront_pack,
)


def test_request_slot_pool_bypasses_another_requests_delayed_layer() -> None:
    work = [
        RequestLanePackWork(0, 0, 0, payload_ready_us=0, pack_duration_us=10),
        RequestLanePackWork(1, 0, 0, payload_ready_us=1_000, pack_duration_us=10),
        RequestLanePackWork(0, 0, 1, payload_ready_us=20, pack_duration_us=10),
    ]
    shared = simulate_request_wavefront_pack(
        work, MultiRequestPackPolicy.SHARED_SOURCE_FIFO
    )
    slot_pool = simulate_request_wavefront_pack(
        work, MultiRequestPackPolicy.REQUEST_SLOT_POOL
    )

    assert shared[2].pack_start_us == shared[1].pack_done_us
    assert slot_pool[2].pack_start_us == 20
    assert slot_pool[2].pack_done_us < shared[2].pack_start_us


def test_request_wavefront_preserves_fifo_inside_each_slot() -> None:
    work = [
        RequestLanePackWork(0, 3, 0, payload_ready_us=100, pack_duration_us=10),
        RequestLanePackWork(0, 3, 1, payload_ready_us=0, pack_duration_us=10),
    ]

    timeline = simulate_request_wavefront_pack(
        work, MultiRequestPackPolicy.REQUEST_SLOT_POOL
    )

    assert timeline[1].pack_start_us == timeline[0].pack_done_us


def test_request_wavefront_rejects_duplicate_or_reordered_lane_work() -> None:
    duplicate = RequestLanePackWork(0, 0, 0, 0, 1)
    with pytest.raises(ValueError, match="unique"):
        simulate_request_wavefront_pack(
            [duplicate, duplicate], MultiRequestPackPolicy.REQUEST_SLOT_POOL
        )

    with pytest.raises(ValueError, match="increasing order"):
        simulate_request_wavefront_pack(
            [
                RequestLanePackWork(0, 0, 1, 0, 1),
                RequestLanePackWork(0, 0, 0, 0, 1),
            ],
            MultiRequestPackPolicy.REQUEST_SLOT_POOL,
        )

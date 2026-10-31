from __future__ import annotations

import pytest

from runtime.async_deepep.protocol import (
    EpochId,
    LaneControl,
    LaneState,
    ProtocolError,
    SourceWork,
    simulate_bulk,
    simulate_streaming,
)


def test_lane_lifecycle_requires_matching_generation_and_ack() -> None:
    lane = LaneControl(source_rank=1, destination_rank=3, num_local_experts=2)
    epoch = EpochId(boot_epoch=7, layer_id=4, slot=0, generation=11)

    identity = lane.reserve(epoch)
    assert identity.epoch == epoch
    lane.publish_descriptor(num_unique_tokens=3, routes_per_expert=(2, 1))
    lane.begin_payload()
    lane.publish_payload(generation=11)
    lane.begin_pack(acquired_generation=11)
    lane.publish_pack(generation=11, packed_routes=3)
    lane.begin_gemm(acquired_generation=11)
    lane.complete_gemm(generation=11, completed_routes=3)
    lane.acknowledge(acquired_generation=11)
    lane.recycle()

    assert lane.state == LaneState.FREE
    assert lane.identity is None


def test_lane_rejects_early_consume_stale_generation_and_early_reuse() -> None:
    lane = LaneControl(source_rank=0, destination_rank=1, num_local_experts=1)
    lane.reserve(EpochId(boot_epoch=1, layer_id=2, slot=0, generation=5))
    lane.publish_descriptor(num_unique_tokens=1, routes_per_expert=(1,))

    with pytest.raises(ProtocolError, match="expected PAYLOAD_READY"):
        lane.begin_pack(acquired_generation=5)

    lane.begin_payload()
    with pytest.raises(ProtocolError, match="does not match"):
        lane.publish_payload(generation=4)
    lane.publish_payload(generation=5)

    with pytest.raises(ProtocolError, match="expected FREE"):
        lane.reserve(EpochId(boot_epoch=1, layer_id=3, slot=0, generation=6))


def test_lane_rejects_route_count_mismatch() -> None:
    lane = LaneControl(source_rank=0, destination_rank=0, num_local_experts=2)
    lane.reserve(EpochId(boot_epoch=1, layer_id=0, slot=0, generation=1))
    lane.publish_descriptor(num_unique_tokens=2, routes_per_expert=(1, 2))
    lane.begin_payload()
    lane.publish_payload(generation=1)
    lane.begin_pack(acquired_generation=1)

    with pytest.raises(ProtocolError, match="packed 2 routes, expected 3"):
        lane.publish_pack(generation=1, packed_routes=2)


def test_streaming_litmus_starts_gemm_before_slow_rank_enters() -> None:
    work = [
        SourceWork(
            source_rank=rank,
            dispatch_enter_us=10_000 if rank == 7 else 0,
            payload_duration_us=100,
            pack_duration_us=25,
            gemm_duration_us=75,
        )
        for rank in range(8)
    ]

    bulk = simulate_bulk(work, destination_dispatch_enter_us=0)
    streaming = simulate_streaming(work, destination_dispatch_enter_us=0)

    assert min(item.gemm_start_us for item in bulk) >= 10_000
    assert min(item.gemm_start_us for item in streaming) < 10_000
    assert min(item.gemm_start_us for item in streaming) < max(
        item.payload_done_us for item in streaming
    )
    assert streaming[7].dispatch_start_us == 10_000
    assert streaming[0].dispatch_start_us == 0


def test_streaming_consumer_does_not_wait_for_lower_rank_lane() -> None:
    work = [
        SourceWork(0, 5_000, 100, 10, 20),
        SourceWork(1, 0, 100, 10, 20),
    ]

    streaming = simulate_streaming(work, destination_dispatch_enter_us=0)
    by_rank = {item.source_rank: item for item in streaming}

    assert by_rank[1].gemm_start_us == 110
    assert by_rank[0].gemm_start_us == 5_110

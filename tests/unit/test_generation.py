from __future__ import annotations

import pytest

from runtime.async_deepep.generation import (
    CrossGenerationPackPolicy,
    GenerationLanePackWork,
    IngressAckPolicy,
    IngressGenerationCredits,
    ingress_reuse_timeline,
    simulate_cross_generation_pack,
)
from runtime.async_deepep.layer import LayerLaneWork, simulate_async_layer
from runtime.async_deepep.protocol import ProtocolError


def _two_source_tail():
    work = []
    for source in range(2):
        for destination in range(2):
            work.append(
                LayerLaneWork(
                    source_rank=source,
                    destination_rank=destination,
                    routes=4,
                    attention_done_us=0,
                    dispatch_duration_us=10,
                    pack_duration_us=10,
                    gemm_duration_us=20 if source == 0 else 200,
                    return_duration_us=10,
                    combine_duration_us=5,
                )
            )
    return simulate_async_layer(work)


def test_per_source_ack_does_not_charge_fast_source_for_unrelated_tail() -> None:
    timelines = _two_source_tail()
    legacy = {
        item.source_rank: item
        for item in ingress_reuse_timeline(
            timelines, IngressAckPolicy.DESTINATION_DRAIN
        )
    }
    per_lane = {
        item.source_rank: item
        for item in ingress_reuse_timeline(
            timelines, IngressAckPolicy.PER_SOURCE_LANE
        )
    }

    assert legacy[0].source_reuse_ready_us == legacy[1].source_reuse_ready_us
    assert per_lane[0].source_reuse_ready_us < per_lane[1].source_reuse_ready_us
    assert (
        per_lane[0].source_reuse_ready_us
        < legacy[0].source_reuse_ready_us
    )


def test_generation_owned_pack_snapshot_releases_before_gemm_and_return() -> None:
    timelines = _two_source_tail()
    after_return = {
        item.source_rank: item
        for item in ingress_reuse_timeline(
            timelines, IngressAckPolicy.PER_SOURCE_LANE
        )
    }
    after_pack = {
        item.source_rank: item
        for item in ingress_reuse_timeline(
            timelines, IngressAckPolicy.PER_SOURCE_PACK
        )
    }

    assert after_pack[0].source_reuse_ready_us < after_return[0].source_reuse_ready_us
    assert after_pack[1].source_reuse_ready_us < after_return[1].source_reuse_ready_us
    for timeline in timelines:
        assert timeline.pack_done_us <= timeline.gemm_start_us


def test_per_source_copy_stream_removes_cross_generation_grid_hol() -> None:
    work = [
        GenerationLanePackWork(0, 1, payload_ready_us=0, pack_duration_us=10),
        GenerationLanePackWork(1, 1, payload_ready_us=1_000, pack_duration_us=10),
        GenerationLanePackWork(0, 2, payload_ready_us=20, pack_duration_us=10),
        GenerationLanePackWork(1, 2, payload_ready_us=1_020, pack_duration_us=10),
    ]
    shared = {
        (item.source_rank, item.generation): item
        for item in simulate_cross_generation_pack(
            work, CrossGenerationPackPolicy.SHARED_GENERATION_GRID
        )
    }
    per_source = {
        (item.source_rank, item.generation): item
        for item in simulate_cross_generation_pack(
            work, CrossGenerationPackPolicy.PER_SOURCE_STREAM
        )
    }

    assert shared[(0, 2)].pack_start_us == shared[(1, 1)].pack_done_us
    assert per_source[(0, 2)].pack_start_us == 20
    assert per_source[(0, 2)].pack_done_us < shared[(0, 2)].pack_start_us


def test_generation_credit_is_source_local_and_requires_every_destination() -> None:
    credits = IngressGenerationCredits(num_sources=2, num_destinations=2)
    credits.issue(0, 1)
    credits.issue(1, 1)

    credits.acknowledge(0, 0, 1)
    assert not credits.can_issue(0, 2)
    credits.acknowledge(0, 1, 1)
    assert credits.can_issue(0, 2)
    assert not credits.can_issue(1, 2)

    credits.issue(0, 2)
    assert credits.acknowledged_generation(0, 0) == 1


def test_generation_credit_rejects_stale_duplicate_future_and_skipped_epochs() -> None:
    credits = IngressGenerationCredits(num_sources=1, num_destinations=2)
    credits.issue(0, 1)

    with pytest.raises(ProtocolError, match="future ACK"):
        credits.acknowledge(0, 0, 2)
    credits.acknowledge(0, 0, 1)
    with pytest.raises(ProtocolError, match="expected ACK generation 2"):
        credits.acknowledge(0, 0, 1)
    with pytest.raises(ProtocolError, match="missing destination ACKs"):
        credits.issue(0, 2)
    with pytest.raises(ProtocolError, match="expected generation 2"):
        credits.issue(0, 3)

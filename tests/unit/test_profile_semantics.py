import pytest

from profiler.moe_timeline import build_moe_component_profile


def profile(**events):
    return build_moe_component_profile(
        execution_model="streaming", detail="component", events=events
    )


def test_output_completion_does_not_imply_drain_completion():
    output_only = profile(layer_entry=10, layer_output_ready=12)
    assert output_only["metrics"]["output_to_epoch_drained_ms"] is None
    drained = profile(layer_entry=10, layer_output_ready=12, epoch_drained=17)
    assert drained["metrics"]["rank_local_output_latency_ms"] == 2
    assert drained["metrics"]["output_to_epoch_drained_ms"] == 5
    with pytest.raises(ValueError, match="precedes"):
        profile(layer_entry=10, layer_output_ready=12, epoch_drained=11)


def test_envelope_overlap_does_not_claim_kernel_activity():
    result = profile(
        layer_entry=0, layer_output_ready=10,
        dispatch_input_ready=0, dispatch_all_output_ready=6,
        compute_first_start=1, compute_all_done=9,
    )
    assert result["metrics"]["envelope_overlap"]["dispatch_compute_ms"] == 5
    assert "not active-kernel" in result["metric_semantics"]["overlap"]
    assert "resource waits" in result["metric_semantics"]["compute.envelope_ms"]

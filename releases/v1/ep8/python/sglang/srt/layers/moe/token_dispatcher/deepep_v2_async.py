"""Async FFN for eager, direct DeepEP v2 prefill with the model's own routes."""
from collections import deque
import os

import torch
import torch.distributed as dist

from sglang.srt.runtime_context import get_exec, get_parallel


from sglang.srt.layers.moe.v2_replica_layout import MODE as REPLICA_MODE

ENABLED = os.environ.get("SGLANG_DEEPEP_V2_ASYNC_FFN") == "1"
if REPLICA_MODE == "rawopt" and not ENABLED:
    raise ValueError("rawopt requires SGLANG_DEEPEP_V2_ASYNC_FFN=1")


class BufferEpochs:
    def __init__(self):
        self.mode = None
        self.protocol_checked = False
        self.inflight = deque()

    def enter(self, mode, group):
        if self.mode == mode:
            return
        if self.mode is not None:
            # The shared symmetric workspace can be reused by a peer as soon
            # as its next dispatch starts. Join remote readers as well.
            if self.mode == "row" and self.inflight:
                torch.cuda.current_stream().wait_event(self.inflight[-1].epoch_drained)
            dist.barrier(group=group, async_op=True).wait()
        self.mode = mode

    def retain(self, result):
        self.inflight.append(result)
        while len(self.inflight) > 4 and self.inflight[0].epoch_drained.query():
            self.inflight.popleft()


SHARE_ATTENTION = ENABLED and os.environ.get("SGLANG_DEEPEP_STREAMING_ROW_SHARE_ATTENTION") == "1"


def attention_scratch(device):
    from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
    if not has_forward_context() or not get_forward_context().moe_async_ffn_prefill:
        return None
    from sglang.srt.layers.moe.deepep_row_service import raw_q_context
    return raw_q_context(device)


def epochs(buffer):
    state = getattr(buffer, "_async_ffn_epochs", None)
    if state is None:
        state = buffer._async_ffn_epochs = BufferEpochs()
    return state


def close(buffer, group):
    state = getattr(buffer, "_async_ffn_epochs", None)
    if state is None:
        return
    if state.inflight:
        state.enter("bulk", group)
        for result in state.inflight:
            result.epoch_drained.synchronize()
        from sglang.srt.layers.moe import deepep_row_service as rows
        owner = rows._POOLS.pop(id(buffer), None)
        if owner is not None:
            owner.close()
        state.inflight.clear()


def compatible(impl, layer):
    from sglang.srt.layers.moe.utils import is_sbo_enabled, is_tbo_enabled
    config = layer.moe_runner_config
    parallel = get_parallel()
    return (
        get_exec().moe.deepep_v2_mode == "direct"
        and impl.use_fp8_dispatch and not impl.scale_format.ue8m0
        and impl.activation_scale_block_size == 128
        and impl.router_topk == 6 and impl.hidden_size == 4096
        and (impl.group.size(), impl.num_local_experts) == (8, 32 if REPLICA_MODE == "off" else 34)
        and parallel.tp_size == parallel.attn_dp_size == impl.group.size()
        and parallel.attn_cp_size == 1 and parallel.tp_group is not None
        # Global DP source counts are indexed in TP rank order. Verify the
        # whole EP order before any receiver can select a single source.
        and dist.get_process_group_ranks(impl.group) == dist.get_process_group_ranks(parallel.tp_group.device_group)
        and torch.cuda.get_device_capability(layer.w13_weight.device) == (9, 0)
        and not is_sbo_enabled() and not is_tbo_enabled()
        and layer.moe_tp_size == 1 and layer.num_fused_shared_experts == 0
        and layer.runner_backend.is_deep_gemm() and not layer._dwdp_bound
        and config.is_gated and config.activation == "silu"
        and not config.no_combine and not config.apply_router_weight_on_input
        and config.swiglu_limit is not None and config.gemm1_alpha is None
        and tuple(layer.quant_method.weight_block_size or ()) == (128, 128)
        and layer.w13_weight.dtype == layer.w2_weight.dtype == torch.float8_e4m3fn
        and tuple(layer.w13_weight.shape) == (impl.num_local_experts, 4096, 4096)
        and tuple(layer.w2_weight.shape) == (impl.num_local_experts, 4096, 2048)
    )


def forward(impl, layer, hidden_states, topk_output):
    from .deepep_v2 import ElasticBuffer, _quantize_for_deepep_v2_dispatch, envs
    from sglang.srt.layers.moe import deepep_row_service as rows
    from sglang.srt.layers.moe.deepep_streaming import (
        DeepEPStreamingDispatch, _require_per_lane_release,
    )

    if torch.is_grad_enabled() or impl._handle is not None:
        raise RuntimeError("v2 async FFN requires inference and a consumed bulk handle")
    ids = topk_output.topk_ids.to(torch.int64).contiguous()
    weights = topk_output.topk_weights.contiguous()
    impl._validate_common(hidden_states, ids)
    buffer = impl._get_buffer()
    state = epochs(buffer)
    if not state.protocol_checked:
        _require_per_lane_release(buffer)
        state.protocol_checked = True
    state.enter("row", impl.group)
    ledger = None
    if REPLICA_MODE == "rawopt":
        from sglang.srt.runtime_context import get_resources
        ledger = get_resources().buffers["async_work_ledger"]
        source_stream = torch.cuda.current_stream(hidden_states.device)
        ledger.quant_stream.wait_stream(source_stream)
        with torch.cuda.stream(ledger.quant_stream):
            x = _quantize_for_deepep_v2_dispatch(hidden_states.contiguous(), impl.scale_format, impl.activation_scale_block_size)
            hidden_states.record_stream(ledger.quant_stream)
        ids = ledger.route(ids, layer.layer_id)
        source_stream.wait_stream(ledger.quant_stream)
        for tensor in x:
            tensor.record_stream(source_stream)
    else:
        x = _quantize_for_deepep_v2_dispatch(
            hidden_states.contiguous(), impl.scale_format, impl.activation_scale_block_size
        )
    ffn_weights = (layer.w13_weight, layer.w13_weight_scale_inv,
                   layer.w2_weight, layer.w2_weight_scale_inv)
    limit = layer.moe_runner_config.swiglu_limit
    slot = rows.direct_slot_target(buffer, hidden_states.shape[0], ffn_weights, limit)
    _, _, _, handle, event = buffer.dispatch(
        x, topk_idx=ids, topk_weights=weights, num_experts=impl.num_experts,
        num_max_tokens_per_rank=impl.num_max_dispatch_tokens_per_rank,
        expert_alignment=128, num_sms=envs.SGLANG_DEEPEP_V2_NUM_SMS.get(),
        previous_event=ElasticBuffer.capture(), async_with_compute_stream=True,
        allocate_on_comm_stream=True, do_handle_copy=True, do_cpu_sync=False,
        do_expand=True, do_zero_padding=False,
        use_tma_aligned_col_major_sf=impl.scale_format.tma_aligned,
        use_streaming_lanes=True, single_slot=slot.native_target() if slot else None,
    )
    dispatch = DeepEPStreamingDispatch.from_runtime(
        buffer=buffer, raw=buffer.get_streaming_lane_view(), source_topk_idx=ids,
        transport_handle=handle, transport_event=event, single_slot=slot,
        replica_layer_id=layer.layer_id if ledger is not None else -1,
    )
    if rows._wave_dir:
        local_tokens = ids.shape[0]
        torch.cuda.nvtx.mark(f"rowframe/{dispatch.generation}/{layer.layer_id}/{local_tokens}")
        if slot is not None:
            torch.cuda.nvtx.mark(f"row_direct_slot/{dispatch.generation}/{slot.source}")
        rows._wave_frames.append((dispatch.generation, layer.layer_id, local_tokens))
    result = rows.launch(dispatch, layer.w13_weight, layer.w2_weight,
                         layer.w13_weight_scale_inv, layer.w2_weight_scale_inv,
                         layer.quant_method.weight_block_size, swiglu_limit=limit)
    state.retain(result)
    return result.output

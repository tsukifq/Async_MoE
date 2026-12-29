"""Model-free Hopper test for the integrated EP4 and EP8 paths. Use launch.py --check.

The projection weights are sparse, but the two grouped FP8 GEMMs, SwiGLU,
row scheduler, transport and optional online replica choices are real.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from async_moe.ep8 import validate_layout

HIDDEN = 4096
MID = 2048
CAPACITY = 4096
LAYER = 2
FP8 = torch.float8_e4m3fn


def weights(local_ids):
    # Gate = 16*x clipped to 10. Up reads the second half of x. Down
    # projects that half twice and masks groups by the logical expert's bits.
    n = len(local_ids)
    a = torch.zeros((n, 2 * MID, HIDDEN), dtype=FP8, device="cuda")
    b = torch.zeros((n, HIDDEN, MID), dtype=FP8, device="cuda")
    d = torch.arange(MID, device="cuda")
    columns = torch.arange(HIDDEN, device="cuda")
    for i, logical in enumerate(local_ids):
        # Set FP8 bit patterns via byte views for PyTorch builds without index_put for FP8.
        a[i].view(torch.uint8)[d, d] = 0x58  # 16
        a[i].view(torch.uint8)[MID + d, MID + d] = 0x38  # 1
        mask = (((logical + 1) >> ((columns // 128) % 9)) & 1).byte()
        b[i].view(torch.uint8)[columns, columns % MID] = mask * 0x38
    return (
        a,
        torch.ones((n, 32, 32), device="cuda"),
        b,
        torch.ones((n, 32, 16), device="cuda"),
    )


def inputs(n, rank, step, hot, ranks):
    t = torch.arange(n, device="cuda")[:, None]
    k = torch.arange(6, device="cuda")[None, :]
    groups = torch.arange(32, device="cuda")[None, :]
    # Values within a 128-element quantization group are identical. All
    # exponents, gate weights and the final BF16 sums are exactly representable.
    code = t + CAPACITY * rank
    values = 1 + ((code >> (groups % 16)) & 1)
    scales = (1 + ((t + groups + step) & 1)).float()
    x = values.repeat_interleave(128, dim=1).to(FP8)
    primaries = 256 // ranks
    if step in (0, 3) or step >= 6:
        # One overloaded group including a logical expert with a replica.
        ids = ((hot + k) % primaries + hot // primaries * primaries).expand(n, -1).contiguous()
    else:
        ids = ((t + rank + k // 3) % ranks) * primaries + (t + step + k) % primaries
    gates = (1 + ((t + k + rank) & 1)).float() / 16
    # SiLU(10) rounds to 10 in BF16. FP8 quantization of a constant group
    # preserves that value upon W2 dequantization and BF16 rounding.
    mask = ((ids[:, :, None] + 1) >> (groups % 9)) & 1
    up = (values * scales)[:, 16:].repeat(1, 2)
    reference = (10 * up * (mask * gates[:, :, None]).sum(1)).bfloat16()
    return (x, scales), ids, gates, reference.repeat_interleave(128, dim=1)


def run(ep, rank, layout):
    from sglang.srt import runtime_context
    from sglang.srt.layers.moe import deepep_row_service as rows
    from sglang.srt.layers.moe.deepep_streaming import DeepEPStreamingDispatch
    from sglang.srt.layers.moe.token_dispatcher import deepep_v2_async
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )

    ranks = dist.get_world_size()
    router = None
    physical = list(range(256))
    if layout is not None:
        from sglang.srt.layers.moe.ep8_replica_route import RouteTable

        validate_layout(layout, ranks)
        router = RouteTable(SimpleNamespace(physical_to_logical_map_cpu=torch.tensor(layout)), rank)
        physical = layout[LAYER]
    width = len(physical) // ranks
    inverse = torch.tensor(physical, device="cuda")
    hot = physical[32] if router else 0
    w13, s13, w2, s2 = weights(physical[rank * width : (rank + 1) * width])
    params = (w13, s13, w2, s2)
    cases = [
        tuple(65 + i for i in range(ranks)),
        (0,) * (ranks - 1) + (193,),
        (2301, 0, 0, 517, 0, 0, 0, 1107) if ranks == 8 else (2301, 0, 517, 1107),
        (4096,) * ranks,  # all top-6 rows target one owner before replica selection
        (CAPACITY,) + (0,) * (ranks - 1),
        (0, 128, 73) + (0,) * (ranks - 3),
    ]
    from sglang.srt.layers.moe.deepep_row_submit import LaunchBundle

    second = os.getenv("ASYNC_MOE_SECOND_WAIT") == "1"
    if second:
        # Send six routes to one logical owner, then exercise both the k+2
        # and seventh-notice bounds and an ineligible short queue.
        for n, size in ((2, 4096), (6, 4096), (8, 2048)):
            cases.append((0,) * (8 - n) + (size,) * n)
        cases.append(
            (768,) * 7 + (3072,) if width == 32 else (512, 768, 896, 896, 896, 896, 1024, 3072)
        )
    submitted = []
    original = LaunchBundle.submit

    def observe(bundle, first, init, reset, generation, completion, budget=None):
        submitted.append((first, budget))
        return original(bundle, first, init, reset, generation, completion, budget)

    results = []
    lanes = ep.lanes
    lifecycle = deepep_v2_async.epochs(ep)
    lifecycle.enter("row", ep.group)
    parallel = SimpleNamespace(attn_dp_size=ranks, attn_dp_rank=rank)
    # No server process: supply just the same topology and scoped DP counts.
    with (
        patch.object(runtime_context, "get_parallel", return_value=parallel),
        patch.object(LaunchBundle, "submit", observe),
    ):
        for step, counts in enumerate(cases):
            n = counts[rank]
            ctx = ForwardContext(
                attn_backend=None,
                moe_async_ffn_prefill=True,
                moe_single_slot_counts=counts,
            )
            if hasattr(ctx, "moe_time_meta"):
                from dataclasses import replace

                squares = tuple(q * q for q in counts)
                pairs = tuple(q * (q + 1) // 2 + 512 * q for q in counts)
                ctx = replace(ctx, moe_time_meta=(counts, pairs, squares))
            with forward_context(ctx):
                x, logical, gates, expected = inputs(n, rank, step, hot, ranks)
                main = logical // 32 * width + logical % 32 if router else logical
                ids = router.route(main, LAYER) if router else main
                slot = rows.direct_slot_target(lanes, n, params, 10.0, fold_route_weights=True)
                handle, event = lanes.dispatch_prefill(
                    x,
                    ids,
                    gates,
                    len(physical),
                    128,
                    0,
                    False,
                    slot.native_target() if slot else None,
                )
                view = DeepEPStreamingDispatch.from_runtime(
                    buffer=lanes,
                    raw=lanes.get_streaming_lane_view(),
                    source_topk_idx=ids,
                    transport_handle=handle,
                    transport_event=event,
                    single_slot=slot,
                )
                result = rows.launch(
                    view,
                    w13,
                    w2,
                    s13,
                    s2,
                    (128, 128),
                    swiglu_limit=10.0,
                    fold_route_weights=True,
                )
                lifecycle.retain(result)
                results.append((result, expected, logical, ids, main, slot, x, gates))
    # Defer byte checks until several generations have shared the same pool.
    totals = torch.zeros(5, device="cuda", dtype=torch.long)
    for result, expected, logical, ids, main, slot, _, _ in results:
        result.epoch_drained.synchronize()
        actual = result.output
        if actual.shape != expected.shape or actual.dtype != torch.bfloat16:
            raise ValueError("Wrong MoE output contract")
        totals[0] += actual.numel()
        totals[1] += (actual.view(torch.int16) != expected.view(torch.int16)).sum()
        totals[2] += (inverse[ids] != logical).sum()
        totals[3] += (ids != main).sum()
        totals[4] += int(slot is not None)
    dist.all_reduce(totals)
    report = dict(
        zip(
            (
                "elements",
                "bf16_mismatches",
                "logical_mismatches",
                "moves",
                "direct_slots",
            ),
            totals.tolist(),
        )
    )
    if second and submitted[-4:] != [(7, (3, 1)), (3, (7, 1, 5)), (2, (5, 1, 4)), (4, (3, 1, 7))]:
        raise RuntimeError(f"Unexpected bounded waits in the actual queue: {submitted}")
    report.update(ranks=ranks, local_experts=width, steps=len(cases), second_wait=second)
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path)
    args = parser.parse_args()
    from deep_ep import destroy_all_managed_nccl_comm

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    ranks = dist.get_world_size()
    if ranks not in (4, 8) or (ranks != 8 and args.layout):
        raise ValueError("Use EP4 or EP8 for async, EP8 for rawopt")
    layout = json.loads(args.layout.read_text())["physical_to_logical_map"] if args.layout else None
    from sglang.srt.layers.moe.token_dispatcher import deepep_v2

    # Exercise the prepared dispatcher's real buffer selection and lifetime.
    # A model-free worker needs only the process-local resource dictionary.
    resources = SimpleNamespace(buffers={})
    with patch.object(deepep_v2, "get_resources", return_value=resources):
        buffers = deepep_v2.DeepEPv2Buffer
        ep = buffers.get_buffer(
            dist.group.WORLD,
            hidden_size=HIDDEN,
            router_topk=6,
            num_max_dispatch_tokens_per_rank=CAPACITY,
            use_fp8_dispatch=True,
            allow_hybrid_mode=False,
        )
        report = run(ep, rank, layout)
        buffers.destroy()
    destroy_all_managed_nccl_comm()
    dist.destroy_process_group()
    if rank == 0:
        print(json.dumps(report), flush=True)
    if (
        report["bf16_mismatches"]
        or report["logical_mismatches"]
        or report["direct_slots"] != 2 * ranks
    ):
        raise RuntimeError(str(report))
    if layout and report["moves"] == 0:
        raise RuntimeError("No physical replica was exercised")


if __name__ == "__main__":
    main()

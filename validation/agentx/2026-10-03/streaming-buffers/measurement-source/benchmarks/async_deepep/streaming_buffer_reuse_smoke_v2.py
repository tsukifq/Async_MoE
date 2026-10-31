#!/usr/bin/env python3
"""EP8 correctness check for queued generations and packed-slot capacity changes.

This is a protocol/numerical check, not a latency benchmark. Consumer completion
is submitted for each generation; host checks happen only after all eight have
been queued. The native slot acquisition may apply its intended backpressure.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.async_deepep.fp8_streaming_layer_smoke import _check_reference, _make_inputs
from benchmarks.common.layer import SMOKE_ENV


def worker(rank, args):
    import deep_ep
    import torch
    import torch.distributed as dist
    from deep_ep.utils.envs import init_dist
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    from sglang.srt.layers.moe.deepep_streaming import DeepEPStreamingDispatch, launch_fp8_streaming_moe

    _, _, group = init_dist(rank, 8, seed=20261003)
    hidden, intermediate, experts = 4096, 2048, 32
    buffer = deep_ep.ElasticBuffer(group, num_max_tokens_per_rank=128,
                                  hidden=hidden, num_topk=6, use_fp8_dispatch=True,
                                  allow_hybrid_mode=False, allow_multiple_reduction=False,
                                  explicitly_destroy=True)
    w13 = torch.randn((experts, 2 * intermediate, hidden), device='cuda').to(torch.float8_e4m3fn)
    w2 = torch.randn((experts, hidden, intermediate), device='cuda').to(torch.float8_e4m3fn)
    s13 = torch.full((experts, 2 * intermediate // 128, hidden // 128),
                     .03125, device='cuda', dtype=torch.float32)
    s2 = torch.full((experts, hidden // 128, intermediate // 128),
                    .03125, device='cuda', dtype=torch.float32)
    streams = tuple(torch.cuda.Stream() for _ in range(8))
    drain = torch.cuda.Stream()
    pending, pointers = [], []
    torch.cuda.synchronize()
    for iteration in range(8):
        # Both slots first repeat at one capacity, then have to replace their
        # storage at a smaller capacity. Every generation changes its payload.
        capacity = 128 if iteration < 4 else 64
        tokens = 16 if args.active_source is None or rank == args.active_source else 0
        routing = args.routing
        if args.vary_routing:
            routing = 'single-destination' if iteration % 4 == 1 else 'spread'
            if iteration % 4 == 2 and rank == 0 or iteration % 4 == 3 and rank != 0:
                tokens = 0
        x, routes, weights = _make_inputs(torch, rank, 8, tokens, hidden, routing, 6)
        x = (x * (1 + .125 * iteration)).contiguous()
        weights = (weights * (1 + .0625 * iteration)).contiguous()
        x_fp8 = sglang_per_token_group_quant_fp8(
            x, 128, column_major_scales=True, scale_tma_aligned=True)
        bulk, _, _, handle, event = buffer.dispatch(
            x_fp8, topk_idx=routes, topk_weights=weights, num_experts=256,
            num_max_tokens_per_rank=capacity, expert_alignment=128,
            previous_event=deep_ep.ElasticBuffer.capture(),
            async_with_compute_stream=True, allocate_on_comm_stream=True,
            do_handle_copy=True, do_cpu_sync=False, do_expand=True,
            do_zero_padding=False, use_tma_aligned_col_major_sf=True)
        assert all(t.numel() == 0 for t in bulk), 'Unused bulk payload was allocated'
        dispatch = DeepEPStreamingDispatch.from_runtime(
            buffer=buffer, raw=buffer.get_streaming_lane_view(),
            source_topk_idx=routes, transport_handle=handle, transport_event=event)
        assert dispatch.generation == iteration + 1
        pointers.append(dict(x=dispatch.x.data_ptr(), sf=dispatch.sf.data_ptr(),
                             weights=dispatch.route_weights.data_ptr(),
                             metadata=dispatch.src_metadata.data_ptr(),
                             psum=dispatch.expert_psum.data_ptr()))
        result = launch_fp8_streaming_moe(
            dispatch, w13, w2, s13, s2, (128, 128), swiglu_limit=10,
            streams=streams, drain_stream=drain)
        result.source_ready.current_stream_wait()
        # Snapshot the source output on the consuming stream before the next
        # generation. Retain its inputs for an independent dense oracle later.
        pending.append((x_fp8, routes, weights, result.output.clone()))
        event.current_stream_wait(release_handle=True)
    torch.cuda.synchronize()
    for start in (0, 4):
        for i in range(start + args.slots, start + 4):
            assert pointers[i] == pointers[i - args.slots], 'Packed storage was not reused'
    checks = []
    for i, (x_fp8, routes, weights, output) in enumerate(pending):
        check = _check_reference(torch, dist, group, rank, x_fp8, routes, weights,
                                 w13, w2, s13, s2, output, 10)
        assert check['pass'], (rank, i, check)
        checks.append(check)
    payload = dict(rank=rank, generations=8, pointers=pointers, reference=checks,
                   allocator_retries=torch.cuda.memory_stats()['num_alloc_retries'])
    rows = [None] * 8
    dist.all_gather_object(rows, payload, group=group)
    if rank == 0:
        args.output.write_text(json.dumps(dict(status='PASS', slots=args.slots,
            routing=args.routing, active_source=args.active_source,
            vary_routing=args.vary_routing,
            capacity_sequence=[128]*4+[64]*4, ranks=rows), indent=2) + '\n')
    dist.barrier(group=group)
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slots', type=int, choices=(1, 2), default=2)
    parser.add_argument('--routing', choices=('spread', 'single-destination'), default='spread')
    parser.add_argument('--active-source', type=int, choices=range(8))
    parser.add_argument('--vary-routing', action='store_true',
                        help='Alternate full, single-destination and empty-source generations')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    if args.vary_routing and args.active_source is not None:
        parser.error('--vary-routing controls active sources itself')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(SMOKE_ENV)
    os.environ.update(EP_STREAMING_SKIP_BULK_ALLOC='1', EP_STREAMING_PACKED_BUFFER_SLOTS=str(args.slots),
        EP_STREAMING_COPY_NUM_WARPS='8', EP_STREAMING_COPY_DEVICE_WAIT='1',
        EP_STREAMING_COMBINE_REDUCE_BLOCKS='16', SGLANG_DEEPEP_STREAMING_WAVE_SIZE='8',
        SGLANG_DEEPEP_STREAMING_RANK_MERGE='1', SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION='1',
        SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE='1', SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS='78',
        SGLANG_DEEPEP_STREAMING_EXPECTED_M_PER_EXPERT='off', SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM='1',
        MASTER_ADDR='127.0.0.1', MASTER_PORT='29979')
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=8, join=True)

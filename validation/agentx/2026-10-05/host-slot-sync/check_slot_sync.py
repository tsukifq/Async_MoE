#!/usr/bin/env python3
"""EP8 grouped pack/return and adaptive-policy correctness stress, not a speed test.

Compare identical inputs and weights for waves 8, 4 and 2. Retain inputs and
outputs across queued generations; verify each arm with an independent dense
oracle after completion. Deliberate skew stresses readiness and buffer reuse.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/workspace')
sys.path.insert(0, str(ROOT))

from benchmarks.async_deepep.fp8_streaming_layer_smoke import _check_reference, _make_inputs
from benchmarks.common.layer import SMOKE_ENV

# The reused smoke helper prepends the main checkout. This experiment uses an
# isolated worktree, so establish and verify that import after loading helpers.
SGLANG_PYTHON = Path(os.environ['ASYNCEP_TEST_SGLANG_PYTHON']).resolve()
sys.path.insert(0, str(SGLANG_PYTHON))


def worker(rank, args):
    import deep_ep
    import torch
    import torch.distributed as dist
    from deep_ep.utils.envs import init_dist
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    from sglang.srt.layers.moe.deepep_streaming import DeepEPStreamingDispatch, launch_fp8_streaming_moe
    import sglang.srt.layers.moe.deepep_streaming as adapter
    assert Path(adapter.__file__).resolve().is_relative_to(SGLANG_PYTHON), adapter.__file__

    _, _, group = init_dist(rank, 8, seed=20261004)
    hidden, intermediate, experts = 4096, 2048, 32
    buffer = deep_ep.ElasticBuffer(group, num_max_tokens_per_rank=args.max_tokens,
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
    pending, pointers, pair_results = [], [], []
    torch.cuda.synchronize()
    modes = (
        ("reference-full", 8, False, False, False, False),
        ("reference-pair", 2, False, False, False, False),
        ("size-groups", 8, False, False, False, False),
    )
    selected_waves = []
    original_launch = adapter._launch_streaming_moe_waves
    def audited_launch(*positional, **kwargs):
        selected_waves.append(dict(wave=kwargs["wave_size"], groups=kwargs.get("source_groups")))
        return original_launch(*positional, **kwargs)
    adapter._launch_streaming_moe_waves = audited_launch
    for iteration in range(args.groups):
        # Both slots first repeat at one capacity, then have to replace their
        # storage at a smaller capacity. Every generation changes its payload.
        capacity = args.max_tokens if iteration < args.groups // 2 else args.max_tokens // 2
        tokens = min(args.tokens, capacity) if args.active_source is None or rank == args.active_source else 0
        routing = args.routing
        if args.vary_routing:
            routing = 'single-destination' if iteration % 6 == 1 else 'spread'
            if (iteration % 6 == 2 and rank == 0 or iteration % 6 == 3 and rank != iteration % 8
                    or iteration % 6 == 4 or iteration % 6 == 5 and rank >= 3):
                tokens = 0
        if args.policy_shapes:
            patterns = ([4096]*8, [4096,0,4096,64,4096,0,256,4096],
                        [2048,4096,128,4096,0,2048,0,512], [0]*8,
                        [0,0,4096,0,0,0,0,0], [2047,2048,4095,4096,32,0,0,0])
            tokens = min(patterns[iteration % len(patterns)][rank], capacity)
        x, routes, weights = _make_inputs(torch, rank, 8, tokens, hidden, routing, 6)
        if args.vary_routing and iteration % 6 == 2:
            # Two contributions per destination exercise the BF16-add path.
            ids = torch.arange(6, device='cuda')
            routes[:] = (ids // 2 * 32 + ids % 2).to(routes.dtype)
        x = (x * (1 + .125 * iteration)).contiguous()
        weights = (weights * (1 + .0625 * iteration)).contiguous()
        x_fp8 = sglang_per_token_group_quant_fp8(
            x, 128, column_major_scales=True, scale_tma_aligned=True)
        from sglang.srt.layers import dp_attention
        counts = [None] * 8
        dist.all_gather_object(counts, tokens, group=group)
        dp_attention._DpGatheredBufferWrapper._global_num_tokens = counts
        outputs = []
        for mode, (label, wave, fused_pack, merged_return, adaptive, merged_input) in enumerate(modes):
            os.environ['SGLANG_DEEPEP_STREAMING_SIZE_GROUPS'] = str(int(label == 'size-groups'))
            os.environ['SGLANG_DEEPEP_STREAMING_FUSED_INPUT_PACK'] = str(int(fused_pack))
            os.environ['SGLANG_DEEPEP_STREAMING_ADAPTIVE_SOURCE_WAVES'] = str(int(adaptive))
            os.environ['SGLANG_DEEPEP_STREAMING_HOPPER_INBOUND_RETURN_WAIT'] = '1'

            merged_x, rows = int(merged_input), 32
            os.environ['SGLANG_DEEPEP_STREAMING_WAVE_SIZE'] = str(wave)
            os.environ['SGLANG_DEEPEP_STREAMING_HOPPER_SOURCE_WAVES'] = str(int(wave != 8))
            blocks, direct, compact = 64, 0, 1
            os.environ['EP_STREAMING_DIRECT_MERGED_X'] = str(merged_x)
            from sglang.srt.layers.moe.deepep_streaming_config import resolve_streaming_source_wave_size
            input_wave = resolve_streaming_source_wave_size(counts, lanes=8, topk=6, local_experts=32) if adaptive else wave
            os.environ['EP_STREAMING_MERGED_WAVE_SIZE'] = str(input_wave)
            os.environ['SGLANG_DEEPEP_STREAMING_SCALE_PACK'] = '1'
            os.environ['EP_STREAMING_COMBINE_REDUCE_BLOCKS'] = str(blocks)
            os.environ['EP_STREAMING_REDUCE_DIRECT_STORE'] = str(direct)
            os.environ['EP_STREAMING_REDUCE_COMPACT_SLOTS'] = str(compact)
            os.environ['SGLANG_DEEPEP_STREAMING_X_PACK_ROWS'] = str(rows)
            os.environ['SGLANG_DEEPEP_STREAMING_MERGED_RETURN'] = str(int(merged_return))
            # Different source arrival times exercise counts-ready independently
            # of payload-ready. Delays are correctness stress, not timed work.
            torch.cuda._sleep(((rank + iteration) % 8) * 200000)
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
            assert dispatch.x_is_rank_merged == bool(merged_x)
            assert dispatch.generation == iteration * len(modes) + mode + 1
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
            outputs.append(result.output.clone())
            event.current_stream_wait(release_handle=True)
        pair_results.append(outputs)
        pending.append((x_fp8, routes, weights, outputs))
    torch.cuda.synchronize()
    segment = args.groups // 2 * len(modes)
    comparisons = []
    for generation, outputs in enumerate(pair_results):
        for (label, wave, _, _, _, _), output in zip(modes[1:], outputs[1:]):
            ref, actual = outputs[0].float(), output.float()
            mse = (actual - ref).square().sum()
            nrmse = (mse / ref.square().sum().clamp_min(1e-30)).sqrt().item()
            maximum = (actual - ref).abs().max().item() if actual.numel() else 0.0
            assert torch.equal(output.view(torch.int16), outputs[0].view(torch.int16)), (rank, generation, label, nrmse, maximum)
            comparisons.append(dict(generation=generation, mode=label, wave=wave, nrmse=nrmse, max_abs=maximum,
                                    bitwise_equal=torch.equal(output.view(torch.int16), outputs[0].view(torch.int16))))
    checks = []
    for i, (x_fp8, routes, weights, outputs) in enumerate(pending if not args.skip_reference else []):
        for (label, wave, _, _, _, _), output in zip(modes, outputs):
            check = _check_reference(torch, dist, group, rank, x_fp8, routes, weights,
                                     w13, w2, s13, s2, output, 10)
            assert check['pass'], (rank, i, wave, check)
            checks.append(dict(generation=i, mode=label, wave=wave, **check))
    stats = buffer.runtime.get_streaming_slot_wait_stats()
    assert stats[2] <= args.max_inflight if args.gpu_wait else stats[2] == 0, stats
    payload = dict(output_sha256=[[hashlib.sha256(out.view(torch.int16).cpu().numpy().tobytes()).hexdigest() for out in outputs] for outputs in pair_results], slot_wait_stats=stats, rank=rank, generations=args.groups*len(modes), selected_waves=selected_waves, comparisons=comparisons, pointers=pointers, reference=checks,
                   allocator_retries=torch.cuda.memory_stats()['num_alloc_retries'])
    rows = [None] * 8
    dist.all_gather_object(rows, payload, group=group)
    if rank == 0:
        args.output.write_text(json.dumps(dict(status='PASS', gpu_wait=args.gpu_wait, lane_drain=args.lane_drain, max_inflight=args.max_inflight, slots=args.slots,
            routing=args.routing, active_source=args.active_source,
            vary_routing=args.vary_routing,
            tokens=args.tokens, reference_skipped=args.skip_reference, scratch_reuse=args.scratch_reuse,
            capacity_sequence=[args.max_tokens]*segment+[args.max_tokens//2]*segment,
            ranks=rows), indent=2) + '\n')
    dist.barrier(group=group)
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-wait', type=int, choices=(0,1), default=0)
    parser.add_argument('--lane-drain', type=int, choices=(0,1), default=0)
    parser.add_argument('--max-inflight', type=int, choices=range(1,9), default=3)
    parser.add_argument('--slots', type=int, choices=(0, 1, 2), default=2)
    parser.add_argument('--tokens', type=int, default=16)
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--policy-shapes', action='store_true')
    parser.add_argument('--groups', type=int, default=6)
    parser.add_argument('--skip-reference', action='store_true', help='Compare against full-wave only for large shapes')
    parser.add_argument('--scratch-reuse', type=int, choices=(0, 1), default=1)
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
    os.environ.update(EP_STREAMING_SLOT_GPU_WAIT=str(args.gpu_wait),
                      EP_STREAMING_SLOT_LANE_DRAIN=str(args.lane_drain),
                      EP_STREAMING_SLOT_MAX_INFLIGHT=str(args.max_inflight))
    os.environ.update(EP_STREAMING_SKIP_BULK_ALLOC='1', EP_STREAMING_PACKED_BUFFER_SLOTS=str(args.slots),
        EP_STREAMING_COPY_NUM_WARPS='8', EP_STREAMING_COPY_DEVICE_WAIT='1',
        EP_STREAMING_COMBINE_REDUCE_BLOCKS='64', EP_STREAMING_COMBINE_RETURN_BLOCKS='8', SGLANG_DEEPEP_STREAMING_WAVE_SIZE='8',
        SGLANG_DEEPEP_STREAMING_RANK_MERGE='1', SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION='1',
        SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE=str(args.scratch_reuse), SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS='78',
        SGLANG_DEEPEP_STREAMING_EXPECTED_M_PER_EXPERT='off', SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM='1',
        MASTER_ADDR='127.0.0.1', MASTER_PORT='29995')
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=8, join=True)

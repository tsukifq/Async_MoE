#!/usr/bin/env python3
"""Compare native reducers on identical pre-ready buffers; no protocol waits.

Each arm uses a fresh generation, with all returns complete before reduce.
All arms use the same source values and routes; every generation has one reduce.
Use kernel durations correlated to NVTX, not host or event elapsed time.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from benchmarks.common.layer import SMOKE_ENV
from benchmarks.async_deepep.fp8_streaming_layer_smoke import _make_inputs

ARMS = [(f'tma{b}', b, 0, 0) for b in (16, 32, 64)] + [
    ('compact16', 16, 0, 1), ('direct16', 16, 1, 0),
    ('both16', 16, 1, 1), ('direct32', 32, 1, 0),
    ('both32', 32, 1, 1), ('direct64', 64, 1, 0), ('both64', 64, 1, 1),
    ('compact32', 32, 0, 1), ('compact64', 64, 0, 1)]


def worker(rank, args):
    import deep_ep
    import torch
    import torch.distributed as dist
    from deep_ep.utils.envs import init_dist
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    from sglang.srt.layers.moe.deepep_streaming import DeepEPStreamingDispatch
    _, _, group = init_dist(rank, 8, seed=20261003)
    buffer = deep_ep.ElasticBuffer(group, num_max_tokens_per_rank=4096, hidden=4096,
        num_topk=6, use_fp8_dispatch=True, allow_hybrid_mode=False,
        allow_multiple_reduction=False, explicitly_destroy=True)
    streams = [torch.cuda.Stream() for _ in range(8)]
    selected = [a for a in ARMS if not args.arms or a[0] in args.arms]
    assert selected[0][0] == 'tma16', 'First arm must establish the original reference'
    checks = []
    for ci, case in enumerate(('single4096', 'full4096', 'ragged', 'one_dst', 'two_dst', 'empty')):
        tokens = 4096 if case == 'full4096' or (case == 'single4096' and rank == 0) else 0
        if case == 'ragged':
            tokens = [0, 1, 17, 127, 317, 1024, 2048, 4096][rank]
        if case in ('one_dst', 'two_dst'):
            tokens = 1024
        x, routes, weights = _make_inputs(torch, rank, 8, tokens, 4096,
            'single-destination' if case == 'one_dst' else 'spread', 6)
        if case == 'two_dst':
            ids = torch.arange(6, device='cuda')
            routes[:] = ids // 3 * 32 + ids % 3
        weights *= 1 + .125 * ci
        x_fp8 = sglang_per_token_group_quant_fp8(x, 128, column_major_scales=True, scale_tma_aligned=True)
        baseline = None
        for repeat in range(args.repeats):
            # Alternate order; first repeat establishes the TMA reference.
            arms = selected if repeat % 2 == 0 else list(reversed(selected))
            for label, blocks, direct, compact in arms:
                _, _, _, handle, event = buffer.dispatch(x_fp8, topk_idx=routes, topk_weights=weights,
                    num_experts=256, num_max_tokens_per_rank=4096, expert_alignment=128,
                    previous_event=deep_ep.ElasticBuffer.capture(), async_with_compute_stream=True,
                    allocate_on_comm_stream=True, do_handle_copy=True, do_cpu_sync=False,
                    do_expand=True, do_zero_padding=False, use_tma_aligned_col_major_sf=True)
                view = DeepEPStreamingDispatch.from_runtime(buffer=buffer, raw=buffer.get_streaming_lane_view(),
                    source_topk_idx=routes, transport_handle=handle, transport_event=event)
                torch.cuda.synchronize()
                # Identical, nontrivial weighted BF16 vectors for every reducer arm.
                values = (view.x.to(torch.bfloat16).float() * (rank+1) * view.route_weights[..., None]).to(torch.bfloat16)
                torch.cuda.synchronize()
                for lane, stream in enumerate(streams):
                    with torch.cuda.stream(stream):
                        buffer.streaming_combine_return(values[lane], view.src_metadata[lane*4096:(lane+1)*4096],
                                                        lane, view.generation)
                        buffer.release_streaming_lane(lane, view.generation)
                torch.cuda.synchronize()
                dist.barrier(group=group)
                torch.cuda.synchronize()
                os.environ['EP_STREAMING_COMBINE_REDUCE_BLOCKS'] = str(blocks)
                os.environ['EP_STREAMING_REDUCE_DIRECT_STORE'] = str(direct)
                os.environ['EP_STREAMING_REDUCE_COMPACT_SLOTS'] = str(compact)
                torch.cuda.nvtx.range_push(f'reduce_ab/{case}/{label}/{repeat}/{rank}')
                combined, ready = buffer.streaming_combine_reduce(routes, view.generation)
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                if baseline is None:
                    baseline = combined.clone()
                assert torch.equal(baseline, combined), (case, label, repeat, rank)
                dist.barrier(group=group)
                torch.cuda.synchronize()
                buffer.release_streaming_lane_view()
                event.current_stream_wait(release_handle=True)
                del view, values, combined
        checks.append(dict(case=case, tokens=tokens, arms=len(selected), repeats=args.repeats,
                           bitwise_equal=True))
        dist.barrier(group=group)
        torch.cuda.synchronize()
        del baseline
        if rank == 0:
            print('PASS', case, flush=True)
    rows = [None]*8
    dist.all_gather_object(rows, dict(rank=rank, checks=checks,
        allocator_retries=torch.cuda.memory_stats()['num_alloc_retries']), group=group)
    if rank == 0:
        args.output.write_text(json.dumps(dict(status='PASS', arms=selected, ranks=rows), indent=2)+'\n')
    dist.barrier(group=group)
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=6)
    p.add_argument('--arms', nargs='+', choices=[a[0] for a in ARMS])
    args = p.parse_args()
    assert not args.output.exists()
    os.environ.update(SMOKE_ENV)
    os.environ.update(EP_STREAMING_SKIP_BULK_ALLOC='1', EP_STREAMING_PACKED_BUFFER_SLOTS='1',
        EP_STREAMING_COPY_NUM_WARPS='8', EP_STREAMING_COPY_DEVICE_WAIT='1',
        EP_STREAMING_COMBINE_RETURN_BLOCKS='8', MASTER_ADDR='127.0.0.1', MASTER_PORT='29991')
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=8, join=True)

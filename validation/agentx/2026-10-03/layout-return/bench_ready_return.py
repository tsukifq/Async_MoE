#!/usr/bin/env python3
"""Profile return/reduce after all payloads and previous-generation ACKs are ready.

Synchronizations are outside the measured native kernels. This isolates data
work; it does not predict asynchronous end-to-end performance.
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


def worker(rank, args):
    import deep_ep
    import torch
    import torch.distributed as dist
    from deep_ep.utils.envs import init_dist
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    from sglang.srt.layers.moe.deepep_streaming import DeepEPStreamingDispatch
    from sglang.srt.layers.moe.deepep_streaming_kernels import (
        build_rank_merged_expert_layout, pack_rank_merged_rows, scatter_rank_merged_rows,
    )
    _, _, group = init_dist(rank, 8, seed=20261003)
    buffer = deep_ep.ElasticBuffer(group, num_max_tokens_per_rank=4096, hidden=4096,
                                  num_topk=6, use_fp8_dispatch=True, allow_hybrid_mode=False,
                                  allow_multiple_reduction=False, explicitly_destroy=True)
    streams = [torch.cuda.Stream() for _ in range(8)]
    summaries = []
    for case in ('single', 'full'):
        tokens = 4096 if case == 'full' or rank == 0 else 0
        x, routes, weights = _make_inputs(torch, rank, 8, tokens, 4096, 'spread', 6)
        x_fp8 = sglang_per_token_group_quant_fp8(x, 128, column_major_scales=True, scale_tma_aligned=True)
        for blocks in (2, 4, 8):
            os.environ['EP_STREAMING_COMBINE_RETURN_BLOCKS'] = str(blocks)
            for repeat in range(4):
                baseline = None
                for merged in (False, True):
                    _, _, _, handle, event = buffer.dispatch(
                        x_fp8, topk_idx=routes, topk_weights=weights, num_experts=256,
                        num_max_tokens_per_rank=4096, expert_alignment=128,
                        previous_event=deep_ep.ElasticBuffer.capture(), async_with_compute_stream=True,
                        allocate_on_comm_stream=True, do_handle_copy=True, do_cpu_sync=False,
                        do_expand=True, do_zero_padding=False, use_tma_aligned_col_major_sf=True)
                    view = DeepEPStreamingDispatch.from_runtime(buffer=buffer, raw=buffer.get_streaming_lane_view(),
                        source_topk_idx=routes, transport_handle=handle, transport_event=event)
                    torch.cuda.synchronize()
                    layout = build_rank_merged_expert_layout(view.expert_psum.contiguous(), view.x.size(1))
                    values = (view.x.to(torch.bfloat16).float() * (rank+1)).to(torch.bfloat16)
                    output = torch.empty((values.size(0)*values.size(1), 4096), device='cuda', dtype=torch.bfloat16)
                    row_map = torch.empty(values.shape[:2], device='cuda', dtype=torch.int32)
                    pack_rank_merged_rows(values, output, layout, row_map=row_map)
                    torch.cuda.synchronize()
                    dist.barrier(group=group)
                    torch.cuda.synchronize()
                    # Every prior reduce and ACK has completed on every rank.
                    label = f'ready_return/{case}/{blocks}/{int(merged)}/{repeat}/{rank}'
                    torch.cuda.nvtx.range_push(label)
                    if not merged:
                        scatter_rank_merged_rows(output, values, layout, route_weights=view.route_weights)
                    torch.cuda.synchronize()
                    for lane, stream in enumerate(streams):
                        metadata = view.src_metadata[lane*4096:(lane+1)*4096]
                        with torch.cuda.stream(stream):
                            if merged:
                                buffer.streaming_combine_return_merged(output, row_map[lane], view.route_weights[lane],
                                                                       metadata, lane, view.generation)
                            else:
                                buffer.streaming_combine_return(values[lane], metadata, lane, view.generation)
                            buffer.release_streaming_lane(lane, view.generation)
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
                    # All destinations have finished all returns before reduce.
                    dist.barrier(group=group)
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_push(label.replace('ready_return/', 'ready_reduce/'))
                    combined, ready = buffer.streaming_combine_reduce(routes, view.generation)
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
                    buffer.release_streaming_lane_view()
                    torch.cuda.synchronize()
                    event.current_stream_wait(release_handle=True)
                    if not merged:
                        baseline = combined.clone()
                    else:
                        assert torch.equal(baseline, combined), (rank, case, blocks, repeat)
                    del view, layout, values, output, row_map, combined
            summaries.append(dict(case=case, blocks=blocks, bitwise_equal=True))
            if rank == 0:
                print('PASS', case, blocks, flush=True)
    rows = [None]*8
    dist.all_gather_object(rows, dict(rank=rank, checks=summaries), group=group)
    if rank == 0:
        args.output.write_text(json.dumps(dict(status='PASS', ranks=rows), indent=2)+'\n')
    dist.barrier(group=group)
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    os.environ.update(SMOKE_ENV)
    os.environ.update(EP_STREAMING_SKIP_BULK_ALLOC='1', EP_STREAMING_PACKED_BUFFER_SLOTS='1',
        EP_STREAMING_COPY_NUM_WARPS='8', EP_STREAMING_COPY_DEVICE_WAIT='1',
        EP_STREAMING_COMBINE_REDUCE_BLOCKS='16', MASTER_ADDR='127.0.0.1', MASTER_PORT='29990')
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=8, join=True)

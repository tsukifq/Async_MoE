#!/usr/bin/env python3
"""Bitwise layout checks and CUDA-graph scale-pack microbench (no protocol waits)."""
import argparse
import json
from pathlib import Path
import statistics

import torch
from sglang.srt.layers.moe.deepep_streaming_kernels import (
    build_rank_merged_expert_layout, pack_rank_merged_rows, pack_rank_merged_scales,
)


def timing(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(100):
            fn()
    samples = []
    for _ in range(5):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000 / 100)
    return dict(median_us=statistics.median(samples), samples_us=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    torch.manual_seed(20261003)
    cap, lanes, experts, columns = 28544, 8, 32, 32
    scenarios = dict(single=[[96]*32]+[[0]*32 for _ in range(7)],
                     full=[[96]*32 for _ in range(8)],
                     ragged=[[0, 1, 127, 128, 129, 4097]+[i % 11]*26 for i in range(8)])
    results = []
    for name, counts in scenarios.items():
        starts, psum = [], []
        for lane_counts in counts:
            cursor, ss, pp = 0, [], []
            for count in lane_counts:
                ss.append(cursor)
                pp.append(cursor+count)
                cursor = (cursor+count+127)//128*128
            assert cursor <= cap
            starts.append(ss)
            psum.append(pp)
        layout = build_rank_merged_expert_layout(torch.tensor(psum, device='cuda', dtype=torch.int32), cap)
        source = torch.randn((lanes, columns, cap), device='cuda').transpose(1, 2)
        expected = torch.full((columns, lanes*cap), -12345., device='cuda').t()
        cursor = 0
        for expert in range(experts):
            for lane in range(lanes):
                count, begin = counts[lane][expert], starts[lane][expert]
                expected[cursor:cursor+count] = source[lane, begin:begin+count]
                cursor += count
            cursor = (cursor+127)//128*128
        output = torch.full_like(expected, -12345.)
        pack_rank_merged_rows(source, output, layout)
        assert torch.equal(output, expected), name
        # A separate row-map oracle checks all valid rows and untouched holes.
        x = torch.randn((lanes, cap, 256), device='cuda').to(torch.float8_e4m3fn)
        y = torch.empty((lanes*cap, 256), device='cuda', dtype=x.dtype)
        row_map = torch.full((lanes, cap), -1, device='cuda', dtype=torch.int32)
        expected_map = torch.full_like(row_map, -1)
        cursor = 0
        for expert in range(experts):
            for lane in range(lanes):
                count, begin = counts[lane][expert], starts[lane][expert]
                expected_map[lane, begin:begin+count] = torch.arange(cursor, cursor+count, device='cuda')
                cursor += count
            cursor = (cursor+127)//128*128
        pack_rank_merged_rows(x, y, layout, row_map=row_map)
        assert torch.equal(row_map, expected_map), name
        configs = {'generic': timing(lambda: pack_rank_merged_rows(source, output, layout))}
        for block in (32, 64, 128, 256):
            for parts in (1, 2, 4, 8):
                output.fill_(-12345.)
                fn = lambda: pack_rank_merged_scales(source, output, layout, block_m=block, row_parts=parts)
                fn()
                assert torch.equal(output, expected), (name, block, parts)
                configs[f'm{block}-p{parts}'] = timing(fn)
        results.append(dict(scenario=name, counts=counts, bitwise_equal=True, configs=configs))
        print(name, {k: round(v['median_us'], 3) for k, v in configs.items()}, flush=True)
    args.output.write_text(json.dumps(dict(status='PASS', scope='Synthetic pre-ready layout work; warm CUDA graph, not E2E',
                                          gpu=torch.cuda.get_device_name(), results=results), indent=2)+'\n')


if __name__ == '__main__':
    main()

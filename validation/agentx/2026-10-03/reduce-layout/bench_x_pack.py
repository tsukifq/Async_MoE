#!/usr/bin/env python3
"""Full-width FP8 pack tile ablation, independent row/padding/map oracle."""
import argparse
import json
from pathlib import Path
import statistics

import torch
from sglang.srt.layers.moe.deepep_streaming_kernels import build_rank_merged_expert_layout, pack_rank_merged_rows


def timing(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(50):
            fn()
    samples = []
    for _ in range(5):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b)*1000/50)
    return dict(median_us=statistics.median(samples), samples_us=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert not args.output.exists()
    torch.manual_seed(20261003)
    cap, lanes, experts, columns = 28544, 8, 32, 4096
    scenarios = dict(single=[[96]*32]+[[0]*32 for _ in range(7)],
        full=[[96]*32 for _ in range(8)],
        ragged=[[0, 1, 127, 128, 129, 4097]+[i % 11]*26 for i in range(8)],
        sparse=[[1 if e == i else 0 for e in range(32)] for i in range(8)])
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
        # uint8 input is interpreted as finite FP8 bytes; no large FP32 temporary.
        source = torch.randint(0, 120, (lanes, cap, columns), dtype=torch.uint8, device='cuda').view(torch.float8_e4m3fn)
        expected = torch.full((lanes*cap, columns), 255, dtype=torch.uint8, device='cuda')
        expected_map = torch.full((lanes, cap), -1, dtype=torch.int32, device='cuda')
        cursor = 0
        for expert in range(experts):
            for lane in range(lanes):
                count, begin = counts[lane][expert], starts[lane][expert]
                expected[cursor:cursor+count] = source.view(torch.uint8)[lane, begin:begin+count]
                expected_map[lane, begin:begin+count] = torch.arange(cursor, cursor+count, device='cuda')
                cursor += count
            cursor = (cursor+127)//128*128
        output_bytes = torch.empty_like(expected)
        output = output_bytes.view(source.dtype)
        row_map = torch.empty_like(expected_map)
        configs = {}
        for block in (8, 16, 32, 64):
            for parts in (1, 2, 4):
                output_bytes.fill_(255)
                row_map.fill_(-1)
                pack_rank_merged_rows(source, output, layout, row_map=row_map, block_m=block, row_parts=parts)
                assert torch.equal(output_bytes, expected), (name, block, parts, 'payload/padding')
                assert torch.equal(row_map, expected_map), (name, block, parts, 'map')
                configs[f'm{block}-p{parts}'] = timing(lambda: pack_rank_merged_rows(
                    source, output, layout, block_m=block, row_parts=parts))
        results.append(dict(scenario=name, counts=counts, bitwise_equal=True, configs=configs))
        print(name, {k: round(v['median_us'],3) for k,v in configs.items()}, flush=True)
        del source, expected, expected_map, output, output_bytes, row_map, layout
    args.output.write_text(json.dumps(dict(status='PASS', scope='Synthetic warm CUDA graph, pre-ready X pack only',
        results=results), indent=2)+'\n')


if __name__ == '__main__':
    main()

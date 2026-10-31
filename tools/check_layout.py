#!/usr/bin/env python3
"""Check the selected Triton layout/pack/scatter kernels on CPU or CUDA."""

import argparse
import os

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
args = parser.parse_args()
if args.device == "cpu":
    os.environ["TRITON_INTERPRET"] = "1"
else:
    os.environ.pop("TRITON_INTERPRET", None)

import importlib.util
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
PATH = (
    ROOT / "third_party/sglang/python/sglang/srt/layers/moe/deepep_streaming_kernels.py"
)
spec = importlib.util.spec_from_file_location("layout_under_test", PATH)
kernels = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = kernels
spec.loader.exec_module(kernels)


def check(counts, dtype):
    lanes, experts, capacity, alignment = 4, 5, 640, 128
    starts = [[0] * experts for _ in range(lanes)]
    psum = [[0] * experts for _ in range(lanes)]
    destinations = [[0] * experts for _ in range(lanes)]
    merged_psum = []
    merged_end = 0
    for expert in range(experts):
        merged_end = (merged_end + alignment - 1) // alignment * alignment
        for lane in range(lanes):
            previous = psum[lane][expert - 1] if expert else 0
            starts[lane][expert] = (previous + alignment - 1) // alignment * alignment
            psum[lane][expert] = starts[lane][expert] + counts[lane][expert]
            destinations[lane][expert] = merged_end
            merged_end += counts[lane][expert]
        merged_psum.append(merged_end)

    source_psum = torch.tensor(psum, dtype=dtype, device=args.device)
    source_starts, actual_counts, destination_starts = (
        torch.empty_like(source_psum) for _ in range(3)
    )
    end_offsets = torch.empty(experts, dtype=dtype, device=args.device)
    kernels._build_rank_merged_expert_layout_kernel[(1,)](
        source_psum,
        source_starts,
        actual_counts,
        destination_starts,
        end_offsets,
        lanes,
        experts,
        alignment,
        lanes,
        num_warps=1,
    )
    assert source_starts.tolist() == starts
    assert actual_counts.tolist() == counts
    assert destination_starts.tolist() == destinations
    assert end_offsets.tolist() == merged_psum
    layout = kernels.RankMergedExpertLayout(
        source_starts,
        actual_counts,
        destination_starts,
        end_offsets,
        capacity,
        alignment,
    )

    # Exercise both row-major activation and column-major packed scale strides.
    activation = torch.arange(
        lanes * capacity * 15, dtype=torch.float32, device=args.device
    ).reshape(lanes, capacity, 15)
    scales = (
        torch.arange(lanes * capacity * 8, dtype=torch.int32, device=args.device)
        .reshape(lanes, 8, capacity)
        .transpose(1, 2)
    )
    float_scales = scales.float()
    fp8_activation = (activation % 16).to(torch.float8_e4m3fn)
    for source in (activation, scales, float_scales, fp8_activation):
        columns = source.shape[2]
        if source is scales or source is float_scales:
            packed = torch.full(
                (columns, lanes * capacity), -7, dtype=source.dtype, device=args.device
            ).t()
        else:
            packed = torch.full(
                (lanes * capacity, columns), -7, dtype=source.dtype, device=args.device
            )
        expected = packed.clone()
        for lane in range(lanes):
            for expert in range(experts):
                start, dest, size = (
                    starts[lane][expert],
                    destinations[lane][expert],
                    counts[lane][expert],
                )
                expected[dest : dest + size] = source[lane, start : start + size]
        kernels.pack_rank_merged_rows(source, packed, layout)
        torch.testing.assert_close(packed.float(), expected.float(), rtol=0, atol=0)

    packed_activation = torch.full(
        (lanes * capacity, 15), -7, dtype=torch.float32, device=args.device
    )
    kernels.pack_rank_merged_rows(activation, packed_activation, layout)
    weights = torch.full((lanes, capacity), 0.5, device=args.device)
    output = torch.full_like(activation, -7)
    expected = output.clone()
    for lane in range(lanes):
        for expert in range(experts):
            start, size = starts[lane][expert], counts[lane][expert]
            expected[lane, start : start + size] = (
                activation[lane, start : start + size] * 0.5
            )
    kernels.scatter_rank_merged_rows(
        packed_activation, output, layout, route_weights=weights
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


if __name__ == "__main__":
    cases = [
        [[0, 1, 128, 129, 0], [0, 0, 129, 7, 1], [0, 9, 0, 0, 0], [0, 3, 128, 0, 0]],
        [[0] * 5 for _ in range(4)],
        [[1, 127, 128, 129, 0], [128, 0, 0, 0, 1], [0] * 5, [0] * 5],
    ]
    for dtype in (torch.int32, torch.int64):
        for counts in cases:
            check(counts, dtype)
    print(
        f"PASS ({args.device}): 6 layout/pack/weighted-scatter cases, including FP8, float/int scales, empty lanes and padding."
    )

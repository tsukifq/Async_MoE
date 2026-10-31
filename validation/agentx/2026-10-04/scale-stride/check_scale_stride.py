#!/usr/bin/env python3
"""Run the existing EP8 numerical stress check and audit real GEMM scale views.

This is a correctness/copy-elimination check, not an end-to-end speed test.
"""
import argparse
import functools
import importlib.util
import json
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent.parent / "source-waves/check_source_waves.py"
SPEC = importlib.util.spec_from_file_location("source_wave_check", BASE)
numerical = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = numerical
SPEC.loader.exec_module(numerical)


def worker(rank, args):
    import deep_gemm
    import torch

    calls = []
    original = deep_gemm.m_grouped_fp8_gemm_nt_contiguous

    @functools.wraps(original)
    def checked_gemm(a, *positional, **kwargs):
        scales = a[1]
        # Ask the actual DeepGEMM consumer: acceptable views must pass through
        # without a new allocation or a layout conversion.
        normalized = deep_gemm.get_mn_major_tma_aligned_tensor(scales)
        assert normalized.data_ptr() == scales.data_ptr(), (scales.shape, scales.stride())
        assert scales.stride() == (1, scales.size(0)), scales.stride()
        calls.append(dict(shape=list(scales.shape), stride=list(scales.stride()),
                          offset=scales.storage_offset(), pointer_preserved=True))
        with torch.profiler.record_function("scale_stride.checked_gemm"):
            return original(a, *positional, **kwargs)

    deep_gemm.m_grouped_fp8_gemm_nt_contiguous = checked_gemm
    if args.profile and rank == 0:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            numerical.worker(rank, args)
        prof.export_chrome_trace(str(args.output.with_suffix(".trace.json")))
    else:
        numerical.worker(rank, args)
    args.output.with_suffix(f".rank{rank}.scales.json").write_text(
        json.dumps(dict(rank=rank, gemm_calls=len(calls), scales=calls), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slots", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--groups", type=int, default=6)
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--scratch-reuse", type=int, choices=(0, 1), default=1)
    parser.add_argument("--routing", choices=("spread", "single-destination"), default="spread")
    parser.add_argument("--active-source", type=int, choices=range(8))
    parser.add_argument("--vary-routing", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Capture rank 0 native kernels with Kineto")
    parser.add_argument("--inbound-return-wait", action="store_true",
                        help="Also check full-wave inbound-return gating against the source-wave oracle")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(numerical.SMOKE_ENV)
    os.environ.update(
        EP_STREAMING_SKIP_BULK_ALLOC="1", EP_STREAMING_PACKED_BUFFER_SLOTS=str(args.slots),
        EP_STREAMING_COPY_NUM_WARPS="8", EP_STREAMING_COPY_DEVICE_WAIT="1",
        EP_STREAMING_COMBINE_REDUCE_BLOCKS="64", EP_STREAMING_COMBINE_RETURN_BLOCKS="8",
        SGLANG_DEEPEP_STREAMING_WAVE_SIZE="8", SGLANG_DEEPEP_STREAMING_RANK_MERGE="1",
        SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION="1",
        SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE=str(args.scratch_reuse),
        SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS="78", SGLANG_DEEPEP_STREAMING_EXPECTED_M_PER_EXPERT="off",
        SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM="1", MASTER_ADDR="127.0.0.1", MASTER_PORT="29993")
    os.environ["SGLANG_DEEPEP_STREAMING_HOPPER_INBOUND_RETURN_WAIT"] = str(int(args.inbound_return_wait))
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=8, join=True)

"""Inspect one intended runtime before starting distributed workers."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import sys
from pathlib import Path


def nccl_runtime():
    """Read the loaded library. The torch build can report different headers."""
    libraries = sorted(
        {
            line.split(maxsplit=5)[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "/libnccl.so" in line
        }
    )
    if len(libraries) != 1:
        raise RuntimeError(f"Expected one loaded NCCL library, got {libraries}")
    handle = ctypes.CDLL(libraries[0])
    version = ctypes.c_int()
    if handle.ncclGetVersion(ctypes.byref(version)):
        raise RuntimeError("Failed to query NCCL")
    major, minor_patch = divmod(version.value, 10000)
    return libraries[0], (major, *divmod(minor_patch, 100))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("public", "async", "rawopt"))
    parser.add_argument("--runtime", type=Path, help="also check the prepared SGLang tree for EP8")
    parser.add_argument("--ranks", type=int, choices=(2, 4, 8), help="minimum visible GPU count")
    args = parser.parse_args()
    if args.runtime:
        sys.path.insert(0, str(args.runtime.resolve()))
    import deep_ep
    import torch

    protocol = getattr(deep_ep._C, "prefill_lanes_version", 0)
    count = torch.cuda.device_count()
    nccl, version = nccl_runtime()
    versions = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_nccl": torch.cuda.nccl.version(),
        "nccl_runtime": version,
        "nccl_library": nccl,
        "deep_ep": deep_ep.__version__,
        "extension": str(Path(deep_ep._C.__file__).resolve()),
        "prefill_lanes_version": protocol,
        "gpus": count,
    }
    problems = []
    if not deep_ep.__version__.startswith("2.6."):
        problems.append("Expected DeepEP 2.6")
    if args.mode == "public" and protocol:
        problems.append("Use the unmodified DeepEP build for a stock comparison")
    if args.mode != "public" and protocol != 1:
        problems.append("Missing Async MoE native extension")
    needed = args.ranks or 0
    if args.runtime:
        needed = 8
        spec = importlib.util.find_spec("sglang")
        versions["sglang"] = spec.origin if spec else None
        if (
            not spec
            or not spec.origin
            or Path(spec.origin).resolve().parent != args.runtime.resolve() / "sglang"
        ):
            problems.append("The prepared SGLang package is not first on the import path")
        moe = args.runtime / "sglang/srt/layers/moe"
        if not (moe / "token_dispatcher/deepep_v2_async.py").is_file():
            problems.append("Missing SGLang integration")
        if args.mode != "public" and not (moe / "librow_budget_ep8.so").is_file():
            problems.append("Missing compiled submitter")
    if count < needed:
        problems.append(f"Expected {needed} visible devices")
    if count and needed:
        versions["devices"] = [torch.cuda.get_device_name(i) for i in range(min(needed, count))]
        if args.mode != "public" and any(
            torch.cuda.get_device_capability(i) != (9, 0) for i in range(min(needed, count))
        ):
            problems.append("This release targets SM90 GPUs")
    print(json.dumps(versions, indent=2))
    if problems:
        raise SystemExit("\n".join(problems))


if __name__ == "__main__":
    main()

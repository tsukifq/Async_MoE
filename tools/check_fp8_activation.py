#!/usr/bin/env python3
"""Check float-scale fused SiLU/FP8 quantization against a PyTorch reference."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/sglang/python"))

import torch
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8


def check(rows, column_major, masked=False):
    torch.manual_seed(20261001)
    # The masked scheduler requires 16 groups along the output hidden axis.
    shape = (3, rows, 4096) if masked else (rows, 512)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    counts = (
        torch.tensor([rows, rows // 3, 0], device="cuda", dtype=torch.int32)
        if masked
        else None
    )
    if masked:
        valid = torch.arange(rows, device="cuda")[None, :] < counts[:, None]
        x[~valid] = float("nan")
    q, scales = sglang_per_token_group_quant_fp8(
        x,
        128,
        column_major_scales=column_major,
        scale_tma_aligned=column_major,
        scale_ue8m0=False,
        fuse_silu_and_mul=True,
        masked_m=counts,
    )
    gate, up = x.chunk(2, dim=-1)
    reference = (torch.nn.functional.silu(gate.float()).to(x.dtype) * up).float()
    actual = q.float() * scales.repeat_interleave(128, dim=-1)
    if masked:
        actual, reference = actual[valid], reference[valid]
    assert bool(torch.isfinite(actual).all())
    nrmse = float((actual - reference).norm() / reference.norm())
    cosine = float(
        torch.nn.functional.cosine_similarity(
            actual.flatten(), reference.flatten(), dim=0
        )
    )
    assert nrmse <= 0.035 and cosine >= 0.999, (
        rows,
        column_major,
        masked,
        nrmse,
        cosine,
    )
    return {
        "rows": rows,
        "column_major": column_major,
        "masked": masked,
        "nrmse": nrmse,
        "cosine": cosine,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = [
        check(rows, major) for rows in (8, 127, 128, 129) for major in (False, True)
    ]
    cases += [check(16, major, masked=True) for major in (False, True)]
    result = {"status": "PASS", "device": torch.cuda.get_device_name(), "cases": cases}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: 10 float-scale fused SiLU/FP8 cases, including masked NaN padding.")

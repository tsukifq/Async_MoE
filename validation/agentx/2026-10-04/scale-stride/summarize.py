#!/usr/bin/env python3
"""Summarize the numerical checks and rank-0 native copy audit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def summarize(directory):
    runs, references, comparisons, scales = [], [], [], []
    for name in ("routing-slots2", "large-profile", "unpooled"):
        result = json.loads((directory / f"{name}.json").read_text())
        assert result["status"] == "PASS"
        for rank in result["ranks"]:
            references.extend(rank["reference"])
            comparisons.extend(rank["comparisons"])
            assert rank["allocator_retries"] == 0
        rank_scales = [json.loads((directory / f"{name}.rank{r}.scales.json").read_text()) for r in range(8)]
        scales.extend(s for rank in rank_scales for s in rank["scales"])
        runs.append(dict(name=name, rank_generations=sum(r["generations"] for r in result["ranks"]),
                         gemm_calls=sum(r["gemm_calls"] for r in rank_scales)))
    assert all(c["bitwise_equal"] for c in comparisons)
    assert all(c["pass"] for c in references)
    assert all(s["pointer_preserved"] and s["stride"] == [1, s["shape"][0]] for s in scales)
    trace = directory / "large-profile.trace.json"
    events = json.loads(trace.read_text())["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    # Conversion to float in the comparison oracle is a different copy: only
    # same-dtype FP32 copies can be the DeepGEMM scale-stride fallback.
    copies = [e for e in kernels if "direct_copy_kernel" in e["name"]]
    float_copies = [e for e in copies if "nocast" in e["name"] and "lambda(float)" in e["name"]]
    transposes = [e for e in kernels if "transpose_fp32" in e["name"].lower()]
    gemms = [e for e in kernels if "sm90_fp8_gemm_1d2d_impl" in e["name"]]
    regions = [e for e in events if e.get("cat") == "gpu_user_annotation"
               and e["name"] == "scale_stride.checked_gemm"]
    in_gemm = [e for e in copies if any(e["tid"] == r["tid"]
               and r["ts"] <= e["ts"] and e["ts"] + e["dur"] <= r["ts"] + r["dur"] + .01
               for r in regions)]
    assert len(gemms) == len(regions) == 28
    assert not float_copies and not transposes and not in_gemm
    return dict(status="PASS", runs=runs, comparisons=len(comparisons), all_bitwise_equal=True,
                oracle_checks=len(references), max_oracle_nrmse=max(c["nrmse"] for c in references),
                min_oracle_cosine=min(c["cosine"] for c in references),
                gemm_scale_checks=len(scales), all_scale_pointers_preserved=True,
                native_trace=dict(path=str(trace.resolve()), sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                                  gemm_kernels=len(gemms), fp32_nocast_copies=len(float_copies),
                                  fp32_transpose_kernels=len(transposes), copies_inside_gemm=len(in_gemm),
                                  copy_kernel_counts=dict(Counter(e["name"] for e in copies))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))

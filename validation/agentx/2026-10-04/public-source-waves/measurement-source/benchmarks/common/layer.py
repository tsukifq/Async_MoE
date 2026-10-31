"""Supported isolated-layer cases and the environment shared with the smoke runner."""
import math
import re

from .results import integer

SMOKE_ENV = {
    "EP_EXPERIMENTAL_STREAMING_SIGNALS": "1", "EP_EXPERIMENTAL_STREAMING_LANES": "1",
    "EP_EXPERIMENTAL_STREAMING_COPY_SHADOW": "0", "EP_EXPERIMENTAL_STREAMING_LAYER": "1",
    "EP_EXPERIMENTAL_RANK_READY": "0", "EP_REUSE_NCCL_COMM": "0",
    "NCCL_CUMEM_ENABLE": "1", "EP_DISABLE_GIN": "1", "NCCL_NVLS_ENABLE": "0",
}
CASE_KEYS = {
    "id", "world_size", "tokens", "max_tokens", "hidden", "intermediate", "topk",
    "iterations", "warmup_iterations", "routing_mode", "weight_format", "random_weights",
    "check_reference", "swiglu_limit",
}


def validate_case(case):
    if set(case) != CASE_KEYS:
        raise ValueError(f"Unexpected or missing case fields: {sorted(set(case) ^ CASE_KEYS)}")
    if not isinstance(case["id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", case["id"]):
        raise ValueError("Invalid case id")
    for key in ("world_size", "tokens", "max_tokens", "hidden", "intermediate", "topk", "iterations"):
        integer(case[key], key, 1)
    integer(case["warmup_iterations"], "warmup_iterations")
    if case["world_size"] not in (4, 8):
        raise ValueError("UNSUPPORTED: smoke requires EP4 or EP8")
    if case["tokens"] > case["max_tokens"] or case["topk"] > 256 // case["world_size"]:
        raise ValueError("Invalid token capacity or topk")
    if case["hidden"] % 128 or case["intermediate"] % 128:
        raise ValueError("Dimensions must be divisible by 128")
    if case["warmup_iterations"] >= case["iterations"]:
        raise ValueError("Warmup must leave measured iterations")
    if case["routing_mode"] not in ("spread", "single-destination"):
        raise ValueError("UNSUPPORTED: routing mode")
    if case["weight_format"] not in ("fp8", "mxfp4"):
        raise ValueError("UNSUPPORTED: weight format")
    if any(type(case[key]) is not bool for key in ("random_weights", "check_reference")):
        raise ValueError("Correctness options must be boolean")
    if case["weight_format"] != "fp8" and (case["random_weights"] or case["check_reference"]):
        raise ValueError("UNSUPPORTED: MXFP4 random weights/dense reference")
    limit = case["swiglu_limit"]
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float))
                              or not math.isfinite(limit) or limit <= 0):
        raise ValueError("Invalid swiglu_limit")
    return case


def smoke_arguments(case):
    validate_case(case)
    arguments = []
    for key in sorted(CASE_KEYS - {"id"}):
        value = case[key]
        if value is True:
            arguments.append("--" + key.replace("_", "-"))
        elif value is not False and value is not None:
            arguments.extend(["--" + key.replace("_", "-"), str(value)])
    return arguments

#!/usr/bin/env python3
"""EP4/EP8 smoke for the lane-local block-FP8 expert runner."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SGLANG_PYTHON = ROOT / "third_party" / "sglang" / "python"
for path in (ROOT, SGLANG_PYTHON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmarks.common.layer import SMOKE_ENV
from benchmarks.common.results import aggregate_layer_ranks

NUM_EXPERTS = 256
BLOCK = 128


def _check_reference(
    torch,
    dist,
    group,
    rank,
    x_fp8,
    topk_idx,
    topk_weights,
    w13,
    w2,
    w13_scale,
    w2_scale,
    output,
    swiglu_limit=None,
):
    """Independent dense FP32 expert oracle, including source routing/reduction.

    Uses the quantized input/weights, but does not reuse DeepEP metadata, layout,
    GEMMs, activation quantization, scatter, or return kernels.
    """
    x = x_fp8[0].float() * x_fp8[1].float().repeat_interleave(BLOCK, dim=1)
    world = dist.get_world_size(group)
    lengths = [None] * world
    dist.all_gather_object(lengths, x.size(0), group=group)
    max_tokens = max(lengths)
    def padded(tensor, value):
        result = torch.full((max_tokens, tensor.size(1)), value,
                            dtype=tensor.dtype, device=tensor.device)
        result[:tensor.size(0)] = tensor
        return result
    padded_x, padded_routes, padded_weights = padded(x, 0), padded(topk_idx, -1), padded(topk_weights, 0)
    inputs = [torch.empty_like(padded_x) for _ in range(world)]
    routes = [torch.empty_like(padded_routes) for _ in range(world)]
    weights = [torch.empty_like(padded_weights) for _ in range(world)]
    dist.all_gather(inputs, padded_x, group=group)
    dist.all_gather(routes, padded_routes, group=group)
    dist.all_gather(weights, padded_weights, group=group)
    expected = torch.zeros(
        (world, max_tokens, output.size(1)), dtype=torch.float32, device=output.device
    )
    for local_expert in range(w13.size(0)):
        expert = rank * w13.size(0) + local_expert
        gate_weight = w13[local_expert].float() * w13_scale[
            local_expert
        ].repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
        down_weight = w2[local_expert].float() * w2_scale[
            local_expert
        ].repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
        for source in range(world):
            rows, positions = torch.where(routes[source] == expert)
            if rows.numel() == 0:
                continue
            gate_up = inputs[source][rows] @ gate_weight.t()
            gate, up = gate_up.chunk(2, dim=1)
            if swiglu_limit is not None:
                gate = gate.clamp(max=swiglu_limit)
                up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
            result = (torch.nn.functional.silu(gate) * up) @ down_weight.t()
            expected[source].index_add_(
                0, rows, result * weights[source][rows, positions, None]
            )
    dist.all_reduce(expected, group=group)
    reference, actual = expected[rank, :output.size(0)], output.float()
    error = actual - reference
    if output.size(0) == 0:
        return {"kind": "dense_fp32_from_fp8_input_and_weights", "nrmse": 0.0,
                "cosine": 1.0, "max_abs_error": 0.0, "pass": True}
    nrmse = float(
        (
            error.square().mean().sqrt()
            / reference.square().mean().sqrt().clamp_min(1e-12)
        ).item()
    )
    cosine = float(
        torch.nn.functional.cosine_similarity(
            actual.flatten(), reference.flatten(), dim=0
        ).item()
    )
    return {
        "kind": "dense_fp32_from_fp8_input_and_weights",
        "nrmse": nrmse,
        "cosine": cosine,
        "max_abs_error": float(error.abs().max().item()),
        "pass": nrmse <= 0.03 and cosine >= 0.999,
    }


def _make_inputs(
    torch,
    rank: int,
    world_size: int,
    tokens: int,
    hidden: int,
    routing_mode: str,
    topk: int,
):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(20260824 + rank)
    x = torch.randn(
        (tokens, hidden),
        generator=generator,
        dtype=torch.bfloat16,
        device="cuda",
    )
    token = torch.arange(tokens, dtype=torch.int64, device="cuda")[:, None]
    route = torch.arange(topk, dtype=torch.int64, device="cuda")[None, :]
    if routing_mode == "spread":
        # Spread every token across destination ranks, matching DSV3's general
        # routing case instead of the easier one-destination-per-token pattern.
        topk_idx = ((token * 17 + route * 31 + rank * 13) % NUM_EXPERTS).contiguous()
    elif routing_mode == "single-destination":
        # Each source targets one distinct destination.  At every destination
        # this creates one nonempty source lane and world_size-1 zero-route
        # lanes, exercising the mandatory empty-completion protocol.
        experts_per_rank = NUM_EXPERTS // world_size
        destination_base = (rank % world_size) * experts_per_rank
        topk_idx = (
            destination_base + (token * 17 + route * 7) % experts_per_rank
        ).contiguous()
    else:
        raise ValueError(f"unsupported routing mode {routing_mode!r}")
    topk_weights = torch.full(
        (tokens, topk), 1.0 / topk, dtype=torch.float32, device="cuda"
    )
    return x, topk_idx, topk_weights


def worker(
    local_rank: int,
    world_size: int,
    args: argparse.Namespace,
    result_path: str,
) -> None:
    import deep_ep
    import torch
    import torch.distributed as dist
    from deep_ep.utils.envs import init_dist
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.moe.deepep_streaming import (
        DeepEPStreamingDispatch,
        launch_fp8_streaming_moe,
    )

    rank, _, group = init_dist(local_rank, world_size, seed=20260824)
    local_experts = NUM_EXPERTS // world_size
    buffer = deep_ep.ElasticBuffer(
        group,
        num_max_tokens_per_rank=args.max_tokens,
        hidden=args.hidden,
        num_topk=args.topk,
        use_fp8_dispatch=True,
        deterministic=False,
        allow_hybrid_mode=False,
        allow_multiple_reduction=False,
        prefer_overlap_with_compute=True,
        explicitly_destroy=True,
        num_gpu_timeout_secs=100,
    )
    x, topk_idx, topk_weights = _make_inputs(
        torch,
        rank,
        world_size,
        args.tokens if args.active_source_rank is None or rank == args.active_source_rank else 0,
        args.hidden,
        args.routing_mode,
        args.topk,
    )
    use_tma_scales = (
        deep_gemm_wrapper.DEEPGEMM_NEED_TMA_ALIGNED_SCALES
        or deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
    )
    x_fp8 = sglang_per_token_group_quant_fp8(
        x,
        BLOCK,
        column_major_scales=use_tma_scales,
        scale_tma_aligned=use_tma_scales,
        scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
    )
    torch.manual_seed(20260904 + rank)
    if args.weight_format == "mxfp4":
        import deep_gemm

        w13 = torch.randint(
            -8,
            8,
            (local_experts, 2 * args.intermediate, args.hidden // 2),
            dtype=torch.int8,
            device="cuda",
        )
        w2 = torch.randint(
            -8,
            8,
            (local_experts, args.hidden, args.intermediate // 2),
            dtype=torch.int8,
            device="cuda",
        )
        raw_w13_scale = torch.ones(
            (local_experts, 2 * args.intermediate, args.hidden // 32),
            dtype=torch.float32,
            device="cuda",
        )
        raw_w2_scale = torch.ones(
            (local_experts, args.hidden, args.intermediate // 32),
            dtype=torch.float32,
            device="cuda",
        )
        w13_scale = deep_gemm.transform_sf_into_required_layout(
            raw_w13_scale,
            mn=2 * args.intermediate,
            k=args.hidden,
            recipe=(1, 32),
            num_groups=local_experts,
            disable_ue8m0_cast=False,
        )
        w2_scale = deep_gemm.transform_sf_into_required_layout(
            raw_w2_scale,
            mn=args.hidden,
            k=args.intermediate,
            recipe=(1, 32),
            num_groups=local_experts,
            disable_ue8m0_cast=False,
        )
    else:
        w13 = torch.full(
            (local_experts, 2 * args.intermediate, args.hidden),
            0.03125,
            dtype=torch.float8_e4m3fn,
            device="cuda",
        )
        w2 = torch.full(
            (local_experts, args.hidden, args.intermediate),
            0.03125,
            dtype=torch.float8_e4m3fn,
            device="cuda",
        )
        w13_scale = torch.full(
            (local_experts, 2 * args.intermediate // BLOCK, args.hidden // BLOCK),
            0.03125,
            dtype=torch.float32,
            device="cuda",
        )
        w2_scale = torch.full(
            (local_experts, args.hidden // BLOCK, args.intermediate // BLOCK),
            0.03125,
            dtype=torch.float32,
            device="cuda",
        )
        if args.random_weights:
            # Distinct weights per owner/expert expose routing/layout mistakes.
            w13 = torch.randn(w13.shape, dtype=torch.float32, device="cuda").to(
                w13.dtype
            )
            w2 = torch.randn(w2.shape, dtype=torch.float32, device="cuda").to(w2.dtype)
    lane_streams = tuple(torch.cuda.Stream(priority=0) for _ in range(world_size))
    drain_stream = torch.cuda.Stream(priority=0)
    activation_stream = torch.cuda.Stream(priority=0)
    torch.cuda.synchronize()
    memory_before_iterations = {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
    }
    torch.cuda.reset_peak_memory_stats()
    iterations = []
    for iteration in range(args.iterations):
        layer_start = torch.cuda.Event(enable_timing=True)
        layer_done = torch.cuda.Event(enable_timing=True)
        layer_start.record(torch.cuda.current_stream())
        previous_event = deep_ep.ElasticBuffer.capture()
        _, _, _, handle, transport_event = buffer.dispatch(
            x_fp8,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=NUM_EXPERTS,
            num_max_tokens_per_rank=args.max_tokens,
            expert_alignment=128,
            previous_event=previous_event,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
            do_handle_copy=True,
            do_cpu_sync=False,
            do_expand=True,
            do_zero_padding=False,
            use_tma_aligned_col_major_sf=use_tma_scales,
        )
        dispatch = DeepEPStreamingDispatch.from_runtime(
            buffer=buffer,
            raw=buffer.get_streaming_lane_view(),
            source_topk_idx=topk_idx,
            transport_handle=handle,
            transport_event=transport_event,
        )
        host_submit_start = time.perf_counter()
        result = launch_fp8_streaming_moe(
            dispatch,
            w13,
            w2,
            w13_scale,
            w2_scale,
            (BLOCK, BLOCK),
            is_fp4_expert=args.weight_format == "mxfp4",
            swiglu_limit=args.swiglu_limit,
            streams=lane_streams,
            drain_stream=drain_stream,
            activation_stream=activation_stream,
        )
        host_submit_ms = (time.perf_counter() - host_submit_start) * 1000
        result.source_ready.current_stream_wait()
        output = result.output
        layer_done.record(torch.cuda.current_stream())
        layer_done.synchronize()
        layer_elapsed_ms = layer_start.elapsed_time(layer_done)
        finite = bool(torch.isfinite(output).all().item())
        checksum = float(output.double().sum().item())
        result.epoch_drained.synchronize()
        transport_event.current_stream_wait(release_handle=True)
        torch.cuda.synchronize()
        iterations.append(
            {
                "iteration": iteration,
                "generation": dispatch.generation,
                "measured": iteration >= args.warmup_iterations,
                "layer_elapsed_ms": layer_elapsed_ms,
                "finite": finite,
                "checksum": checksum,
                "output_shape": list(output.shape),
                "payload_dtype": str(dispatch.x.dtype),
                "scale_shape": list(dispatch.sf.shape),
                "scale_stride": list(dispatch.sf.stride()),
                "lane_capacity": dispatch.x.size(1),
                "weight_format": args.weight_format,
                "host_submit_ms": host_submit_ms,
            }
        )

    memory_after_iterations = {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    reference = None
    if args.check_reference:
        reference = _check_reference(
            torch,
            dist,
            group,
            rank,
            x_fp8,
            topk_idx,
            topk_weights,
            w13,
            w2,
            w13_scale,
            w2_scale,
            output,
            args.swiglu_limit,
        )
    if args.save_outputs:
        torch.save(
            output.cpu(), args.output.with_name(args.output.stem + f"-rank{rank}.pt")
        )
    payload = {
        "rank": rank,
        "reference": reference,
        "iterations": iterations,
        "memory_before_iterations": memory_before_iterations,
        "memory_after_iterations": memory_after_iterations,
    }
    gathered = [None] * world_size
    dist.all_gather_object(gathered, payload, group=group)
    if rank == 0:
        Path(result_path).write_text(
            json.dumps({"ranks": gathered}, indent=2) + "\n", encoding="utf-8"
        )
    group.barrier()
    buffer.destroy()
    dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=2)
    parser.add_argument("--active-source-rank", type=int, help="Only this source supplies tokens; all other sources are empty")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=512)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--swiglu-limit", type=float)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup-iterations", type=int, default=1)
    parser.add_argument(
        "--weight-format",
        choices=("fp8", "mxfp4"),
        default="fp8",
    )
    parser.add_argument(
        "--routing-mode",
        choices=("spread", "single-destination"),
        default="spread",
    )
    parser.add_argument("--master-port", type=int, default=29931)
    parser.add_argument("--random-weights", action="store_true")
    parser.add_argument("--check-reference", action="store_true")
    parser.add_argument("--save-outputs", action="store_true")
    args = parser.parse_args()
    if args.world_size not in (4, 8):
        parser.error("this smoke requires exactly four or eight GPUs")
    if args.active_source_rank is not None and not 0 <= args.active_source_rank < args.world_size:
        parser.error("active-source-rank must be a valid EP rank")
    if not 0 < args.topk <= NUM_EXPERTS // args.world_size:
        parser.error("topk must be in (0, experts-per-rank]")
    if args.swiglu_limit is not None and (
        not math.isfinite(args.swiglu_limit) or args.swiglu_limit <= 0
    ):
        parser.error("swiglu-limit must be finite and positive")
    if not 0 < args.tokens <= args.max_tokens:
        parser.error("tokens must be in (0, max-tokens]")
    if args.hidden % BLOCK or args.intermediate % BLOCK:
        parser.error("hidden and intermediate must be divisible by 128")
    if args.iterations <= 0:
        parser.error("iterations must be positive")
    if not 0 <= args.warmup_iterations < args.iterations:
        parser.error("warmup-iterations must be in [0, iterations)")
    if (args.random_weights or args.check_reference) and args.weight_format != "fp8":
        parser.error(
            "random weights and the dense reference currently require FP8 weights"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    import torch.multiprocessing as mp

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.master_port)
    os.environ.update(SMOKE_ENV)
    temporary = args.output.with_suffix(".ranks.json")
    mp.spawn(
        worker,
        args=(args.world_size, args, str(temporary)),
        nprocs=args.world_size,
        join=True,
    )
    result = json.loads(temporary.read_text(encoding="utf-8"))
    samples = [sample for item in result["ranks"] for sample in item["iterations"]]
    measured_times = sorted(
        sample["layer_elapsed_ms"] for sample in samples if sample["measured"]
    )

    def percentile(values, fraction):
        return values[round((len(values) - 1) * fraction)]

    checks = {
        "dense_reference": (
            all(item["reference"]["pass"] for item in result["ranks"])
            if args.check_reference
            else None
        ),
        "all_finite": all(item["finite"] for item in samples),
        "all_fp8_payloads": all(
            item["payload_dtype"] == "torch.float8_e4m3fn" for item in samples
        ),
        "all_lane_capacities_aligned": all(
            item["lane_capacity"] % 128 == 0 for item in samples
        ),
        "all_generations_monotonic": all(
            [sample["generation"] for sample in item["iterations"]]
            == list(range(1, args.iterations + 1))
            for item in result["ranks"]
        ),
        "all_checksums_finite": all(
            math.isfinite(sample["checksum"]) for sample in samples
        ),
        "all_generations_numerically_stable": all(
            all(
                math.isclose(
                    sample["checksum"],
                    item["iterations"][0]["checksum"],
                    rel_tol=1e-5,
                    abs_tol=1e-3,
                )
                for sample in item["iterations"][1:]
            )
            for item in result["ranks"]
        ),
    }
    document = {
        "schema": "async-deepep-fp8-streaming-layer-smoke-v1",
        "status": (
            "PASS" if all(value is not False for value in checks.values()) else "FAIL"
        ),
        "configuration": {
            "weight_format": args.weight_format,
            "random_weights": args.random_weights,
            "swiglu_limit": args.swiglu_limit,
            "wave_size": os.getenv("SGLANG_DEEPEP_STREAMING_WAVE_SIZE"),
            "rank_merge": os.getenv("SGLANG_DEEPEP_STREAMING_RANK_MERGE", "0"),
            "hopper_active_activation": os.getenv("SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION", "0"),
            "hopper_scratch_reuse": os.getenv("SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE", "0"),
            "hopper_device_wait": os.getenv("SGLANG_DEEPEP_STREAMING_HOPPER_DEVICE_WAIT", "0"),
            "copy_num_warps": os.getenv("EP_STREAMING_COPY_NUM_WARPS", "2"),
            "copy_device_wait": os.getenv("EP_STREAMING_COPY_DEVICE_WAIT", "0"),
        },
        "shape": {
            "world_size": args.world_size,
            "tokens_per_rank": args.tokens,
            "active_source_rank": args.active_source_rank,
            "max_tokens_per_rank": args.max_tokens,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "experts": NUM_EXPERTS,
            "local_experts": NUM_EXPERTS // args.world_size,
            "topk": args.topk,
            "iterations": args.iterations,
            "warmup_iterations": args.warmup_iterations,
            "routing_mode": args.routing_mode,
        },
        "timing_ms": {
            "samples": len(measured_times),
            "p50": percentile(measured_times, 0.5),
            "p90": percentile(measured_times, 0.9),
            "max": measured_times[-1],
        },
        "rank_aggregation": aggregate_layer_ranks(
            result["ranks"], world_size=args.world_size, iterations=args.iterations,
            warmup_iterations=args.warmup_iterations,
        ),
        "checks": checks,
        **result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: document[key]
                for key in ("status", "shape", "configuration", "timing_ms", "checks")
            },
            indent=2,
        )
    )
    return 0 if document["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

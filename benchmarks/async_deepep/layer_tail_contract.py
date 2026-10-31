#!/usr/bin/env python3
"""Ordering benchmark for the fully asynchronous single-layer contract.

This is a deterministic discrete-event benchmark, not a GPU performance
number. It is kept beside the GPU benchmarks so every CUDA implementation can
be rejected early if it reintroduces an all-rank stage gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.async_deepep.layer import (
    LayerLaneWork,
    simulate_async_layer,
    simulate_bulk_layer,
    simulate_next_attention,
    source_completion_us,
)


NUM_EXPERTS = 256
TOPK = 8


def build_route_counts(
    world_size: int, tokens_per_rank: int
) -> list[list[int]]:
    if NUM_EXPERTS % world_size != 0:
        raise ValueError("world size must divide the DSV3 expert count")
    experts_per_rank = NUM_EXPERTS // world_size
    counts = [[0] * world_size for _ in range(world_size)]
    for source in range(world_size):
        for token in range(tokens_per_rank):
            for topk_slot in range(TOPK):
                expert = (token * 17 + topk_slot * 31 + source * 13) % NUM_EXPERTS
                counts[source][expert // experts_per_rank] += 1
    return counts


def build_work(args: argparse.Namespace) -> list[LayerLaneWork]:
    counts = build_route_counts(args.world_size, args.tokens_per_rank)
    return [
        LayerLaneWork(
            source_rank=source,
            destination_rank=destination,
            routes=counts[source][destination],
            attention_done_us=(
                args.tail_us if source == args.slow_rank else 0
            ),
            dispatch_duration_us=args.dispatch_us,
            pack_duration_us=args.pack_us,
            gemm_duration_us=args.gemm_us,
            return_duration_us=args.return_us,
            combine_duration_us=args.combine_us,
        )
        for source in range(args.world_size)
        for destination in range(args.world_size)
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    work = build_work(args)
    bulk = simulate_bulk_layer(work)
    asynchronous = simulate_async_layer(work)
    globally_gated_next_attention = simulate_next_attention(
        asynchronous,
        args.next_attention_us,
        synchronize_sources=True,
    )
    rank_local_next_attention = simulate_next_attention(
        asynchronous,
        args.next_attention_us,
        synchronize_sources=False,
    )
    fast_sources = [
        source
        for source in range(args.world_size)
        if source != args.slow_rank
    ]
    bulk_done = {
        str(source): source_completion_us(bulk, source)
        for source in range(args.world_size)
    }
    async_done = {
        str(source): source_completion_us(asynchronous, source)
        for source in range(args.world_size)
    }
    globally_gated_next_start = {
        str(item.source_rank): item.attention_start_us
        for item in globally_gated_next_attention
    }
    rank_local_next_start = {
        str(item.source_rank): item.attention_start_us
        for item in rank_local_next_attention
    }
    last_attention = max(item.attention_done_us for item in work)
    first_async_gemm = min(item.gemm_start_us for item in asynchronous)
    fast_before_slow_attention = all(
        async_done[str(source)] < last_attention for source in fast_sources
    )
    return {
        "schema": "async-deepep-layer-tail-contract-v2",
        "kind": "ordering-model-not-gpu-performance",
        "shape": {
            "model": "DeepSeek-V3-0324",
            "world_size": args.world_size,
            "experts": NUM_EXPERTS,
            "topk": TOPK,
            "tokens_per_rank": args.tokens_per_rank,
        },
        "tail": {
            "slow_rank": args.slow_rank,
            "attention_delay_us": args.tail_us,
        },
        "bulk_source_done_us": bulk_done,
        "async_source_done_us": async_done,
        "globally_gated_next_attention_start_us": globally_gated_next_start,
        "rank_local_next_attention_start_us": rank_local_next_start,
        "first_async_gemm_us": first_async_gemm,
        "last_attention_done_us": last_attention,
        "checks": {
            "gemm_before_last_attention": first_async_gemm < last_attention,
            "all_fast_sources_done_before_slow_attention": (
                fast_before_slow_attention
            ),
            "slow_source_still_completes": (
                async_done[str(args.slow_rank)] > last_attention
            ),
            "fast_ranks_enter_next_attention_before_slow_source_done": all(
                rank_local_next_start[str(source)]
                < async_done[str(args.slow_rank)]
                for source in fast_sources
            ),
            "next_attention_preserves_local_combine_dependency": all(
                rank_local_next_start[str(source)] == async_done[str(source)]
                for source in range(args.world_size)
            ),
            "legacy_inter_layer_gate_waits_for_slowest_source": len(
                set(globally_gated_next_start.values())
            )
            == 1,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--tokens-per-rank", type=int, default=32)
    parser.add_argument("--slow-rank", type=int, default=7)
    parser.add_argument("--tail-us", type=int, default=20_000)
    parser.add_argument("--dispatch-us", type=int, default=80)
    parser.add_argument("--pack-us", type=int, default=20)
    parser.add_argument("--gemm-us", type=int, default=100)
    parser.add_argument("--return-us", type=int, default=30)
    parser.add_argument("--combine-us", type=int, default=10)
    parser.add_argument("--next-attention-us", type=int, default=500)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if not 0 <= args.slow_rank < args.world_size:
        parser.error("--slow-rank must be in [0, world-size)")
    if min(
        args.world_size,
        args.tokens_per_rank,
        args.tail_us,
        args.dispatch_us,
        args.pack_us,
        args.gemm_us,
        args.return_us,
        args.combine_us,
        args.next_attention_us,
    ) <= 0:
        parser.error("world size, token count, and durations must be positive")
    return args


def main() -> int:
    args = parse_args()
    result = run(args)
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded + "\n")
    print(encoded)
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

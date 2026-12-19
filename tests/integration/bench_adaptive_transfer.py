"""Measure EP8 FP8 staging and publication in a fresh process group per transport."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_adaptive_transfer import L, R, Staging, balanced_wave, load, metadata, raw, set_tables

from integrations.sglang.launch import environment
from tools.doctor import nccl_runtime


def payload(layer, owner, tensor):
    """Use different bytes per logical expert, layer and tensor, including NaNs."""
    code = (owner * 13 + layer * 19 + tensor) % 256
    if tensor in (0, 2):
        return code
    n = 32 if tensor == 1 else 16
    return torch.arange(n * 32, device="cuda", dtype=torch.float32).reshape(32, n) + code * 2000


def make_layer(layer, row):
    count = len(row)
    fp8 = {"device": "cuda", "dtype": torch.float8_e4m3fn}
    scale = {"device": "cuda", "dtype": torch.float32}
    tensors = (
        torch.empty((count, 4096, 4096), **fp8),
        torch.empty((count, 32, 32), **scale).transpose(1, 2),
        torch.empty((count, 4096, 2048), **fp8),
        torch.empty((count, 16, 32), **scale).transpose(1, 2),
    )
    for idx, w in enumerate(tensors):
        for pos, expert in enumerate(row):
            value = payload(layer, int(expert), idx)
            if isinstance(value, int):
                w[pos].view(torch.uint8).fill_(value)
            else:
                w[pos].copy_(value)
    return tensors


def verify(weights, meta, alt, layout, rank):
    for layer in range(4):
        expert = int(layout[layer, rank, 32])
        for idx, w in enumerate(weights[layer]):
            value = payload(layer, expert, idx)
            if isinstance(value, int):
                assert (raw(w[32]) == value).all()
            else:
                assert torch.equal(w[32], value)
    set_tables(meta, alt, layout, verify=True)


def report(samples, peer):
    # Match ranks for each transaction before taking percentiles across time.
    rows = {}
    for size in samples[0][1]:
        worst = np.max([item[1][size] for item in samples], axis=0)
        rows[size] = {
            field: {
                "median": float(np.median(worst[:, col])),
                "p95": float(np.quantile(worst[:, col], 0.95)),
            }
            for col, field in enumerate(("stage_ms", "publish_ms", "wall_ms"))
        }
    return {
        "peer_staging": peer,
        "torch": str(torch.__version__),
        "torch_nccl": torch.cuda.nccl.version(),
        "nccl_runtime": nccl_runtime()[1],
        "gpu": torch.cuda.get_device_name(),
        "nccl_settings": {key: os.environ[key] for key in ("NCCL_BUFFSIZE", "NCCL_MAX_CTAS")},
        "growth_mib_by_rank": [m for m, _ in samples],
        "iterations_per_size": len(samples[0][1][1]),
        "waves": rows,
    }


@torch.inference_mode()
def bench(rank, cpu, args):
    def free_mib():
        torch.cuda.synchronize()
        with torch.inference_mode(False):
            dist.barrier(group=cpu)
        return torch.cuda.mem_get_info()[0] / 2**20

    # The service already uses the group for count reduction and publication.
    counts = torch.zeros(L * 256, device="cuda", dtype=torch.int32)
    dist.reduce(counts, 0)
    dist.all_reduce(counts[:1])
    initial = layout = load(1)
    meta = metadata(initial, "cuda")
    alt = torch.empty((L, R * 33), device="cuda", dtype=torch.int32)
    # The four active layers have independent model-size tensors. Unused
    # layers share one placeholder and are never sources or destinations.
    weights = {l: make_layer(l, initial[l, rank]) for l in range(5)}
    weights.update({l: weights[4] for l in range(5, L)})
    verify(weights, meta, alt, initial, rank)
    torch.cuda.empty_cache()
    start = free_mib()
    transfer = Staging(
        weights, rank, dist.group.WORLD, 4, audit_group=cpu, peer_staging=args.peer_staging
    )
    assert transfer.width == 25_171_968
    memory = {"created": start - free_mib()}
    transfer.warmup(meta, alt, initial)
    memory["warm"] = start - free_mib()
    records = {}
    for size in (1, 8, 16, 32):
        moves = balanced_wave(initial)[:size]
        undo = [(l, d, pos, new, old) for l, d, pos, old, new in moves]
        for patch in (moves, undo):
            transfer.stage(layout, patch)
            layout = transfer.publish(meta, alt, readers=[])
            verify(weights, meta, alt, layout, rank)
        free_mib()
        records[size] = []
        for step in range(args.iterations):
            patch = undo if step % 2 else moves
            before = time.perf_counter()
            sent = transfer.stage(layout, patch)
            layout = transfer.publish(meta, alt, readers=[])
            torch.cuda.current_stream().synchronize()
            elapsed = 1000 * (time.perf_counter() - before)
            assert sent == size * transfer.width
            a, b, c, d = transfer.times
            records[size].append((a.elapsed_time(b), c.elapsed_time(d), elapsed))
        np.testing.assert_array_equal(layout, initial)
        verify(weights, meta, alt, layout, rank)
    memory["final"] = start - free_mib()
    with torch.inference_mode(False):
        samples = [None] * R
        dist.all_gather_object(samples, (memory, records), group=cpu)
    if rank == 0:
        print(json.dumps(report(samples, args.peer_staging), sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peer-staging", action="store_true")
    parser.add_argument("--iterations", type=int, default=64)
    args = parser.parse_args()
    if args.iterations < 2 or args.iterations % 2:
        parser.error("Use a positive even number of iterations")
    if any(int(os.environ.get(name, "0")) != R for name in ("LOCAL_WORLD_SIZE", "WORLD_SIZE")):
        parser.error("Run one node with eight ranks via torch.distributed.run")
    env = environment("rawopt", Path.cwd(), os.environ)
    for key, val in env.items():
        if key.startswith("NCCL_") or key == "PYTORCH_CUDA_ALLOC_CONF":
            os.environ[key] = val
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("nccl")
    try:
        assert dist.get_rank() == rank
        bench(rank, dist.new_group(backend="gloo"), args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

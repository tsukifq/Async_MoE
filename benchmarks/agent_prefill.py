"""Standalone prefill transport correctness matrix. Launch with torchrun."""

from __future__ import annotations

import argparse
import json
import os

import deep_ep
import torch
import torch.distributed as dist

from async_moe import Batch, Buffer, Config


def cases(capacity, world):
    yield "balanced", [capacity // 2] * world
    yield "single", [0] * (world - 1) + [capacity]
    yield "hot", [capacity - i % capacity for i in range(world)]
    yield "ragged", [capacity // (i + 1) if i % 3 else 0 for i in range(world)]
    yield "masked", [max(1, capacity // 3)] * world
    yield "empty", [0] * world
    yield "fanout", [capacity] + [1] * (world - 1)


def _values(x, scales):
    if scales is None:
        return x.float()
    return x.float() * scales.repeat_interleave(128, dim=1)


def _expert_bias(ids, width):
    # Spread all bits of a logical expert ID across columns.
    shift = (torch.arange(width, device=ids.device) % 6) * 2
    return ((ids[:, None] >> shift) & 3).float() - 1


def experts(batch: Batch, logical_map):
    # An exact, diagnostic (non-GEMM) expert function. Real grouped GEMMs
    # should consume expert_ends on device and ignore the unused suffix.
    value = _values(batch.x, batch.scales)
    ids = batch.row_experts()
    bias = _expert_bias(logical_map[ids.clamp_min(0)], value.shape[1])
    return batch.weight(value + bias)


def inputs(config, rank, world, n, scenario, epoch, local):
    h, k, total = config.hidden, config.num_topk, local * world
    t = torch.arange(n, device="cuda")[:, None]
    col = torch.arange(h, device="cuda")
    route = torch.arange(k, device="cuda")
    raw = (((t >> (col % 8 * 2)) ^ (rank * 5 + col + epoch)) & 3).float() - 2
    x = raw.to(torch.bfloat16)
    if config.use_fp8_dispatch:
        scale = 1.0 + ((t + torch.arange(h // 128, device="cuda") + epoch) % 2).float()
        x = (raw.to(torch.float8_e4m3fn), scale)
    ids = (t * 7 + route + rank * local + epoch) % total
    if scenario == "hot":
        ids = (t + route) % max(local, k)
    if scenario == "fanout":
        ids = ((t + route) % world) * local + (route // world + t) % local
    if scenario == "masked":
        ids.masked_fill_(((t + route) % 3 == 0) | (t % 7 == 0), -1)
    # Bound every partial sum to 240 eighths for exact BF16 comparisons,
    # including top-k 32 and rank-local reductions in different orders.
    weights = (((t + route) % 2).float() + 1) / 8
    return x, ids.to(deep_ep.topk_idx_t), weights


def physical_ids(ids, world, local, copies, epoch):
    # Test-only placement. Each rank copies the preceding rank's first
    # experts. Alternate the selected copy to exercise physical routing.
    if not copies:
        return ids
    owner, offset = ids // local, ids % local
    primary = owner * (local + copies) + offset
    secondary = ((owner + 1) % world) * (local + copies) + local + offset
    token = torch.arange(ids.shape[0], device=ids.device)[:, None]
    use_copy = (offset < copies) & ((token + epoch) % 2 == 0)
    return torch.where(ids < 0, -1, torch.where(use_copy, secondary, primary))


def reference(x, ids, weights):
    value = _values(*x) if isinstance(x, tuple) else x.float()
    expected = torch.zeros_like(value)
    for route, gate in zip(ids.T, weights.T):
        y = value + _expert_bias(route, value.shape[1])
        expected += torch.where(route[:, None] >= 0, y * gate[:, None], 0)
    return expected.bfloat16()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["async", "auto", "public"], default="auto")
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--replicas-per-rank", type=int, default=0)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--alignment", type=int, default=1)
    parser.add_argument("--source-tokens", action="store_true")
    parser.add_argument(
        "--alternate",
        action="store_true",
        help="Switch the shared buffer between async and public every batch",
    )
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    world, rank = dist.get_world_size(), dist.get_rank()
    local, copies = args.experts // world, args.replicas_per_rank
    if args.experts % world or not 0 <= copies <= local or args.topk > args.experts:
        raise ValueError("Invalid logical expert count, replica count or top-k")
    config = Config(
        args.capacity,
        args.hidden,
        args.experts + world * copies,
        args.topk,
        args.fp8,
        args.alignment,
    )
    logical = torch.arange(args.experts, device="cuda").reshape(world, local)
    logical_map = torch.cat((logical, logical.roll(1, 0)[:, :copies]), 1).flatten()
    replica_counts = []
    batches = list(cases(args.capacity, world)) * args.repeats
    checks = []
    sizes = []

    def compute(batch):
        sizes.append((batch.source_rank, batch.x.size(0)))
        return experts(batch, logical_map)

    with Buffer(dist.group.WORLD, config, backend=args.backend, validate=args.validate) as buffer:
        if args.alternate and buffer.backend != "async":
            raise ValueError("Alternating modes requires an async-capable buffer")
        if rank == 0:
            print(
                json.dumps(
                    {
                        "world": world,
                        "deep_ep": deep_ep.__version__,
                        "config": vars(config),
                        "backend": buffer.backend,
                        "reason": buffer.reason,
                        "source_tokens": args.source_tokens,
                        "alternate": args.alternate,
                        "replicas_per_rank": copies,
                    }
                ),
                flush=True,
            )
        for i, (name, counts) in enumerate(batches):
            if args.alternate and i:
                buffer.set_backend("public" if i % 2 else "async")
            data = inputs(config, rank, world, counts[rank], name, i, local)
            physical = physical_ids(data[1], world, local, copies, i)
            replica_counts.append(((physical >= 0) & (physical % (local + copies) >= local)).sum())
            hints = counts if args.source_tokens else None
            handle = buffer.dispatch(data[0], physical, data[2], source_tokens=hints)
            offset = len(sizes)
            result = buffer.combine(handle, compute)
            if buffer.backend == "async":
                bounds = counts if args.source_tokens else [args.capacity] * world
                expected_sizes = [
                    (src, config.lane_rows(world, n)) for src, n in enumerate(bounds) if n
                ]
                if sizes[offset:] != expected_sizes:
                    raise AssertionError((sizes[offset:], expected_sizes))
            expected = reference(*data)
            actual = result.wait()
            if actual.dtype != torch.bfloat16 or actual.shape != expected.shape:
                raise AssertionError((actual.dtype, actual.shape, expected.shape))
            checks.append((actual.view(torch.int16) != expected.view(torch.int16)).sum())
        errors = torch.stack(checks)
        dist.all_reduce(errors)
        replica_routes = torch.stack(replica_counts).sum()
        dist.all_reduce(replica_routes)
        mismatches = errors.tolist()
        if rank == 0:
            print(
                json.dumps(
                    {
                        "epochs": len(batches),
                        "tokens": sum(sum(c) for _, c in batches),
                        "callbacks_per_rank": len(sizes),
                        "replica_routes": replica_routes.item(),
                        "capacity_rows_per_rank": sum(n for _, n in sizes),
                        "scenarios": [name for name, _ in batches],
                        "mismatches": mismatches,
                    }
                ),
                flush=True,
            )
        if any(mismatches):
            raise AssertionError("Output differed from direct per-token BF16 reference")
    deep_ep.destroy_all_managed_nccl_comm()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

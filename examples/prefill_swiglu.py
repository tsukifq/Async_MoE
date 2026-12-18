"""Run a BF16 MoE layer on synthetic tokens with two real grouped GEMMs.

Use torchrun --nproc-per-node=4 examples/prefill_swiglu.py --backend async.
Optionally delay source 0 to check whether source 1 can overtake it.
"""

import argparse
import json
import os
from statistics import median

import deep_ep
import torch
import torch.distributed as dist
import torch.nn.functional as F

from async_moe import Batch, Buffer, Config


def swiglu(batch: Batch, w13, w2):
    """Unpadded grouped GEMMs consume exclusive expert end offsets."""
    ends = batch.expert_ends.int()
    gate, up = F.grouped_mm(batch.x, w13.mT, offs=ends).chunk(2, dim=-1)
    hidden = F.silu(gate) * up
    return batch.weight(F.grouped_mm(hidden, w2.mT, offs=ends))


def weights(rank, local, h, mid):
    # Each output channel selects one input channel. These are dense BF16
    # weights. The sparse values allow a separate indexing-only oracle.
    e = torch.arange(local, device="cuda")[:, None]
    ids = e + rank * local
    i = torch.arange(mid, device="cuda")
    j = torch.arange(h, device="cuda")
    w13 = torch.zeros((local, 2 * mid, h), device="cuda", dtype=torch.bfloat16)
    w2 = torch.zeros((local, h, mid), device="cuda", dtype=torch.bfloat16)
    w13[e, i, (2 * i + ids * 17) % h] = 1
    w13[e, i + mid, (3 * i + ids * 31) % h] = 1
    w2[e, j, (j + ids) % mid] = 1
    return w13, w2


def reference(x, ids, gates, mid):
    h = x.shape[1]
    j = torch.arange(h, device=x.device)
    expected = torch.zeros_like(x)
    for expert, gate in zip(ids.T, gates.T):
        e = expert[:, None]
        i = (j + e) % mid
        a = x.gather(1, (2 * i + e * 17) % h)
        b = x.gather(1, (3 * i + e * 31) % h)
        expected += (F.silu(a) * b * gate[:, None]).bfloat16()
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["auto", "async", "public"], default="auto")
    parser.add_argument("--delay-cycles", type=int, default=0)
    parser.add_argument("--experts-ready", action="store_true")
    parser.add_argument("--tokens", type=int, help="Equal source lengths. Default is ragged.")
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument(
        "--timing-only",
        action="store_true",
        help="Omit per-source CUDA markers from the timed region",
    )
    args = parser.parse_args()
    if args.steps <= 0 or (args.tokens is not None and args.tokens <= 0):
        parser.error("steps and tokens must be positive")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    world, rank = dist.get_world_size(), dist.get_rank()
    h, mid, local = args.hidden, args.intermediate, 8
    counts = [args.tokens] * world if args.tokens else [128 - 9 * r for r in range(world)]
    cfg = Config(max(counts), h, local * world, 2)
    w13, w2 = weights(rank, local, h, mid)
    torch.manual_seed(rank)
    x = torch.randn(counts[rank], h, dtype=torch.bfloat16, device="cuda")
    t = torch.arange(counts[rank], device="cuda")[:, None]
    k = torch.arange(2, device="cuda")
    ids = ((t + k) % world) * local + (3 * t + k + rank) % local
    gates = torch.full(ids.shape, 0.5, device="cuda")
    expected = reference(x, ids, gates, mid)
    ids = ids.to(deep_ep.topk_idx_t)
    deltas = []
    local_lead = []
    durations = []
    errors = []
    ticks = {}

    def local_ffn(batch):
        track = not args.timing_only and rank in (0, 1) and batch.source_rank in (0, 1)
        if track and batch.source_rank == 0:
            ticks["late_ready"].record()
        y = swiglu(batch, w13, w2)
        if track and batch.source_rank == 1:
            ticks["early_done"].record()
        return y

    with Buffer(dist.group.WORLD, cfg, backend=args.backend) as buf:
        weights_ready = torch.cuda.current_stream().record_event() if args.experts_ready else None
        for step in range(-3, args.steps):
            ticks = {
                name: torch.cuda.Event(enable_timing=True)
                for name in ("late_ready", "early_done", "input_ready", "start", "end")
            }
            torch.cuda.synchronize()
            dist.barrier()
            ticks["start"].record()
            if rank == 0 and step >= 0 and args.delay_cycles:
                torch.cuda._sleep(args.delay_cycles)
            if not args.timing_only:
                ticks["input_ready"].record()
            handle = buf.dispatch(x, ids, gates, source_tokens=counts)
            result = buf.combine(handle, local_ffn, experts_ready=weights_ready).wait()
            ticks["end"].record()
            errors.append((result.view(torch.int16) != expected.view(torch.int16)).sum())
            if step >= 0:
                torch.cuda.synchronize()
                durations.append(ticks["start"].elapsed_time(ticks["end"]))
                if not args.timing_only and buf.backend == "async" and rank == 1:
                    # Positive when source 1 finished before source 0 began.
                    deltas.append(ticks["early_done"].elapsed_time(ticks["late_ready"]))
                if not args.timing_only and buf.backend == "async" and rank == 0:
                    # Positive when remote source 1 finished on the delayed
                    # GPU before its local input became ready.
                    local_lead.append(ticks["early_done"].elapsed_time(ticks["input_ready"]))
        mismatches = torch.stack(errors)
        dist.all_reduce(mismatches)
        wall = torch.tensor(durations, device="cuda")
        dist.all_reduce(wall, op=dist.ReduceOp.MAX)
        if rank == 0 and local_lead:
            print(
                json.dumps(
                    {
                        "local_lead_ms": local_lead,
                        "median_local_lead_ms": median(local_lead),
                    }
                ),
                flush=True,
            )
        if rank == 1:
            print(
                json.dumps(
                    {
                        "backend": buf.backend,
                        "world": world,
                        "hidden": h,
                        "intermediate": mid,
                        "source_tokens": counts,
                        "mismatches": mismatches.tolist(),
                        "warmup": 3,
                        "delay_cycles": args.delay_cycles,
                        "experts_ready": args.experts_ready,
                        "max_rank_ms": wall.tolist(),
                        "median_max_rank_ms": median(wall.tolist()),
                        "overtake_ms": deltas,
                        "median_overtake_ms": median(deltas) if deltas else None,
                    }
                ),
                flush=True,
            )
        if mismatches.sum().item():
            raise AssertionError("SwiGLU result disagreed with the channel selection oracle")
    deep_ep.destroy_all_managed_nccl_comm()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

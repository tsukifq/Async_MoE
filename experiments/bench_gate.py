"""Measure the two early waits in one process per GPU on eight idle H20s."""

import argparse
import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from integrations.sglang.launch import environment

CHECK = Path(__file__).resolve().parents[1] / "tests/integration/ep8_ffn.py"


POLL_CASES = (
    (2, 128),
    (2, 2048),
    (2, 4096),
    (3, 1024),
    (3, 2048),
    (3, 4096),
    (4, 2048),
    (4, 4096),
    (6, 4096),
    (7, 3936),
)


def dispatch_delay(skew, live, rank, first_group):
    """Start a group together, then stagger the other active sources."""
    if not 1 <= first_group < live <= 8 or not 0 <= rank < 8 or skew < 0:
        raise ValueError("Invalid EP8 launch order")
    position = max(0, rank - (8 - live) - first_group + 1)
    return skew * position // (live - first_group)


def _worker(args):
    import torch
    import torch.distributed as dist

    from async_moe.ep8 import first_live_gate, validate_layout

    spec = importlib.util.spec_from_file_location("ep8_ffn", CHECK)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    layout = json.loads(args.layout.read_text())["physical_to_logical_map"]
    validate_layout(layout, 8)

    @torch.inference_mode()
    def measure(ep, rank, layout):
        from sglang.srt import runtime_context
        from sglang.srt.layers.moe import deepep_row_service as service
        from sglang.srt.layers.moe.ep8_replica_route import RouteTable
        from sglang.srt.layers.moe.token_dispatcher import deepep_v2_async
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

        if not hasattr(service, "NOTICE_DELTA"):
            raise RuntimeError("Use the runtime from experiments.prepare_gate")
        from sglang.srt.layers.moe import ep8_second_gate

        fresh = getattr(ep8_second_gate, "FRESH_NOTICE", False)
        if not args.first_wave and getattr(ep8_second_gate, "POLL_ROWS", 3072) != 3072:
            raise ValueError("Use --first-wave for polling experiments")
        width = 34
        physical = layout[ref.LAYER]
        params = ref.weights(physical[rank * width : (rank + 1) * width])
        inverse = torch.tensor(physical, device="cuda")
        table = RouteTable(SimpleNamespace(physical_to_logical_map_cpu=torch.tensor(layout)), rank)
        state = deepep_v2_async.epochs(ep)
        state.enter("row", ep.group)
        parallel = SimpleNamespace(attn_dp_size=8, attn_dp_rank=rank)
        samples = []
        marker = torch.zeros(1, device="cuda")
        # CUDA events measure the local intervals only. The same queued
        # start delay lets the CPU submit before the source skew begins.
        start, arrived, ready, drained = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        if args.first_wave:
            # Hold the second graph until all sources in every measurement.
            orders, shapes, delays = [(0,)], POLL_CASES, (0, 160_000, args.cycles)
        else:
            orders = list(itertools.permutations(range(3)))
            shapes, delays = ((5, 2048), (6, 4096), (7, 3936)), (0, args.cycles)
        with patch.object(runtime_context, "get_parallel", return_value=parallel):
            for live, tokens in shapes:
                counts = (0,) * (8 - live) + (tokens,) * live
                ctx = ForwardContext(
                    attn_backend=None,
                    moe_async_ffn_prefill=True,
                    moe_single_slot_counts=counts,
                    moe_time_meta=(
                        counts,
                        tuple(n * (n + 1) // 2 + n * 512 for n in counts),
                        tuple(n * n for n in counts),
                    ),
                )
                with forward_context(ctx):
                    x, logical, gates, expected = ref.inputs(counts[rank], rank, 2, physical[32])
                    primary = logical // 32 * width + logical % 32
                    ids = table.route(primary, ref.LAYER)
                    if not torch.equal(inverse[ids], logical):
                        raise AssertionError("Logical expert changed")
                    for skew in delays:
                        for group in range(-2, args.repeats):
                            for delta in orders[group % len(orders)]:
                                service.NOTICE_DELTA = delta
                                torch.cuda.synchronize()
                                dist.all_reduce(marker)
                                torch.cuda._sleep(6_000_000)
                                start.record()
                                cycles = dispatch_delay(skew, live, rank, args.first_group)
                                if cycles:
                                    torch.cuda._sleep(cycles)
                                arrived.record()
                                result, _ = ref.launch_layer(
                                    state, ep.lanes, params, x, ids, gates, len(physical)
                                )
                                ready.record()
                                torch.cuda.current_stream().wait_event(result.epoch_drained)
                                drained.record()
                                drained.synchronize()
                                if not torch.equal(result.output, expected):
                                    raise AssertionError("BF16 output changed")
                                if group < 0:
                                    continue
                                pool = ep.lanes._ffn_pool.pool
                                row = pool.leases[(pool.next_bank - 1) % 3].row
                                skip_empty = bool(row.empty_node_update)
                                if skip_empty and (
                                    row._node_templates.shape != (8, 2, 6, 40)
                                    or row._node_updates_ready.item() != 1
                                ):
                                    raise AssertionError("Missing EP8 empty-slot node updates")
                                if args.first_wave and (
                                    skip_empty
                                    or fresh
                                    or row.first_gate != first_live_gate(counts, 3072)
                                    or row.first_rows != getattr(ep8_second_gate, "POLL_ROWS", 3072)
                                    or row.first_wait_ns != 96_000
                                ):
                                    raise AssertionError(
                                        "Expected only the local polling threshold to vary"
                                    )
                                count, _, *second = row.slot_budget
                                if second != ([row.first_gate + delta] if delta else []):
                                    raise AssertionError("Expected the certified second wait")
                                slots = [*range(count - 1), 7]
                                hist = row.history_counts[:8].cpu()[slots]
                                times = row.history_times[:8].cpu()[slots]
                                if not (times[:, 0] > 0).all() or (times.diff(dim=1) < 0).any():
                                    raise AssertionError("Missing or invalid planner timestamps")
                                # Read existing diagnostics only after epoch drain. The
                                # planner stamps each source once, on first observation.
                                observed = row.times.cpu()
                                if not ((observed > 0) & (observed <= times[-1, 1])).all():
                                    raise AssertionError("Missing source observation")
                                seen = (observed[None, :] <= times[:2, 1:2]).sum(1).tolist()
                                word = int(row.arrivals.item())
                                if bool(getattr(row, "packed_gate", False)) != fresh:
                                    raise AssertionError("Arrival encoding disagrees with runtime")
                                if word != (17 * 8 + 7 - min(7, seen[0]) if fresh else 8):
                                    raise AssertionError("Notice counter changed or was not reset")
                                need = row.first_gate + delta if delta else 8
                                if fresh:
                                    need = min(8, max(need, seen[0] + 1))
                                if seen[0] < row.first_gate or seen[1] < need:
                                    raise AssertionError("Planner ran before the requested notices")
                                samples.append(
                                    {
                                        "live": live,
                                        "first_rows": row.first_rows,
                                        "skew": skew,
                                        "group": group,
                                        "delta": delta,
                                        "fresh": fresh,
                                        "skip_empty": skip_empty,
                                        "first_group": args.first_group,
                                        "seen": seen,
                                        "first_gate": row.first_gate,
                                        "arrival_word": word,
                                        "rank": rank,
                                        "source_tokens": counts[rank],
                                        "source_start_ms": start.elapsed_time(arrived),
                                        "ready_ms": start.elapsed_time(ready),
                                        "drain_ms": start.elapsed_time(drained),
                                        "since_dispatch_ms": arrived.elapsed_time(ready),
                                        "rows": hist.sum(-1).tolist(),
                                        "padded": (((hist + 63) // 64) * 64).sum(-1).tolist(),
                                        "plan_us": ((times[:, 1] - times[:, 0]) / 1000).tolist(),
                                        "post_plan_us": (
                                            (times[:, 2] - times[:, 1]) / 1000
                                        ).tolist(),
                                    }
                                )
        gathered = [None] * 8
        dist.all_gather_object(gathered, samples)
        return gathered

    with torch.inference_mode():
        rank, result = ref.distributed_check(layout, measure)
    if rank == 0:
        with args.output.open("x") as stream:
            for records in zip(*result, strict=True):
                if len({(r["live"], r["skew"], r["group"], r["delta"]) for r in records}) != 1:
                    raise AssertionError("Ranks disagree on the benchmark case")
                if sum(sum(r["rows"]) for r in records) != 6 * sum(
                    r["source_tokens"] for r in records
                ):
                    raise AssertionError("Expert rows were lost or duplicated")
                stream.write(json.dumps(records, allow_nan=False) + "\n")
        print(f"Wrote {len(result[0])} checked EP8 measurements to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--cycles", type=int, default=4_000_000)
    parser.add_argument(
        "--first-group",
        type=int,
        choices=range(1, 5),
        default=1,
        help="Number of active sources to start together in the staggered trial",
    )
    parser.add_argument(
        "--first-wave",
        action="store_true",
        help="Sweep local polling on two to seven active sources",
    )
    parser.add_argument("--port", type=int, default=29785)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output.exists() or args.repeats < 1 or args.cycles < 1:
        parser.error("Choose a new output file and positive cycles and repetitions")
    if args.first_wave and (args.first_group != 1 or args.cycles <= 160_000):
        parser.error("--first-wave requires --first-group 1 and more than 160000 cycles")
    if args.worker:
        _worker(args)
        return
    env = environment("rawopt", args.runtime.resolve(), os.environ)
    root = str(CHECK.parents[2])
    env["PYTHONPATH"] += os.pathsep + root
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node=8",
            "--master-addr=127.0.0.1",
            f"--master-port={args.port}",
            "--module",
            "experiments.bench_gate",
            "--worker",
            *sys.argv[1:],
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

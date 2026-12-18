"""Isolate feedback arithmetic and retirement on one idle H20.

Put the prepared feedback runtime first on PYTHONPATH. Pass an independent
time-aware runtime with adaptive slots as --reference. No model is loaded.
"""

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.check_feedback import reference
from experiments.retirement import decode

LAYERS = 43


def original(root, module):
    # Resolve sibling imports against the same pinned SGLang package. The
    # two modules under study have no dependency on each other's globals.
    path = root / "sglang/srt/layers/moe" / f"{module}.py"
    spec = importlib.util.spec_from_file_location(f"sglang.srt.layers.moe.base_{module}", path)
    instance = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = instance
    spec.loader.exec_module(instance)
    return instance


def measure(tasks, groups, reset=None):
    """One captured sequence per arm. Exclude reset, JIT and verification."""
    graphs = []
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for task in tasks:
            if reset:
                reset()
            task()
            if reset:
                reset()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                task()
            graphs.append(graph)
    torch.cuda.synchronize()
    orders = list(itertools.permutations(range(len(tasks))))
    timing = np.empty((groups, len(tasks)))
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for j in range(-len(orders), groups):
        for i in orders[j % len(orders)]:
            if reset:
                reset()
            torch.cuda._sleep(300_000)
            start.record()
            graphs[i].replay()
            end.record()
            end.synchronize()
            if j >= 0:
                timing[j, i] = start.elapsed_time(end) * 1000 / LAYERS
    return {
        "median_us": np.median(timing, axis=0).tolist(),
        "paired_pct": np.median(100 * (timing / timing[:, :1] - 1), axis=0).tolist(),
        "samples_us": timing.tolist(),
    }


def routes(base, variant, layout, n, counters, groups):
    rng = np.random.default_rng(43)
    table = variant.RouteTable(SimpleNamespace(physical_to_logical_map_cpu=torch.tensor(layout)), 0)
    logical = torch.rand((LAYERS, n, 256), device="cuda").topk(6)[1]
    ids = logical + 2 * (logical // 32)
    outputs = [torch.empty_like(ids) for _ in range(3)]
    counts = torch.zeros((LAYERS, 256), device="cuda", dtype=torch.int32) if counters else None
    pressure = rng.integers(0, 20, (LAYERS, 8)).tolist()
    bias = rng.integers(0, 65, (LAYERS, 8)).tolist()
    words = [(1 << 60) | sum(v << (7 * i) for i, v in enumerate(row)) for row in bias]

    def task(module, arm):
        codes = [module._pack(row) for row in pressure]

        def call():
            for j in range(LAYERS):
                feedback = () if arm == 0 else (1 << 60 if arm == 1 else words[j],)
                # Match the default volume policy, including its visit price.
                module._place[((n + 127) // 128,)](
                    *feedback,
                    ids[j],
                    table.alts[j],
                    outputs[arm][j],
                    n,
                    codes[j],
                    0,
                    1,
                    2,
                    4,
                    128,
                    1,
                    160,
                    48,
                    counts[j] if counters else None,
                    num_warps=4,
                )

        return call

    tasks = [task(base, 0), task(variant, 1), task(variant, 2)]
    for fn in tasks:
        fn()
    if not torch.equal(outputs[0], outputs[1]) or torch.equal(outputs[1], outputs[2]):
        raise AssertionError("Zero pressure must match the reference and nonzero pressure must act")
    host = ids.cpu().numpy()
    alts = table.alt_matrix.cpu().numpy()
    actual = outputs[2].cpu().numpy()
    for j in range(LAYERS):
        expected = reference(host[j], alts[j], 0, np.array(pressure[j]), np.array(bias[j]))
        np.testing.assert_array_equal(actual[j], expected)
    return measure(tasks, groups, counts.zero_ if counters else None)


def retire(base, variant, empty, groups):
    from experiments import retire_detail

    def zeros(*shape, dtype=torch.int32):
        return torch.zeros(shape, dtype=dtype, device="cuda")

    count = zeros(LAYERS, 8, 34)
    if not empty:
        count.random_(0, 32)
        count[:, :, -1] = 0  # a zero last expert still has a nonzero end
    totals = count.sum(-1, dtype=torch.int32)
    known = torch.ones_like(totals)
    active = count.sum(1, dtype=torch.int32)
    aligned = (active + 63) // 64 * 64
    psum = aligned.cumsum(1, dtype=torch.int32) - aligned + active
    tags = torch.arange(1, LAYERS + 1, device="cuda", dtype=torch.int64)
    arrivals = torch.full_like(tags, 8)
    done, completed = zeros(LAYERS, 8, dtype=torch.int64), zeros(LAYERS, 8)
    prefix, flags = zeros(LAYERS, 8, 34), zeros(LAYERS, 5)
    times = zeros(LAYERS, 8, 3, dtype=torch.int64)
    bank = zeros(4, LAYERS, 8, dtype=torch.int64)
    detail = zeros(4, LAYERS, 8, 34, dtype=torch.int16)

    def reset():
        for tensor in (done, completed, prefix, flags):
            tensor.zero_()

    def task(module):
        def call():
            for j in range(LAYERS):
                eos, error, sources, launches, useful = flags[j].unbind()
                extra = () if module is base else (bank, arrivals[j], psum[j])
                if module is retire_detail:
                    extra += (detail,)
                module._slot_retire_after_write[(1,)](
                    count[j],
                    completed[j],
                    prefix[j],
                    done[j],
                    totals[j],
                    known[j],
                    eos,
                    error,
                    sources,
                    times[j],
                    tags[j],
                    launches,
                    useful,
                    *extra,
                    SLOT=7,
                    SOURCES=8,
                    EXPERTS=34,
                    num_warps=4,
                )

        return call

    tasks = [task(base), task(variant), task(retire_detail)]
    # Check early and late observations separately. Time late retirement.
    for arm, notices in [(0, 8), (1, 8), (2, 7), (2, 8)]:
        reset()
        bank.zero_()
        detail.fill_(-1)
        arrivals.fill_(notices)
        tasks[arm]()
        if not torch.equal(completed, totals) or flags[:, 1].any() or (done != tags[:, None]).any():
            raise AssertionError("Incomplete retirement")
        expected = (tags << 16) + (arrivals >= 8) * (aligned // 64).sum(1)
        if arm and not torch.equal(bank[0, :, 7], expected):
            raise AssertionError("Incorrect slot accounting")
        if arm == 2:
            real = torch.where(arrivals[:, None] >= 8, active, -active)
            if not torch.equal(detail[0, :, 7].int(), real):
                raise AssertionError("Incorrect per-expert rows")
            decoded = decode(bank[0].cpu().numpy(), detail[0].cpu().numpy(), 1)
            expected = torch.stack([active, real.clamp_min(0), aligned * (real > 0)], -1)
            np.testing.assert_array_equal(decoded, expected.cpu().numpy())
    return measure(tasks, groups, reset)


def copies(groups):
    # The two payloads use the same number of contiguous pinned transfers.
    # Capture 43 copies per group, each covering one whole forward.
    def task(size):
        gpu = torch.randint(0, 256, (LAYERS, size), dtype=torch.uint8, device="cuda")
        pinned = torch.empty_like(gpu, device="cpu", pin_memory=True)

        def call():
            for src, dst in zip(gpu.unbind(), pinned.unbind()):
                dst.copy_(src, non_blocking=True)

        call()
        torch.cuda.synchronize()
        if not torch.equal(gpu.cpu(), pinned):
            raise AssertionError("Incorrect copy payload")
        return call

    return measure([task(LAYERS * 8 * size) for size in (8, 8 + 34 * 2)], groups)


def host(fb):
    # Measure the local unpack and the CPU update on an already gathered
    # matrix. Excludes the transfer and distributed exchange.
    history = fb.History()
    rows = torch.tensor([[2, 1, 1, *([r + 1] * LAYERS)] for r in range(8)])
    slots = (np.arange(1, LAYERS + 1)[:, None] << 16) + np.arange(8)
    samples = []
    for t in range(1, 2001):
        rows[:, 0] = t + 1
        rows[:, 2] = t
        start = time.perf_counter_ns()
        fb.unpack(slots, 1)
        mid = time.perf_counter_ns()
        history.update(rows.tolist(), 32, 2)
        end = time.perf_counter_ns()
        if t > 200:
            samples.append(((mid - start) / 1000, (end - mid) / 1000))
    if history.accepted != 2000:
        raise AssertionError("Lost host updates")
    return {"median_us": np.median(samples, axis=0).tolist()}


def host_detail():
    # Include stale slot filtering, per-graph tile validation and the
    # reduction to real, unfinished and padded rows. One receiver only.
    rows = np.full((LAYERS, 8, 34), 64, np.int16)
    rows[:, :4] *= -1
    rows[:, -1] = 5
    tags = (np.arange(1, LAYERS + 1)[:, None] << 16) + np.zeros((LAYERS, 8), np.int64)
    tags[:, 4:] += 34
    samples = []
    for t in range(2000):
        start = time.perf_counter_ns()
        result = decode(tags, rows, 1)
        end = time.perf_counter_ns()
        if t >= 200:
            samples.append((end - start) / 1000)
    np.testing.assert_array_equal(result, np.broadcast_to([453, 197, 256], (LAYERS, 34, 3)))
    return {"median_us": [float(np.median(samples))]}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=96)
    args = parser.parse_args()
    if args.output.exists() or args.groups < 6 or args.groups % 6:
        parser.error("Choose a new output file and a positive multiple of six groups")
    from sglang.srt.layers.moe import deepep_row_slot_scatter, ep8_feedback, ep8_replica_route

    if (args.reference / "sglang/srt/layers/moe/ep8_feedback.py").exists():
        parser.error("Use an unmodified adaptive reference")
    base = original(args.reference, "ep8_replica_route")
    old_retire = original(args.reference, "deepep_row_slot_scatter")
    if any(m.POLICY != "volume" or m.GAIN != 2 for m in (base, ep8_replica_route)):
        parser.error("Use the standard volume policy with pressure gain two")
    layout = json.loads(args.layout.read_text())["physical_to_logical_map"]
    report = {}
    torch.manual_seed(43)
    for n in (128, 4096):
        for active in (False, True):
            report[f"route_{n}_counters_{int(active)}"] = routes(
                base, ep8_replica_route, layout, n, active, args.groups
            )
    for empty in (False, True):
        report[f"retire_empty_{int(empty)}"] = retire(
            old_retire, deepep_row_slot_scatter, empty, args.groups
        )
    report["host"] = host(ep8_feedback)
    report["host_detail"] = host_detail()
    report["forward_copy"] = copies(args.groups)
    with args.output.open("x") as output:
        json.dump(report, output, allow_nan=False)
    for name, values in report.items():
        print(name, "median_us", np.round(values["median_us"], 4))


if __name__ == "__main__":
    main()

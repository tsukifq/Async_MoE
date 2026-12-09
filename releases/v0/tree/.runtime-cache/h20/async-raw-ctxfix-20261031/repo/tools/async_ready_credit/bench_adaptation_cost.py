"""Four-GPU cost probes; never launches a model or modifies resident weights.

Physical GPUs 4--7 only. Measures ledger primitives, segmented replica copies,
and interference with synthetic BF16 GEMM. This is NOT EP8 dispatch timing or
an end-to-end serving benchmark. The copy target is unused private storage;
reader drain, mapping publication, and bank switching are not measured.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

H20 = Path("/home/o_qinjin/Async_MoE/.runtime-cache/h20")
SEGMENTS = (4096 * 4096, 4096 * 2048, 32 * 32 * 4, 32 * 16 * 4)
EXPERT_BYTES = sum(SEGMENTS)


def query(kind, fields):
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-" + kind + "=" + fields,
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def snapshot():
    cards = [
        {
            "index": int(r[0]),
            "uuid": r[1],
            "memory_mib": int(r[2]),
            "utilization": int(r[3]),
        }
        for r in query("gpu", "index,uuid,memory.used,utilization.gpu")
    ]
    apps = [
        {"uuid": r[0], "pid": int(r[1]), "name": r[2]}
        for r in query("compute-apps", "gpu_uuid,pid,process_name")
        if r
    ]
    return {"time": time.time(), "cards": cards, "processes": apps}


def summary(values):
    x = sorted(values)
    return {
        "n": len(x),
        "p50": statistics.median(x),
        "p90": x[min(len(x) - 1, int(0.9 * len(x)))],
        "min": x[0],
        "max": x[-1],
    }


def main():
    global torch, triton, tl
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=15)
    parser.add_argument("--workload", choices=("gemm", "hbm", "nvlink"), default="gemm")
    parser.add_argument("--interference-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "bench_adaptation_cost.py").write_bytes(Path(__file__).read_bytes())
    lock = (
        H20 / "dynamic-pair-control-cost-20261012/row-dispatch-first-e2e.LOCK"
    ).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    initial = snapshot()
    selected = sorted(
        (c for c in initial["cards"] if c["index"] in (4, 5, 6, 7)),
        key=lambda c: c["index"],
    )
    if len(selected) != 4:
        raise RuntimeError("Physical GPUs 4--7 must exist")
    uuids = {c["uuid"] for c in selected}
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(c["uuid"] for c in selected)
    os.environ["OMP_NUM_THREADS"] = "1"
    audit_file = (args.out / "audit.jsonl").open("w", buffering=1)
    bad = []

    def audit(own=False, idle=False):
        item = snapshot()
        audit_file.write(json.dumps(item) + "\n")
        external = [
            p
            for p in item["processes"]
            if p["uuid"] in uuids and (not own or p["pid"] != os.getpid())
        ]
        if external:
            raise RuntimeError("External process on selected GPUs: " + str(external))
        if idle and any(
            c["memory_mib"] > 128 or c["utilization"] != 0
            for c in item["cards"]
            if c["uuid"] in uuids
        ):
            raise RuntimeError("Selected GPUs are not idle")

    # Read-only monitoring of all GPUs; external work on 0--3 is allowed.
    for _ in range(16):
        audit(idle=True)
        time.sleep(2)

    stop = threading.Event()

    def monitor():
        while not stop.wait(1):
            try:
                audit(own=True)
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as exc:
                bad.append(str(exc))
                return

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()

    import torch
    import triton
    import triton.language as tl
    from cuda.bindings import runtime as cudart

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 4:
        raise RuntimeError("CUDA visibility must contain exactly four GPUs")
    for d, card in enumerate(selected):
        prop = torch.cuda.get_device_properties(d)
        if str(prop.uuid).removeprefix("GPU-") != card["uuid"].removeprefix("GPU-"):
            raise RuntimeError("CUDA UUID differs from authorized GPU mapping")
    for d in range(4):
        torch.cuda.set_device(d)
        for p in range(4):
            if p == d:
                continue
            error, supported = cudart.cudaDeviceGetP2PAttribute(
                cudart.cudaDeviceP2PAttr.cudaDevP2PAttrNativeAtomicSupported, d, p
            )
            if int(error) or not supported:
                raise RuntimeError("Native peer atomics unavailable")
            (error,) = cudart.cudaDeviceEnablePeerAccess(p, 0)
            if int(error) not in (0, 704):
                raise RuntimeError("Cannot enable peer access: " + str(error))
            if int(error) == 704:
                cudart.cudaGetLastError()

    @triton.jit
    def ledger_snapshot(pointers, output):
        i = tl.arange(0, 4)
        address = tl.load(pointers + i).to(tl.pointer_type(tl.int64))
        tl.store(output + i, tl.atomic_add(address, 0, sem="acquire", scope="sys"))

    @triton.jit
    def ledger_add(pointers, DELTA: tl.constexpr):
        i = tl.arange(0, 4)
        address = tl.load(pointers + i).to(tl.pointer_type(tl.int64))
        tl.atomic_add(address, DELTA, sem="acq_rel", scope="sys")

    @triton.jit
    def peer_read(pointer, output, N: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        address = tl.load(pointer).to(tl.pointer_type(tl.float32))
        tl.store(output + i, tl.load(address + i, i < N, other=0), i < N)

    report = {
        "schema": "async-moe-four-gpu-adaptation-cost-v1",
        "complete": False,
        "selected": selected,
        "initial": initial,
        "pid": os.getpid(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "expert_bytes": EXPERT_BYTES,
        "interference_workload": args.workload,
        "command_parameters": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "ledger": [],
        "copies": [],
        "interference": [],
        "limitations": [
            "Four physical GPUs only; not an EP8 serving measurement.",
            "Ledger probe omits histogram, allocation, physical-ID emission and transport.",
            "Copies write private unused memory; no reader drain or mapping publication.",
            "Weights are synthetic byte tensors with actual FP8/scale segment sizes.",
            "BF16 square GEMM is a contention probe, not production attention/grouped GEMM.",
            "HBM add and peer-read ring are synthetic bandwidth stressors, not production attention/dispatch.",
            "Other workloads on GPUs 0--3 may share the NVSwitch fabric.",
        ],
    }

    def save():
        report["audit_errors"] = bad.copy()
        (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n")

    def check():
        if bad:
            save()
            raise RuntimeError("Invalidated by process audit: " + str(bad))

    def sync():
        for d in range(4):
            torch.cuda.synchronize(d)

    streams = [torch.cuda.Stream(device=d) for d in range(4)]
    for d in range(4):
        torch.cuda.set_stream(streams[d])
    ledgers = [torch.zeros(4, device=f"cuda:{d}", dtype=torch.int64) for d in range(4)]
    pointers = [
        torch.tensor(
            [v.data_ptr() for v in ledgers], device=f"cuda:{d}", dtype=torch.uint64
        )
        for d in range(4)
    ]
    local_pointers = [
        torch.tensor(
            [v.data_ptr() + 8 * j for j in range(4)],
            device=v.device,
            dtype=torch.uint64,
        )
        for v in ledgers
    ]
    outputs = [torch.zeros(4, device=f"cuda:{d}", dtype=torch.int64) for d in range(4)]
    sync()

    for topology, ptrs in (
        []
        if args.interference_only
        else [("local", local_pointers), ("peer", pointers)]
    ):
        graphs = []
        loops = 128
        for d in range(4):
            with torch.cuda.device(d), torch.cuda.stream(streams[d]):

                def iteration(pointer=ptrs[d], output=outputs[d]):
                    ledger_snapshot[(1,)](pointer, output, num_warps=4)
                    ledger_add[(1,)](pointer, 64, num_warps=4)
                    ledger_add[(1,)](pointer, -64, num_warps=4)

                for _ in range(4):
                    iteration()
                streams[d].synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=streams[d]):
                    for _ in range(loops):
                        iteration()
                graphs.append(graph)
        for sources in [1, 4]:
            samples = []
            for rep in range(args.repetitions + 3):
                sync()
                with torch.cuda.device(0), torch.cuda.stream(streams[0]):
                    torch.cuda._sleep(3_000_000)
                    gate = torch.cuda.Event()
                    gate.record()
                events = []
                for d in range(sources):
                    with torch.cuda.device(d), torch.cuda.stream(streams[d]):
                        streams[d].wait_event(gate)
                        start, end = (
                            torch.cuda.Event(enable_timing=True) for _ in range(2)
                        )
                        start.record()
                        graphs[d].replay()
                        end.record()
                        events.append((start, end))
                sync()
                if rep >= 3:
                    samples.append(
                        [b.elapsed_time(e) * 1000 / loops for b, e in events]
                    )
            if any(torch.count_nonzero(v).item() for v in ledgers):
                raise RuntimeError("Ledger reserve/retire did not conserve rows")
            row = {
                "topology": topology,
                "concurrent_sources": sources,
                "three_kernel_round_us": summary([max(x) for x in samples]),
                "samples_us": samples,
                "iterations_per_graph": loops,
            }
            report["ledger"].append(row)
            check()
            save()
            print("LEDGER", topology, sources, row["three_kernel_round_us"], flush=True)

    # Allocate before timing. Each destination receives only from its paired owner.
    max_bytes = 43 * 2 * EXPERT_BYTES
    source = {
        d: torch.full((max_bytes,), 17 + d, device=f"cuda:{d}", dtype=torch.uint8)
        for d in (0, 2)
    }
    target = {
        d: torch.zeros(max_bytes, device=f"cuda:{d}", dtype=torch.uint8) for d in (1, 3)
    }
    sync()

    def make_transfers(layers, slots, pairs, segmented=True):
        transfers = []
        for owner, dest in pairs:
            if segmented:
                offset = 0
                for _ in range(layers * slots):
                    for size in SEGMENTS:
                        transfers.append(
                            (
                                dest,
                                target[dest][offset : offset + size],
                                source[owner][offset : offset + size],
                            )
                        )
                        offset += size
            else:
                size = layers * slots * EXPERT_BYTES
                transfers.append((dest, target[dest][:size], source[owner][:size]))
        return transfers

    def copy_once(transfers):
        for dest, dst, src in transfers:
            with torch.cuda.device(dest), torch.cuda.stream(streams[dest]):
                dst.copy_(src, non_blocking=True)

    for pairs in [] if args.interference_only else [[(0, 1)], [(0, 1), (2, 3)]]:
        for layers, slots in [(1, 1), (1, 2), (4, 1), (4, 2), (43, 1), (43, 2)]:
            transfers = make_transfers(layers, slots, pairs)
            samples, cuda_samples, submit = [], [], []
            for rep in range(args.repetitions + 3):
                sync()
                begin = time.perf_counter_ns()
                events = []
                for _, dest in pairs:
                    with torch.cuda.device(dest), torch.cuda.stream(streams[dest]):
                        b, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        b.record()
                        events.append((dest, b, e))
                copy_once(transfers)
                for dest, _, e in events:
                    e.record(streams[dest])
                submitted = time.perf_counter_ns()
                for _, _, e in events:
                    e.synchronize()
                elapsed = (time.perf_counter_ns() - begin) / 1e6
                if rep >= 3:
                    samples.append(elapsed)
                    submit.append((submitted - begin) / 1e6)
                    cuda_samples.append([b.elapsed_time(e) for _, b, e in events])
            for owner, dest in pairs:
                if not bool(
                    (target[dest][: layers * slots * EXPERT_BYTES] == 17 + owner).all()
                ):
                    raise RuntimeError("Replica copy byte verification failed")
            row = {
                "pairs": pairs,
                "layers": layers,
                "slots": slots,
                "total_bytes": len(pairs) * layers * slots * EXPERT_BYTES,
                "copy_calls": len(transfers),
                "host_complete_ms": summary(samples),
                "host_submit_ms": summary(submit),
                "cuda_envelope_ms": summary([max(x) for x in cuda_samples]),
                "samples_ms": samples,
                "cuda_samples_ms": cuda_samples,
                "bytes_verified": True,
            }
            report["copies"].append(row)
            check()
            save()
            print("COPY", pairs, layers, slots, row["host_complete_ms"], flush=True)

    # Captured compute keeps host submission from pacing this contention probe.
    compute_streams = [torch.cuda.Stream(device=d) for d in range(4)]
    compute_graphs, compute_storage = [], []
    memory_n = 256 * 1024 * 1024 // 4
    peer_inputs = []
    if args.workload == "nvlink":
        peer_inputs = [
            torch.full((memory_n,), 31.0 + d, device=f"cuda:{d}") for d in range(4)
        ]
        sync()
    for d in range(4):
        with torch.cuda.device(d), torch.cuda.stream(compute_streams[d]):
            if args.workload == "gemm":
                a = torch.randn((4096, 4096), device=f"cuda:{d}", dtype=torch.bfloat16)
                b = torch.randn_like(a)
                c = torch.empty_like(a)

                def work(a=a, b=b, c=c):
                    torch.mm(a, b, out=c)
            elif args.workload == "hbm":
                a = torch.ones(memory_n, device=f"cuda:{d}")
                b = torch.ones_like(a)
                c = torch.empty_like(a)

                def work(a=a, b=b, c=c):
                    torch.add(a, b, out=c)
            else:
                a = torch.tensor(
                    [peer_inputs[(d - 1) % 4].data_ptr()],
                    device=f"cuda:{d}",
                    dtype=torch.uint64,
                )
                b = peer_inputs[(d - 1) % 4]
                c = torch.empty_like(peer_inputs[d])

                def work(a=a, c=c, n=memory_n):
                    peer_read[(triton.cdiv(n, 1024),)](a, c, n, 1024, num_warps=4)

            for _ in range(4):
                work()
            compute_streams[d].synchronize()
            if args.workload == "nvlink" and not bool((c == 31.0 + (d - 1) % 4).all()):
                raise RuntimeError("Peer workload byte verification failed")
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=compute_streams[d]):
                for _ in range(32):
                    work()
            compute_graphs.append(g)
            compute_storage.append((a, b, c))
    sync()
    coordinator = torch.cuda.Stream(device=0)
    pairs = [(0, 1), (2, 3)]
    for layers in [1, 4, 43]:
        transfers = make_transfers(layers, 1, pairs)
        records = {"compute": [], "copy": [], "both": []}
        for rep in range(args.repetitions + 3):
            # Rotate condition order to limit clock/order bias.
            modes = ["compute", "copy", "both"]
            modes = modes[rep % 3 :] + modes[: rep % 3]
            for mode in modes:
                sync()
                with torch.cuda.device(0), torch.cuda.stream(coordinator):
                    torch.cuda._sleep(10_000_000)
                    gate = torch.cuda.Event()
                    gate.record()
                for d in range(4):
                    streams[d].wait_event(gate)
                    compute_streams[d].wait_event(gate)
                compute_events, copy_events = [], []
                if mode in ("compute", "both"):
                    for d in range(4):
                        with (
                            torch.cuda.device(d),
                            torch.cuda.stream(compute_streams[d]),
                        ):
                            b, e = (
                                torch.cuda.Event(enable_timing=True) for _ in range(2)
                            )
                            b.record()
                            compute_graphs[d].replay()
                            e.record()
                            compute_events.append((d, b, e))
                if mode in ("copy", "both"):
                    for _, d in pairs:
                        with torch.cuda.device(d), torch.cuda.stream(streams[d]):
                            b, e = (
                                torch.cuda.Event(enable_timing=True) for _ in range(2)
                            )
                            b.record()
                            copy_events.append((d, b, e))
                    copy_once(transfers)
                    for d, _, e in copy_events:
                        e.record(streams[d])
                sync()
                item = {
                    "compute_ms": [b.elapsed_time(e) for _, b, e in compute_events],
                    "copy_ms": [b.elapsed_time(e) for _, b, e in copy_events],
                }
                if compute_events and copy_events:
                    overlap = []
                    for d, b, e in copy_events:
                        _, cb, ce = compute_events[d]
                        cs, cf = cb.elapsed_time(b), cb.elapsed_time(e)
                        duration = cb.elapsed_time(ce)
                        overlap.append(
                            max(0.0, min(cf, duration) - max(cs, 0.0))
                            / max(cf - cs, 1e-9)
                        )
                    item["copy_overlapping_compute_fraction"] = overlap
                if rep >= 3:
                    records[mode].append(item)
        base = statistics.median(max(x["compute_ms"]) for x in records["compute"])
        both = statistics.median(max(x["compute_ms"]) for x in records["both"])
        solo_copy = statistics.median(max(x["copy_ms"]) for x in records["copy"])
        both_copy = statistics.median(max(x["copy_ms"]) for x in records["both"])
        row = {
            "workload": args.workload,
            "layers": layers,
            "slots": 1,
            "pairs": pairs,
            "compute_only_ms": base,
            "compute_with_copy_ms": both,
            "compute_added_ms": both - base,
            "compute_slowdown_pct": 100 * (both / base - 1),
            "copy_only_ms": solo_copy,
            "copy_with_compute_ms": both_copy,
            "samples": records,
        }
        report["interference"].append(row)
        check()
        save()
        print(
            "INTERFERENCE", {k: v for k, v in row.items() if k != "samples"}, flush=True
        )

    check()
    audit(own=True)
    stop.set()
    worker.join(timeout=10)
    report["complete"] = True
    report["valid"] = not bad
    save()
    audit_file.close()
    print("COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()

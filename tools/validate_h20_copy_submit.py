#!/usr/bin/env python3
"""Bounded EP8 numerical/protocol and per-layer copy/readiness ablations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".runtime-cache/h20"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", default="asyncep-agentx-build-20261001")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--performance", action="store_true")
    parser.add_argument("--reverse", action="store_true", help="Reverse treatment order in an independent repeat")
    parser.add_argument("--copy-device-wait", action="store_true")
    parser.add_argument("--combine-reduce-blocks", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument("--async-gemm", action="store_true")
    parser.add_argument("--skip-streaming-bulk", action="store_true")
    parser.add_argument("--streaming-buffer-slots", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--quick", action="store_true", help="Check only the 8-warp candidate with host readiness gating")
    parser.add_argument("--case", choices=("both", "full-dp", "single-source"), default="both")
    parser.add_argument("--full-dp-tokens", type=int, choices=(1024, 4096), default=1024)
    args = parser.parse_args()
    for enabled, capability in ((args.skip_streaming_bulk, "EP_STREAMING_SKIP_BULK_ALLOC"),
                                (args.streaming_buffer_slots, "EP_STREAMING_PACKED_BUFFER_SLOTS")):
        if enabled:
            if not args.overlay:
                parser.error("Streaming buffer tuning requires a qualified overlay")
            manifest = json.loads((args.overlay / "build-manifest.json").read_text())
            if capability not in manifest.get("capabilities", []):
                parser.error("Overlay does not support " + capability)
    if args.copy_device_wait:
        if not args.overlay:
            parser.error("Copy device waits require a qualified overlay")
        manifest = json.loads((args.overlay / "build-manifest.json").read_text())
        if "EP_STREAMING_COPY_DEVICE_WAIT" not in manifest.get("capabilities", []):
            parser.error("Overlay does not support copy device waits")
    output = args.output.resolve()
    relative = output.relative_to(CACHE.resolve())
    output.mkdir(parents=True, exist_ok=False)
    pythonpath = "/workspace/third_party/sglang/python:/runtime/deps:/cache/agentx-deps"
    if args.overlay:
        overlay = args.overlay.resolve().relative_to(CACHE.resolve())
        pythonpath = pythonpath.replace(":/runtime/deps", ":/cache/" + str(overlay) + "/deps:/runtime/deps", 1)
    variants = [(2, False)]
    if args.overlay:
        variants += [(8, False), (16, False)]
    if args.quick:
        if not args.overlay:
            parser.error("--quick requires an overlay")
        variants = [(8, False)]
    if args.reverse:
        variants.reverse()
    sources = {name: subprocess.check_output(["git", "-C", str(ROOT / "third_party" / name),
                                             "rev-parse", "HEAD"], text=True).strip()
               for name in ("sglang", "DeepEP", "DeepGEMM")}
    (output / "source-revisions.json").write_text(json.dumps(sources, indent=2) + "\n")
    if args.overlay:
        (output / "build-manifest.json").write_bytes((args.overlay / "build-manifest.json").read_bytes())
    runtime = args.overlay if args.overlay else ROOT / ".runtime-cache/agentx/runtime"
    binaries = list((runtime / "deps/deep_ep").glob("_C.*.so"))
    if len(binaries) != 1:
        raise RuntimeError("Expected one DeepEP runtime binary")
    (output / "runtime-binary.json").write_text(json.dumps({"path": str(binaries[0]),
        "sha256": hashlib.sha256(binaries[0].read_bytes()).hexdigest()}, indent=2) + "\n")
    cases = [("spread", 16, None), ("single-destination", 16, None), ("spread", 128, 0)]
    if args.performance:
        cases = [("spread", args.full_dp_tokens, None), ("spread", 4096, 0)]
        if args.case != "both":
            cases = [cases[0 if args.case == "full-dp" else 1]]
    results = []
    for routing, tokens, active_source in cases:
        for warps, device_wait in variants:
            name = "{}-t{}-{}-w{}-wait{}".format(routing, tokens, "all" if active_source is None else "source0", warps, int(device_wait))
            environment = {"PYTHONPATH": pythonpath, "LOGNAME": "o_qinjin",
                           "SGLANG_DEEPEP_STREAMING_WAVE_SIZE": "8",
                           "SGLANG_DEEPEP_STREAMING_RANK_MERGE": "1",
                           "SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION": "1",
                           "SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE": "1",
                           "SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS": "78",
                           "SGLANG_DEEPEP_STREAMING_EXPECTED_M_PER_EXPERT": "off",
                           "SGLANG_DEEPEP_STREAMING_HOPPER_DEVICE_WAIT": str(int(device_wait)),
                           "EP_STREAMING_COPY_NUM_WARPS": str(warps)}
            environment["EP_STREAMING_COPY_DEVICE_WAIT"] = str(int(args.copy_device_wait))
            environment["EP_STREAMING_COMBINE_REDUCE_BLOCKS"] = str(args.combine_reduce_blocks)
            environment["SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM"] = str(int(args.async_gemm))
            environment["EP_STREAMING_SKIP_BULK_ALLOC"] = str(int(args.skip_streaming_bulk))
            environment["EP_STREAMING_PACKED_BUFFER_SLOTS"] = str(args.streaming_buffer_slots)
            command = ["docker", "exec"]
            for key, value in environment.items():
                command.extend(["-e", key + "=" + value])
            command += [args.container, "timeout", "240", "/cache/venv/bin/python",
                        "/workspace/benchmarks/async_deepep/fp8_streaming_layer_smoke.py",
                        "--output", "/cache/" + str(relative) + "/" + name + ".json",
                        "--world-size", "8", "--tokens", str(tokens), "--max-tokens", "4096" if args.performance else "128",
                        "--hidden", "4096", "--intermediate", "2048", "--topk", "6",
                        "--swiglu-limit", "10", "--iterations", "16" if args.performance else "4",
                        "--warmup-iterations", "6" if args.performance else "2",
                        "--random-weights", "--routing-mode", routing, "--master-port", "29977"]
            if active_source is not None:
                command += ["--active-source-rank", str(active_source)]
            if not args.performance:
                command.append("--check-reference")
            print("START", name, flush=True)
            with (output / (name + "-plan.json")).open("w") as plan:
                json.dump({"command": command, "environment": environment}, plan, indent=2)
            with (output / (name + ".log")).open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            result = json.loads((output / (name + ".json")).read_text())
            if result["status"] != "PASS":
                raise RuntimeError("Layer validation failed: " + name)
            max_rank_times = sorted(max(rank["iterations"][i]["layer_elapsed_ms"] for rank in result["ranks"])
                                    for i in range(result["shape"]["warmup_iterations"], result["shape"]["iterations"]))
            results.append({"name": name, "timing_ms": result["timing_ms"],
                            "max_rank_local_latency_p50_ms": max_rank_times[round((len(max_rank_times) - 1) * .5)],
                            "rank_aggregation": result.get("rank_aggregation")})
            (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            print("PASS", name, result["timing_ms"], flush=True)


if __name__ == "__main__":
    main()

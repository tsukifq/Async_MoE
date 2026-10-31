#!/usr/bin/env python3
"""Bounded H20 prefill comparison using the previously profiled AgentX prompt."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

import profile_agentx_cases as probes
import run_agentx_compare as runtime
import h20_copy_submit_config as copy_submit
import service_overrides as overrides
import logprob_probe

sys.path.insert(0, str(runtime.ROOT))
from benchmarks.common.compare import read_run
from benchmarks.common.gpu_monitor import GpuMonitor
from benchmarks.common.records import create_manifest, digest, register_artifact, write_json


def configure_profile(command, cache_subdir, mode):
    """Return an off/trace command; off never loads nsys or enables layer NVTX."""
    command = list(command)
    if mode not in ("off", "trace"):
        raise ValueError("Unsupported profile mode")
    index = command.index(runtime.IMAGE)
    command[index:index] = ["-e", "SGLANG_DEEPEP_TIMELINE=0"]
    if mode == "trace":
        index = command.index(runtime.IMAGE) + 1
        command[index:index] = [
            "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi", "--capture-range-end=repeat:1:async",
            "--output=/cache/" + cache_subdir + "/nsys", "--force-overwrite=false",
        ]
        command.append("--enable-layerwise-nvtx-marker")
    return command


def check_usage(value):
    if value.get("usage", {}).get("prompt_tokens") != 89016 or value["usage"].get("completion_tokens") != 1:
        raise ValueError("Fixed prefill probe must have 89016 input tokens and one output token")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("public", "asyncep"), required=True)
    parser.add_argument("--global-chunk", type=int, choices=(4096, 8192, 16384, 32768, 65536), default=32768)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=2,
                        help="Unmeasured requests before timing; the first measured request was slow after one")
    parser.add_argument("--arm-label", help="Manifest arm name; distinct labels allow A/A comparisons of one configuration")
    parser.add_argument("--monitor-interval", type=float, default=1.0,
                        help="GPU occupancy/clock sampling period during measured requests")
    parser.add_argument("--ffn-variant", choices=("baseline", "active", "active-pool"), default="baseline")
    parser.add_argument("--gemm-m-hint", default="off", help="Hopper rank-merge tile hint: off, auto, or positive rows/expert")
    parser.add_argument("--gemm-num-sms", type=int, help="Explicit streaming DeepGEMM SM quota; omitted preserves transport reserve")
    parser.add_argument("--host-poll-yield-after", type=int, help="Yield after this many unsuccessful readiness polls; 0 disables yielding")
    copy_submit.add_arguments(parser)
    overrides.add_arguments(parser)
    parser.add_argument("--asyncep-revision", help="Exact committed feature revision qualified by GPU checks")
    parser.add_argument("--verify-short-output", action="store_true")
    parser.add_argument("--logprob-subset", type=Path,
                        help="Frozen prefill subset; after timing, record teacher-forced logprobs of 8 prompts")
    parser.add_argument("--logprob-tail", type=int, default=512, help="Positions with returned logprobs per prompt")
    parser.add_argument("--profile", choices=("off", "trace"), default="off",
                        help="off: standalone timing; trace: Nsight/NVTX diagnostic process")
    parser.add_argument("--pair-id", help="Shared experiment ID across paired independent restarts")
    parser.add_argument("--repeat-id", default="0", help="Independent restart block ID, not request index")
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"),
                        help="Fresh container/cache suffix; share this ID between the two arms")
    args = parser.parse_args()
    if args.arm == "public" and args.ffn_variant != "baseline":
        parser.error("FFN variants apply only to asyncep")
    if args.gemm_m_hint not in ("off", "auto") and not (args.gemm_m_hint.isdigit() and int(args.gemm_m_hint) > 0):
        parser.error("GEMM M hint must be off, auto, or a positive integer")
    if args.gemm_num_sms is not None and args.gemm_num_sms <= 0:
        parser.error("GEMM SM quota must be positive")
    if args.host_poll_yield_after is not None and args.host_poll_yield_after < 0:
        parser.error("Host poll yield interval must be nonnegative")
    if args.arm == "public" and (args.gemm_m_hint != "off" or args.gemm_num_sms is not None or args.host_poll_yield_after is not None):
        parser.error("Streaming GEMM settings apply only to asyncep")
    copy_submit.validate_arguments(args, parser, args.arm)
    overrides.validate(args, parser, runtime.ROOT)
    if args.asyncep_revision and not re.fullmatch(r"[0-9a-f]{40}", args.asyncep_revision):
        parser.error("Feature revision must be a full Git commit")
    if args.repetitions < 2:
        parser.error("Use at least two repetitions")
    if args.warmups < 1:
        parser.error("Use at least one warmup request")
    if args.monitor_interval <= 0:
        parser.error("Monitor interval must be positive")
    if args.logprob_tail <= 0:
        parser.error("Logprob tail must be positive")
    logprob_prompts = logprob_probe.build_prompts(args.logprob_subset) if args.logprob_subset else None
    if args.arm_label is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", args.arm_label):
        parser.error("Arm label must contain only letters, numbers, dots, underscores or hyphens")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Run ID must contain only letters, numbers, underscores or hyphens")
    root = runtime.ROOT
    slug = f"agentx-chunk-{args.global_chunk}-{args.run_id}"
    base = root / ".runtime-cache" / slug
    if any(base.glob(f"{args.arm}-*")) or (base / args.arm).exists():
        raise FileExistsError(f"Run arm already exists: {base / args.arm}")
    base.mkdir(parents=True, exist_ok=True)
    runtime.OWNER = "asyncep-" + slug
    prompts_path = root / ".runtime-cache/agentx-prof/prompts.json"
    prompt = json.loads(prompts_path.read_text())["long"]
    source = runtime.PUBLIC if args.arm == "public" else root / "third_party/sglang"
    commit = runtime.call(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True).stdout.strip()
    expected = args.asyncep_revision if args.arm == "asyncep" and args.asyncep_revision else runtime.EXPECTED[args.arm]
    if not commit.startswith(expected):
        raise RuntimeError(f"Unqualified source revision: {commit}")
    runtime.call(["git", "-C", str(source), "diff", "--exit-code", "HEAD", "--"])
    if not runtime.gpu_idle():
        raise RuntimeError("GPUs occupied; refusing to launch")
    cache_subdir = f"{slug}/{args.arm}"
    (runtime.CACHE / cache_subdir).mkdir(parents=True, exist_ok=True)
    name, command = runtime.server_command(args.arm)
    command, overlay_build = copy_submit.configure(command, args, arm=args.arm, cache=runtime.CACHE, image=runtime.IMAGE)
    command[command.index("--chunked-prefill-size") + 1] = str(args.global_chunk)
    # Public legacy normal mode never uses the low-latency capacity. Its
    # constructor nevertheless asserts <=1024, so preserve that unused value.
    # ElasticBuffer streaming uses the capacity and must cover the new chunk.
    capacity = args.global_chunk // 8 if args.arm == "asyncep" else 1024
    key = "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024"
    command[command.index(key)] = key.rsplit("=", 1)[0] + "=" + str(capacity)
    flags = {
        "SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION": int(args.ffn_variant != "baseline"),
        "SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE": int(args.ffn_variant == "active-pool"),
        "SGLANG_DEEPEP_STREAMING_EXPECTED_M_PER_EXPERT": args.gemm_m_hint,
    }
    if args.gemm_num_sms is not None:
        flags["SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS"] = args.gemm_num_sms
    if args.host_poll_yield_after is not None:
        flags["SGLANG_DEEPEP_STREAMING_HOST_POLL_YIELD_AFTER"] = args.host_poll_yield_after
    environment_index = command.index(runtime.IMAGE)
    command[environment_index:environment_index] = [part for key, value in flags.items() for part in ("-e", f"{key}={value}")]
    command = configure_profile(command, cache_subdir, args.profile)
    # The contract fixes the measured workload; server variants are treatments.
    engine_arguments = command[command.index("sglang.launch_server") + 1:]
    command, server_overrides = overrides.apply(command, args, root=root, image=runtime.IMAGE)
    plan = {"arm": args.arm, "ffn_variant": args.ffn_variant, "ffn_flags": flags, "global_chunk": args.global_chunk,
        "profile_mode": args.profile, "repetitions": args.repetitions, "warmups": args.warmups,
        "deepep_overlay_build": overlay_build,
        "server_overrides": server_overrides, "per_dp_rank_chunk": args.global_chunk // 8, "dispatch_capacity": capacity,
        "public_capacity_unused_in_normal_mode": args.arm == "public",
        "sglang_commit": commit, "image": runtime.IMAGE, "server_command": command,
        "prompt_file": str(prompts_path), "prompt_sha256": hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
        "scope": "Single cold-cache AgentX 89016-token prompt, one output token, one active DP rank; not full dataset or saturated 8-DP prefill"}
    run_dir = base / args.arm
    engine_env = {command[i + 1].split("=", 1)[0]: command[i + 1].split("=", 1)[1]
                  for i, item in enumerate(command) if item == "-e"}
    manifest = create_manifest(
        run_dir, root=root, arm=args.arm_label or args.arm + "-" + args.ffn_variant,
        pair_id=args.pair_id or args.run_id, repeat_id=args.repeat_id,
        contract={"adapter": "cold_prefill", "benchmark_level": "end_to_end",
                  "benchmark_scope": "single_request_cold_prefill", "profile": args.profile,
                  "timing_boundary": "request_send_to_stream_end", "cache_state": "cold",
                  "environment_monitor": {"interval_s": args.monitor_interval,
                                          "window": "measured_requests_only"},
                  "image_digest": runtime.IMAGE, "model_path": str(runtime.MODEL),
                  "model_config_sha256": digest(runtime.MODEL / "config.json"),
                  "engine_arguments": engine_arguments,
                  "cases": [{"id": "cold-prefill", "repetitions": args.repetitions, "warmups": args.warmups,
                             "global_chunk": args.global_chunk, "prompt_sha256": plan["prompt_sha256"]}]},
        treatment={"service_revision": commit, "environment": engine_env, "deepep_overlay_build": overlay_build,
                   "server_overrides": server_overrides}, command=command)
    runtime.save(base / f"{args.arm}-plan.json", plan)
    started, follower = False, None
    try:
        runtime.call(command, capture_output=True)
        started = True
        print("STARTED", name, flush=True)
        with (base / f"{args.arm}-server.log").open("w") as log, (run_dir / "samples.jsonl").open("x") as samples:
            follower = subprocess.Popen(["docker", "logs", "-f", name], stdout=log, stderr=subprocess.STDOUT)
            runtime.wait_ready(name)
            print("READY", args.arm, flush=True)
            def run():
                probes.flush_cache()
                value = probes.generate([prompt], 1)[0]
                check_usage(value)
                return value
            warmups = []
            for index in range(args.warmups):
                warmups.append(run())
                samples.write(json.dumps({"phase": "warmup", "index": index, **warmups[-1]}) + "\n")
                samples.flush()
                print("WARMED", args.arm, index, warmups[-1]["elapsed_s"], flush=True)
            runtime.save(base / f"{args.arm}-warmup.json", warmups)
            memory = runtime.call(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                "--format=csv,noheader,nounits"], capture_output=True).stdout
            memory = [dict(zip(("gpu", "used_mib", "total_mib"), map(int, line.split(","))))
                for line in memory.splitlines()]
            measured = []
            monitor = GpuMonitor(run_dir / "gpu-monitor.jsonl", container=name,
                                 interval_s=args.monitor_interval).start()
            try:
                for repetition in range(args.repetitions):
                    measured.append(run())
                    samples.write(json.dumps({"phase": "measure", "repetition": repetition, **measured[-1]}) + "\n")
                    samples.flush()
                    runtime.save(base / f"{args.arm}-measurements.json", measured)
                    print("MEASURED", args.arm, repetition, measured[-1]["elapsed_s"], flush=True)
            finally:
                gpu_monitor = monitor.stop()
                write_json(run_dir / "gpu-monitor.json", gpu_monitor)
            print("ENVIRONMENT", "QUALIFIED" if gpu_monitor["qualified"] else gpu_monitor["problems"], flush=True)
            probes.flush_cache()
            if args.verify_short_output:
                short = json.loads(prompts_path.read_text())["short"][:1]
                runtime.save(base / f"{args.arm}-short-output.json", probes.generate(short, 32))
                probes.flush_cache()
            if args.logprob_subset:
                # Numerical evidence only; collected after all timed requests.
                write_json(run_dir / "logprobs.json", logprob_probe.collect(
                    probes.request, logprob_prompts, tail=args.logprob_tail))
                register_artifact(run_dir, manifest, "raw", run_dir / "logprobs.json")
                probes.flush_cache()
            captured = None
            if args.profile == "trace":
                probes.request("/start_profile", {"activities": ["CUDA_PROFILER"], "num_steps": 8,
                    "output_dir": "/cache/" + cache_subdir, "profile_id": "long-prefill-b1"})
                captured = probes.generate([prompt], 1)[0]
                check_usage(captured)
                runtime.save(base / f"{args.arm}-captured.json", captured)
            visible_ttft = [x["ttft_s"] for x in measured if x["ttft_s"] is not None]
            result = {"schema": "async-moe-prefill-result-v1", **plan, "warmup_samples": warmups,
                "gpu_monitor": gpu_monitor,
                "unprofiled": measured, "captured": captured,
                "measurement_instrumentation": "none" if args.profile == "off" else "nsight_launcher_nvtx_outside_capture",
                "gpu_memory_after_warmup_mib": memory, "memory_snapshot_is_not_peak": True,
                "profile_steps": 8 if args.profile == "trace" else 0,
                "median_ttft_s": statistics.median(visible_ttft) if visible_ttft else None,
                "visible_ttft_samples": len(visible_ttft),
                "median_one_token_request_latency_s": statistics.median(x["elapsed_s"] for x in measured),
                "nsight_report": str(runtime.CACHE / cache_subdir / "nsys.1.nsys-rep") if args.profile == "trace" else None}
            runtime.save(base / f"{args.arm}-results.json", result)
            write_json(run_dir / "cold-prefill.json", result)
            register_artifact(run_dir, manifest, "cold-prefill", run_dir / "cold-prefill.json")
            write_json(run_dir / "status.json", {"status": "COMPLETE"})
            _, summary = read_run(run_dir)
            write_json(run_dir / "summary.json", summary)
            print("COMPLETE", args.arm, "one-token request latency",
                  result["median_one_token_request_latency_s"], flush=True)
    except BaseException as error:
        write_json(run_dir / "status.json", {"status": "INCOMPLETE", "error": str(error),
                                              "error_type": type(error).__name__})
        raise
    finally:
        try:
            if started:
                runtime.owned_stop(name)
        finally:
            if follower is not None:
                try:
                    follower.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    follower.terminate()
                    try:
                        follower.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        follower.kill()
                        follower.wait()
    print("STOPPED", name, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run isolated MoE layer experiments; analyze/compare evidence without CUDA."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.common.compare import compare_runs, read_run
from benchmarks.common.layer import SMOKE_ENV, smoke_arguments, validate_case
from benchmarks.common.records import (
    create_manifest, environment_snapshot, register_artifact, write_json,
)
from benchmarks.common.results import analyze_layer


def load_suite(name, selected=None):
    path = Path(name)
    if not path.is_file():
        path = ROOT / "benchmarks/cases" / (name + ".json")
    suite = json.loads(path.read_text())
    if suite.get("schema") != "async-moe-layer-suite-v1":
        raise ValueError("Unsupported suite schema")
    cases = [validate_case(case) for case in suite["cases"]]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Empty suite or duplicate case id")
    if selected:
        cases = [case for case in cases if case["id"] == selected]
        if not cases:
            raise ValueError(f"Unknown case: {selected}")
    return {**suite, "cases": cases}


def execute(command, *, environment, log, timeout):
    """Timeout/interrupt cleanup is confined to this new process group."""
    with Path(log).open("x") as stream:
        process = subprocess.Popen(command, env=environment, cwd=ROOT,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            except ProcessLookupError:
                pass
            finally:
                # A dead leader does not imply all of its workers exited.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise
    return returncode


def run(args):
    suite = load_suite(args.suite, args.case)
    if args.timeout <= 0 or not 0 < args.master_port < 65536:
        raise ValueError("Invalid timeout or master port")
    if args.wave_size is not None and args.wave_size <= 0:
        raise ValueError("wave-size must be positive")
    for case in suite["cases"]:
        wave = args.wave_size or (case["world_size"] if args.rank_merge else 1)
        if wave != (case["world_size"] if args.rank_merge else 1):
            raise ValueError("P0 supports full-wave rank merge or single-lane control only")
        if args.ffn_variant != "baseline" and (not args.rank_merge or case["swiglu_limit"] is None
                                               or case["weight_format"] != "fp8"):
            raise ValueError("Active FFN requires FP8 rank merge with clamp")
    environment = os.environ.copy()
    environment.update(SMOKE_ENV)
    environment.update({
        "SGLANG_DEEPEP_TIMELINE": "0",
        "SGLANG_DEEPEP_STREAMING_RANK_MERGE": str(args.rank_merge),
        "SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION": str(int(args.ffn_variant != "baseline")),
        "SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE": str(int(args.ffn_variant == "active-pool")),
    })
    # A suite may not silently change the effective wave treatment between cases.
    waves = {args.wave_size or (case["world_size"] if args.rank_merge else 1) for case in suite["cases"]}
    if len(waves) != 1:
        raise ValueError("Use separate runs for different world/wave sizes")
    environment["SGLANG_DEEPEP_STREAMING_WAVE_SIZE"] = str(waves.pop())
    relevant = {key: value for key, value in environment.items()
                if key.startswith(("SGLANG_", "EP_", "NCCL_", "DG_"))
                or key in ("PYTHONPATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_LAUNCH_BLOCKING")}
    hardware = environment_snapshot()
    if not hardware["gpu_inventory"]:
        raise ValueError("Cannot identify GPUs; run validate/analyze on CPU hosts")
    if suite.get("target_gpu") and suite["target_gpu"] not in hardware["gpu_inventory"]:
        raise ValueError(f"UNSUPPORTED: suite targets {suite['target_gpu']}")
    directory = args.output.resolve()
    manifest = create_manifest(
        directory, root=ROOT, arm=args.arm, pair_id=args.pair_id, repeat_id=args.repeat_id,
        contract={"adapter": "fp8_layer", "benchmark_level": "micro",
                  "benchmark_scope": "moe_layer", "profile": "off", "mode": "isolated",
                  "cases": suite["cases"], "timeout_s": args.timeout,
                  "input_seed_base": 20260824, "weight_seed_base": 20260904,
                  "timing_boundary": "layer_start_to_source_ready_with_per_iteration_drain"},
        treatment={"environment": relevant}, command=sys.argv, environment=hardware)
    try:
        with (directory / "samples.jsonl").open("x") as samples:
            for case in suite["cases"]:
                result = directory / (case["id"] + ".json")
                command = [sys.executable, str(ROOT / "benchmarks/async_deepep/fp8_streaming_layer_smoke.py"),
                           "--output", str(result), "--master-port", str(args.master_port), *smoke_arguments(case)]
                print(f"RUN {case['id']} -> {directory}", flush=True)
                write_json(directory / (case["id"] + "-command.json"), command)
                returncode = execute(command, environment=environment,
                                     log=directory / (case["id"] + ".log"), timeout=args.timeout)
                if result.is_file():
                    register_artifact(directory, manifest, case["id"], result)
                    raw = json.loads(result.read_text())
                    for rank in raw["ranks"]:
                        for sample in rank["iterations"]:
                            samples.write(json.dumps({"case_id": case["id"], "rank": rank["rank"], **sample},
                                                     allow_nan=False) + "\n")
                    samples.flush()
                if returncode:
                    raise RuntimeError(f"{case['id']} exited {returncode}; see preserved log/result")
        write_json(directory / "status.json", {"status": "COMPLETE"})
        _, summary = read_run(directory)
        write_json(directory / "summary.json", summary)
        return summary
    except BaseException as error:
        write_json(directory / "status.json", {"status": "INCOMPLETE", "error": str(error),
                                                "error_type": type(error).__name__})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    validate = commands.add_parser("validate", help="Validate case configuration without CUDA")
    launch = commands.add_parser("run", help="Launch one independent process per case; profiler off")
    for command in (validate, launch):
        command.add_argument("--suite", default="dev-h20", help="Built-in name or JSON file")
        command.add_argument("--case", help="Select one case id from suite")
    launch.add_argument("--output", type=Path, required=True, help="New run directory; never overwritten")
    launch.add_argument("--arm", required=True)
    launch.add_argument("--pair-id", required=True, help="Same experiment pairing ID in both arms")
    launch.add_argument("--repeat-id", required=True, help="Same independent block ID in both arms")
    launch.add_argument("--profile", choices=("off",), default="off")
    launch.add_argument("--rank-merge", type=int, choices=(0, 1), default=1)
    launch.add_argument("--wave-size", type=int)
    launch.add_argument("--ffn-variant", choices=("baseline", "active", "active-pool"), default="baseline")
    launch.add_argument("--timeout", type=int, default=900)
    launch.add_argument("--master-port", type=int, default=29931)
    analyze = commands.add_parser("analyze", help="Recompute a run directory or legacy smoke JSON")
    analyze.add_argument("--run", type=Path, required=True)
    compare = commands.add_parser("compare", help="Compare explicitly paired independent runs")
    compare.add_argument("--baseline", type=Path, nargs="+", required=True)
    compare.add_argument("--candidate", type=Path, nargs="+", required=True)
    compare.add_argument("--allow-difference", action="append", default=[])
    compare.add_argument("--threshold", type=float, default=0.03)
    compare.add_argument("--min-pairs", type=int, default=5)
    for command in (analyze, compare):
        command.add_argument("--output", type=Path, help="Optional new JSON file; default stdout")
    args = parser.parse_args(argv)
    try:
        if args.action == "validate":
            result = {"status": "VALID", "validation_scope": "configuration_only_not_GPU_qualification",
                      **load_suite(args.suite, args.case)}
        elif args.action == "run":
            result = run(args)
        elif args.action == "analyze":
            result = (read_run(args.run)[1] if args.run.is_dir()
                      else analyze_layer(json.loads(args.run.read_text())))
        else:
            result = compare_runs(args.baseline, args.candidate, allow=args.allow_difference,
                                  threshold=args.threshold, min_pairs=args.min_pairs)
        serialized = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.action in ("analyze", "compare") and args.output:
            with args.output.open("x") as stream:
                stream.write(serialized)
        print(serialized, end="")
        if args.action == "compare" and any(
                case["status"] in ("FAIL", "REGRESSION", "INVALID_ENVIRONMENT") for case in result["cases"].values()):
            return 1
        if args.action in ("analyze", "run"):
            summaries = [result] if "correctness" in result else result.values()
            if any(summary.get("correctness") == "FAIL" for summary in summaries):
                return 1
        return 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "INVALID", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

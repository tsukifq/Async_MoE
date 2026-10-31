#!/usr/bin/env python3
"""Finite AgentX public/AsyncEP comparison on one eight-H20 node.

Run with the existing agentx virtualenv. Dry-run is the default; --run starts
only owned containers and requires every GPU to be free before each arm.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".runtime-cache/agentx"
CACHE = ROOT / ".runtime-cache/h20"
MODEL = Path("/home/o_qinjin/models/DeepSeek-V4-Flash-FP8")
PUBLIC = BASE / "public-sglang"
RUNTIME = BASE / "runtime"
SOURCE = Path("/home/o_qinjin/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl")
IMAGE = "sha256:b21852a252074734cdef2596310190d241531dbe56fa03be11f618cf41f223c2"
OWNER = "asyncep-agentx-20261001"
URL = "http://127.0.0.1:31045"
EXPECTED = {"public": "f9ac9b24e", "asyncep": "8e5a2d583"}


def call(argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, **kwargs)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def state(phase, **extra):
    value = {"phase": phase, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), **extra}
    save(BASE / "status.json", value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def server_command(arm):
    name = OWNER + "-" + arm
    source = "/public-sglang/python" if arm == "public" else "/workspace/third_party/sglang/python"
    command = [
        "docker", "run", "-d", "--name", name, "--label", "asyncep.owner=" + OWNER,
        "--gpus", "all", "--shm-size", "32g", "--ulimit", "memlock=-1",
        "--user", f"{os.getuid()}:{os.getgid()}", "-p", "127.0.0.1:31045:30000",
        "-v", f"{ROOT}:/workspace:ro", "-v", f"{PUBLIC}:/public-sglang:ro",
        "-v", f"{CACHE}:/cache:rw", "-v", f"{MODEL}:/model:ro",
        "-v", f"{RUNTIME}:/runtime:ro",
    ]
    environment = {
        "PYTHONPATH": source + ":/runtime/deps:/cache/agentx-deps",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LOGNAME": "o_qinjin",
        "XDG_CACHE_HOME": "/cache/xdg",
        "TRITON_CACHE_DIR": "/cache/triton",
        "TORCH_EXTENSIONS_DIR": "/cache/torch-extensions",
        "TORCHINDUCTOR_CACHE_DIR": "/cache/torchinductor",
        "TILELANG_CACHE_DIR": "/cache/tilelang",
        "CUPY_CACHE_DIR": "/cache/cupy",
        "SGLANG_DG_CACHE_DIR": "/cache/deep-gemm",
        "EP_JIT_CACHE_DIR": "/cache/deep-ep",
        "TVM_FFI_CACHE_DIR": "/cache/tvm-ffi",
        "FLASHINFER_WORKSPACE_BASE": "/cache/flashinfer",
        "HF_HOME": "/cache/huggingface",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TORCH_CUDA_ARCH_LIST": "9.0", "MAX_JOBS": "8",
        "SGLANG_DSV4_FP4_EXPERTS": "0", "SGLANG_JIT_DEEPGEMM_FAST_WARMUP": "1",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "1024",
        "SGLANG_ENABLE_DEEPEP_STREAMING": "1" if arm == "asyncep" else "0",
        "SGLANG_DEEPEP_STREAMING_WAVE_SIZE": "8",
        "SGLANG_DEEPEP_STREAMING_RANK_MERGE": "1" if arm == "asyncep" else "0",
        "SGLANG_DEEPEP_V2_SYNC_BASELINE": "0",
        "EP_EXPERIMENTAL_STREAMING_LANES": "1" if arm == "asyncep" else "0",
        "EP_EXPERIMENTAL_STREAMING_LAYER": "1" if arm == "asyncep" else "0",
        "EP_EXPERIMENTAL_STREAMING_SIGNALS": "1" if arm == "asyncep" else "0",
        "EP_EXPERIMENTAL_STREAMING_COPY_SHADOW": "0", "EP_EXPERIMENTAL_RANK_READY": "0",
        "EP_REUSE_NCCL_COMM": "0", "EP_DISABLE_GIN": "1", "NCCL_NVLS_ENABLE": "0",
        "NCCL_CUMEM_ENABLE": "1",
    }
    for key, value in environment.items():
        command.extend(["-e", f"{key}={value}"])
    command.extend([
        IMAGE, "/cache/venv/bin/python", "-m", "sglang.launch_server",
        "--model-path", "/model", "--served-model-name", "deepseek-v4-flash-fp8",
        "--trust-remote-code", "--tp-size", "8", "--dp-size", "8", "--enable-dp-attention",
        "--ep-size", "8", "--moe-a2a-backend", "deepep", "--deepep-mode", "normal",
        "--moe-runner-backend", "deep_gemm", "--attention-backend", "dsv4",
        "--mem-fraction-static", "0.70", "--kv-cache-dtype", "fp8_e4m3",
        "--context-length", "1048576", "--chunked-prefill-size", "8192",
        "--max-running-requests", "32", "--disable-cuda-graph",
        "--disable-shared-experts-fusion", "--dist-timeout", "1800",
        "--random-seed", "20261001",
        "--reasoning-parser", "auto", "--tool-call-parser", "auto",
        "--enable-metrics", "--enable-cache-report", "--host", "0.0.0.0", "--port", "30000",
    ])
    return name, command


def profile_arguments(arm, concurrency, selection):
    dataset_args = (["--input-file", selection["replay_source"], "--custom-dataset-type", "weka_trace"]
                    if selection.get("manifest") else
                    ["--public-dataset", "semianalysis_cc_traces_weka_062126"])
    return [
        "--url", URL, "--model", "deepseek-v4-flash-fp8", "--tokenizer", str(MODEL),
        "--endpoint-type", "chat", *dataset_args,
        "--num-conversations", str(selection["root_sessions"]),
        "--num-dataset-entries", str(selection["root_sessions"]),
        "--dataset-sampling-strategy", "sequential", "--no-fixed-schedule",
        "--ignore-trace-delays", "--concurrency", str(concurrency),
        "--random-seed", "20261001", "--streaming", "--use-server-token-count",
        "--request-timeout-seconds", "21600",
        "--failed-request-threshold", "0.01",
        # The harness coerces the bare string "none" to null. SGLang accepts
        # nested reasoning.effort and the harness preserves nested JSON values.
        "--extra-inputs", json.dumps({"ignore_eos": True, "reasoning": {"effort": "none"}, "temperature": 0}),
        "--server-metrics", URL + "/metrics", "--server-metrics-formats", "json", "csv", "parquet",
        "--artifact-dir", str(BASE / arm), "--ui", "simple",
    ]


def prepare(concurrency, subset_manifest=None):
    from aiperf.cli_commands.profile import app
    from aiperf.config.flags.resolver import resolve_config
    selection = {"scope": "full_corpus", "source": str(SOURCE), "root_sessions": 393, "requests": 98827}
    if subset_manifest is not None:
        from audit_agentx import audit
        manifest = json.loads(subset_manifest.read_text())
        source = subset_manifest.parent / manifest["source_file"]
        replay = subset_manifest.parent / manifest["replay_directory"]
        assert {p.stem for p in replay.glob("*.json")} == set(manifest["selected_root_ids"])
        for line in source.open("rb"):
            assert (replay / (json.loads(line)["id"] + ".json")).read_bytes() == line
        selection = audit(source, manifest=manifest)
        selection.pop("roots")
        selection.update(source=str(source), replay_source=str(replay), manifest=str(subset_manifest))
    plan = {"image": IMAGE, "upstream": "fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1", "dataset": selection, "arms": {}}
    for arm in ("public", "asyncep"):
        source = PUBLIC if arm == "public" else ROOT / "third_party/sglang"
        commit = call(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True).stdout.strip()
        if not commit.startswith(EXPECTED[arm]):
            raise RuntimeError(f"Unqualified {arm} revision: {commit}")
        arguments = profile_arguments(arm, concurrency, selection)
        _, bound, _ = app.parse_args(arguments)
        config = resolve_config(bound.arguments["cli_config"])
        phase = config.benchmark.phases[0]
        assert phase.sessions == selection["root_sessions"] and phase.requests is None and phase.duration is None
        assert str(phase.type) == "concurrency" and config.benchmark.scenario is None
        dataset = config.benchmark.get_default_dataset()
        assert dataset.entries == selection["root_sessions"] and dataset.max_context_length is None
        assert dataset.sampling == "sequential" and dataset.ignore_trace_delays
        assert config.benchmark.endpoint.extra == {
            "ignore_eos": True, "reasoning": {"effort": "none"}, "temperature": 0}
        name, command = server_command(arm)
        save(BASE / f"{arm}-client-config.json", config.model_dump(mode="json", exclude_none=True))
        plan["arms"][arm] = {"sglang_commit": commit, "container": name,
            "server_command": command,
            "client_command": [str(Path(os.sys.executable).with_name("aiperf")), "profile", *arguments]}
    save(BASE / "plan.json", plan)
    return plan


def gpu_idle():
    apps = call(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True).stdout.strip()
    memory = call(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True).stdout
    values = [int(x) for x in memory.splitlines()]
    return not apps and len(values) == 8 and max(values) < 2048


def owned_stop(name):
    owner = call(["docker", "inspect", name, "--format", '{{index .Config.Labels "asyncep.owner"}}'], capture_output=True).stdout.strip()
    if owner != OWNER:
        raise RuntimeError("Refusing to stop a container owned by another task")
    call(["docker", "stop", "-t", "20", name], capture_output=True)


def wait_ready(name):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        running = call(["docker", "inspect", name, "--format", "{{.State.Running}}"], capture_output=True).stdout.strip()
        if running != "true":
            raise RuntimeError("Server exited during initialization; see server log")
        try:
            with opener.open(URL + "/health_generate", timeout=10) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(15)
    raise TimeoutError("Server did not become ready within two hours")


def input_counts(path):
    result = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            metadata = row["metadata"]
            if metadata.get("benchmark_phase") != "profiling":
                continue
            key = (metadata["source_trace_id"], metadata["source_outer_idx"],
                   metadata.get("source_inner_idx"))
            result[key] = row.get("metrics", {}).get("usage_prompt_tokens", {}).get("value")
    return result


def compare_results():
    reports = {arm: json.loads((BASE / arm / "coverage.json").read_text())["coverage"]
               for arm in ("public", "asyncep")}
    public = input_counts(BASE / "public/profile_export.jsonl")
    optimized = input_counts(BASE / "asyncep/profile_export.jsonl")
    if public != optimized or any(value is None for value in public.values()):
        raise RuntimeError("Per-request prompt token counts differ between arms")
    result = {"status": "PASS", "dataset": json.loads((BASE / "plan.json").read_text())["dataset"],
        "same_input_token_counts": True, "arms": reports,
        "output_throughput_change_percent": 100 * (
            reports["asyncep"]["output_tokens_s"] / reports["public"]["output_tokens_s"] - 1),
        "makespan_reduction_percent": 100 * (
            1 - reports["asyncep"]["elapsed_s"] / reports["public"]["elapsed_s"])}
    save(BASE / "comparison.json", result)


def qualify_servers(plan, reuse_public):
    """Exercise both complete models before committing to two long corpus runs."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for arm in ("public", "asyncep"):
        name = plan["arms"][arm]["container"]
        if not (arm == "public" and reuse_public):
            deadline = time.monotonic() + 120
            while not gpu_idle() and time.monotonic() < deadline:
                time.sleep(5)
            if not gpu_idle():
                raise RuntimeError("GPUs are not free for service qualification")
            call(plan["arms"][arm]["server_command"], capture_output=True)
        state("qualifying_complete_model", arm=arm, container=name)
        with (BASE / f"{arm}-qualification.log").open("w") as log:
            follower = subprocess.Popen(["docker", "logs", "-f", name], stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_ready(name)
                probes = []
                for prompt in ("Reply with a short explanation of expert parallelism.",
                               "Engineering validation of expert dispatch. " * 2048):
                    body = {"model": "deepseek-v4-flash-fp8", "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 32, "temperature": 0, "ignore_eos": True,
                        "reasoning_effort": "none", "stream": False}
                    request = urllib.request.Request(URL + "/v1/chat/completions",
                        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                    with opener.open(request, timeout=1800) as response:
                        payload = json.load(response)
                    if payload.get("error") or payload.get("usage", {}).get("completion_tokens") != 32:
                        raise RuntimeError("Complete-model qualification returned an error or truncated output")
                    probes.append(payload)
                save(BASE / f"{arm}-qualification.json", {"status": "PASS", "probes": probes})
            finally:
                owned_stop(name)
                follower.terminate()
                follower.wait()
                call(["docker", "rename", name, name + "-qualification"], capture_output=True)


def main():
    global BASE, OWNER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--start-only", choices=("public", "asyncep"))
    parser.add_argument("--reuse-public", action="store_true")
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--subset-manifest", type=Path)
    args = parser.parse_args()
    if args.concurrency <= 0:
        parser.error("concurrency must be positive")
    if args.subset_manifest:
        args.subset_manifest = args.subset_manifest.resolve()
        BASE = args.subset_manifest.parent
        OWNER = "asyncep-agentx-subset-20261001"
    plan = prepare(args.concurrency, args.subset_manifest)
    selection = plan["dataset"]
    run_phase = "running_subset" if args.subset_manifest else "running_full_corpus"
    if not args.run and not args.start_only:
        print(str(BASE / "plan.json"))
        return
    if args.qualify:
        qualify_servers(plan, args.reuse_public)
        args.reuse_public = False
    arms = [args.start_only] if args.start_only else ["public", "asyncep"]
    for arm in arms:
        name = plan["arms"][arm]["container"]
        if not (arm == "public" and args.reuse_public):
            deadline = time.monotonic() + 120
            while not gpu_idle() and time.monotonic() < deadline:
                time.sleep(5)
            if not gpu_idle():
                raise RuntimeError("GPUs are occupied; refusing to touch existing processes")
            state("loading_model", arm=arm, container=name)
            call(plan["arms"][arm]["server_command"], capture_output=True)
        if args.start_only:
            return
        with (BASE / f"{arm}-server.log").open("w") as log:
            follower = subprocess.Popen(["docker", "logs", "-f", name], stdout=log, stderr=subprocess.STDOUT)
            try:
                state("waiting_for_server", arm=arm, container=name)
                wait_ready(name)
                state(run_phase, arm=arm, expected_requests=selection["requests"], roots=selection["root_sessions"])
                environment = os.environ.copy()
                environment.update({"HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                    "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1",
                    "AIPERF_DATASET_WEKA_PARALLEL_WORKERS": "8", "AIPERF_DATASET_CONFIGURATION_TIMEOUT": "7200",
                    "AIPERF_DATASET_PUBLIC_DATASET_TIMEOUT": "7200", "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT": "7200",
                    "AIPERF_DATASET_MMAP_CACHE_DIR": str(BASE / "mmap-cache")})
                environment.pop("HF_HUB_OFFLINE", None)
                environment.pop("TRANSFORMERS_OFFLINE", None)
                with (BASE / f"{arm}-profile.log").open("w") as client_log:
                    client = subprocess.Popen(plan["arms"][arm]["client_command"], env=environment,
                        stdout=client_log, stderr=subprocess.STDOUT)
                    offset, completed = 0, 0
                    while client.poll() is None:
                        time.sleep(30)
                        records = BASE / arm / "profile_export.jsonl"
                        if records.exists():
                            with records.open() as stream:
                                stream.seek(offset)
                                while line := stream.readline():
                                    if not line.endswith("\n"):
                                        break
                                    offset = stream.tell()
                                    row = json.loads(line)
                                    if row["metadata"].get("benchmark_phase") == "profiling":
                                        completed += 1
                        state(run_phase, arm=arm, completed_records=completed,
                            expected_requests=selection["requests"], roots=selection["root_sessions"])
                    if client.returncode:
                        raise RuntimeError(f"AgentX client exited with code {client.returncode}; see {arm}-profile.log")
                state("checking_coverage", arm=arm)
                audit_command = [os.sys.executable, str(ROOT / "tools/audit_agentx.py"),
                    "--source", selection["source"], "--records", str(BASE / arm / "profile_export.jsonl"),
                    "--output", str(BASE / arm / "coverage.json")]
                if args.subset_manifest:
                    audit_command.extend(["--manifest", str(args.subset_manifest)])
                call(audit_command)
            except Exception as error:
                state("failed", arm=arm, error=str(error))
                raise
            finally:
                owned_stop(name)
                follower.terminate()
                follower.wait()
    if not args.start_only:
        compare_results()
    state("complete", arms=arms)


if __name__ == "__main__":
    main()

"""Audited EP4 full-model probe on physical GPUs 4--7, isolated source snapshot."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "async_ready_credit"))
from bench_adaptation_cost import H20, snapshot

REPO = Path(__file__).resolve().parents[2]
IMAGE = "sha256:b21852a252074734cdef2596310190d241531dbe56fa03be11f618cf41f223c2"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http(url, body=None, timeout=120):
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(req, timeout=timeout) as response:
        raw = response.read().decode()
        try:
            return json.loads(raw)
        except ValueError:
            return raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["off", "static", "raw", "stage", "nomove", "rawopt"],
        default="off",
    )
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--port", type=int, default=31947)
    parser.add_argument("--cache-diagnostic", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--cache-seed", type=Path)
    workloads = parser.add_mutually_exclusive_group()
    workloads.add_argument("--workload", type=Path)
    workloads.add_argument("--workload-suite", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--swa-ratio", type=float, default=0.1)
    parser.add_argument("--max-total-tokens", type=int, default=524288)
    parser.add_argument("--profile-steps", type=int, default=0)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    lock = (
        H20 / "dynamic-pair-control-cost-20261012/row-dispatch-first-e2e.LOCK"
    ).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.cache_seed:
        shutil.copytree(args.cache_seed / "cache", args.out / "cache")
    src = args.out / "source"
    shutil.copytree(
        REPO.parent / "sglang/python",
        src / "python",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copyfile(__file__, args.out / "run_service.py")
    arm = json.loads(
        (
            REPO
            / "benchmarks/configs/prefill_e2e/prefill-extra-decode-20261021-v1/L2-4s.json"
        ).read_text()
    )
    common = json.loads(
        (
            REPO
            / "benchmarks/configs/prefill_e2e/prefill-extra-decode-20261021-v1/common.json"
        ).read_text()
    )
    env = {k: str(v).format(run_dir="/result") for k, v in arm["env"].items()}
    for key in list(env):
        if key.startswith("ASYNCEP_"):
            del env[key]
    native = "/cache/dynamic-pair-control-cost-20261012/row-source-return-parallel-v1/host-build/runtime/deps"
    env.update(
        PYTHONPATH=f"{native}:/result/source/python:/cache/host-slot-sync-20261005/runtime/deps:/runtime/deps:/cache/agentx-deps",
        CUDA_VISIBLE_DEVICES="0,1,2,3",
        OMP_NUM_THREADS="1",
        MAX_JOBS="4",
        SGLANG_DEEPEP_STREAMING_ROW_TASK_CAP_ROWS="512",
        SGLANG_USE_ASYNC_WORK_LEDGER=args.mode,
    )
    if args.cache_diagnostic:
        shutil.copytree(
            Path(__file__).parent / "cache_hook",
            args.out / "cache_hook",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        env["PYTHONPATH"] = "/result/cache_hook:" + env["PYTHONPATH"]
    server = common["server_args"][:]
    overrides = {
        "--tp-size": "4",
        "--dp-size": "4",
        "--ep-size": "4",
        "--mem-fraction-static": "0.90",
        "--context-length": "262144",
        "--chunked-prefill-size": "16384",
        "--max-running-requests": "128",
        "--max-total-tokens": str(args.max_total_tokens),
        "--port": "30000",
    }
    for key, value in overrides.items():
        server[server.index(key) + 1] = value
    if args.max_total_tokens == 0:
        index = server.index("--max-total-tokens")
        del server[index : index + 2]
    index = server.index("--kv-events-config")
    del server[index : index + 2]
    server += [
        "--swa-full-tokens-ratio",
        str(args.swa_ratio),
        "--watchdog-timeout",
        "900",
    ]
    if args.mode != "off":
        if args.layout is None:
            raise ValueError("R2 requires a frozen EP4 mapping")
        shutil.copyfile(args.layout, args.out / "layout.json")
        server += [
            "--ep-num-redundant-experts",
            "8",
            "--init-expert-location",
            "/result/layout.json",
            "--ep-dispatch-algorithm",
            "static",
        ]
    cards = [c for c in snapshot()["cards"] if c["index"] in (4, 5, 6, 7)]
    assert len(cards) == 4
    uuids = {c["uuid"] for c in cards}
    name = "asyncep-stage-service-" + str(os.getpid())
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--label",
        "asyncep.owner=" + name,
        "--gpus",
        '"device=' + ",".join(c["uuid"] for c in cards) + '"',
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--shm-size",
        "16g",
        "--ulimit",
        "memlock=-1",
        "-p",
        f"127.0.0.1:{args.port}:30000",
        "-v",
        str(H20) + ":/cache:ro",
        "-v",
        str(H20.parent / "agentx/runtime") + ":/runtime:ro",
        "-v",
        "/home/o_qinjin/models/DeepSeek-V4-Flash-FP8:/model:ro",
        "-v",
        str(args.out) + ":/result:rw",
    ]
    for key, value in env.items():
        command += ["-e", key + "=" + value]
    command += [
        IMAGE,
        "/cache/venv/bin/python",
        "-u",
        "-m",
        "sglang.launch_server",
        *server,
    ]
    manifest = {
        "complete": False,
        "mode": args.mode,
        "GPUs": cards,
        "command": command,
        "profiler": False,
        "cache_diagnostic": args.cache_diagnostic,
        "swa_ratio": args.swa_ratio,
        "separate_profile_steps": args.profile_steps,
        "max_total_tokens": args.max_total_tokens,
        "source_sha256": {
            str(p.relative_to(src)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(src.rglob("*"))
            if p.is_file()
        },
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    audit = (args.out / "audit.jsonl").open("w", buffering=1)
    failures, stopping = [], threading.Event()

    def sample(idle=False, running=False):
        value = snapshot()
        own = set()
        if running:
            r = subprocess.run(
                ["docker", "top", name, "-eo", "pid"],
                capture_output=True,
                text=True,
                check=False,
            )
            if r.returncode == 0:
                own = {int(p.strip()) for p in r.stdout.splitlines()[1:]}
        value["own_pids"] = sorted(own)
        audit.write(json.dumps(value) + "\n")
        foreign = [
            p for p in value["processes"] if p["uuid"] in uuids and p["pid"] not in own
        ]
        if foreign:
            raise RuntimeError(
                "Foreign process on selected GPU; attempt invalid: " + str(foreign)
            )
        if idle and any(
            c["uuid"] in uuids and (c["memory_mib"] > 128 or c["utilization"])
            for c in value["cards"]
        ):
            raise RuntimeError("GPU4--7 not idle")
        if shutil.disk_usage(args.out).free < 200 * 1024**3:
            raise RuntimeError("Free disk below 200 GiB")

    def monitor():
        while not stopping.wait(1):
            try:
                sample(running=True)
                log_path = args.out / "server.log"
                if log_path.exists():
                    with log_path.open("rb") as source:
                        source.seek(max(0, log_path.stat().st_size - 65536))
                        recent = source.read().decode(errors="replace")
                    if "Scheduler hit an exception" in recent:
                        failures.append("Scheduler exception; see server.log")
                        subprocess.run(
                            ["docker", "stop", "--time", "10", name],
                            capture_output=True,
                            check=False,
                        )
                        return
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
                failures.append(repr(e))
                return

    process = None
    thread = None
    try:
        for _ in range(16):
            sample(idle=True)
            time.sleep(2)
        begin = time.monotonic()
        with (args.out / "server.log").open("x") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            thread = threading.Thread(target=monitor, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{args.port}"
            while True:
                if failures:
                    raise RuntimeError(failures)
                if process.poll() is not None:
                    raise RuntimeError("Server exited: " + str(process.returncode))
                if time.monotonic() - begin > 3600:
                    raise TimeoutError("Full service startup exceeded one hour")
                try:
                    http(url + "/health", timeout=2)
                    break
                except (OSError, TimeoutError):
                    time.sleep(2)
            manifest["startup_s"] = time.monotonic() - begin
            info = http(url + "/server_info")
            (args.out / "server-info.json").write_text(json.dumps(info, indent=2))
            capacities = [
                s["memory_usage"]["token_capacity"] for s in info["internal_states"]
            ]
            manifest["actual_token_capacities"] = capacities
            if args.max_total_tokens and capacities != [args.max_total_tokens] * 4:
                raise RuntimeError(
                    f"Actual KV capacities differ from pinned budget: {capacities}"
                )
            print("SERVICE_READY", manifest["startup_s"], flush=True)

            def request(i, tokens, logprob=False):
                b = {
                    "input_ids": tokens,
                    "routed_dp_rank": i % 4,
                    "stream": False,
                    "sampling_params": {
                        "max_new_tokens": 1,
                        "temperature": 0,
                        "ignore_eos": True,
                    },
                }
                if logprob:
                    b.update(
                        return_logprob=True, logprob_start_len=-1, top_logprobs_num=10
                    )
                t = time.monotonic()
                response = http(url + "/generate", b, timeout=1200)
                return {
                    "index": i,
                    "wall_s": time.monotonic() - t,
                    "response": response,
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                smoke = list(
                    ex.map(
                        lambda i: request(i, [1000 + i, 2000, 3000, 4000] * 128, True),
                        range(4),
                    )
                )
            (args.out / "smoke.json").write_text(json.dumps(smoke, indent=2))
            print("SMOKE_DONE", flush=True)
            if args.probe_only:
                tests = []
                for length in (1024, 8192, 59833):
                    for suffix in (0, 1024):
                        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                            results = list(
                                ex.map(
                                    lambda i, length=length, suffix=suffix: request(
                                        i,
                                        [1000 + i, 2000, 3000, 4000]
                                        * ((length + suffix) // 4)
                                        + [5000] * ((length + suffix) % 4),
                                    ),
                                    range(4),
                                )
                            )
                        tests.append(
                            {"length": length, "suffix": suffix, "results": results}
                        )
                        (args.out / "cache-probes.json").write_text(
                            json.dumps(tests, indent=2)
                        )
                        print(
                            "CACHE_PROBE",
                            length,
                            suffix,
                            [
                                r["response"]["meta_info"]["cached_tokens"]
                                for r in results
                            ],
                            flush=True,
                        )
            if (args.workload or args.workload_suite) and not args.probe_only:
                if args.workload_suite:
                    suite = json.loads(args.workload_suite.read_text())
                    names = [s["name"] for s in suite]
                    if len(set(names)) != len(names) or any(
                        not n
                        or any(
                            c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in n
                        )
                        for n in names
                    ):
                        raise ValueError(
                            "Suite names must be unique safe path components"
                        )
                    shutil.copyfile(
                        args.workload_suite, args.out / "workload-suite.json"
                    )
                else:
                    suite = [{"name": "", "path": str(args.workload.resolve())}]

                def replay(work, profile_steps=0):
                    http(url + "/flush_cache", {}, timeout=120)
                    diagnostics_before = http(url + "/server_info")
                    log_start_byte = (args.out / "server.log").stat().st_size
                    records = []
                    start = time.monotonic()
                    start_unix_ns = time.time_ns()
                    progress = {"completed": 0, "profile_armed": False}
                    progress_lock = threading.Lock()
                    total_requests = sum(len(s["turns"]) for s in work["sessions"])

                    # Each session owns a stable DP and sends its next turn only after its parent.
                    def session(s):
                        rows = []
                        for j, tokens in enumerate(s["turns"]):
                            issued_s = time.monotonic() - start
                            r = request(
                                s["dp"], tokens, work.get("return_logprob", False)
                            )
                            r.update(
                                session=s["id"],
                                turn=j,
                                dp=s["dp"],
                                issued_s=issued_s,
                                completed_s=time.monotonic() - start,
                            )
                            rows.append(r)
                            with progress_lock:
                                progress["completed"] += 1
                                arm = (
                                    profile_steps
                                    and not progress["profile_armed"]
                                    and progress["completed"] >= total_requests * 0.3
                                )
                                if arm:
                                    progress["profile_armed"] = True
                                    progress["armed_after_completed"] = progress[
                                        "completed"
                                    ]
                            if arm:
                                http(
                                    url + "/start_profile",
                                    {
                                        "output_dir": "/result/profile",
                                        "start_step": 1,
                                        "num_steps": profile_steps,
                                        "activities": ["CPU", "GPU"],
                                        "with_stack": True,
                                        "record_shapes": False,
                                        "merge_profiles": False,
                                        "profile_id": args.mode,
                                    },
                                    timeout=180,
                                )
                        return rows

                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=len(work["sessions"])
                    ) as ex:
                        for rows in ex.map(session, work["sessions"]):
                            records.extend(rows)
                    return {
                        "diagnostics_before": diagnostics_before,
                        "start_unix_ns": start_unix_ns,
                        "end_unix_ns": time.time_ns(),
                        "log_start_byte": log_start_byte,
                        "log_end_byte": (args.out / "server.log").stat().st_size,
                        "profiler": bool(profile_steps),
                        "profile_progress": progress if profile_steps else None,
                        "makespan_s": time.monotonic() - start,
                        "requests": records,
                    }

                if args.workload_suite and args.profile_steps:
                    raise ValueError("Profile separately; suites are profiler-off only")
                for item in suite:
                    target = (
                        args.out / "workloads" / item["name"]
                        if item["name"]
                        else args.out
                    )
                    target.mkdir(parents=True, exist_ok=True)
                    workload_path = Path(item["path"])
                    work = json.loads(workload_path.read_text())
                    shutil.copyfile(workload_path, target / "workload.json")
                    for repeat in range(args.repeats + 1):
                        result = {
                            **replay(work),
                            "repeat": repeat,
                            "warmup": repeat == 0,
                        }
                        (target / f"replay-{repeat}.json").write_text(
                            json.dumps(result)
                        )
                        state = http(url + "/server_info")
                        (target / f"server-info-{repeat}.json").write_text(
                            json.dumps(state)
                        )
                        if failures:
                            raise RuntimeError(failures)
                        print(
                            "REPLAY_DONE",
                            item["name"],
                            repeat,
                            result["makespan_s"],
                            flush=True,
                        )
                    if args.profile_steps:
                        result = replay(work, args.profile_steps)
                        (target / "profile-replay.json").write_text(json.dumps(result))
                        traces = list((args.out / "profile").glob("*.json*"))
                        if len(traces) != 4:
                            raise RuntimeError(
                                f"Expected 4 rank traces, found {len(traces)}"
                            )
                        print("PROFILE_DONE", [p.name for p in traces], flush=True)
            final_info = http(url + "/server_info")
            (args.out / "final-server-info.json").write_text(
                json.dumps(final_info, indent=2)
            )
            if args.mode in ("raw", "stage", "nomove", "rawopt"):
                ledgers = [
                    s["async_work_ledger"] for s in final_info["internal_states"]
                ]
                if len(ledgers) != 4 or any(
                    not s["lifetime_epoch_ok"]
                    or any(s["work"])
                    or any(s["outstanding_rows"])
                    for s in ledgers
                ):
                    raise RuntimeError("Ledger did not conserve/drain after replay")
            if failures:
                raise RuntimeError(failures)
            manifest["complete"] = True
            manifest["measurement_completed_at"] = time.time()
    except BaseException as e:
        manifest["error"] = repr(e)
        raise
    finally:
        # End measurement auditing before tearing down owned workers. NVML may
        # still list an exiting CUDA PID after docker top has already lost it.
        stopping.set()
        if thread:
            thread.join(timeout=20)
        if process is not None and process.poll() is None:
            subprocess.run(
                ["docker", "stop", "--time", "10", name],
                capture_output=True,
                check=False,
            )
            process.wait(timeout=30)
        manifest["monitor_failures"] = failures
        if failures:
            manifest["complete"] = False
        save()
        print(
            json.dumps(
                {
                    k: v
                    for k, v in manifest.items()
                    if k not in ("source_sha256", "command")
                }
            ),
            flush=True,
        )
    if not manifest["complete"]:
        raise RuntimeError("Attempt failed final audit; see manifest.json")


if __name__ == "__main__":
    main()

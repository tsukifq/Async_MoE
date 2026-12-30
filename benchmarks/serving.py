"""Shared single-node benchmark protocol. Starts only loopback services owned by this run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from uuid import UUID

from async_moe.ep8 import validate_layout
from async_moe.profiles import PROFILES, resolve_profile, visible_devices
from integrations.sglang import launch

from .agent_sessions import MIXED, Workload, request
from .compare import read_run

MODES = ("public", "async", "rawopt")


def add_options(parser):
    parser.add_argument("--profile", choices=("auto", *PROFILES), default="auto")
    parser.add_argument("--model", type=Path, help="local DeepSeek V4 Flash FP8 checkpoint")
    parser.add_argument("--runtime", type=Path, default=Path("build/runtime"))
    parser.add_argument("--public-runtime", type=Path, default=Path("build/public"))
    parser.add_argument("--layout", type=Path, help="rawopt EP8 layout")
    parser.add_argument(
        "--config", type=Path, help="site or autotune JSON with all requested modes"
    )
    parser.add_argument("--workload", choices=("long", "mixed"), default="long")
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--port", type=int, default=30080)
    parser.add_argument("--context", type=int)
    parser.add_argument("--kv-tokens", type=int)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--client-timeout", type=int, default=1800)
    parser.add_argument("--output", type=Path, help="new directory, required unless --dry-run")
    parser.add_argument(
        "--dry-run", action="store_true", help="explicit profile needs no GPU or files"
    )


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape(name, ranks):
    if name == "mixed":
        return MIXED
    # One session per DP worker. All cases fit EP4 and EP8 at the stated KV limits.
    return Workload("long", ranks, 4, (32768, 4096, 16384, 65536), (512, 2048, 8192, 16384))


def client_command(args, workload):
    return [
        sys.executable,
        "-m",
        "benchmarks.agent_sessions",
        "--per-request",
        "--freeze-gc",
        "--port",
        str(args.port),
        "--seed",
        str(args.seed),
        "--warmup",
        str(args.warmup),
        "--sessions",
        str(workload.sessions),
        "--turns",
        str(workload.turns),
        "--prefixes",
        ",".join(map(str, workload.prefixes)),
        "--chunks",
        ",".join(map(str, workload.chunks)),
    ]


def validate_server(info, profile, args):
    expected = {
        "tp_size": profile.ranks,
        "ep_size": profile.ranks,
        "attn_dp_size": profile.ranks,
        "moe_a2a_backend": "deepep_v2",
        "deepep_v2_mode": "direct",
        "ep_num_redundant_experts": 16 if profile.mode == "rawopt" else 0,
        "chunked_prefill_size": 4096,
        "context_length": args.context,
        "max_total_tokens": args.kv_tokens,
        "max_running_requests": args.max_requests,
    }
    for k, v in expected.items():
        if info.get(k) != v:
            raise ValueError(f"Unexpected server {k}={info.get(k)!r}, expected {v!r}")


def _stop(server):
    # The launcher execs SGLang in a new session. Never signal unrelated listeners.
    for sig, timeout in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(server.pid, sig)
        except ProcessLookupError:
            break
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            server.poll()
            try:
                os.killpg(server.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            continue
        break
    server.wait(timeout=5)


@contextmanager
def service(cmd, env, args, log):
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", args.port))
    with log.open("x") as out:
        server = subprocess.Popen(
            cmd, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            end = time.monotonic() + args.startup_timeout
            while server.poll() is None:
                if time.monotonic() >= end:
                    raise TimeoutError(f"Server readiness timeout. See {log}")
                try:
                    info = request(args.port, "/server_info", timeout=5)
                except (OSError, HTTPException, RuntimeError):
                    time.sleep(1)
                    continue
                if server.poll() is None:
                    yield info
                    if server.poll() is not None:
                        raise RuntimeError(f"Server exited during scoring. See {log}")
                    return
            raise RuntimeError(f"Server failed to start. See {log}")
        finally:
            _stop(server)


# Run outside the controller, with exactly the PYTHONPATH used by the child.
PROBE = """
import json, sys, torch, deep_ep, sglang
from pathlib import Path
from sglang.srt.layers.moe.token_dispatcher import deepep_v2 as dispatcher
root = Path(sys.argv[1])
public = sys.argv[2] == 'public'
if (Path(sglang.__file__).resolve().parent != (root / 'sglang').resolve()
        or deep_ep.__version__ != '2.6.0' or not dispatcher.use_deepep_v2):
    raise RuntimeError('Wrong SGLang runtime or DeepEP version')
lanes = getattr(deep_ep._C, 'prefill_lanes_version', 0)
if public:
    if (lanes or Path(deep_ep.__file__).resolve().parent != (root / 'deep_ep').resolve()
            or dispatcher.ElasticBuffer is not deep_ep.EPBuffer):
        raise RuntimeError('Expected an independent upstream DeepEP 2.6 package')
elif lanes != 1 or not hasattr(dispatcher, 'AsyncEPBuffer'):
    raise RuntimeError('Expected an Async MoE build')
print(json.dumps(dict(sglang=sglang.__file__, deep_ep=deep_ep.__file__, extension=deep_ep._C.__file__,
                      lanes=lanes, torch=torch.__version__, cuda=torch.version.cuda)))
"""


def _gpu_uuid(value):
    # PyTorch may return a bare UUID. nvidia-smi --id expects GPU-<uuid>.
    try:
        return "GPU-" + str(UUID(str(value).removeprefix("GPU-")))
    except ValueError:
        return ""


def gpu_inventory():
    """Record the actual rank order (including otherwise invisible slow cards)."""
    import torch

    result = []
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        result.append(
            {
                "rank": i,
                "name": prop.name,
                "sms": prop.multi_processor_count,
                "bytes": prop.total_memory,
                "uuid": _gpu_uuid(getattr(prop, "uuid", None)),
            }
        )
    return result


@contextmanager
def sample_clocks(root, inventory):
    # Only query assigned UUIDs. Absence of NVML never changes the winning config.
    uuids = [row["uuid"] for row in inventory]
    if not uuids or not all(uuids):
        yield
        return
    with (root / "gpu.csv").open("x") as output, (root / "gpu.log").open("x") as errors:
        try:
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--id=" + ",".join(uuids),
                    "--query-gpu=timestamp,uuid,clocks.sm,memory.used,utilization.gpu,power.draw",
                    "--format=csv,nounits",
                    "--loop=1",
                ],
                stdout=output,
                stderr=errors,
                start_new_session=True,
            )
        except FileNotFoundError:
            print("nvidia-smi not found, GPU telemetry unavailable", file=sys.stderr)
            yield
            return
        try:
            yield
        finally:
            # Some cluster wrappers spawn nvidia-smi rather than exec'ing it.
            # Signal only our private group so no sample leaks into the next start.
            if monitor.poll() is not None:
                print(f"GPU sampling stopped early. Check {root / 'gpu.log'}", file=sys.stderr)
            try:
                os.killpg(monitor.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(monitor.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                monitor.wait(timeout=5)


class Campaign:
    def __init__(self, args, modes):
        self.args = args
        self.modes = modes
        self.devices = None if args.dry_run and args.profile != "auto" else visible_devices()
        if len(set(modes)) != len(modes):
            raise ValueError("Duplicate arm")
        self.base = {m: self.profile(m) for m in modes}
        first = self.base[modes[0]]
        self.name = first.name
        if args.workload == "long" and first.ranks == 8 and args.context is None:
            args.context = 98304
        launch.server_defaults(args, first)
        self.workload = shape(args.workload, first.ranks)
        if max(self.workload.prefixes) + sum(self.workload.chunks) >= args.context:
            raise ValueError("Insufficient context for the requested workload")
        if not (1 <= args.warmup <= 100 and min(args.startup_timeout, args.client_timeout) > 0):
            raise ValueError("Use 1..100 warmup passes and positive timeouts")
        if args.layout and "rawopt" not in modes:
            raise ValueError("--layout requires rawopt")
        self.output = args.output
        self.metadata = {
            "workload": vars(self.workload).copy(),
            "seed": args.seed,
            "warmup": args.warmup,
            "freeze_gc": True,
            "context": args.context,
            "kv_tokens": args.kv_tokens,
            "max_requests": args.max_requests,
            "deepep": "2.6.0",
            "backend": "direct",
        }
        if self.devices:
            self.metadata["device"] = list(self.devices[0])
        self.reference = None
        self.client = client_command(args, self.workload)
        if not args.dry_run:
            if not self.output or not args.model or not (args.model / "config.json").is_file():
                raise ValueError("Provide a fresh --output and a local --model with config.json")
            self.metadata["model_config_sha256"] = digest(args.model / "config.json")
            if "rawopt" in modes:
                if not args.layout:
                    raise ValueError("rawopt requires --layout")
                validate_layout(json.loads(args.layout.read_text())["physical_to_logical_map"], 8)
                self.metadata["layout_sha256"] = digest(args.layout)
        # Convert tuple lengths to the same arrays used in the JSON.
        self.metadata = json.loads(json.dumps(self.metadata))
        for mode, profile in self.base.items():
            if profile.source != "builtin":
                previous = json.loads(Path(profile.source).read_text()).get("metadata", {})
                for k, v in self.metadata.items():
                    if (
                        k in previous
                        and previous[k] != v
                        and (k != "layout_sha256" or mode == "rawopt")
                    ):
                        raise ValueError(f"{mode} tuning metadata mismatch: {k}")
        if args.dry_run:
            return
        self.inventory = gpu_inventory()
        self.output.mkdir(parents=True, exist_ok=False)
        for profile in self.base.values():
            self.preflight(profile)
        save(
            self.output / "manifest.json",
            {
                "profile": self.name,
                "modes": modes,
                "metadata": self.metadata,
                "devices": os.getenv("CUDA_VISIBLE_DEVICES"),
                "inventory": self.inventory,
                "command": sys.argv,
                "client": self.client,
                "initial": {m: p.params for m, p in self.base.items()},
            },
        )

    def profile(self, mode, **params):
        return resolve_profile(
            self.args.profile, self.devices, mode=mode, config=self.args.config, **params
        )

    def spec(self, profile):
        args = argparse.Namespace(**vars(self.args))
        args.check = False
        if profile.mode != "rawopt":
            args.layout = None
        if profile.mode == "public":
            root = args.public_runtime.resolve()
            env = launch.common_environment(root, os.environ, profile)
            env["SGLANG_DEEPEP_V2_ASYNC_FFN"] = "0"
        else:
            root = args.runtime.resolve()
            env = launch.environment(profile.mode, root, os.environ, profile=profile)
        return root, launch.command(args, profile), env

    def preflight(self, profile):
        root, _, env = self.spec(profile)
        moe = root / "sglang/srt/layers/moe"
        if profile.mode == "public":
            if (
                not (root / "deep_ep/__init__.py").is_file()
                or (moe / "token_dispatcher/deepep_v2_async.py").exists()
            ):
                raise ValueError("Build the standalone public reference in --public-runtime")
        else:
            if (
                not (moe / f"librow_budget_ep{profile.ranks}.so").is_file()
                or "submit_bounded_v2" not in (moe / "deepep_row_submit.py").read_text()
            ):
                raise ValueError("Rebuild the async runtime with both compiled submitters")
        log = self.output / f"probe-{profile.mode}.log"
        with log.open("x") as out:
            result = subprocess.run(
                [sys.executable, "-c", PROBE, str(root), profile.mode],
                check=False,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=self.args.startup_timeout,
            )
        if result.returncode:
            raise RuntimeError(f"Backend verification failed. See {log}")

    def run(self, label, profile):
        root = self.output / label
        root.mkdir()
        runtime, cmd, env = self.spec(profile)
        print(f"{label} {profile.params}", file=sys.stderr, flush=True)
        save(
            root / "launch.json",
            {
                "mode": profile.mode,
                "profile": profile.name,
                "runtime": str(runtime),
                "params": profile.params,
                "command": cmd,
            },
        )
        path = root / "sessions.jsonl"
        with service(cmd, env, self.args, root / "server.log") as info:
            validate_server(info, profile, self.args)
            with sample_clocks(root, self.inventory), path.open("x") as out:
                subprocess.run(
                    self.client, stdout=out, timeout=self.args.client_timeout, check=True
                )
        settings, cases, copies = read_run(path)
        validate_server(
            settings["server"] | {"ep_num_redundant_experts": copies}, profile, self.args
        )
        if self.reference is not None and settings != self.reference:
            raise ValueError("Inconsistent server settings or workloads across runs")
        self.reference = settings
        row = cases["custom"]
        metrics = {k: v for k, v in row.items() if k not in ("samples", "warmup", "case")}
        metrics["hit_rate"] = row["cached_tokens"] / row["input_tokens"]
        metrics["run"] = label
        save(root / "metrics.json", metrics)
        return metrics


def main_guard(parser, execute):
    def terminate(*_):
        raise SystemExit(128 + signal.SIGTERM)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        execute(parser.parse_args())
    except (
        OSError,
        RuntimeError,
        ImportError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))
    finally:
        signal.signal(signal.SIGTERM, previous)

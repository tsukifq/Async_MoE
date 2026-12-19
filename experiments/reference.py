"""Launch the pinned DeepEP 2.6 direct or EPLB control for H20 prefill."""

from __future__ import annotations

import argparse
import json
import os
import shlex
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

from integrations.sglang.launch import (
    add_service_options,
    model_command,
    prefill_environment,
    validate_service_options,
)
from tools.prepare import ROOT, verify


def reference_command(args):
    """Match the model invocation, allowing only the public load balancer."""
    count = args.eplb_replicas
    if type(count) is not int or count not in (0, 1, 2):
        raise ValueError("Expected 0, 1 or 2 redundant experts per GPU")
    cmd = model_command(args, ["--ep-num-redundant-experts", str(8 * count)])
    if count:
        cmd += ["--enable-eplb", "--eplb-rebalance-num-iterations", "128"]
    return cmd


def reference_environment(runtime, native, parent):
    # A separate import root takes precedence over any installed async wheel.
    env = prefill_environment(runtime, parent)
    env.update(
        PYTHONPATH=os.pathsep.join((str(native), env["PYTHONPATH"])),
        CUDA_DEVICE_MAX_CONNECTIONS="32",
        SGLANG_DEEPEP_V2_REFERENCE="1",
        SGLANG_DEEPEP_V2_ASYNC_FFN="0",
        SGLANG_DEEPEP_V2_REPLICA_MODE="off",
    )
    return env


def check_upstream(native, *, compiled=True):
    """Catch a mixed-up import directory before loading torch or starting workers."""
    package = native / "deep_ep"
    if not (package / "__init__.py").is_file():
        raise ValueError("--native must contain the upstream deep_ep package")
    relative = "deep_ep/buffers/ep.py"
    expected = json.loads((ROOT / "native/upstream.json").read_text())[relative]
    verify(native / relative, expected)
    if compiled and not any((package / ("_C" + suffix)).is_file() for suffix in EXTENSION_SUFFIXES):
        raise ValueError("Build the upstream extension for this Python in --native first")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True, help="prepared SGLang tree")
    parser.add_argument(
        "--native", type=Path, required=True, help="upstream wheel installation root"
    )
    parser.add_argument("--model", type=Path, required=True, help="local DeepSeek V4 Flash FP8")
    parser.add_argument(
        "--eplb-replicas",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="extra experts per rank and layer, zero disables EPLB",
    )
    parser.add_argument("--dry-run", action="store_true")
    add_service_options(parser)
    args = parser.parse_args()
    validate_service_options(parser, args)
    native, runtime = args.native.resolve(), args.runtime.resolve()
    if not (args.model / "config.json").is_file():
        parser.error("The local model directory must contain config.json")
    dispatcher = runtime / "sglang/srt/layers/moe/token_dispatcher/deepep_v2.py"
    if not dispatcher.is_file() or "SGLANG_DEEPEP_V2_REFERENCE" not in dispatcher.read_text():
        parser.error("Rebuild the SGLang tree with tools/prepare.py sglang for reference support")
    try:
        check_upstream(native, compiled=not args.dry_run)
    except (OSError, ValueError) as exc:
        parser.error(f"Invalid upstream DeepEP installation ({exc})")
    cmd = reference_command(args)
    env = reference_environment(runtime, native, os.environ)
    print(f"DeepEP 2.6 direct  native={native}  runtime={runtime}", flush=True)
    print(shlex.join(cmd), flush=True)
    if not args.dry_run:
        os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main()

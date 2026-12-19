"""Entry point for the single-node H20 EP8 reference integration."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from async_moe.ep8 import replica_width, validate_layout

HERE = Path(__file__).resolve().parent
MODES = ("async", "rawopt")


def prefill_environment(runtime, parent):
    """Settings shared by EP8 model services before choosing the transport."""
    # SGLang and CUDA read settings at import. Use a fresh process and
    # avoid inheriting research switches from an earlier run.
    env = {
        k: v
        for k, v in parent.items()
        if not k.startswith(
            (
                "ASYNC_MOE_REBALANCE",
                "ASYNC_MOE_BOTH",
                "ASYNC_MOE_ADAPTIVE_BUDGET",
                "ASYNC_MOE_PEER_STAGING",
                "ASYNC_MOE_PLAN_LOG",
                "ASYNC_MOE_AUDIT",
                "SGLANG_DEEPEP_",
                "ASYNCEP_",
                "EP_EXPERIMENTAL_",
                "EP_STREAMING_",
                "ROW_FIRST_",
            )
        )
    }
    env.update(
        PYTHONPATH=os.pathsep.join(filter(None, [str(runtime), env.get("PYTHONPATH")])),
        PYTHONSAFEPATH="1",
        NCCL_NVLS_ENABLE="0",
        NCCL_CUMEM_ENABLE="1",
        NCCL_IB_DISABLE="1",
        EP_DISABLE_GIN="1",
        EP_REUSE_NCCL_COMM="0",
        NCCL_BUFFSIZE="1048576",
        NCCL_MAX_CTAS="8",
        SGLANG_JIT_DEEPGEMM_PRECOMPILE="0",
        SGLANG_DSA_FUSE_TOPK="1",
        SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC="1",
        SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK="small",
        SGLANG_DSV4_FP4_EXPERTS="0",
        SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK="4096",
        SGLANG_DEEPEP_V2_WEIGHT_AFTER_W2="0",
    )
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def environment(mode, runtime, parent, *, primary_only=False):
    if mode not in MODES:
        raise ValueError(f"Unknown Async MoE mode {mode!r}")
    env = prefill_environment(runtime, parent)
    env.update(json.loads((HERE / "ep8.json").read_text()))
    if primary_only:
        if mode != "rawopt":
            raise ValueError("Only rawopt has physical replica slots")
        env["EP_STREAMING_R2_POLICY"] = "primary"
    env.update(
        SGLANG_DEEPEP_V2_ASYNC_FFN="1",
        SGLANG_DEEPEP_V2_REPLICA_MODE="rawopt" if mode == "rawopt" else "off",
    )
    return env


def _load_layout(path):
    layout = json.loads(Path(path).read_text())["physical_to_logical_map"]
    validate_layout(layout, 8)
    return layout


def command(args, *, layout=None):
    if args.check:
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--node-rank=0",
            "--nproc-per-node=8",
            "--master-addr=127.0.0.1",
            f"--master-port={args.port}",
            str(HERE.parents[1] / "tests/integration/ep8_ffn.py"),
            *(["--layout", str(args.layout)] if args.layout else []),
        ]
    replica = ["--ep-num-redundant-experts", "0"]
    if args.layout:
        width = replica_width(_load_layout(args.layout) if layout is None else layout)
        replica = [
            "--ep-num-redundant-experts",
            str(8 * (width - 32)),
            "--init-expert-location",
            str(args.layout),
            "--ep-dispatch-algorithm",
            "static",
        ]
    return model_command(args, replica)


def model_command(args, replica):
    """Use the same attention, precision, batching and cache options in all arms."""
    # SGLang divides the global chunk by attention DP size.
    return [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(args.model),
        "--served-model-name",
        "deepseek-v4-flash-fp8",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tp-size",
        "8",
        "--dp-size",
        "1",
        "--ep-size",
        "8",
        "--attn-dp-size",
        "8",
        "--moe-a2a-backend",
        "deepep_v2",
        "--deepep-v2-mode",
        "direct",
        *replica,
        "--moe-runner-backend",
        "deep_gemm",
        "--deepep-dispatcher-output-dtype",
        "fp8",
        "--max-running-requests",
        str(args.max_requests),
        "--context-length",
        str(args.context),
        "--max-total-tokens",
        str(args.kv_tokens),
        "--chunked-prefill-size",
        "32768",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--cuda-graph-backend-decode",
        "disabled",
        "--disable-shared-experts-fusion",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--mem-fraction-static",
        "0.95",
        "--disable-custom-all-reduce",
        "--skip-server-warmup",
        "--dsa-topk-backend",
        "flashinfer",
    ]


def add_service_options(parser):
    parser.add_argument("--port", type=int, default=30080)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--kv-tokens", type=int, default=131072)
    parser.add_argument("--max-requests", type=int, default=64)


def validate_service_options(parser, args):
    if (
        not 1 <= args.port <= 65535
        or not 0 < args.context <= args.kv_tokens
        or args.max_requests < 1
    ):
        parser.error("Invalid port, context, KV or request limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument(
        "--runtime", type=Path, required=True, help="output of tools/prepare.py sglang"
    )
    parser.add_argument("--layout", type=Path, help="EP8 32+1 or 32+2 placement JSON for rawopt")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path, help="local DeepSeek V4 Flash FP8 checkpoint")
    group.add_argument(
        "--check",
        action="store_true",
        help="model-free FP8 FFN validation on eight GPUs",
    )
    add_service_options(parser)
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="rawopt model diagnostic: load replicas but always use the primary",
    )
    parser.add_argument(
        "--adaptive-slots",
        type=int,
        choices=(1, 2),
        help="rawopt only, allow replacement of the last N slots allocated by the layout",
    )
    parser.add_argument(
        "--peer-staging",
        action="store_true",
        help="use one peer-visible CUDA inbox per rank for weight replacement (experimental)",
    )
    parser.add_argument(
        "--adaptive-budget",
        action="store_true",
        help="scale each transfer to 16–32 copies and retain recently busy replicas",
    )
    parser.add_argument(
        "--placement-log-dir",
        type=Path,
        help="optional directory for rank-zero placement diagnostics",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.adaptive_slots and (args.mode != "rawopt" or args.check or args.primary_only):
        parser.error("--adaptive-slots needs rawopt --model with replica routing enabled")
    if args.peer_staging and not args.adaptive_slots:
        parser.error("--peer-staging needs --adaptive-slots")
    if args.adaptive_budget and not args.adaptive_slots:
        parser.error("--adaptive-budget needs --adaptive-slots")
    if args.placement_log_dir and not args.adaptive_slots:
        parser.error("--placement-log-dir needs --adaptive-slots")
    if args.primary_only and (args.mode != "rawopt" or args.check):
        parser.error("--primary-only is for rawopt --model")
    if (args.mode == "rawopt") != bool(args.layout):
        parser.error("Only rawopt takes a layout and it requires one")
    validate_service_options(parser, args)
    layout = None
    if args.layout:
        try:
            layout = _load_layout(args.layout)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            parser.error(f"Invalid replica layout ({exc})")
        if args.adaptive_slots and args.adaptive_slots > replica_width(layout) - 32:
            parser.error("--adaptive-slots exceeds the physical slots in --layout")
    args.runtime = args.runtime.resolve()
    moe = args.runtime / "sglang/srt/layers/moe"
    if args.peer_staging and not (moe / "adaptive_peer.py").is_file():
        parser.error("Rebuild the SGLang tree with peer staging support")
    if args.adaptive_budget and not (moe / "adaptive_budget.py").is_file():
        parser.error("Rebuild the SGLang tree to include the adaptive budget")
    if args.adaptive_slots and not (moe / "adaptive_runtime.py").is_file():
        parser.error("Prepare the SGLang tree with --adaptive-slots first")
    if not (moe / "token_dispatcher/deepep_v2_async.py").is_file():
        parser.error("Generate the SGLang tree with tools/prepare.py sglang")
    if not args.dry_run and not (moe / "librow_budget_ep8.so").is_file():
        parser.error("Missing compiled EP8 submitter. Rebuild without --sources-only")
    if args.model and not (args.model / "config.json").is_file():
        parser.error("The local model directory must contain config.json")
    cmd = command(args, layout=layout)
    env = environment(args.mode, args.runtime, os.environ, primary_only=args.primary_only)
    if args.adaptive_slots:
        env["ASYNC_MOE_REBALANCE"] = "1"
        if args.adaptive_budget:
            env["ASYNC_MOE_ADAPTIVE_BUDGET"] = "1"
        if args.peer_staging:
            env["ASYNC_MOE_PEER_STAGING"] = "1"
        env["ASYNC_MOE_BOTH"] = "1" if args.adaptive_slots == 2 else "0"
        if args.placement_log_dir:
            dest = args.placement_log_dir.resolve()
            initial = dest / "initial.json"
            if initial.exists() or (dest / "plan.jsonl").exists():
                parser.error("Choose a fresh directory for placement diagnostics")
            if not args.dry_run:
                try:
                    dest.mkdir(parents=True, exist_ok=True)
                    with initial.open("x") as f:
                        json.dump({"physical_to_logical_map": layout}, f)
                        f.write("\n")
                except OSError as exc:
                    parser.error(f"Cannot save initial placement ({exc})")
            env["ASYNC_MOE_PLAN_LOG"] = str(dest)
        print(f"Adaptive replica slots per rank and layer={args.adaptive_slots}", flush=True)
        if args.peer_staging:
            print("Adaptive transfer uses peer-visible CUDA staging", flush=True)
    print(f"Async MoE mode={args.mode} runtime={args.runtime}", flush=True)
    if args.mode == "rawopt":
        print("Replica policy", env["EP_STREAMING_R2_POLICY"], flush=True)
    print(shlex.join(cmd), flush=True)
    if not args.dry_run:
        os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main()

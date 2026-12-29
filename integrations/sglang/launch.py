"""Entry point for the single-node H20 and H100 integration."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from async_moe.ep8 import validate_layout
from async_moe.profiles import COMMON, EP8, PROFILES, resolve_profile, visible_devices

HERE = Path(__file__).resolve().parent
MODES = ("async", "rawopt")


def environment(mode, runtime, parent, *, primary_only=False, profile=PROFILES["h20-ep8"]):
    if mode not in MODES:
        raise ValueError(f"Unknown Async MoE mode {mode!r}")
    if mode == "rawopt" and profile.ranks != 8:
        raise ValueError("rawopt requires EP8 with 32+2 experts per rank")
    env = common_environment(runtime, parent, profile)
    env.update(json.loads((HERE / "defaults.json").read_text()))
    env.update(profile.settings())
    if primary_only:
        if mode != "rawopt":
            raise ValueError("Only rawopt has physical replica slots")
        env["EP_STREAMING_R2_POLICY"] = "primary"
    env.update(
        SGLANG_DEEPEP_V2_WEIGHT_AFTER_W2="0",
        SGLANG_DEEPEP_V2_ASYNC_FFN="1",
        SGLANG_DEEPEP_V2_REPLICA_MODE="rawopt" if mode == "rawopt" else "off",
    )
    return env


def common_environment(runtime, parent, profile):
    # SGLang and CUDA read settings at import. Use a fresh process and
    # avoid inheriting research switches from an earlier run.
    env = {
        k: v
        for k, v in parent.items()
        if not k.startswith(
            (
                "ASYNC_MOE_SECOND_WAIT",
                "ASYNC_MOE_REBALANCE",
                "ASYNC_MOE_BOTH",
                "ASYNC_MOE_ADAPTIVE_BUDGET",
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
    )
    env.update(profile.settings())
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def command(args, profile):
    ranks = str(profile.ranks)
    if args.check:
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--node-rank=0",
            f"--nproc-per-node={ranks}",
            "--master-addr=127.0.0.1",
            f"--master-port={args.port}",
            str(HERE.parents[1] / "tests/integration/ep8_ffn.py"),
            *(["--layout", str(args.layout)] if args.layout else []),
        ]
    replica = ["--ep-num-redundant-experts", "0"]
    if args.layout:
        replica = [
            "--ep-num-redundant-experts",
            "16",
            "--init-expert-location",
            str(args.layout),
            "--ep-dispatch-algorithm",
            "static",
        ]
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
        ranks,
        "--dp-size",
        "1",
        "--ep-size",
        ranks,
        "--attn-dp-size",
        ranks,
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
        str(4096 * profile.ranks),
        "--cuda-graph-backend-prefill",
        "disabled",
        "--cuda-graph-backend-decode",
        "disabled",
        "--disable-shared-experts-fusion",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--mem-fraction-static",
        "0.995" if profile.mapped_embedding else "0.95",
        *(["--swa-full-tokens-ratio", str(12288 / args.kv_tokens)] if profile.ranks == 4 else []),
        "--disable-custom-all-reduce",
        "--skip-server-warmup",
        "--dsa-topk-backend",
        "flashinfer",
    ]


def server_defaults(args, profile):
    ep4 = profile.ranks == 4
    if args.context is None:
        args.context = 163840 if ep4 else 16384
    if args.kv_tokens is None:
        args.kv_tokens = 163840 if ep4 else 131072
    if args.max_requests is None:
        args.max_requests = 4 if ep4 else 64
    if ep4 and args.kv_tokens < 12288:
        raise ValueError("EP4 needs at least 12288 KV tokens for its SWA pool")
    if (
        not 1 <= args.port <= 65535
        or not 0 < args.context <= args.kv_tokens
        or args.max_requests < 1
    ):
        raise ValueError("Invalid port, context, KV or request limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument(
        "--profile",
        choices=("auto", *PROFILES),
        default="auto",
        help="Detect all visible GPUs by default. Use an explicit profile for offline dry runs.",
    )
    parser.add_argument("--config", type=Path, help="Mode-specific tuning JSON")
    for key in (*COMMON, *EP8):
        parser.add_argument(
            "--" + key.replace("_", "-"), type=int, choices=None if key == "comm_sms" else (0, 1)
        )
    parser.add_argument("--return-ctas", type=int, help="Adaptive return CTA budget")
    parser.add_argument("--reduce-blocks", type=int, help="Combine reduction blocks")
    parser.add_argument("--gemm-sms", type=int, help="FFN DeepGEMM SM budget")
    parser.add_argument("--first-wait-us", type=int, help="First FFN planner wait in microseconds")
    parser.add_argument("--first-rows", type=int, help="First FFN planner row target")
    parser.add_argument(
        "--first-tokens",
        type=int,
        choices=(0, 1, 3072),
        help="Input token threshold for the first planner",
    )
    parser.add_argument(
        "--runtime", type=Path, required=True, help="output of tools/prepare.py sglang"
    )
    parser.add_argument("--layout", type=Path, help="EP8 32+2 placement JSON, required for rawopt")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path, help="local DeepSeek V4 Flash FP8 checkpoint")
    group.add_argument(
        "--check",
        action="store_true",
        help="model-free FP8 FFN validation on four or eight GPUs",
    )
    parser.add_argument("--port", type=int, default=30080)
    parser.add_argument("--context", type=int)
    parser.add_argument("--kv-tokens", type=int)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="rawopt model diagnostic: load replicas but always use the primary",
    )
    parser.add_argument(
        "--adaptive-slots",
        type=int,
        choices=(1, 2),
        help="rawopt only, let the online controller replace one or both replica slots",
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
    try:
        profile = resolve_profile(
            args.profile,
            None if args.dry_run and args.profile != "auto" else visible_devices(),
            mode=args.mode,
            config=args.config,
            **{key: getattr(args, key) for key in (*COMMON, *EP8)},
            return_ctas=args.return_ctas,
            reduce_blocks=args.reduce_blocks,
            gemm_sms=args.gemm_sms,
            first_wait_us=args.first_wait_us,
            first_rows=args.first_rows,
            first_tokens=args.first_tokens,
        )
        server_defaults(args, profile)
        env = environment(
            args.mode,
            args.runtime.resolve(),
            os.environ,
            primary_only=args.primary_only,
            profile=profile,
        )
    except (ImportError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if args.adaptive_slots and (args.mode != "rawopt" or args.check or args.primary_only):
        parser.error("--adaptive-slots needs rawopt --model with replica routing enabled")
    if args.adaptive_budget and not args.adaptive_slots:
        parser.error("--adaptive-budget needs --adaptive-slots")
    if args.placement_log_dir and not args.adaptive_slots:
        parser.error("--placement-log-dir needs --adaptive-slots")
    if args.primary_only and (args.mode != "rawopt" or args.check):
        parser.error("--primary-only is for rawopt --model")
    if (args.mode == "rawopt") != bool(args.layout):
        parser.error("Only rawopt takes a layout and it requires one")
    if args.layout:
        try:
            layout = json.loads(args.layout.read_text())["physical_to_logical_map"]
            validate_layout(layout, 8)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            parser.error(f"Invalid replica layout ({exc})")
    args.runtime = args.runtime.resolve()
    moe = args.runtime / "sglang/srt/layers/moe"
    if args.adaptive_budget and not (moe / "adaptive_budget.py").is_file():
        parser.error("Rebuild the SGLang tree to include the adaptive budget")
    if args.adaptive_slots and not (moe / "adaptive_runtime.py").is_file():
        parser.error("Prepare the SGLang tree with --adaptive-slots first")
    if not (moe / "token_dispatcher/deepep_v2_async.py").is_file():
        parser.error("Generate the SGLang tree with tools/prepare.py sglang")
    if not (moe / "deepep_row_submit.py").is_file():
        parser.error("Rebuild the SGLang runtime with the current tools/prepare.py")
    if not args.dry_run and "submit_bounded_v2" not in (moe / "deepep_row_submit.py").read_text():
        parser.error("Rebuild SGLang with the current two-wait submitter ABI")
    if not args.dry_run and not (moe / f"librow_budget_ep{profile.ranks}.so").is_file():
        parser.error(
            f"Missing compiled EP{profile.ranks} submitter. Rebuild without --sources-only"
        )
    if args.model and not (args.model / "config.json").is_file():
        parser.error("The local model directory must contain config.json")
    cmd = command(args, profile)
    if args.adaptive_slots:
        env["ASYNC_MOE_REBALANCE"] = "1"
        if args.adaptive_budget:
            env["ASYNC_MOE_ADAPTIVE_BUDGET"] = "1"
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
    print(
        f"Async MoE mode={args.mode} runtime={args.runtime} profile={profile.name} config={profile.source}",
        flush=True,
    )
    print(json.dumps(profile.settings(), sort_keys=True), flush=True)
    if args.mode == "rawopt":
        print("Replica policy", env["EP_STREAMING_R2_POLICY"], flush=True)
    print(shlex.join(cmd), flush=True)
    if not args.dry_run:
        os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Tune legacy DeepEP normal-mode configs for the public SGLang path on this node.

The public arm uses DeepEP's H800-tuned defaults (20 SMs) on 78-SM H20s, and
SGLang warns that this may be highly suboptimal. This sweeps the SM count shared
by dispatch and combine (SGLang requires them equal) and each NVL chunk size,
with the public data path: FP8 dispatch with row-major float32 per-128 scales,
BF16 combine, expert alignment 128. Kernel timings are rank-max averages; the
chosen config must still be validated end to end.

Host:  python tools/tune_deepep_normal.py --run-id ID
       (launches the service image with the public arm's deep_ep build)
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("all", "single")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tokens", type=int, default=4096, help="Tokens per active rank (per-DP chunk)")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--sms", type=int, nargs="+", default=[16, 20, 24, 32, 40, 48, 64])
    parser.add_argument("--recv-tokens", type=int, default=256, help="num_max_nvl_chunked_recv_tokens")
    parser.add_argument("--scenarios", choices=SCENARIOS, nargs="+", default=list(SCENARIOS),
                        help="all: every rank sends --tokens; single: only rank 0 does (one active DP)")
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--tests", type=int, default=30)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Run ID must contain only letters, numbers, underscores or hyphens")
    if any(s <= 0 or s % 2 for s in args.sms):
        parser.error("SM counts must be positive and even (two SMs per channel)")
    return args


def configs(sms, recv):
    import deep_ep
    dispatch = {c: deep_ep.Config(sms, c, recv, 6, 128) for c in range(4, 33, 2) if c < recv}
    combine = {c: deep_ep.Config(sms, c, recv, 6, 128) for c in range(1, 17) if c < recv}
    return dispatch, combine


def worker(local_rank, num_ranks, args):
    import torch
    import torch.distributed as dist
    import deep_ep
    from deep_ep.utils.envs import init_dist
    from deep_ep.utils.math import calc_diff, per_token_cast_to_fp8
    from deep_ep.utils.testing import bench

    rank, world, group = init_dist(local_rank, num_ranks)
    # Config does not expose its fields; the defaults use Buffer.num_sms for both.
    default_sms = deep_ep.Buffer.num_sms
    defaults = {"dispatch": deep_ep.Buffer.get_dispatch_config(world),
                "combine": deep_ep.Buffer.get_combine_config(world)}
    hidden_bytes = args.hidden * 2
    every = [defaults["dispatch"], defaults["combine"]]
    for sms in args.sms:
        dispatch, combine = configs(sms, args.recv_tokens)
        every += [*dispatch.values(), *combine.values()]
    nvl_bytes = max(c.get_nvl_buffer_size_hint(hidden_bytes, world) for c in every)
    buffer = deep_ep.Buffer(group, nvl_bytes, 0, low_latency_mode=False, num_qps_per_rank=1,
                            explicitly_destroy=True)

    def rank_max(value):
        tensor = torch.tensor([value], dtype=torch.float64, device="cuda")
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=group)
        return tensor.item()

    def timed(fn):
        return rank_max(bench(fn, num_warmups=args.warmups, num_tests=args.tests)[0]) * 1e6

    report = {}
    for scenario in args.scenarios:
        tokens = args.tokens if scenario == "all" or rank == 0 else 0
        generator = torch.Generator(device="cuda").manual_seed(1000 + rank)
        x = torch.randn((tokens, args.hidden), dtype=torch.bfloat16, device="cuda", generator=generator)
        # The compiled helper cannot reshape an empty batch (idle ranks in "single").
        x_fp8 = per_token_cast_to_fp8(x) if tokens else (
            x.to(torch.float8_e4m3fn), torch.empty((0, args.hidden // 128), dtype=torch.float32, device="cuda"))
        scores = torch.rand((tokens, args.experts), dtype=torch.float32, device="cuda", generator=generator) + 1
        topk_idx = torch.topk(scores, args.topk, dim=-1, sorted=False)[1].to(deep_ep.topk_idx_t)
        topk_weights = torch.rand((tokens, args.topk), dtype=torch.float32, device="cuda", generator=generator)
        per_rank, per_rdma, per_expert, in_rank, _ = buffer.get_dispatch_layout(topk_idx, args.experts)
        common = dict(num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_rdma,
                      is_token_in_rank=in_rank, num_tokens_per_expert=per_expert,
                      topk_idx=topk_idx, topk_weights=topk_weights, expert_alignment=128)

        def dispatch(cfg, payload=x_fp8):
            return buffer.dispatch(x=payload, config=cfg, **common)

        def combine_input(cfg):
            recv_x, _, _, _, handle, _ = dispatch(cfg)
            rows = recv_x[0].size(0)
            return torch.randn((rows, args.hidden), dtype=torch.bfloat16, device="cuda", generator=generator), handle

        def check(dispatch_cfg, combine_cfg):
            """BF16 round trip: combine(dispatch(x)) sums one copy per destination rank."""
            recv_x, _, _, _, handle, _ = dispatch(dispatch_cfg, payload=x)
            combined, _, _ = buffer.combine(x=recv_x, handle=handle, config=combine_cfg)
            copies = in_rank.sum(dim=1, keepdim=True).to(torch.float32).clamp(min=1)
            diff = calc_diff((combined.float() / copies), x.float()) if tokens else 0.0
            return rank_max(float(diff))

        default_input, default_handle = combine_input(defaults["dispatch"])
        result = {"active_ranks": world if scenario == "all" else 1, "tokens_per_active_rank": args.tokens,
                  "default": {
                      "dispatch_us": timed(lambda: dispatch(defaults["dispatch"])),
                      "combine_us": timed(lambda: buffer.combine(x=default_input, handle=default_handle,
                                                                 config=defaults["combine"])),
                      "roundtrip_diff": check(defaults["dispatch"], defaults["combine"])},
                  "grid": {}}
        result["default"]["total_us"] = result["default"]["dispatch_us"] + result["default"]["combine_us"]
        for sms in args.sms:
            deep_ep.Buffer.set_num_sms(sms)
            dispatch_cfgs, combine_cfgs = configs(sms, args.recv_tokens)
            row = {"dispatch_us": {c: timed(lambda cfg=cfg: dispatch(cfg)) for c, cfg in dispatch_cfgs.items()}}
            # A combine handle carries channel prefixes, so it must come from the same SM count.
            recv, handle = combine_input(dispatch_cfgs[min(dispatch_cfgs)])
            row["combine_us"] = {c: timed(lambda cfg=cfg: buffer.combine(x=recv, handle=handle, config=cfg))
                                 for c, cfg in combine_cfgs.items()}
            d = min(row["dispatch_us"], key=row["dispatch_us"].get)
            c = min(row["combine_us"], key=row["combine_us"].get)
            row["best"] = {"dispatch_chunk": d, "combine_chunk": c,
                           "total_us": row["dispatch_us"][d] + row["combine_us"][c],
                           "roundtrip_diff": check(dispatch_cfgs[d], combine_cfgs[c])}
            result["grid"][sms] = row
            if rank == 0:
                print(f"[{scenario}] SMs {sms}: dispatch {row['dispatch_us'][d]:.1f} us (chunk {d}), "
                      f"combine {row['combine_us'][c]:.1f} us (chunk {c}), "
                      f"default total {result['default']['total_us']:.1f} us", flush=True)
        deep_ep.Buffer.set_num_sms(default_sms)
        report[scenario] = result

    if rank == 0:
        primary = report["all"] if "all" in report else report[args.scenarios[0]]
        sms = min(primary["grid"], key=lambda s: primary["grid"][s]["best"]["total_us"])
        best = primary["grid"][sms]["best"]
        recv = args.recv_tokens

        def entry(chunk):
            return {"num_sms": sms, "num_max_nvl_chunked_send_tokens": chunk,
                    "num_max_nvl_chunked_recv_tokens": recv,
                    "num_max_rdma_chunked_send_tokens": 6, "num_max_rdma_chunked_recv_tokens": 128}

        recommendation = {"normal_dispatch": entry(best["dispatch_chunk"]),
                          "normal_combine": entry(best["combine_chunk"])}
        document = {
            "schema": "async-moe-deepep-normal-tuning-v1",
            "shape": {k: getattr(args, k) for k in ("tokens", "hidden", "topk", "experts")},
            "ranks": world, "deep_ep_file": deep_ep.__file__, "timing": "rank-max mean, L2 flushed",
            "defaults": {"num_sms": default_sms, "source": "Buffer.get_dispatch_config/get_combine_config"},
            "scenarios": report, "selected_by": "all" if "all" in report else args.scenarios[0],
            "sglang_deepep_config": recommendation,
            "scope": "Kernel microbenchmark only; validate the config with paired service runs",
        }
        Path(args.output).write_text(json.dumps(document, indent=2) + "\n")
        print("RECOMMENDED", json.dumps(recommendation), flush=True)
    dist.barrier()
    buffer.destroy()
    dist.destroy_process_group()


def main(argv=None):
    args = arguments(argv)
    if args.worker:
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(8, args), nprocs=8)
        return 0
    sys.path.insert(0, str(ROOT / "tools"))
    import run_agentx_compare as runtime
    out = runtime.CACHE / "deepep-tune" / args.run_id
    if out.exists():
        raise FileExistsError(f"Run already exists: {out}")
    if not runtime.gpu_idle():
        raise RuntimeError("GPUs occupied; refusing to launch")
    out.mkdir(parents=True)
    passthrough = [a for a in (argv if argv is not None else sys.argv[1:])]
    command = ["docker", "run", "--rm", "--name", "asyncep-deepep-tune-" + args.run_id,
               "--label", "asyncep.owner=asyncep-deepep-tune-" + args.run_id,
               "--gpus", "all", "--shm-size", "32g", "--ulimit", "memlock=-1",
               "--user", f"{os.getuid()}:{os.getgid()}",
               "-v", f"{ROOT}:/workspace:ro", "-v", f"{runtime.RUNTIME}:/runtime:ro",
               "-v", f"{runtime.CACHE}:/cache:rw",
               # The container has no passwd entry for this uid; torch.compile needs a user name.
               "-e", "LOGNAME=" + getpass.getuser(),
               "-e", "PYTHONPATH=/runtime/deps", "-e", "PYTHONDONTWRITEBYTECODE=1",
               "-e", "XDG_CACHE_HOME=/cache/xdg", "-e", "TRITON_CACHE_DIR=/cache/triton",
               "-e", "TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor", "-e", "MASTER_PORT=8361",
               runtime.IMAGE, "/cache/venv/bin/python", "/workspace/tools/tune_deepep_normal.py",
               *passthrough, "--worker", "--output", f"/cache/deepep-tune/{args.run_id}/result.json"]
    (out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (out / "tune.log").open("x") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    print((out / "tune.log").read_text()[-4000:])
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())

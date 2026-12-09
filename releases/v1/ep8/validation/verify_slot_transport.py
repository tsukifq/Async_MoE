"""Eight-rank H20 transport regression. Run the legacy control before the candidate."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

HIDDEN = 4096
MID = 2048
RANKS = 8
FORMAT = torch.float8_e4m3fn
SMALL_CASES = (tuple(65 + i for i in range(RANKS)), (0, 0, 0, 0, 0, 0, 0, 193),
         (127, 0, 0, 0, 0, 0, 0, 0), (0, 71, 0, 0, 193, 0, 0, 0),
         (0, 0, 0, 0, 0, 0, 0, 256), tuple(191 - i for i in range(RANKS)))


def routes(rank, n, experts, device):
    t = torch.arange(n, device=device)[:, None]
    k = torch.arange(6, device=device)[None, :]
    dest = (rank + t + k // 3) % RANKS
    local = (t + k + experts - 2) % experts
    return (dest * experts + local).contiguous()


def make_weights(rank, experts):
    # Sparse, expert-specific, exactly representable weights exercise both dense GEMMs.
    a = torch.zeros((experts, 4096, HIDDEN), dtype=FORMAT, device="cuda")
    b = torch.zeros((experts, HIDDEN, MID), dtype=FORMAT, device="cuda")
    d = torch.arange(MID, device="cuda")
    # Set bytes using the FP8 representation so indexing also works on older torch builds.
    for e in range(experts):
        e_id = rank * experts + e
        for start, shift in ((0, e_id), (MID, e_id + 11)):
            a[e].view(torch.uint8)[start+d, (d+shift) % HIDDEN] = 0x38
        for start in (0, MID):
            b[e].view(torch.uint8)[start+d, (d + e_id) % MID] = 0x38 if e_id % 2 else 0x30
    scale13 = torch.ones((experts, 32, 32), device="cuda")
    scale2 = torch.ones((experts, 32, 16), device="cuda")
    return a, scale13, b, scale2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("legacy", "compact"))
    ap.add_argument("experts", type=int, choices=(32, 34))
    ap.add_argument("output", type=Path)
    ap.add_argument("--capacity", type=int, choices=(256, 4096), default=256)
    args = ap.parse_args()
    compact = args.mode == "compact"
    capacity = args.capacity
    cases = SMALL_CASES if capacity == 256 else (
        tuple(1024 + 17 * i for i in range(RANKS)), (0, 0, 0, 0, 0, 0, 0, 4096),
        (3073, 0, 0, 0, 0, 0, 0, 0), (0, 2113, 0, 0, 2987, 0, 0, 0),
        (0, 0, 0, 0, 0, 0, 0, 4095), tuple(1023 - 7 * i for i in range(RANKS)))
    # Exercise every physical single-source ID, including successive changes of owner.
    cases += tuple(tuple(67 + src if i == src else 0 for i in range(RANKS))
                   for src in range(1, RANKS - 1))
    if not compact:
        os.environ.update(EP_STREAMING_COPY_CLUSTER_CTAS="1", EP_STREAMING_SLOT_SCATTER="legacy", EP_STREAMING_INPLACE_ROW_OUTPUT="0",
                          EP_STREAMING_COMPACT_SOURCE_X="0", ASYNCEP_FFN_SINGLE_SOURCE_SLOT="0")
    from deep_ep import ElasticBuffer, _C
    from sglang.srt.layers.moe import deepep_row_service as rows
    from sglang.srt.layers.moe.deepep_streaming import DeepEPStreamingDispatch
    from sglang.srt.model_executor import forward_context as fc
    from sglang.srt import runtime_context as rc

    root = Path(os.environ["ASYNC_MOE_V2_ROOT"]).resolve()
    assert Path(_C.__file__).resolve().is_relative_to(root / "DeepEP")
    assert Path(rows.__file__).resolve().is_relative_to(root / "python")
    if compact:
        from sglang.srt.layers.moe.deepep_row_single_slot import active_source
        assert active_source([1] + [0] * 3, 0, 1, capacity, RANKS) is None
        assert active_source([0] * 7 + [1], 7, 0, capacity, RANKS) is None
        assert active_source([1] * 8, 0, 1, capacity, RANKS) is None

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    device = torch.device("cuda", rank)
    buf = ElasticBuffer(dist.group.WORLD, num_max_tokens_per_rank=capacity, hidden=HIDDEN,
                        num_topk=6, use_fp8_dispatch=True, allow_hybrid_mode=False,
                        prefer_overlap_with_compute=False, explicitly_destroy=True)
    w13, s13, w2, s2 = make_weights(rank, args.experts)
    weights = (w13, s13, w2, s2)
    # Production admission is tested separately in serving. Seed receiver counters
    # with exact counts from all source routes to check slot retirement in isolation.
    epoch_open = 3 << 32
    counters = torch.full((1, 2), epoch_open, dtype=torch.int64, device=device)
    ledger = SimpleNamespace(counters=counters)
    resources = SimpleNamespace(buffers={"async_work_ledger": ledger})
    args.output.mkdir(exist_ok=True, parents=True)
    pending = []
    results = []
    if args.experts == 34:
        admitted = sum(int((routes(src, count, args.experts, "cpu") // args.experts == rank).sum())
                       for counts in cases for src, count in enumerate(counts))
        counters.fill_(epoch_open + admitted)
    with torch.inference_mode(), ExitStack() as ctx:
        ctx.enter_context(patch.object(rc, "get_resources", return_value=resources))
        ctx.enter_context(patch.object(rc, "get_parallel", return_value=SimpleNamespace(
            attn_dp_size=RANKS, attn_dp_rank=rank)))
        ctx.enter_context(patch.object(fc, "has_forward_context", return_value=True))
        context = SimpleNamespace(moe_single_slot_counts=None)
        ctx.enter_context(patch.object(fc, "get_forward_context", return_value=context))
        for step, counts in enumerate(cases):
            context.moe_single_slot_counts = counts
            n = counts[rank]
            ids = routes(rank, n, args.experts, device)
            t = torch.arange(n, device=device)[:, None]
            cols = torch.arange(HIDDEN, device=device)[None, :]
            x = ((3*t + cols + rank + step) % 13 - 5).to(FORMAT)
            sf = (((t + cols[:, :32] + rank + step) % 4 + 1) / 4).float()
            k = torch.arange(6, device=device)[None, :]
            rw = (((t + k + rank) % 7 + 1) / 32).float()
            slot = rows.direct_slot_target(buf, n, weights, 10.0)
            single = [i for i, count in enumerate(counts) if count]
            expected = single[0] if compact and len(single) == 1 else None
            assert (slot.source if slot else None) == expected
            _, _, _, handle, event = buf.dispatch(
                (x, sf), topk_idx=ids, topk_weights=rw, num_experts=args.experts * RANKS,
                num_max_tokens_per_rank=capacity, expert_alignment=128, previous_event=ElasticBuffer.capture(),
                async_with_compute_stream=True, allocate_on_comm_stream=True, do_handle_copy=True,
                do_cpu_sync=False, do_expand=True, do_zero_padding=False, use_tma_aligned_col_major_sf=False,
                use_streaming_lanes=True, single_slot=slot.native_target() if slot else None)
            view = DeepEPStreamingDispatch.from_runtime(buffer=buf, raw=buf.get_streaming_lane_view(),
                source_topk_idx=ids, transport_handle=handle, transport_event=event, single_slot=slot,
                replica_layer_id=0 if args.experts == 34 else -1)
            if compact:
                assert tuple(view.x.shape) == (RANKS, capacity, HIDDEN)
                assert tuple(view.route_to_token.shape) == (RANKS, capacity * 6)
            run = rows.launch(view, w13, w2, s13, s2, (128, 128), swiglu_limit=10.0)
            # Keep inputs and transport handles alive while three control banks turn over.
            pending.append((run, (x, sf, ids, rw, handle, view), expected, n))
        for step, (run, _owners, expected, n) in enumerate(pending):
            run.epoch_drained.synchronize()
            actual = run.output.cpu().contiguous()
            assert actual.shape == (n, HIDDEN) and torch.isfinite(actual).all()
            if n:
                assert actual[:8].abs().max() > 0 and actual[:8].unique().numel() > 16
            # Compare all BF16 bytes, including the sign of zero, with the old transport.
            digest = hashlib.sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest()
            results.append(dict(step=step, source=expected, rows=n, sha256=digest))
            if compact:
                legacy = json.loads((args.output / f"legacy-E{args.experts}-rank{rank}.json").read_text())
                assert digest == legacy[step]["sha256"], (rank, step, digest, legacy[step])
        if args.experts == 34:
            assert counters.cpu().tolist() == [[epoch_open, epoch_open]]
    (args.output / f"{args.mode}-E{args.experts}-rank{rank}.json").write_text(json.dumps(results, indent=1)+"\n")
    rows._POOLS.pop(id(buf)).close()
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Compare all BF16 output bytes across prefill epochs on H20 EP4/EP8."""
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
RANKS = int(os.environ["WORLD_SIZE"])
FORMAT = torch.float8_e4m3fn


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
    capacity = int(os.environ.get("CAPACITY", 256))
    experts = 256 // RANKS
    cases = (
        tuple(65 + i for i in range(RANKS)),
        (0,) * (RANKS - 1) + (193 if capacity == 256 else capacity,),
        (127,) + (0,) * (RANKS - 1),
        tuple(71 if i == 1 else 193 if i == RANKS // 2 else 0 for i in range(RANKS)),
        (0,) * (RANKS - 1) + (capacity,),
        tuple(191 - i for i in range(RANKS)),
    ) + tuple(tuple(67 + src if i == src else 0 for i in range(RANKS))
              for src in range(1, RANKS - 1))
    if capacity == 256 and RANKS == 8:
        cases = cases[:6]  # The published small-capacity baseline has six epochs.
    if capacity == 4096 and RANKS == 8:
        cases = (tuple(1024 + 17*i for i in range(RANKS)), (0,)*7 + (4096,),
                 (3073,) + (0,)*7, (0,2113,0,0,2987,0,0,0), (0,)*7 + (4095,),
                 tuple(1023 - 7*i for i in range(RANKS))) + cases[6:]
    from deep_ep import _C, __version__
    baseline = os.getenv("BASELINE") == "1"
    if baseline:
        from deep_ep import ElasticBuffer as Buffer
    else:
        from deep_ep.buffers.async_ffn import AsyncEPBuffer as Buffer
    from sglang.srt.layers.moe import deepep_row_service as rows
    from sglang.srt.layers.moe.deepep_streaming import DeepEPStreamingDispatch
    from sglang.srt.layers.moe.token_dispatcher import deepep_v2
    from sglang.srt.model_executor import forward_context as fc
    from sglang.srt import runtime_context as rc
    root = Path(os.environ["ASYNC_MOE_V2_ROOT"]).resolve()
    assert __version__ == ("2.1.0" if baseline else "2.6.0")
    if not baseline:
        assert issubclass(Buffer, deepep_v2.EPBuffer)
    assert Path(_C.__file__).resolve().is_relative_to((root / "DeepEP").resolve())
    assert Path(rows.__file__).resolve().is_relative_to(root / "python")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    device = torch.device("cuda", rank)
    ep = Buffer(dist.group.WORLD, num_max_tokens_per_rank=capacity, hidden=HIDDEN,
                       num_topk=6, use_fp8_dispatch=True, allow_hybrid_mode=False,
                       prefer_overlap_with_compute=False, explicitly_destroy=True)
    if not baseline:
        assert ep.num_lb_bytes == 0
    buf = ep if baseline else ep.lanes
    print(f"rank {rank}: buffer initialized, {ep.num_bytes=}", flush=True)
    w13, s13, w2, s2 = make_weights(rank, experts)
    weights = (w13, s13, w2, s2)
    pending = []
    results = []
    with torch.inference_mode(), ExitStack() as ctx:
        ctx.enter_context(patch.object(rc, "get_parallel", return_value=SimpleNamespace(
            attn_dp_size=RANKS, attn_dp_rank=rank)))
        ctx.enter_context(patch.object(fc, "has_forward_context", return_value=True))
        context = SimpleNamespace(moe_single_slot_counts=None)
        ctx.enter_context(patch.object(fc, "get_forward_context", return_value=context))
        for step, counts in enumerate(cases):
            context.moe_single_slot_counts = counts
            n = counts[rank]
            ids = routes(rank, n, experts, device)
            t = torch.arange(n, device=device)[:, None]
            cols = torch.arange(HIDDEN, device=device)[None, :]
            x = ((3*t + cols + rank + step) % 13 - 5).to(FORMAT)
            sf = (((t + cols[:, :32] + rank + step) % 4 + 1) / 4).float()
            k = torch.arange(6, device=device)[None, :]
            rw = (((t + k + rank) % 7 + 1) / 32).float()
            slot = rows.direct_slot_target(buf, n, weights, 10.0)
            single = [i for i, count in enumerate(counts) if count]
            expected = single[0] if len(single) == 1 else None
            assert (slot.source if slot else None) == expected
            target = slot.native_target() if slot else None
            if baseline:
                _, _, _, handle, event = buf.dispatch(
                    (x, sf), topk_idx=ids, topk_weights=rw, num_experts=256, num_max_tokens_per_rank=capacity,
                    expert_alignment=128, previous_event=ep.capture(), async_with_compute_stream=True,
                    allocate_on_comm_stream=True, do_handle_copy=True, do_cpu_sync=False, do_expand=True,
                    do_zero_padding=False, use_tma_aligned_col_major_sf=False, use_streaming_lanes=True,
                    single_slot=target)
            else:
                handle, event = buf.dispatch_prefill((x, sf), ids, rw, 256, 128, 0, False, target)
            view = DeepEPStreamingDispatch.from_runtime(buffer=buf, raw=buf.get_streaming_lane_view(),
                source_topk_idx=ids, transport_handle=handle, transport_event=event, single_slot=slot)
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
            if RANKS == 4 and not baseline:
                legacy = json.loads((Path(__file__).parent / f"baseline4-{capacity}-rank{rank}.json").read_text())
                assert (n, digest) == (legacy[step]["rows"], legacy[step]["sha256"])
            if RANKS == 8 and not baseline:
                ref = Path(__file__).parent / ("reference" if capacity == 256 else "reference4096")
                legacy = json.loads((ref / f"legacy-E32-rank{rank}.json").read_text())
                assert (n, digest) == (legacy[step]["rows"], legacy[step]["sha256"]), (rank, step, digest, legacy[step])
    if not baseline:
        # Reuse the same 2.6 window on stock EP after the row epochs have drained.
        from sglang.srt.layers.moe.token_dispatcher import deepep_v2_async as async_ffn
        state = async_ffn.epochs(ep)
        state.enter("row", ep.group)
        state.retain(pending[-1][0])
        state.enter("bulk", ep.group)
        count = 8
        x = torch.full((count, HIDDEN), rank + 1, device=device, dtype=torch.bfloat16)
        ids = torch.full((count, 1), ((rank + 1) % RANKS) * experts, device=device, dtype=torch.int64)
        received, _, _, handle, _ = ep.dispatch(x, topk_idx=ids, num_experts=256, do_cpu_sync=True)
        restored, _, _ = ep.combine(received, handle)
        assert torch.equal(restored, x)
        state.enter("row", ep.group)
    tag = "baseline" if baseline else "ep"
    path = Path("/work/validation") / f"{tag}{RANKS}-{capacity}-rank{rank}.json"
    path.write_text(json.dumps(results, indent=1) + "\n")
    rows._POOLS.pop(id(buf)).close()
    dist.barrier()
    ep.destroy()
    dist.destroy_process_group()
    print(f"rank {rank}: {len(cases)} cases passed", flush=True)


if __name__ == "__main__":
    main()

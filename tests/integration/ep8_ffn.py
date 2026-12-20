"""Model-free H20 test for the integrated EP8 path. Use launch.py --check.

The projection weights are sparse, but the two grouped FP8 GEMMs, SwiGLU,
row scheduler, transport and optional online replica choices are real.
"""

import argparse
import json
import os
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from async_moe.ep8 import validate_layout

HIDDEN = 4096
MID = 2048
CAPACITY = 4096
LAYER = 2
FP8 = torch.float8_e4m3fn


def weights(local_ids):
    # Gate = 16*x clipped to 10. Up reads the second half of x. Down
    # projects that half twice and masks groups by the logical expert's bits.
    n = len(local_ids)
    a = torch.zeros((n, 2 * MID, HIDDEN), dtype=FP8, device="cuda")
    b = torch.zeros((n, HIDDEN, MID), dtype=FP8, device="cuda")
    d = torch.arange(MID, device="cuda")
    columns = torch.arange(HIDDEN, device="cuda")
    for i, logical in enumerate(local_ids):
        # Set FP8 bit patterns via byte views for PyTorch builds without index_put for FP8.
        a[i].view(torch.uint8)[d, d] = 0x58  # 16
        a[i].view(torch.uint8)[MID + d, MID + d] = 0x38  # 1
        mask = (((logical + 1) >> ((columns // 128) % 9)) & 1).byte()
        b[i].view(torch.uint8)[columns, columns % MID] = mask * 0x38
    return (
        a,
        torch.ones((n, 32, 32), device="cuda"),
        b,
        torch.ones((n, 32, 16), device="cuda"),
    )


def inputs(n, rank, step, hot, *, forced=None):
    t = torch.arange(n, device="cuda")[:, None]
    k = torch.arange(6, device="cuda")[None, :]
    groups = torch.arange(32, device="cuda")[None, :]
    # Values within a 128-element quantization group are identical. All
    # exponents, gate weights and the final BF16 sums are exactly representable.
    code = t + CAPACITY * rank
    values = 1 + ((code >> (groups % 16)) & 1)
    scales = (1 + ((t + groups + step) & 1)).float()
    x = values.repeat_interleave(128, dim=1).to(FP8)
    if forced is not None:
        ids = forced.expand(n, -1).contiguous()
    elif step in (0, 3, 7):
        # One overloaded group including a logical expert with a replica.
        ids = ((hot + k) % 32 + hot // 32 * 32).expand(n, -1).contiguous()
    else:
        ids = ((t + rank + k // 3) % 8) * 32 + (t + step + k) % 32
    gates = (1 + ((t + k + rank) & 1)).float() / 16
    # SiLU(10) rounds to 10 in BF16. FP8 quantization of a constant group
    # preserves that value upon W2 dequantization and BF16 rounding.
    mask = ((ids[:, :, None] + 1) >> (groups % 9)) & 1
    up = (values * scales)[:, 16:].repeat(1, 2)
    reference = (10 * up * (mask * gates[:, :, None]).sum(1)).bfloat16()
    return (x, scales), ids, gates, reference.repeat_interleave(128, dim=1)


def gather_feedback_for_test(feedback, counts, generation):
    # Exercise the prepared scheduler's own DP row exchange and metadata
    # propagation at a fully drained boundary. Only the test waits for it.
    from sglang.srt.managers.scheduler_components import dp_attn

    torch.cuda.synchronize()
    n = counts[dist.get_rank()]
    info = dp_attn.MLPSyncBatchInfo(
        num_dp_ranks=8,
        tp_size=1,
        cp_size=1,
        num_tokens=n,
        num_tokens_for_logprob=0,
        can_run_decode_cuda_graph=False,
        can_run_draft_cuda_graph=False,
        can_run_prefill_cuda_graph=False,
        is_extend_in_batch=bool(n),
        local_can_run_tbo=False,
        local_forward_mode=1,
        attention_pairs=n * (n + 1) // 2 + 512 * n,
        moe_query_squares=n * n,
    )
    group = SimpleNamespace(active_ranks=torch.ones(8, device="cuda", dtype=torch.long))
    with patch.object(dp_attn, "get_parallel", return_value=SimpleNamespace(tp_group=group)):
        info.all_gather("cuda", dist.group.WORLD)
    batch = SimpleNamespace()
    dp_attn._update_gather_batch(batch, info, require_mlp_tp_gather=True)
    if batch.moe_time_meta[:3] != (
        counts,
        tuple(q * (q + 1) // 2 + 512 * q for q in counts),
        tuple(q * q for q in counts),
    ):
        raise AssertionError("Feedback changed the original DP metadata")
    messages = info.tp0_info_cpu[:, 12:].tolist()
    expected_step = generation // 43 - feedback.LAG + 1
    if any(row[2] != expected_step for row in messages):
        raise AssertionError("Feedback did not match the expected completed forward")
    if not sum(sum(row[3:]) for row in messages):
        raise AssertionError("No unfinished work observed in the test")
    return batch.moe_time_meta[3]


def launch_layer(lifecycle, lanes, params, x, ids, gates, experts):
    from sglang.srt.layers.moe import deepep_row_service as rows
    from sglang.srt.layers.moe.deepep_streaming import DeepEPStreamingDispatch

    w13, s13, w2, s2 = params
    slot = rows.direct_slot_target(lanes, ids.shape[0], params, 10.0, fold_route_weights=True)
    handle, event = lanes.dispatch_prefill(
        x,
        ids,
        gates,
        experts,
        128,
        0,
        False,
        slot.native_target() if slot else None,
    )
    view = DeepEPStreamingDispatch.from_runtime(
        buffer=lanes,
        raw=lanes.get_streaming_lane_view(),
        source_topk_idx=ids,
        transport_handle=handle,
        transport_event=event,
        single_slot=slot,
    )
    result = rows.launch(
        view,
        w13,
        w2,
        s13,
        s2,
        (128, 128),
        swiglu_limit=10.0,
        fold_route_weights=True,
    )
    lifecycle.retain(result)
    return result, slot


def run(ep, rank, layout):
    from sglang.srt import runtime_context
    from sglang.srt.layers.moe import deepep_row_service as rows
    from sglang.srt.layers.moe.token_dispatcher import deepep_v2_async
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )

    router = None
    physical = list(range(256))
    if layout is not None:
        from sglang.srt.layers.moe.ep8_replica_route import RouteTable

        validate_layout(layout, 8)
        router = RouteTable(SimpleNamespace(physical_to_logical_map_cpu=torch.tensor(layout)), rank)
        physical = layout[LAYER]
    width = len(physical) // 8
    inverse = torch.tensor(physical, device="cuda")
    hot = physical[32] if router else 0
    w13, s13, w2, s2 = weights(physical[rank * width : (rank + 1) * width])
    params = (w13, s13, w2, s2)
    cases = [
        tuple(65 + i for i in range(8)),
        (0,) * 7 + (193,),
        (2301, 0, 0, 517, 0, 0, 0, 1107),
        (4096,) * 8,  # all top-6 rows target one owner before replica selection
        (CAPACITY,) + (0,) * 7,
        (0, 128, 73, 0, 0, 0, 0, 0),
    ]
    if router:
        # Short queues with 5, 6 and 7 live sources. The middle case sends
        # all six choices to the same primary rank before replica routing.
        cases.extend(
            [
                (2048,) * 5 + (0,) * 3,
                (4096,) * 6 + (0,) * 2,
                (0,) + (3936,) * 7,
                (0, 0, 512, 4096, 2401, 902, 1600, 4096),
            ]
        )
    feedback = None
    feedback_updates = 0
    changed = torch.zeros(1, device="cuda", dtype=torch.long)
    bias = None
    if router and find_spec("sglang.srt.layers.moe.ep8_feedback") is not None:
        from sglang.srt.layers.moe import ep8_feedback as feedback

        # First make one primary busy and leave its replica destination
        # idle. Excluding already replicated experts keeps this true for
        # arbitrary legal layouts and the smallest nonzero feedback gain.
        owner = hot // 32 * 32
        replicas = {e for j, e in enumerate(physical) if j % width >= 32}
        heavy = [e for e in range(owner, owner + 32) if e not in replicas][:6]
        # Then give the two candidate ranks equal primary traffic.
        balanced = [owner + (hot + k) % 32 for k in range(3)] + [0, 1, 2]
        past_ids, next_ids = torch.tensor([heavy, balanced], device="cuda").unbind()
        # Skip the first partial recording. Exercise ring reuse with
        # complete multi-source forwards and a fixed synthetic layer.
        cases.extend([(128, 96, 80, 64, 56, 40, 32, 24)] * (43 * (feedback.LAG + 4) - len(cases)))
    results = []
    lanes = ep.lanes
    lifecycle = deepep_v2_async.epochs(ep)
    lifecycle.enter("row", ep.group)
    parallel = SimpleNamespace(attn_dp_size=8, attn_dp_rank=rank)
    # No server process: supply just the same topology and scoped DP counts.
    submitted_waits = []
    return_checks = []
    return_audit = nullcontext()
    arrival = None
    if find_spec("sglang.srt.layers.moe.ep8_arrival") is not None:
        from sglang.srt.layers.moe import deepep_row_token_loop as loop
        from sglang.srt.layers.moe import ep8_arrival as arrival

        order_returns = loop._order_returns

        def capture_return(streams, reset, completed):
            event = order_returns(streams, reset, completed)
            if len(streams) != 8 or event is not (completed if arrival.DELAY_RETURN else reset):
                raise AssertionError("Unexpected multi-source return dependency")
            return_checks.append(event is completed)
            return event

        return_audit = patch.object(loop, "_order_returns", capture_return)

    delta = getattr(rows, "NOTICE_DELTA", None) if layout else None
    drain_mode = getattr(rows, "DRAIN_MODE", None)
    overlap_mode = getattr(rows, "OVERLAP_MODE", None)
    if drain_mode or overlap_mode:
        # All six choices can stay at the same receiver in these tail cases.
        # The 4096 pair needs both drain slots even after the tighter proof.
        boundary = {32: 2847, 33: 2936, 34: 3025}[width]
        shapes = (
            (2, 3072),
            (2, 4096),
            (3, 4096),
            (6, 4096),
            (3, boundary),
            (4, 4096),
            (8, 2048),
        )
        drain_cases = [(0,) * (8 - n) + (size,) * n for n, size in shapes]
        if overlap_mode:
            # At k=4, k+2 leaves too many possible rows for one drain.
            # Waiting for seven notices certifies the same three graphs.
            uneven = {
                32: (768,) * 7 + (3072,),
                33: (640, 768, 832, 832, 832, 832, 896, 3072),
                34: (512, 768, 896, 896, 896, 896, 1024, 3072),
            }[width]
            drain_cases.append(uneven)
        cases.extend(drain_cases)
        primary = [e for e in range(32) if physical.count(e) == 1][:6]
        concentrated = torch.tensor(primary, device="cuda")
    fresh = False
    audit = nullcontext()
    if delta is not None:
        # Verify the actual driver arguments. A silent fallback to the
        # ordinary submitter would otherwise pass every numerical check.
        from sglang.srt.layers.moe import deepep_row_submit_ep8 as submitter
        from sglang.srt.layers.moe import ep8_second_gate

        original = submitter._submit
        fresh = getattr(ep8_second_gate, "FRESH_NOTICE", False)

        def capture(*args):
            if args[11:] != ((1,) if fresh else ()):
                raise AssertionError("Unexpected EP8 arrival counter encoding")
            submitted_waits.append((args[3], *args[8:11]))
            return original(*args)

        audit = patch.object(submitter, "_submit", capture)
    elif drain_mode or overlap_mode or arrival:
        from sglang.srt.layers.moe import deepep_row_submit_ep8 as submitter

        original = submitter._submit

        def capture_drain(*args):
            submitted_waits.append((args[3], *args[8:]))
            return original(*args)

        audit = patch.object(submitter, "_submit", capture_drain)
    with audit, return_audit, patch.object(runtime_context, "get_parallel", return_value=parallel):
        for step, counts in enumerate(cases):
            if feedback and step % 43 == 0 and step >= (feedback.LAG + 1) * 43:
                bias = gather_feedback_for_test(feedback, counts, step)
                feedback_updates += 1
            n = counts[rank]
            ctx = ForwardContext(
                attn_backend=None,
                moe_async_ffn_prefill=True,
                moe_single_slot_counts=counts,
            )
            if hasattr(ctx, "moe_time_meta"):
                from dataclasses import replace

                squares = tuple(q * q for q in counts)
                pairs = tuple(q * (q + 1) // 2 + 512 * q for q in counts)
                meta = (counts, pairs, squares)
                ctx = replace(ctx, moe_time_meta=meta if bias is None else (*meta, bias))
            with forward_context(ctx):
                # First record heavy work at one primary, then balance the
                # two candidate ranks while the signal is still in flight.
                forced = None
                if feedback and step >= 43:
                    forced = past_ids if bias is None else next_ids
                if (drain_mode or overlap_mode) and step >= len(cases) - len(drain_cases):
                    forced = concentrated
                x, logical, gates, expected = inputs(n, rank, step, hot, forced=forced)
                main = logical // 32 * width + logical % 32
                ids = router.route(main, LAYER) if router else main
                if bias is not None:
                    with forward_context(replace(ctx, moe_time_meta=meta)):
                        control = router.route(main, LAYER)
                    changed += (ids != control).sum()
                result, slot = launch_layer(lifecycle, lanes, params, x, ids, gates, len(physical))
                results.append((result, expected, logical, ids, main, slot, x, gates))
    # Defer byte checks until several generations have shared the same pool.
    totals = torch.zeros(5, device="cuda", dtype=torch.long)
    for result, expected, logical, ids, main, slot, _, _ in results:
        result.epoch_drained.synchronize()
        actual = result.output
        if actual.shape != expected.shape or actual.dtype != torch.bfloat16:
            raise ValueError("Wrong MoE output contract")
        totals[0] += actual.numel()
        totals[1] += (actual.view(torch.int16) != expected.view(torch.int16)).sum()
        totals[2] += (inverse[ids] != logical).sum()
        totals[3] += (ids != main).sum()
        totals[4] += int(slot is not None)
    dist.all_reduce(totals)
    report = dict(
        zip(
            (
                "elements",
                "bf16_mismatches",
                "logical_mismatches",
                "moves",
                "direct_slots",
            ),
            totals.tolist(),
        )
    )
    if arrival:
        multi = sum(counts.count(0) < 7 for counts in cases)
        if len(submitted_waits) < multi or len(return_checks) != multi:
            raise AssertionError("Expected both arrival controls on every multi-source forward")
        if any((gate == 8) != arrival.DELAY_FFN for gate, _, _ in submitted_waits[-multi:]):
            raise AssertionError(f"Unexpected first waits {submitted_waits}")
        report.update(arrival_mode=arrival.MODE, waits=submitted_waits, return_waits=return_checks)
    if delta is not None:
        expected = [
            (5, 4, 1, 5 + delta if delta else 0),
            (3, 7, 1, 3 + delta if delta else 0),
            (2, 7, 1, 2 + delta if delta else 0),
            (6, 4, 1, 7 if delta == 1 else 0),
        ]
        if submitted_waits[-4:] != expected or any(row[-1] for row in submitted_waits[:-4]):
            raise AssertionError(f"Unexpected second-gate submissions {submitted_waits}")
        report.update(notice_delta=delta, fresh=fresh, waits=submitted_waits)
    if drain_mode or overlap_mode:
        gates = [7, 7, 6, 3, 7, 5, 2]
        early = overlap_mode in ("wait", "both")
        original = drain_mode == "seven" or bool(overlap_mode)
        graphs = [3, 3, 4, 7, 4, 5, 5] if original else [2, 3, 3, 6, 2, 4, 4]
        expected_waits = [(k, n, 1) for k, n in zip(gates, graphs, strict=True)]
        if drain_mode != "short":
            # Three 4096-token sources need two drain graphs after two early
            # plans. Keep the second wait at eight if shortening removed one.
            extra = (0, 0, 7 if original else 0, 7, 0, 7, 7)
            if overlap_mode:
                extra = (0, 0, 7, 5, 0, 7, 4) if early else (0,) * 7
            expected_waits = [(*row, k) for row, k in zip(expected_waits, extra, strict=True)]
        if overlap_mode:
            expected_waits.append((4, 3, 1, 7 if early else 0))
        if submitted_waits[-len(drain_cases) :] != expected_waits:
            raise AssertionError(f"Unexpected drain submissions {submitted_waits}")
        report["waits"] = submitted_waits
        if overlap_mode:
            skip = overlap_mode in ("empty", "both")
            for lease in lanes._ffn_pool.pool.leases:
                row = lease.row
                if bool(row.empty_node_update) != skip:
                    raise AssertionError("Unexpected empty-node setting")
                if skip and (
                    row._node_templates.shape != (8, 2, 6, 40)
                    or row._node_updates_ready.item() != 1
                ):
                    raise AssertionError("Incomplete empty-slot node templates")
            report.update(overlap_mode=overlap_mode, skip_empty=skip)
        else:
            report["drain_mode"] = drain_mode
    if feedback:
        if feedback_updates != 3 or feedback._history.accepted != feedback_updates:
            raise AssertionError("Expected three complete feedback samples")
        dist.all_reduce(changed)
        if bool(changed.item()) != bool(feedback.GAIN):
            raise AssertionError("Feedback did not exercise the expected physical choices")
        report.update(
            feedback_updates=feedback_updates,
            lag=feedback.LAG,
            gain=feedback.GAIN,
            changed_by_feedback=changed.item(),
        )
    report.update(
        local_experts=width,
        steps=len(cases),
        local_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        local_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    return report


def distributed_check(layout, run_case):
    from deep_ep import destroy_all_managed_nccl_comm

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    if dist.get_world_size() != 8:
        raise ValueError("The integrated test needs eight ranks")
    from sglang.srt.layers.moe.token_dispatcher import deepep_v2

    # Exercise the prepared dispatcher's real buffer selection and lifetime.
    # A model-free worker needs only the process-local resource dictionary.
    resources = SimpleNamespace(buffers={})
    with patch.object(deepep_v2, "get_resources", return_value=resources):
        buffers = deepep_v2.DeepEPv2Buffer
        ep = buffers.get_buffer(
            dist.group.WORLD,
            hidden_size=HIDDEN,
            router_topk=6,
            num_max_dispatch_tokens_per_rank=CAPACITY,
            use_fp8_dispatch=True,
            allow_hybrid_mode=False,
        )
        report = run_case(ep, rank, layout)
        buffers.destroy()
    destroy_all_managed_nccl_comm()
    dist.destroy_process_group()
    return rank, report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path)
    args = parser.parse_args()
    layout = json.loads(args.layout.read_text())["physical_to_logical_map"] if args.layout else None
    rank, report = distributed_check(layout, run)
    if rank == 0:
        print(json.dumps(report), flush=True)
    if report["bf16_mismatches"] or report["logical_mismatches"] or report["direct_slots"] != 16:
        raise RuntimeError(str(report))
    if layout and report["moves"] == 0:
        raise RuntimeError("No physical replica was exercised")


if __name__ == "__main__":
    main()

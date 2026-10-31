#!/usr/bin/env python3
"""Measure the fixed launch cost of the DSV4 streaming expert pipeline.

The benchmark keeps the service's three GPU stages and psum layout intact:
W13 grouped GEMM, the selected SwiGLU + UE8M0 activation domain, and W2
grouped GEMM. ``passes`` is the number of sequential launches, while
``repeat_groups`` is the number of source-lane expert groups in one launch.
Keeping those axes separate prevents a faster repeated-group launch from being
misread as evidence that an extra pass is free.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
SGLANG_PYTHON = ROOT / "third_party" / "sglang" / "python"
for path in (ROOT, SGLANG_PYTHON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ.setdefault("SGLANG_ENABLE_JIT_DEEPGEMM", "1")


BLOCK = 128
DEFAULT_ROWS = "0,64,128,256,512,1024,2048,3072,4096,6144,8192,12288,16384,32768"


def parse_ints(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError(
            "expected a nonempty CSV of nonnegative integers"
        )
    return values


def parse_names(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    allowed = {"uniform", "skewed"}
    if not values or any(item not in allowed for item in values):
        raise argparse.ArgumentTypeError(
            f"distributions must be drawn from {sorted(allowed)}"
        )
    return values


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[math.floor((len(ordered) - 1) * fraction)]


def summarize(values: list[float]) -> dict[str, Any]:
    return {
        "samples_us": values,
        "mean_us": statistics.fmean(values),
        "median_us": statistics.median(values),
        "p90_us": percentile(values, 0.90),
        "min_us": min(values),
        "max_us": max(values),
    }


def allocate_integer(total: int, weights: list[float]) -> list[int]:
    if total == 0:
        return [0] * len(weights)
    weight_sum = sum(weights)
    exact = [total * weight / weight_sum for weight in weights]
    result = [math.floor(value) for value in exact]
    remainder = total - sum(result)
    order = sorted(
        range(len(weights)),
        key=lambda index: exact[index] - result[index],
        reverse=True,
    )
    for index in order[:remainder]:
        result[index] += 1
    return result


def build_counts(
    total_rows: int,
    passes: int,
    repeat_groups: int,
    experts: int,
    active_experts: int,
    distribution: str,
    seed: int,
) -> list[list[list[int]]]:
    """Build deterministic [pass][lane][expert] useful-row histograms."""

    group_rows = allocate_integer(total_rows, [1.0] * (passes * repeat_groups))
    result: list[list[list[int]]] = []
    group_index = 0
    for pass_index in range(passes):
        pass_counts = []
        for lane in range(repeat_groups):
            rows = group_rows[group_index]
            group_index += 1
            counts = [0] * experts
            # Rotate active experts so repeated lanes do not share an artificial
            # hot prefix.  Skewed approximates the observed many-small/few-hot
            # DSV4 histogram without claiming to reproduce a particular trace.
            rng = random.Random(seed + pass_index * 104729 + lane * 1009)
            selected = list(range(experts))
            rng.shuffle(selected)
            selected = selected[:active_experts]
            if distribution == "uniform":
                weights = [1.0] * active_experts
            elif distribution == "skewed":
                weights = [
                    1.0 / ((index + 1) ** 1.25) for index in range(active_experts)
                ]
            else:
                raise ValueError(f"unsupported distribution {distribution!r}")
            for expert, count in zip(selected, allocate_integer(rows, weights)):
                counts[expert] = count
            pass_counts.append(counts)
        result.append(pass_counts)
    return result


def build_psums(
    counts: list[list[int]], alignment: int
) -> tuple[list[list[int]], list[int]]:
    psums = []
    active_rows = []
    for lane_counts in counts:
        cursor = 0
        lane_psum = []
        for count in lane_counts:
            cursor = align_up(cursor, alignment)
            cursor += count
            lane_psum.append(cursor)
        psums.append(lane_psum)
        active_rows.append(cursor)
    return psums, active_rows


@dataclass
class PipelineFixture:
    torch: Any
    deep_gemm: Any
    silu_and_mul_masked_post_quant: Any
    silu_and_mul_psum_post_quant: Any
    experts: int
    hidden: int
    intermediate: int
    lane_capacity: int
    repeat_groups: int
    expected_m: int | None
    weight_format: str
    activation_domain: str
    weights_w13: Any
    weights_w2: Any
    scales_w13: Any
    scales_w2: Any
    x: Any
    x_scale_storage: Any
    gate_up: Any
    down: Any
    down_scale_storage: Any
    output: Any

    @classmethod
    def create(cls, args: argparse.Namespace, repeat_groups: int) -> "PipelineFixture":
        import deep_gemm
        import torch
        from sglang.jit_kernel.dsv4.moe import (
            silu_and_mul_masked_post_quant,
            silu_and_mul_psum_post_quant,
        )
        from sglang.srt.layers import deep_gemm_wrapper

        if not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            raise RuntimeError("this benchmark requires the B200 UE8M0 DeepGEMM path")
        if args.hidden % BLOCK or args.intermediate % BLOCK:
            raise ValueError("hidden and intermediate must be divisible by 128")
        packed_scale_width = args.hidden // BLOCK // 4
        down_scale_width = args.intermediate // BLOCK // 4
        if packed_scale_width <= 0 or down_scale_width <= 0:
            raise ValueError("packed UE8M0 scale width must be positive")

        if args.weight_format == "mxfp4":
            weights_w13 = torch.randint(
                -8,
                8,
                (args.experts, 2 * args.intermediate, args.hidden // 2),
                dtype=torch.int8,
                device="cuda",
            )
            weights_w2 = torch.randint(
                -8,
                8,
                (args.experts, args.hidden, args.intermediate // 2),
                dtype=torch.int8,
                device="cuda",
            )
            raw_scales_w13 = torch.ones(
                (
                    args.experts,
                    2 * args.intermediate,
                    args.hidden // 32,
                ),
                dtype=torch.float32,
                device="cuda",
            )
            raw_scales_w2 = torch.ones(
                (
                    args.experts,
                    args.hidden,
                    args.intermediate // 32,
                ),
                dtype=torch.float32,
                device="cuda",
            )
            scales_w13 = deep_gemm.transform_sf_into_required_layout(
                raw_scales_w13,
                mn=2 * args.intermediate,
                k=args.hidden,
                recipe=(1, 32),
                num_groups=args.experts,
                disable_ue8m0_cast=False,
            )
            scales_w2 = deep_gemm.transform_sf_into_required_layout(
                raw_scales_w2,
                mn=args.hidden,
                k=args.intermediate,
                recipe=(1, 32),
                num_groups=args.experts,
                disable_ue8m0_cast=False,
            )
            del raw_scales_w13, raw_scales_w2
        else:
            weights_w13 = torch.full(
                (args.experts, 2 * args.intermediate, args.hidden),
                0.03125,
                dtype=torch.float8_e4m3fn,
                device="cuda",
            )
            weights_w2 = torch.full(
                (args.experts, args.hidden, args.intermediate),
                0.03125,
                dtype=torch.float8_e4m3fn,
                device="cuda",
            )
            scales_w13 = torch.full(
                (
                    args.experts,
                    2 * args.intermediate // BLOCK,
                    args.hidden // BLOCK,
                ),
                0.03125,
                dtype=torch.float32,
                device="cuda",
            )
            scales_w2 = torch.full(
                (
                    args.experts,
                    args.hidden // BLOCK,
                    args.intermediate // BLOCK,
                ),
                0.03125,
                dtype=torch.float32,
                device="cuda",
            )
        x = torch.full(
            (repeat_groups, args.lane_capacity, args.hidden),
            0.0625,
            dtype=torch.float8_e4m3fn,
            device="cuda",
        )
        # Each lane's service-side scale view is [rows, packed-groups] with
        # stride(rows)=1.  Store the transposed backing allocation explicitly.
        x_scale_storage = torch.full(
            (repeat_groups, packed_scale_width, args.lane_capacity),
            0x7F7F7F7F,
            dtype=torch.int32,
            device="cuda",
        )
        gate_up = torch.empty(
            (repeat_groups, args.lane_capacity, 2 * args.intermediate),
            dtype=torch.bfloat16,
            device="cuda",
        )
        down = torch.empty(
            (repeat_groups, args.lane_capacity, args.intermediate),
            dtype=torch.float8_e4m3fn,
            device="cuda",
        )
        down_scale_storage = torch.empty(
            (repeat_groups, down_scale_width, args.lane_capacity),
            dtype=torch.int32,
            device="cuda",
        )
        output = torch.empty(
            (repeat_groups, args.lane_capacity, args.hidden),
            dtype=torch.bfloat16,
            device="cuda",
        )
        return cls(
            torch=torch,
            deep_gemm=deep_gemm,
            silu_and_mul_masked_post_quant=silu_and_mul_masked_post_quant,
            silu_and_mul_psum_post_quant=silu_and_mul_psum_post_quant,
            experts=args.experts,
            hidden=args.hidden,
            intermediate=args.intermediate,
            lane_capacity=args.lane_capacity,
            repeat_groups=repeat_groups,
            expected_m=args.expected_m,
            weight_format=args.weight_format,
            activation_domain=args.activation_domain,
            weights_w13=weights_w13,
            weights_w2=weights_w2,
            scales_w13=scales_w13,
            scales_w2=scales_w2,
            x=x,
            x_scale_storage=x_scale_storage,
            gate_up=gate_up,
            down=down,
            down_scale_storage=down_scale_storage,
            output=output,
        )

    def launch_activation(
        self,
        wave_psum: Any,
        active_rows: Any,
    ) -> None:
        if self.activation_domain == "psum":
            if self.repeat_groups != 1:
                raise ValueError("psum activation benchmark supports one group")
            self.silu_and_mul_psum_post_quant(
                self.gate_up.reshape(self.lane_capacity, 2 * self.intermediate),
                self.down.reshape(self.lane_capacity, self.intermediate),
                self.down_scale_storage[0].transpose(0, 1),
                BLOCK,
                wave_psum,
                expert_alignment=BLOCK,
                scale_ue8m0=True,
                transposed=True,
                swiglu_limit=None,
                swizzle=False,
            )
            return
        self.silu_and_mul_masked_post_quant(
            self.gate_up,
            self.down,
            self.down_scale_storage,
            BLOCK,
            active_rows,
            scale_ue8m0=True,
            topk=self.repeat_groups,
            transposed=True,
            use_pdl=False,
            swiglu_limit=None,
        )

    def launch_pass(
        self, host_psums: list[list[int]], host_active_rows: list[int]
    ) -> None:
        torch = self.torch
        wave_rows = self.repeat_groups * self.lane_capacity
        x = self.x.reshape(wave_rows, self.hidden)
        x_sf_storage = self.x_scale_storage.permute(1, 0, 2).contiguous()
        x_sf = x_sf_storage.reshape(x_sf_storage.size(0), wave_rows).t()
        lane_offsets = (
            torch.arange(self.repeat_groups, dtype=torch.int32, device="cuda")[:, None]
            * self.lane_capacity
        )
        psum = torch.tensor(host_psums, dtype=torch.int32, device="cuda")
        wave_psum = (psum + lane_offsets).reshape(-1)
        active_rows = torch.tensor(host_active_rows, dtype=torch.int32, device="cuda")
        kwargs = {
            "use_psum_layout": True,
            "expected_m_for_psum_layout": self.expected_m,
            "repeat_weight_groups": self.repeat_groups > 1,
        }
        if self.weight_format == "mxfp4":
            kwargs.update(recipe_a=(1, 128), recipe_b=(1, 32))
        self.deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (x, x_sf),
            (self.weights_w13, self.scales_w13),
            self.gate_up.reshape(wave_rows, 2 * self.intermediate),
            wave_psum,
            **kwargs,
        )
        self.launch_activation(wave_psum, active_rows)
        down_lane_sf = self.down_scale_storage.transpose(-1, -2)
        down_sf_storage = down_lane_sf.permute(2, 0, 1).contiguous()
        down_sf = down_sf_storage.reshape(down_sf_storage.size(0), wave_rows).t()
        self.deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (self.down.reshape(wave_rows, self.intermediate), down_sf),
            (self.weights_w2, self.scales_w2),
            self.output.reshape(wave_rows, self.hidden),
            wave_psum,
            **kwargs,
        )

    def measure(
        self,
        pass_psums: list[list[list[int]]],
        pass_active_rows: list[list[int]],
        warmup: int,
        repeats: int,
    ) -> dict[str, Any]:
        torch = self.torch
        for _ in range(warmup):
            for psums, active_rows in zip(pass_psums, pass_active_rows):
                self.launch_pass(psums, active_rows)
        torch.cuda.synchronize()

        total_samples = []
        # Overall timing is deliberately marker-light; stage-level timings are
        # collected in a second loop so event records do not inflate total_us.
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for psums, active_rows in zip(pass_psums, pass_active_rows):
                self.launch_pass(psums, active_rows)
            end.record()
            end.synchronize()
            total_samples.append(start.elapsed_time(end) * 1000.0)

        stage_samples = {"w13_us": [], "activation_us": [], "w2_us": []}
        for _ in range(repeats):
            elapsed = {key: 0.0 for key in stage_samples}
            for psums, active_rows in zip(pass_psums, pass_active_rows):
                wave_rows = self.repeat_groups * self.lane_capacity
                x_sf_storage = self.x_scale_storage.permute(1, 0, 2).contiguous()
                x_sf = x_sf_storage.reshape(x_sf_storage.size(0), wave_rows).t()
                offsets = (
                    torch.arange(self.repeat_groups, dtype=torch.int32, device="cuda")[
                        :, None
                    ]
                    * self.lane_capacity
                )
                psum = torch.tensor(psums, dtype=torch.int32, device="cuda")
                wave_psum = (psum + offsets).reshape(-1)
                active = torch.tensor(active_rows, dtype=torch.int32, device="cuda")
                kwargs = {
                    "use_psum_layout": True,
                    "expected_m_for_psum_layout": self.expected_m,
                    "repeat_weight_groups": self.repeat_groups > 1,
                }
                if self.weight_format == "mxfp4":
                    kwargs.update(recipe_a=(1, 128), recipe_b=(1, 32))
                marks = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                marks[0].record()
                self.deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                    (self.x.reshape(wave_rows, self.hidden), x_sf),
                    (self.weights_w13, self.scales_w13),
                    self.gate_up.reshape(wave_rows, 2 * self.intermediate),
                    wave_psum,
                    **kwargs,
                )
                marks[1].record()
                self.launch_activation(wave_psum, active)
                marks[2].record()
                down_lane_sf = self.down_scale_storage.transpose(-1, -2)
                down_sf_storage = down_lane_sf.permute(2, 0, 1).contiguous()
                down_sf = down_sf_storage.reshape(
                    down_sf_storage.size(0), wave_rows
                ).t()
                self.deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                    (self.down.reshape(wave_rows, self.intermediate), down_sf),
                    (self.weights_w2, self.scales_w2),
                    self.output.reshape(wave_rows, self.hidden),
                    wave_psum,
                    **kwargs,
                )
                marks[3].record()
                marks[3].synchronize()
                elapsed["w13_us"] += marks[0].elapsed_time(marks[1]) * 1000.0
                elapsed["activation_us"] += marks[1].elapsed_time(marks[2]) * 1000.0
                elapsed["w2_us"] += marks[2].elapsed_time(marks[3]) * 1000.0
            for key, value in elapsed.items():
                stage_samples[key].append(value)
        return {
            "total_us": summarize(total_samples),
            **{key: summarize(values) for key, values in stage_samples.items()},
        }


def derive(points: list[dict[str, Any]]) -> dict[str, Any]:
    c0 = {}
    baseline = {}
    for point in points:
        key = (
            point["distribution"],
            point["active_experts_requested"],
            point["repeat_groups"],
            point["sms"],
        )
        if point["total_rows"] == 0 and point["passes"] == 1:
            baseline[key] = point["timing"]["total_us"]["median_us"]
            c0["/".join(map(str, key))] = baseline[key]
    pass_overhead = []
    m80 = {}
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for point in points:
        key = (
            point["distribution"],
            point["active_experts_requested"],
            point["repeat_groups"],
            point["sms"],
        )
        base = baseline.get(key)
        point["effective_us_per_row"] = (
            (point["timing"]["total_us"]["median_us"] - base) / point["total_rows"]
            if base is not None and point["total_rows"] > 0
            else None
        )
        point["useful_rows_per_ms"] = (
            point["total_rows"] * 1000.0 / point["timing"]["total_us"]["median_us"]
            if point["total_rows"] > 0
            else 0.0
        )
        pass_key = key + (point["total_rows"],)
        grouped.setdefault(pass_key, []).append(point)
    for key, candidates in grouped.items():
        one = next((point for point in candidates if point["passes"] == 1), None)
        if one is not None:
            for point in candidates:
                pass_overhead.append(
                    {
                        "distribution": point["distribution"],
                        "active_experts": point["active_experts_requested"],
                        "repeat_groups": point["repeat_groups"],
                        "sms": point["sms"],
                        "total_rows": point["total_rows"],
                        "passes": point["passes"],
                        "overhead_us": point["timing"]["total_us"]["median_us"]
                        - one["timing"]["total_us"]["median_us"],
                    }
                )
    configs: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for point in points:
        key = (
            point["distribution"],
            point["active_experts_requested"],
            point["passes"],
            point["repeat_groups"],
            point["sms"],
        )
        configs.setdefault(key, []).append(point)
    for key, candidates in configs.items():
        nonzero = sorted(
            (point for point in candidates if point["total_rows"] > 0),
            key=lambda point: point["total_rows"],
        )
        if not nonzero:
            continue
        asymptotic = nonzero[-1]["useful_rows_per_ms"]
        threshold = 0.8 * asymptotic
        first = next(
            (
                point["total_rows"]
                for point in nonzero
                if point["useful_rows_per_ms"] >= threshold
            ),
            None,
        )
        m80["/".join(map(str, key))] = {
            "rows": first,
            "asymptotic_rows_per_ms": asymptotic,
        }
    return {"c0_median_us": c0, "pass_overhead": pass_overhead, "m80": m80}


def iter_points(
    args: argparse.Namespace,
) -> Iterable[tuple[int, int, int, str, int, int]]:
    for sms in args.sms:
        for distribution in args.distributions:
            for active_experts in args.active_experts:
                for total_rows in args.rows:
                    for passes in args.passes:
                        for repeat_groups in args.repeat_groups:
                            yield sms, active_experts, total_rows, distribution, passes, repeat_groups


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rows", type=parse_ints, default=parse_ints(DEFAULT_ROWS))
    parser.add_argument("--passes", type=parse_ints, default=parse_ints("1,2,4,8"))
    parser.add_argument(
        "--repeat-groups", type=parse_ints, default=parse_ints("1,2,4,8")
    )
    parser.add_argument("--sms", type=parse_ints, default=parse_ints("124,148"))
    parser.add_argument(
        "--active-experts", type=parse_ints, default=parse_ints("1,2,4,8,16,32")
    )
    parser.add_argument(
        "--distributions", type=parse_names, default=parse_names("uniform,skewed")
    )
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument(
        "--weight-format",
        choices=("fp8", "mxfp4"),
        default="fp8",
    )
    parser.add_argument(
        "--activation-domain",
        choices=("masked-prefix", "psum"),
        default="masked-prefix",
    )
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=2048)
    parser.add_argument("--lane-capacity", type=int, default=16256)
    parser.add_argument("--expected-m", type=int)
    parser.add_argument(
        "--prewarm",
        type=int,
        default=10,
        help="nonzero pipeline launches per (SMS, repeat-groups) before the sweep",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260903)
    args = parser.parse_args()

    import deep_gemm
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if any(value <= 0 for value in args.passes + args.repeat_groups + args.sms):
        raise ValueError("passes, repeat groups, and SMS values must be positive")
    if any(value <= 0 or value > args.experts for value in args.active_experts):
        raise ValueError("active experts must be in [1, experts]")
    if args.prewarm < 0 or args.warmup < 0 or args.repeats <= 0:
        raise ValueError(
            "prewarm/warmup must be nonnegative and repeats must be positive"
        )
    if args.activation_domain == "psum" and args.repeat_groups != [1]:
        raise ValueError("psum activation benchmark requires --repeat-groups 1")
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    if alignment != BLOCK:
        raise RuntimeError(
            f"expected B200 grouped-layout alignment 128, got {alignment}"
        )

    fixtures = {
        repeat_groups: PipelineFixture.create(args, repeat_groups)
        for repeat_groups in args.repeat_groups
    }
    # Compile and heat the real nonzero path before recording M=0.  An empty
    # psum can early-return before DeepGEMM JIT/clock ramp, which otherwise
    # makes the first c0 point depend on sweep order.
    for sms in args.sms:
        deep_gemm.set_num_sms(sms)
        for repeat_groups, fixture in fixtures.items():
            prewarm_counts = build_counts(
                min(4096 * repeat_groups, args.lane_capacity * repeat_groups // 2),
                1,
                repeat_groups,
                args.experts,
                args.experts,
                "uniform",
                args.seed,
            )[0]
            prewarm_psums, prewarm_active = build_psums(prewarm_counts, alignment)
            for _ in range(args.prewarm):
                fixture.launch_pass(prewarm_psums, prewarm_active)
        torch.cuda.synchronize()
    points = []
    skipped = []
    for (
        sms,
        active_experts,
        total_rows,
        distribution,
        passes,
        repeat_groups,
    ) in iter_points(args):
        deep_gemm.set_num_sms(sms)
        fixture = fixtures[repeat_groups]
        counts = build_counts(
            total_rows,
            passes,
            repeat_groups,
            args.experts,
            active_experts,
            distribution,
            args.seed,
        )
        pass_psums = []
        pass_active_rows = []
        for pass_counts in counts:
            psums, active_rows = build_psums(pass_counts, alignment)
            pass_psums.append(psums)
            pass_active_rows.append(active_rows)
        max_active_rows = max((max(rows) for rows in pass_active_rows), default=0)
        if max_active_rows > args.lane_capacity:
            skipped.append(
                {
                    "sms": sms,
                    "distribution": distribution,
                    "active_experts": active_experts,
                    "total_rows": total_rows,
                    "passes": passes,
                    "repeat_groups": repeat_groups,
                    "reason": "padded lane span exceeds capacity",
                    "max_padded_lane_rows": max_active_rows,
                }
            )
            continue
        timing = fixture.measure(
            pass_psums,
            pass_active_rows,
            args.warmup,
            args.repeats,
        )
        point = {
            "sms": sms,
            "distribution": distribution,
            "active_experts_requested": active_experts,
            "active_experts_actual": max(
                sum(count > 0 for count in lane_counts)
                for pass_counts in counts
                for lane_counts in pass_counts
            ),
            "total_rows": total_rows,
            "passes": passes,
            "repeat_groups": repeat_groups,
            "logical_groups": passes * repeat_groups,
            "padded_rows": sum(sum(rows) for rows in pass_active_rows),
            "max_padded_lane_rows": max_active_rows,
            "timing": timing,
        }
        points.append(point)
        print(
            f"sms={sms} dist={distribution} active={active_experts} rows={total_rows} "
            f"passes={passes} repeat={repeat_groups} "
            f"median={timing['total_us']['median_us']:.1f} us",
            flush=True,
        )

    payload = {
        "schema": (
            "dsv4-mxfp4-grouped-ffn-threshold-v1"
            if args.weight_format == "mxfp4"
            else "async-deepep-grouped-gemm-launch-threshold-v1"
        ),
        "environment": {
            "hostname": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "deep_gemm_num_sms_final": deep_gemm.get_num_sms(),
        },
        "configuration": {
            "experts": args.experts,
            "weight_format": args.weight_format,
            "activation_domain": args.activation_domain,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "lane_capacity": args.lane_capacity,
            "alignment": alignment,
            "expected_m": args.expected_m,
            "prewarm": args.prewarm,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "stage_sequence": [
                (
                    "w13_grouped_fp8_mxfp4"
                    if args.weight_format == "mxfp4"
                    else "w13_grouped_fp8"
                ),
                (
                    "psum_active_swiglu_ue8m0"
                    if args.activation_domain == "psum"
                    else "masked_swiglu_ue8m0"
                ),
                (
                    "w2_grouped_fp8_mxfp4"
                    if args.weight_format == "mxfp4"
                    else "w2_grouped_fp8"
                ),
            ],
            "measurement_note": "total timing excludes per-stage CUDA event markers; stage timing is a separate pass",
        },
        "points": points,
        "skipped": skipped,
    }
    payload["derived"] = derive(points)
    rendered = json.dumps(payload, indent=2)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

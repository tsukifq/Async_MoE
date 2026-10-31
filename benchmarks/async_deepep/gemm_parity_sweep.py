#!/usr/bin/env python3
"""Fixed-work psum GEMM sweep. No communication or timed metadata allocation."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from grouped_gemm_launch_threshold import (
    PipelineFixture, align_up, allocate_integer, build_psums, parse_ints, summarize,
)


def counts_for(rows, experts, distribution):
    weights = [1.0 if distribution == 'uniform' else (i + 1) ** -1.2 for i in range(experts)]
    return allocate_integer(rows, weights)


def workload(rows, experts, distribution):
    counts = counts_for(rows, experts, distribution)
    psums, spans = build_psums([counts], 128)
    valid = []
    cursor = 0
    for count in counts:
        cursor = align_up(cursor, 128)
        valid.extend(range(cursor, cursor + count))
        cursor += count
    return counts, psums[0], spans[0], valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows', type=parse_ints, default=[4096, 8768, 16384])
    parser.add_argument('--capacities', type=parse_ints, default=[130560])
    parser.add_argument('--hints', default='none,64,128,256,512')
    parser.add_argument('--sms', type=parse_ints, default=[124, 148])
    parser.add_argument('--experts', type=int, default=64)
    parser.add_argument('--hidden', type=int, default=4096)
    parser.add_argument('--intermediate', type=int, default=2048)
    parser.add_argument('--distributions', default='uniform,skewed')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--seed', type=int, default=20260908)
    args = parser.parse_args()
    hints = [None if h.strip() == 'none' else int(h) for h in args.hints.split(',')]
    distributions = args.distributions.split(',')
    if any(d not in ('uniform', 'skewed') for d in distributions):
        parser.error('distributions must be uniform or skewed')
    if (min(args.rows + args.capacities + args.sms + [args.experts, args.rounds, args.repeats]) <= 0
            or args.warmup < 1 or any(h is not None and h <= 0 for h in hints)):
        parser.error('dimensions, hints, warmup, rounds and repeats must be positive')
    if any(cap % 128 for cap in args.capacities):
        parser.error('capacities must be multiples of 128')
    import torch
    import deep_gemm
    if not torch.cuda.is_available():
        raise RuntimeError('requires an idle B200 and the Async_MoE GPU environment')
    if max(args.sms) > torch.cuda.get_device_properties(0).multi_processor_count:
        parser.error('requested SM count exceeds device SM count')
    if deep_gemm.get_mk_alignment_for_contiguous_layout() != 128:
        raise RuntimeError('this experiment requires M alignment 128')
    torch.manual_seed(args.seed)
    fixture_args = argparse.Namespace(**vars(args), lane_capacity=max(args.capacities),
        expected_m=None, weight_format='mxfp4', activation_domain='psum')
    base = PipelineFixture.create(fixture_args, 1)
    # Reuse identical weights and logical input across capacities and hints.
    x_master = torch.randn((max(args.capacities), args.hidden), device='cuda', dtype=torch.bfloat16)
    x_master = (x_master * 0.05).to(torch.float8_e4m3fn)
    original_sms = deep_gemm.get_num_sms()
    report = {'schema': 'async-moe-gemm-parity-v1',
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'deep_gemm_file': deep_gemm.__file__, 'points': [],
        'timing': 'CUDA event envelopes; stage pass separate from total pass; no communication',
        'correctness': 'same-psum no-hint reference, not a pristine-stack parity check'}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + '\n')

    def measure(fn):
        samples = []
        for _ in range(args.repeats):
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            fn()
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end) * 1000)
        return summarize(samples)

    try:
        for rows in args.rows:
            for distribution in distributions:
                counts, psum_list, span, indices = workload(rows, args.experts, distribution)
                if span > min(args.capacities):
                    raise ValueError(f'capacity too small: rows={rows}, {distribution}, span={span}')
                psum = torch.tensor(psum_list, dtype=torch.int32, device='cuda')
                valid = torch.tensor(indices, dtype=torch.int64, device='cuda')
                # Canonical row order gives identical values even when expert gaps differ.
                base.x.zero_()
                base.x.view(torch.uint8)[0].index_copy_(0, valid, x_master[:rows].view(torch.uint8))
                candidates = [(cap, sm, hint) for cap in args.capacities for sm in args.sms for hint in hints]
                random.Random(args.seed).shuffle(candidates)
                reference = None

                def prepare(cap, sm, hint):
                    deep_gemm.set_num_sms(sm)
                    # Construct all views before entering timed loops.
                    x = base.x[0, :cap]
                    x_sf = base.x_scale_storage[0, :, :cap].contiguous().t()
                    gate = base.gate_up[0, :cap]
                    down = base.down[0, :cap]
                    down_sf = torch.empty((args.intermediate // 512, cap), dtype=torch.int32, device='cuda').t()
                    output = base.output[0, :cap]
                    kwargs = dict(use_psum_layout=True, expected_m_for_psum_layout=hint,
                                  recipe_a=(1, 128), recipe_b=(1, 32))
                    def w13():
                        deep_gemm.m_grouped_fp8_gemm_nt_contiguous((x, x_sf),
                            (base.weights_w13, base.scales_w13), gate, psum, **kwargs)
                    def activation():
                        base.silu_and_mul_psum_post_quant(gate, down, down_sf, 128, psum,
                            expert_alignment=128, scale_ue8m0=True, transposed=True,
                            swiglu_limit=10.0, use_pdl=False)
                    def w2():
                        deep_gemm.m_grouped_fp8_gemm_nt_contiguous((down, down_sf),
                            (base.weights_w2, base.scales_w2), output, psum, **kwargs)
                    def pipeline():
                        w13(); activation(); w2()
                    return pipeline, (w13, activation, w2), output

                run, _, output = prepare(args.capacities[0], args.sms[0], None)
                output.fill_(float('nan'))
                run()
                reference = output.index_select(0, valid).float().clone()
                if not torch.isfinite(reference).all().item():
                    raise RuntimeError('nonfinite reference')
                # Compile every candidate before measurements; alternate sweep order.
                for candidate in candidates:
                    run, _, _ = prepare(*candidate)
                    for _ in range(args.warmup):
                        run()
                torch.cuda.synchronize()
                for round_id in range(args.rounds):
                    for cap, sm, hint in (candidates if round_id % 2 == 0 else candidates[::-1]):
                        run, stages, output = prepare(cap, sm, hint)
                        output.fill_(float('nan'))
                        for _ in range(args.warmup):
                            run()
                        actual = output.index_select(0, valid).float()
                        torch.testing.assert_close(actual, reference, rtol=0.02, atol=0.02)
                        error = (actual - reference).abs().max().item()
                        torch.cuda.synchronize()
                        point = dict(rows=rows, counts=counts, distribution=distribution,
                            psum_span=span, m128_tile_rows=sum(align_up(c, 128) for c in counts),
                            capacity=cap, sms=sm, expected_m=hint, round=round_id,
                            max_abs_error=error, exact_equal=torch.equal(actual, reference),
                            total_us=measure(run))
                        point.update({name: measure(fn) for name, fn in zip(
                            ('w13_us', 'activation_us', 'w2_us'), stages)})
                        report['points'].append(point)
                        save()
                        print(json.dumps({k: point[k] for k in ('rows', 'distribution', 'sms', 'expected_m', 'round', 'total_us')}), flush=True)
        report['complete'] = True
        save()
    finally:
        deep_gemm.set_num_sms(original_sms)


if __name__ == '__main__':
    main()

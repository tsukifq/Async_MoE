#!/usr/bin/env python3
"""GPU equivalence, hole preservation and timing for Hopper active-row FFN."""
import argparse
import json
from pathlib import Path

import torch

from profile_activation_padding import bench
from sglang.jit_kernel.dsv4.moe import silu_and_mul_clamp, silu_and_mul_psum_post_quant
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8


def verify_scratch_lifetime():
    from sglang.srt.layers.moe.deepep_streaming import (
        _HOPPER_SCRATCH_POOLS, _acquire_hopper_scratch,
    )
    writer, reader, drain = [torch.cuda.Stream() for _ in range(3)]
    observed, leases, busy_reuses = [], set(), 0
    for generation in range(24):
        slot = _acquire_hopper_scratch(torch.device('cuda', 0), 8, 128, 256, 128)
        leases.add(id(slot))
        before = slot.epoch_drained
        busy_reuses += not before.query()
        with torch.cuda.stream(writer):
            writer.wait_event(before)
            slot.tensors['gate_up'].fill_(generation)
            written = torch.cuda.Event()
            written.record(writer)
        with torch.cuda.stream(reader):
            reader.wait_event(written)
            torch.cuda._sleep(2_000_000)
            observed.append(slot.tensors['gate_up'].float().mean())
            read = torch.cuda.Event()
            read.record(reader)
        with torch.cuda.stream(drain):
            drain.wait_event(read)
            slot.epoch_drained = torch.cuda.Event()
            slot.epoch_drained.record(drain)
        assert all(slot.owns(t.reshape(-1)[:1]) for t in slot.tensors.values())
    torch.cuda.synchronize()
    values = [x.item() for x in observed]
    assert values == list(range(24)), values
    assert len(leases) == 2 and busy_reuses > 2, (len(leases), busy_reuses)
    return {'generations': 24, 'slots': len(leases), 'busy_reuses': busy_reuses,
            'observed_generations_exact': True,
            'pool_shapes': len(_HOPPER_SCRATCH_POOLS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--capacities', type=int, nargs='+', default=[56320, 80896, 130048])
    args = parser.parse_args()
    torch.manual_seed(20261001)
    torch.cuda.set_device(0)
    result = {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
              'scope': 'isolated kernel, exact valid-row FP8/scale and untouched padding; no model speedup claim',
              'cases': []}
    if any(capacity < 8192 or capacity % 128 for capacity in args.capacities):
        parser.error('Capacities must be multiples of 128 and at least 8192')
    for capacity in args.capacities:
        width = 2048
        x = torch.randn((capacity, 2 * width), dtype=torch.bfloat16, device='cuda') * 12
        # Include clamp boundaries, all-zero groups and near-zero inputs.
        x[:4] = 0
        x[4:8] = 10
        x[8:12] = -10
        x[12:16] = 1e-8
        activation = torch.empty((capacity, width), dtype=torch.bfloat16, device='cuda')
        def dense():
            silu_and_mul_clamp(x, activation, 10)
            return sglang_per_token_group_quant_fp8(activation, 128,
                column_major_scales=True, scale_tma_aligned=True,
                scale_ue8m0=False, fuse_silu_and_mul=False)
        ref, ref_scale = dense()
        dense_time = bench(dense)
        for counts in ([0] * 32, [1] * 32, [0, 1, 127, 128, 129, 0, 257, 7] * 4,
                       [48] * 32, [192] * 32):
            ends, valid, end = [], [], 0
            for count in counts:
                start = (end + 127) // 128 * 128
                valid.extend(range(start, start + count))
                end = start + count
                ends.append(end)
            psum = torch.tensor(ends, dtype=torch.int32, device='cuda')
            out = torch.full((capacity, width), 1, dtype=torch.float8_e4m3fn, device='cuda')
            scale = torch.full((width // 128, capacity), -123, dtype=torch.float32, device='cuda').t()
            def active():
                silu_and_mul_psum_post_quant(x, out, scale, 128, psum,
                    swiglu_limit=10, use_pdl=False, round_bf16=True,
                    column_major_scales=True)
            active()
            torch.cuda.synchronize()
            indices = torch.tensor(valid, dtype=torch.long, device='cuda')
            valid_mask = torch.zeros(capacity, dtype=torch.bool, device='cuda')
            valid_mask[indices] = True
            fp8_mismatches = (out.view(torch.int8)[indices] != ref.view(torch.int8)[indices]).sum().item()
            scale_mismatches = (scale[indices] != ref_scale[indices]).sum().item()
            assert fp8_mismatches == scale_mismatches == 0, (capacity, counts, fp8_mismatches, scale_mismatches)
            assert (out.float()[~valid_mask] == 1).all() and (scale[~valid_mask] == -123).all()
            row = {'capacity': capacity, 'active_rows': len(valid), 'counts': counts,
                'fp8_mismatches': fp8_mismatches, 'scale_mismatches': scale_mismatches,
                'padding_untouched': True, 'dense': dense_time, 'active': bench(active)}
            result['cases'].append(row)
            print(capacity, len(valid), row['active']['median_ms'], flush=True)
    result['scratch_lifetime'] = verify_scratch_lifetime()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()

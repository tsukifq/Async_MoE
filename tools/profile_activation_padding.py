#!/usr/bin/env python3
"""Isolated Hopper activation padding ablation; no model or production edits."""
import argparse
from pathlib import Path
import json
import statistics
import torch
from sglang.jit_kernel.dsv4.moe import silu_and_mul_clamp, silu_and_mul_psum_post_quant
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8

def bench(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        vals.append(start.elapsed_time(end) / 20)
    return {'median_ms': statistics.median(vals), 'samples_ms': vals}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/cache/agentx-prof/activation-padding-ablation.json'))
    args = parser.parse_args()
    torch.manual_seed(20261001)
    torch.cuda.set_device(0)
    M, H, E = (80896, 2048, 32)
    x = torch.randn((M, 2 * H), device='cuda', dtype=torch.bfloat16)
    a = torch.empty((M, H), device='cuda', dtype=torch.bfloat16)
    out = torch.empty((M, H), device='cuda', dtype=torch.float8_e4m3fn)
    sf = torch.empty((M, H // 128), device='cuda', dtype=torch.float32)
    tma_sf = torch.empty_strided((M, H // 128), (1, M), device='cuda', dtype=torch.float32)

    def dense_for(inp, activation):
        silu_and_mul_clamp(inp, activation, 10)
        return sglang_per_token_group_quant_fp8(activation, 128, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=False, fuse_silu_and_mul=False)

    def dense():
        return dense_for(x, a)
    res = {'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'capacity_rows': M, 'intermediate': H, 'dense': bench(dense), 'cases': [], 'scope': 'single GPU isolated activation; not an end-to-end speedup claim'}
    for active in (0, 1, 6, 24, 6144):
        counts = [active // E + (i < active % E) for i in range(E)]
        ends = []
        rows = []
        end = 0
        for n in counts:
            start = (end + 127) // 128 * 128
            rows.extend(range(start, start + n))
            end = start + n
            ends.append(end)
        psum = torch.tensor(ends, device='cuda', dtype=torch.int32)

        # The existing fused psum kernel keeps the activation in FP32.
        # Record its numerical difference; it is not an equivalent drop-in.
        def masked():
            silu_and_mul_psum_post_quant(x, out, sf, 128, psum, expert_alignment=128, scale_ue8m0=False, transposed=False, swiglu_limit=10, use_pdl=False)
            tma_sf.copy_(sf)
            return (out, tma_sf)
        d, ds = dense()
        masked()
        torch.cuda.synchronize()
        if rows:
            idx = torch.tensor(rows, device='cuda', dtype=torch.long)
            ref = d.float()[idx] * ds[idx].repeat_interleave(128, dim=-1)
            got = out.float()[idx] * tma_sf[idx].repeat_interleave(128, dim=-1)
            nrmse = ((got - ref).square().mean() / ref.square().mean()).sqrt().item()
            cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
            # Prepacking is outside the timing: this isolates padding cost.
            compact_x = x[idx].contiguous()
            compact_a = torch.empty((active, H), device='cuda', dtype=torch.bfloat16)

            def compact():
                return dense_for(compact_x, compact_a)
            cq, cs = compact()
            assert torch.equal(cq.float(), d.float()[idx]) and torch.equal(cs, ds[idx]), active
            compact_result = bench(compact)
        else:
            nrmse = 0
            cos = None
            compact_result = None
        v = {'active_rows': active, 'compact_dense': compact_result, 'compact_dense_valid_rows_exact': bool(rows), 'compact_dense_scope': 'identical operations on prepacked valid rows; packing excluded', 'masked_with_tma_scale_copy': bench(masked), 'valid_row_nrmse': nrmse, 'valid_row_cosine': cos}
        res['cases'].append(v)
        print(active, v, flush=True)
    args.output.write_text(json.dumps(res, indent=2) + '\n')
if __name__ == '__main__':
    main()

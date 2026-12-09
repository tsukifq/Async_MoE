import os
from pathlib import Path
from typing import Optional
import torch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

@cache_once
def _jit_silu_mul_quant_psum_module(
    quant_group_size: int,
    scale_ue8m0: bool,
    swizzle: bool,
    apply_swiglu_limit: bool,
    use_pdl: bool,
    round_bf16: bool,
    column_major_scales: bool,
    warp_row_map: bool,
):
    args = make_cpp_args(
        quant_group_size,
        scale_ue8m0,
        swizzle,
        use_pdl,
        apply_swiglu_limit,
        round_bf16,
        column_major_scales,
        warp_row_map,
    )
    fast_b = os.environ.get("ASYNCEP_FAST_B") == "1" and round_bf16 and warp_row_map and not use_pdl
    return load_jit(
        "v2_async_silu_quant_fast_b" if fast_b else "v2_async_silu_quant",
        *args,
        extra_include_paths=[str(Path(__file__).resolve().parents[4] / "kernels/jit/csrc/async_ffn")],
        cuda_files=["async_ffn/silu_and_mul_masked_post_quant.cuh"],
        cuda_wrappers=[("run", f"SiluAndMulPsumPostQuantKernel<{args}>::run")],
        extra_cuda_cflags=["-use_fast_math"] + (["-DASYNCEP_FAST_B"] if fast_b else []),
    )


def silu_and_mul_psum_post_quant(
    input: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    quant_group_size: int,
    expert_psum: torch.Tensor,
    expert_alignment: int = 128,
    scale_ue8m0: bool = False,
    transposed: bool = False,
    swiglu_limit: Optional[float] = None,
    swizzle: bool = False,
    use_pdl: bool = False,
    round_bf16: bool = False,
    column_major_scales: bool = False,
    warp_row_map: bool = False,
) -> None:
    """Activate only valid rows in an aligned expert prefix-sum layout.

    ``expert_psum[e]`` is the exclusive end of expert ``e``.  Its start is
    zero for the first expert and ``align(expert_psum[e - 1])`` afterwards.
    Padding rows remain untouched because psum-aware grouped GEMMs skip them.

    ``round_bf16`` preserves the BF16 intermediate of clamp + quantization.
    ``column_major_scales`` writes Float32 TMA scales directly, with strides
    ``(1, padded_rows)``; it cannot be combined with UE8M0 or ``transposed``.

    PDL stays disabled by default: the persistent CTA grid does not preserve
    the one-CTA-per-row dependency mapping used by the contiguous kernel.
    """

    apply_swiglu_limit = swiglu_limit is not None
    module = _jit_silu_mul_quant_psum_module(
        quant_group_size,
        scale_ue8m0,
        swizzle,
        apply_swiglu_limit,
        use_pdl,
        round_bf16,
        column_major_scales,
        warp_row_map,
    )
    module.run(
        input,
        output,
        output_scale,
        expert_psum,
        expert_alignment,
        transposed,
        float(swiglu_limit) if apply_swiglu_limit else 0.0,
    )

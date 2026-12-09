"""Epoch-owned metadata and per-source data-reader retirement certificates."""
import triton
import triton.language as tl

from .deepep_row_tasks import _acquire_generation, _acquire_generation_uniform


@triton.jit
def _snapshot_metadata(native_metadata, native_control, native_ready,
                       owned_metadata, owned_control, owned_ready,
                       generation_ptr, error,
                       META: tl.constexpr, WIDTH: tl.constexpr,
                       CONTROL_STRIDE: tl.constexpr, READY_STRIDE: tl.constexpr,
                       BLOCK: tl.constexpr):
    source = tl.program_id(0)
    generation = tl.load(generation_ptr)
    # A retired lane may already contain generation N+1. Never read it again
    # after this generation's private snapshot has been published.
    if _acquire_generation_uniform(owned_ready + source) != generation:
        if _acquire_generation_uniform(native_ready + source * READY_STRIDE) == generation:
            tokens = tl.load(native_control + source * CONTROL_STRIDE)
            if (tokens < 0) | (tokens > META):
                tl.atomic_or(error, 1)
            else:
                index = tl.arange(0, BLOCK)
                controls = tl.load(native_control + source * CONTROL_STRIDE + index,
                                   index < 34, other=0)
                tl.store(owned_control + source * 34 + index, controls, index < 34)
                for begin in range(tl.cdiv(tokens * WIDTH, BLOCK)):
                    offset = begin * BLOCK + index
                    values = tl.load(native_metadata + source * META * WIDTH + offset,
                                     offset < tokens * WIDTH, other=0)
                    tl.store(owned_metadata + source * META * WIDTH + offset, values,
                             offset < tokens * WIDTH)
                tl.debug_barrier()
                tl.inline_asm_elementwise(
                    "st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;",
                    constraints="=r,l,l", args=[owned_ready + source, generation],
                    dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _certify_source(owned_control, owned_ready, returned, ffn_done,
                    certificate, generation_ptr, error):
    sources = tl.arange(0, 8)
    generation = tl.load(generation_ptr)
    snapshots = _acquire_generation(owned_ready + sources)
    compute = _acquire_generation(ffn_done + sources)
    tokens = tl.load(owned_control + sources * 34, snapshots == generation, other=0)
    completed = tl.load(returned + sources, cache_modifier=".cg")
    expected = tl.where(tokens == 0, -1, tokens)
    done = (snapshots == generation) & (compute == generation) & (completed == expected)
    done &= tl.load(error) == 0
    previous = tl.load(certificate + sources)
    tags = tl.where(done, generation, previous).to(tl.int64)
    # This node depends on the entire native return scan. The release tag
    # therefore covers all CTA payload/metadata reads and header publication.
    tl.inline_asm_elementwise(
        "st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;",
        constraints="=r,l,l", args=[certificate + sources, tags],
        dtype=tl.int32, is_pure=False, pack=1)

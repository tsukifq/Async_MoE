"""Bounded one-thread CUDA device-node update, fused into the existing plan."""
import triton
import triton.language as tl


@tl.core.extern
def _updates_apply(address, count, _semantic=None):
    return tl.core.extern_elementwise('', '', [address, count],
        {(tl.uint64, tl.uint64): ('cudaGraphKernelNodeUpdatesApply', tl.int32)},
        is_pure=False, _semantic=_semantic)


@triton.jit
def _update_slot_nodes(templates, enabled, ready, COUNT: tl.constexpr = 5):
    # Cold eager warmup compiles the same specialization before handles exist.
    # The flag becomes1 only after all handles are copied and graphs uploaded.
    if tl.load(ready) != 0:
        tid = tl.inline_asm_elementwise('mov.u32 $0, %tid.x;', constraints='=r',
            args=[], dtype=tl.int32, is_pure=False, pack=1)
        if tid == 0:
            updates = (templates + enabled.to(tl.int32) * (COUNT * 40)).to(tl.uint64)
            status = _updates_apply(updates, tl.full((), COUNT, tl.uint64))
            if status != 0:
                tl.inline_asm_elementwise('trap; mov.u32 $0, 0;', constraints='=r',
                    args=[], dtype=tl.int32, is_pure=False, pack=1)
            # No programmatic launch trigger is issued by plan. Full kernel
            # completion orders the updates before its dependent pack node.
            tl.inline_asm_elementwise('membar.gl; mov.u32 $0, 0;', constraints='=r',
                args=[], dtype=tl.int32, is_pure=False, pack=1)

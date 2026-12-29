"""Compile representative Hopper planner specializations offline, without launching kernels.

Run from the checkout with python -m tools.check_planner and the reference
Torch / Triton environment. This checks compilation, not GPU execution.
"""

from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

from async_moe.profiles import PROFILES
from integrations.sglang.overlay.srt.layers.moe.deepep_row_multistream_plan import (
    _plan_slot_parallel as planner,
)
from integrations.sglang.overlay.srt.layers.moe.deepep_row_slot_reference import (
    required_slot_scratch,
)


def compile_slot(profile, experts, slot, *, empty=False):
    rows = required_slot_scratch(4096, "waterfill", num_experts=experts)
    constants = dict(
        PSUM_STRIDE=experts + 2,
        READY_STRIDE=1,
        NUM_SOURCES=profile.ranks,
        NUM_EXPERTS=experts,
        CAP_ROWS=rows // experts,
        LANE_CAPACITY=4096 * 6,
        SLOT=slot,
        FIXED_PAIR=-1,
        FINAL=slot == profile.ranks - 1,
        node_updates=None,
        node_updates_ready=None,
        UPDATE_EMPTY_NODES=empty,
        UPDATE_COUNT=6,
        NATIVE_ALIGNMENT=1,
        FIRST_ROWS=profile.first_rows,
        FIRST_WAIT_NS=profile.first_wait_us * 1000,
        wave_log=None,
        LOG_DEPTH=0,
    )
    if empty:
        del constants["node_updates"], constants["node_updates_ready"]
    wide = {"native_ready", "times", "history_times", "generation", "plan_seq"}
    signature = {
        name: "constexpr" if name in constants else "*i64" if name in wide else "*i32"
        for name in planner.arg_names
    }
    if empty:
        signature["node_updates"] = "*u8"
    source = ASTSource(planner, signature=signature, constexprs=constants)
    kernel = compile(source, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4})
    if not kernel.asm["cubin"]:
        raise RuntimeError("Triton returned an empty CUDA binary")
    return len(kernel.asm["cubin"])


if __name__ == "__main__":
    for profile in PROFILES.values():
        for width in (64,) if profile.ranks == 4 else (32, 34):
            for index in (0, 1, profile.ranks - 1):
                for empty in [False] if profile.ranks == 4 else [False, True]:
                    size = compile_slot(profile, width, index, empty=empty)
                    print(
                        f"{profile.name} experts={width} slot={index} empty={empty} cubin_bytes={size}"
                    )

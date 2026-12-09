"""Control-plane allocator and Triton cache-miss evidence for raw planning.

Installed on the first server-info query. No per-forward callback, file I/O, GPU
synchronization or allocator reset is added to the inference path. JIT hooks
only run when Triton's in-process compiled-kernel cache misses; a disk cache hit
still counts as such a miss and is labelled accordingly.
"""

import time

import torch
from sglang.srt.runtime_context import get_buffer


class PlannerDiagnostics:
    def __init__(self):
        from triton import knobs

        self.events = []
        self.pending = {}
        self.previous_pre = knobs.runtime.jit_cache_hook
        self.previous_post = knobs.runtime.jit_post_compile_hook
        knobs.runtime.jit_cache_hook = self.before_compile
        knobs.runtime.jit_post_compile_hook = self.after_compile

    def before_compile(self, **kwargs):
        previous = self.previous_pre(**kwargs) if self.previous_pre else None
        if not previous:
            fn = kwargs["fn"]
            key = (fn.module, fn.name, str(kwargs["key"]))
            self.pending[key] = (time.time_ns(), time.perf_counter_ns())
        return previous

    def after_compile(self, **kwargs):
        fn = kwargs["fn"]
        key = (fn.module, fn.name, str(kwargs["key"]))
        begin = self.pending.pop(key, None)
        if begin is not None:
            self.events.append(
                {
                    "module": fn.module,
                    "kernel": fn.name,
                    "begin_unix_ns": begin[0],
                    "end_unix_ns": time.time_ns(),
                    "compile_or_disk_load_ms": (time.perf_counter_ns() - begin[1])
                    / 1e6,
                    "constants": {
                        str(k): str(v)
                        for k, v in kwargs["compile"]["constants"].items()
                    },
                }
            )
        if self.previous_post:
            return self.previous_post(**kwargs)
        return None

    def snapshot(self):
        stats = torch.cuda.memory_stats()
        keys = (
            "num_alloc_retries",
            "num_ooms",
            "num_device_alloc",
            "num_device_free",
            "num_sync_all_streams",
            "allocated_bytes.all.current",
            "allocated_bytes.all.peak",
            "reserved_bytes.all.current",
            "reserved_bytes.all.peak",
            "inactive_split_bytes.all.current",
            "inactive_split_bytes.all.peak",
        )
        return {
            "cuda_device": torch.cuda.current_device(),
            "unix_ns": time.time_ns(),
            "allocator": {key: stats.get(key) for key in keys},
            "triton_memory_cache_misses": len(self.events),
            "triton_events": list(self.events),
            "pending_triton_compiles": len(self.pending),
            "scope": "Since first server-info query; Triton events include disk-cache loads, not necessarily compiler execution. Device alloc counters describe PyTorch allocator calls, not all CUDA allocations.",
        }


def snapshot():
    return get_buffer("async_planner_diagnostics", PlannerDiagnostics).snapshot()

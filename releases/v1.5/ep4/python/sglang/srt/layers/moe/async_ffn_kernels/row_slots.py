"""Cold-only compilation of the finite-slot notifier; no conditional graphs."""
from pathlib import Path
import hashlib
from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def row_slots_module():
    import deep_ep
    include = Path(deep_ep.__file__).resolve().parent / 'include'
    layout_sha = hashlib.sha256((include/'deep_ep/async_moe/streaming.cuh').read_bytes()).hexdigest()[:16]
    return load_jit('asyncep_row_slots_v3', layout_sha, cuda_files=['async_ffn/row_slots.cuh'],
        extra_include_paths=[str(include)], extra_ldflags=['-lcuda', '-pthread'],
        extra_cuda_cflags=['-Xcompiler=-pthread', '-DASYNCEP_RETURN_LAYOUT_SHA=0x'+layout_sha],
        cuda_wrappers=[(name, 'async_row_graph::SlotNotifications::' + name)
                       for name in ('create', 'reset', 'begin', 'wait_arrivals', 'wait_pair',
                                    'end', 'wait_queue', 'wait_idle', 'destroy')])

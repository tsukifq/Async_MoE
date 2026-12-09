"""Cold-only opt-in/upload for finite-slot CUDA13 device-updatable nodes."""
from sglang.jit_kernel.utils import cache_once, load_jit


@cache_once
def row_slot_nodes_module():
    return load_jit('asyncep_row_slot_nodes_v1',
                    cuda_files=['deepseek_v4/row_slot_nodes.cuh'],
                    extra_ldflags=['-lcuda'],
                    cuda_wrappers=[(name, 'async_row_slot_nodes::' + name)
                                   for name in ('configure', 'upload')])

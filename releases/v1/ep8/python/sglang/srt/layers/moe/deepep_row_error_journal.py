"""Diagnostic-only host-mapped error receipt, inactive without an explicit path.

The controller owns a shared file mapping and keeps it alive even if a device
assertion destroys the worker. No per-token observer or CUDA polling kernel is
introduced. The device writes only on an invariant failure.
"""
import ctypes
import mmap
import os
from pathlib import Path

import torch
from cuda.bindings import driver as cuda

_RESOURCES = {}
_ATTACHED = set()


def _checked(result):
    if result[0] != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"mapped error journal CUDA failure: {result}")
    return result[1:]


def attach(buffer):
    directory = os.getenv('ASYNCEP_ROW_ERROR_JOURNAL_DIR')
    if not directory:
        return
    if os.getenv('EP_STREAMING_TOKEN_NONRESIDENT') != '2':
        raise ValueError('error journal uses reserved words exclusive to diagnostic mode 2')
    ready = buffer.get_streaming_return_ready_seq()
    if ready.dtype != torch.int64 or ready.stride(0) != 8 or ready.numel() != 8:
        raise ValueError('unexpected native ReturnControl layout')
    signature = id(buffer), ready.data_ptr()
    if signature in _ATTACHED:
        return
    device = torch.cuda.current_device()
    path = Path(directory) / f'rank{device}.bin'
    key = device, str(path)
    if key not in _RESOURCES:
        file = path.open('r+b')
        if path.stat().st_size != 4096:
            raise ValueError('controller must preallocate one page per rank')
        mapping = mmap.mmap(file.fileno(), 4096, flags=mmap.MAP_SHARED,
                            prot=mmap.PROT_READ | mmap.PROT_WRITE)
        backing = ctypes.c_char.from_buffer(mapping)
        address = ctypes.addressof(backing)
        _checked(cuda.cuMemHostRegister(address, 4096, cuda.CU_MEMHOSTREGISTER_DEVICEMAP))
        pointer, = _checked(cuda.cuMemHostGetDevicePointer(address, 0))
        _RESOURCES[key] = file, mapping, backing, pointer
    pointer = _RESOURCES[key][-1]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    # The public ready view starts at ReturnControl[0].return_done_seq (word1).
    # ReturnControl is eight u64 words. Control2 reserved0/1 are unused by the
    # mode2 packet/EOS counters, which exclusively use control0/1 reserved1.
    slot = ready.data_ptr() + 2 * ready.stride(0) * ready.element_size()
    _checked(cuda.cuStreamWriteValue64(stream, cuda.CUdeviceptr(slot + 5 * 8), 0, 0))
    _checked(cuda.cuStreamWriteValue64(stream, cuda.CUdeviceptr(slot + 6 * 8), int(pointer), 0))
    _ATTACHED.add(signature)


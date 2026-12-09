"""Default-off own-source payload-ready dependency for the EP8 experiment.

The native doorbell is published after payload/metadata stores. It does not
represent the copy kernel's exit, nor does it change the source planner.
"""
import os

from cuda.bindings import driver as cuda
import torch


def enabled():
    value = os.getenv('SGLANG_DEEPEP_STREAMING_OWN_COPY_FIRST', '0')
    if value not in ('0', '1'):
        raise ValueError('OWN_COPY_FIRST must be 0 or 1')
    return value == '1'


def enqueue(dispatch, stream):
    buffer = dispatch.buffer
    if buffer.num_scaleout_ranks != 1 or buffer.num_scaleup_ranks != 8:
        raise ValueError('Own-copy experiment requires one EP8 scale-up domain')
    source = buffer.scaleup_rank_idx
    ready = dispatch.pack_done_seq
    if (not 0 <= source < 8 or ready.ndim != 1 or ready.numel() != 8
            or ready.dtype != torch.int64 or not ready.is_cuda
            or ready.element_size() != 8 or ready.stride(0) < 1
            or dispatch.generation <= 0):
        raise ValueError('Invalid own-source copy generation/address')
    # Empty local input has no payload competing with FFN. Do not delay useful
    # remote-source rows behind an empty lane's metadata/previous-epoch drain.
    if dispatch.source_topk_idx.size(0) == 0:
        return False
    address = ready.data_ptr() + source * ready.stride(0) * ready.element_size()
    result = cuda.cuStreamWaitValue64(
        cuda.CUstream(stream.cuda_stream), cuda.CUdeviceptr(address),
        dispatch.generation,
        int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ))
    if result[0] != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'Own-source copy stream wait failed: {result[0]}')
    return True

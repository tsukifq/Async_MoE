"""Process-lifetime private stream sets, leased only through drained pools.

The physical streams remain alive for PyTorch allocator record_stream events.
Sets are reused after drain; they do not grow with layers or forward count.
"""
import threading

import torch
from cuda.bindings import driver as cuda

_LOCK = threading.Lock()
_SETS = {}


class StreamLease:
    def __init__(self, entry):
        self._entry = entry
        self.streams = entry['streams']
        self.closed = False

    def release_after_drain(self):
        with _LOCK:
            if not self.closed:
                self._entry['leased'] = False
                self.closed = True


def lease_streams(device, count=12):
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    with _LOCK, torch.cuda.device(index):
        entries = _SETS.setdefault((index, count), [])
        for entry in entries:
            if not entry['leased']:
                entry['leased'] = True
                return StreamLease(entry)
        handles, streams = [], []
        for _ in range(count):
            status, handle = cuda.cuStreamCreate(int(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING))
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError('private event stream creation failed: ' + str(status))
            handles.append(handle)
            streams.append(torch.cuda.ExternalStream(int(handle), device=index))
        entry = dict(handles=tuple(handles), streams=tuple(streams), leased=True)
        entries.append(entry)
        return StreamLease(entry)


def stats():
    with _LOCK:
        return dict(physical_streams=sum(key[1] * len(entries) for key, entries in _SETS.items()),
                    stream_sets=sum(len(entries) for entries in _SETS.values()),
                    leased_sets=sum(entry['leased'] for entries in _SETS.values() for entry in entries))

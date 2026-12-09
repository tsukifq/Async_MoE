"""Four full-capacity FFN scratch owners, shared by three control banks."""
from dataclasses import dataclass
import torch
from .deepep_row_event_streams import lease_streams
from .deepep_row_multistream_reference import SCRATCH_FIELDS, SCRATCH_VIEWS, scratch_bytes


class FFNScratch:
    def __init__(self, rows, device):
        self.rows, self.device = rows, torch.device(device)
        self.x = torch.empty((rows, 4096), dtype=torch.float8_e4m3fn, device=self.device)
        self.scales_storage = torch.empty((32, rows), dtype=torch.float32, device=self.device)
        self.scales = self.scales_storage.t()
        self.gate = torch.empty((rows, 4096), dtype=torch.bfloat16, device=self.device)
        self.down = torch.empty((rows, 2048), dtype=torch.float8_e4m3fn, device=self.device)
        self.down_scales_storage = torch.empty((16, rows), dtype=torch.float32, device=self.device)
        self.down_scales = self.down_scales_storage.t()
        self.result = torch.empty((rows, 4096), dtype=torch.bfloat16, device=self.device)

    def bind(self, owner, *, rows, device, hidden=4096, intermediate=2048):
        if (rows, torch.device(device), hidden, intermediate) != (self.rows, self.device, 4096, 2048):
            raise ValueError('shared scratch capacity/device cannot change')
        for name in SCRATCH_FIELDS + SCRATCH_VIEWS:
            setattr(owner, name, getattr(self, name))


@dataclass
class ComputeContext:
    index: int
    stream: object
    scratch: FFNScratch


class SharedSlotContexts:
    def __init__(self, config, device):
        self.lease = lease_streams(device, count=4)
        self.contexts = tuple(ComputeContext(i, stream, FFNScratch(config.batch_capacity, device))
                              for i, stream in enumerate(self.lease.streams))
        if len({c.stream.cuda_stream for c in self.contexts}) != 4:
            raise ValueError('four physically distinct compute streams required')
        self.initialized = torch.cuda.Event()
        self.initialized.record(torch.cuda.current_stream(device))
        self.scratch_bytes = 4 * scratch_bytes(config.batch_capacity)
        self.closed = False

    def drain_for_cold(self):
        for context in self.contexts:
            context.stream.synchronize()

    def close_after_drain(self):
        if not self.closed:
            self.drain_for_cold()
            self.lease.release_after_drain()
            self.closed = True

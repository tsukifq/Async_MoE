"""Four full-capacity FFN scratch owners, shared by three control banks."""
from dataclasses import dataclass
from math import prod
import os

import torch
from .deepep_row_event_streams import lease_streams
from .deepep_row_multistream_reference import SCRATCH_FIELDS, SCRATCH_VIEWS, scratch_bytes


class FFNScratch:
    def __init__(self, rows, device, *, reuse=False, gate_storage=None):
        self.rows, self.device = rows, torch.device(device)
        self.storage = None
        if reuse:
            x_bytes = rows * 4096
            gate_bytes = rows * 4096 * 2 if gate_storage is None else 0
            scale_bytes = rows * 32 * 4
            self.storage = torch.empty((x_bytes + gate_bytes + scale_bytes,),
                                       dtype=torch.uint8, device=self.device)
            # Keep each region TMA-aligned, including the column-major scales.
            self.x = self.storage[:x_bytes].view(torch.float8_e4m3fn).view(rows, 4096)
            self.gate = (gate_storage if gate_storage is not None else
                         self.storage[x_bytes:x_bytes + gate_bytes].view(torch.bfloat16).view(rows, 4096))
            self.scales_storage = self.storage[x_bytes + gate_bytes:].view(torch.float32).view(32, rows)
        else:
            self.x = torch.empty((rows, 4096), dtype=torch.float8_e4m3fn, device=self.device)
            self.gate = torch.empty((rows, 4096), dtype=torch.bfloat16, device=self.device)
            self.scales_storage = torch.empty((32, rows), dtype=torch.float32, device=self.device)
        self.scales = self.scales_storage.t()
        if reuse:
            # W13 consumes x/scales before activation writes down/down_scales.
            # Activation finishes reading gate before W2 writes the result.
            self.down = self.x.view(-1)[: rows * 2048].view(rows, 2048)
            self.down_scales_storage = self.scales_storage[:16]
            self.result = self.gate
        else:
            self.down = torch.empty((rows, 2048), dtype=torch.float8_e4m3fn, device=self.device)
            self.down_scales_storage = torch.empty((16, rows), dtype=torch.float32, device=self.device)
            self.result = torch.empty((rows, 4096), dtype=torch.bfloat16, device=self.device)
        self.down_scales = self.down_scales_storage.t()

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
    def __init__(self, config, device, *, num_sources=4):
        self.lease = lease_streams(device, count=4)
        self.reuse_scratch = os.getenv("SGLANG_DEEPEP_STREAMING_ROW_REUSE_SCRATCH", "0") == "1"
        self.concurrent_ffn = os.getenv("ASYNCEP_FFN_MULTISTREAM") == "1"
        if self.concurrent_ffn:
            self.reuse_scratch = False
        scratch = FFNScratch(config.batch_capacity, device, reuse=True) if self.reuse_scratch else None
        count = int(os.environ["SGLANG_DEEPEP_STREAMING_ROW_SLOT_STREAMS"]) if self.concurrent_ffn else 4
        if count not in (2, 4):
            raise ValueError("two or four distinct FFN streams required")
        self.slot_output = None
        self.reader_done = None
        if os.getenv("EP_STREAMING_SLOT_SCATTER") == "mapped":
            if not self.concurrent_ffn:
                raise ValueError("mapped return requires independent FFN contexts")
            # One arena across all three banks. Each slot reuses its own W13 gate for W2; attention cannot borrow it.
            self.slot_output = torch.empty((num_sources, config.batch_capacity, 4096),
                                           dtype=torch.bfloat16, device=device)
            self.reader_done = torch.cuda.Event()
            self.reader_done.record(torch.cuda.current_stream(device))
        self.contexts = tuple(
            ComputeContext(i, stream, scratch if scratch is not None else FFNScratch(
                config.batch_capacity, device, reuse=self.concurrent_ffn,
                gate_storage=self.slot_output[i] if self.slot_output is not None else None))
            for i, stream in enumerate(self.lease.streams[:count])
        )
        self.can_lend_attention = self.reuse_scratch or self.concurrent_ffn
        self.scratch_done = torch.cuda.Event() if self.can_lend_attention else None
        if self.concurrent_ffn:
            self.scratch_done.record(torch.cuda.current_stream(device))
        self.attention_view = None
        self.raw_q_view = None
        self.holds_sparse_output = False
        self.uses_raw_q = (self.concurrent_ffn and
                           os.getenv("SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK") == "4096")
        self.raw_q_done = torch.cuda.Event() if self.uses_raw_q else None
        if self.uses_raw_q:
            self.raw_q_done.record(torch.cuda.current_stream(device))
        if len({c.stream.cuda_stream for c in self.contexts}) != count:
            raise ValueError('four physically distinct compute streams required')
        self.initialized = torch.cuda.Event()
        self.initialized.record(torch.cuda.current_stream(device))
        if scratch is None:
            self.scratch_bytes = (sum(c.scratch.storage.numel() for c in self.contexts)
                                  if self.concurrent_ffn else 4 * scratch_bytes(config.batch_capacity))
        else:
            self.scratch_done.record(torch.cuda.current_stream(device))
            self.scratch_bytes = sum(t.numel() * t.element_size()
                                     for t in (scratch.x, scratch.scales_storage, scratch.gate))
        if self.slot_output is not None:
            self.scratch_bytes += self.slot_output.nbytes
        self.closed = False

    def acquire_attention(self, shape, dtype):
        if not self.can_lend_attention or dtype != torch.bfloat16:
            return None
        storage = self.contexts[0].scratch.storage
        size = prod(shape) * 2
        if size > storage.numel() or self.attention_view is not None:
            return None
        torch.cuda.current_stream(storage.device).wait_event(self.scratch_done)
        self.attention_view = storage[:size].view(dtype).view(shape)
        return self.attention_view

    def release_attention(self, q):
        if q is not self.attention_view:
            return
        self.scratch_done.record(torch.cuda.current_stream(q.device))
        self.attention_view = None

    def borrow_raw_q(self, shape, dtype):
        if not self.uses_raw_q or self.raw_q_view is not None or dtype != torch.bfloat16:
            return None
        storage = self.contexts[1].scratch.storage
        size = prod(shape) * 2
        if size > storage.numel():
            return None
        current = torch.cuda.current_stream(storage.device)
        current.wait_event(self.raw_q_done)
        self.raw_q_view = storage[:size].view(dtype).view(shape)
        return self.raw_q_view

    def release_raw_q(self):
        self.raw_q_done.record(torch.cuda.current_stream(self.raw_q_view.device))
        self.raw_q_view = None

    def drain_for_cold(self):
        if self.reader_done is not None:
            self.reader_done.synchronize()
        for context in self.contexts:
            context.stream.synchronize()

    def close_after_drain(self):
        if not self.closed:
            self.drain_for_cold()
            self.lease.release_after_drain()
            self.closed = True

"""Receiver-local EP8 planner diagnostics for isolated SGLang builds."""

import os
from pathlib import Path

import numpy as np

# One 16 MiB ring for all three banks on this rank. Every dispatch owns a
# different row until an idle cache flush drains and resets the ring.
DEPTH = 32768


class Recorder:
    def __init__(self):
        self.device_log = None
        self.host = []
        self.generation = 0

    def buffer(self, device):
        import torch

        if self.device_log is None:
            out = os.environ.get("ASYNC_MOE_WAVE_DIR")
            if not out or not Path(out).is_dir():
                raise ValueError("Set ASYNC_MOE_WAVE_DIR to a new local directory")
            self.directory = Path(out)
            self.device_log = torch.zeros((DEPTH, 8, 8), dtype=torch.int64, device=device)
        if self.device_log.device != device:
            raise ValueError("Use one EP8 receiver per process")
        return self.device_log

    def record(self, dispatch, row):
        tag = dispatch.generation
        if tag != self.generation + 1 or len(self.host) >= DEPTH:
            raise ValueError("Missing generation or full EP8 ring. Flush between shorter passes")
        graphs, eager, *second = row.slot_budget or (8, 6)
        self.host.append(
            (
                tag,
                dispatch.buffer.scaleup_rank_idx,
                dispatch.source_topk_idx.size(0),
                int(dispatch.single_slot is not None),
                graphs,
                eager,
                row.first_gate,
                second[0] if second else 0,
            )
        )
        self.generation = tag

    def flush(self):
        """Called only at an idle cache flush, never between MoE layers."""
        if not self.host:
            return
        import torch

        from . import ep8_second_gate

        log = self.device_log
        torch.cuda.synchronize(log.device)
        meta = np.asarray(self.host, dtype=np.int64)
        tags = meta[:, 0]
        waves = log.cpu().numpy()[tags % DEPTH]
        if ((waves[:, :, 0] != 0) & (waves[:, :, 0] != tags[:, None])).any():
            raise ValueError("EP8 generation overwritten")
        target = self.directory / f"ep8-{tags[0]:07d}-r{meta[0, 1]}.npz"
        with target.open("xb") as f:
            np.savez_compressed(
                f,
                meta=meta,
                waves=waves,
                delta=ep8_second_gate.NOTICE_DELTA,
                fresh=getattr(ep8_second_gate, "FRESH_NOTICE", False),
            )
        self.host.clear()
        log.zero_()
        torch.cuda.synchronize(log.device)


recorder = Recorder()

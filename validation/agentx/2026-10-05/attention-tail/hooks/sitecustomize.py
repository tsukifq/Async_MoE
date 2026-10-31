"""Opt-in request-to-DP NVTX tags; loaded only by diagnostic services."""
import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time


def install(module):
    import torch

    original = module.Scheduler.run_batch
    directory = Path(os.environ["ASYNCEP_REQUEST_TRACE_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    stream = None

    @functools.wraps(original)
    def run_batch(self, batch, *args, **kwargs):
        nonlocal stream
        if stream is None:
            stream = (directory / f"scheduler-{os.getpid()}.jsonl").open("a", buffering=1)
        # All fields are existing host metadata. No device readback or sync.
        record = dict(kind="asyncep_request_batch", pid=os.getpid(), dp=self.ps.dp_rank,
                      forward=self.forward_ct + 1, mode=str(batch.forward_mode),
                      mode_name=batch.forward_mode.name,
                      global_tokens=batch.global_num_tokens,
                      rids=[r.rid for r in batch.reqs],
                      extend_lens=batch.extend_lens,
                      prefix_lens=[len(r.prefix_indices) for r in batch.reqs],
                      input_lens=[len(r.origin_input_ids) for r in batch.reqs],
                      host_monotonic_ns=time.monotonic_ns())
        text = json.dumps(record, separators=(",", ":"))
        stream.write(text + "\n")
        torch.cuda.nvtx.range_push(text)
        try:
            return original(self, batch, *args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    module.Scheduler.run_batch = run_batch


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        install(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != "sglang.srt.managers.scheduler":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None:
            spec.loader = Loader(spec.loader)
        return spec


if os.environ.get("ASYNCEP_REQUEST_TRACE_DIR"):
    sys.meta_path.insert(0, Finder())

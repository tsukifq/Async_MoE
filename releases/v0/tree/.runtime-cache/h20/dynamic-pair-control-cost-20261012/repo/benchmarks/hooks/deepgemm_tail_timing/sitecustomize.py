"""Record SGLang's existing DeviceTimer intervals with CPU batch identities.

Timing runs have no Nsight, torch profiler, NVTX, row hook, tensor readback or
extra CUDA event. SGLANG_ENABLE_METRICS_DEVICE_TIMER enables the same native
forward events for every arm. Reading elapsed time happens only after query.
"""
from contextvars import ContextVar
import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys

ACTIVE = ContextVar('tailfetch_timing_batch', default=None)
STREAM = None


def install_scheduler(module):
    original = module.Scheduler.run_batch
    @functools.wraps(original)
    def run(self, batch, *args, **kwargs):
        meta = dict(dp=self.ps.dp_rank, forward=self.forward_ct+1,
                    mode=batch.forward_mode.name, rids=[r.rid for r in batch.reqs],
                    global_tokens=batch.global_num_tokens,
                    extend_lens=batch.extend_lens,
                    prefix_lens=[len(r.prefix_indices) for r in batch.reqs])
        token = ACTIVE.set(meta)
        try: return original(self, batch, *args, **kwargs)
        finally: ACTIVE.reset(token)
    module.Scheduler.run_batch = run


def install_timer(module):
    end = module._TimingInterval.end
    elapsed = module._TimingInterval.elapsed_time
    def with_identity(self, metadata):
        self.tailfetch_meta = ACTIVE.get()
        return end(self, metadata)
    def record_elapsed(self):
        global STREAM
        value = elapsed(self)
        meta = getattr(self, 'tailfetch_meta', None)
        if meta is not None:
            if STREAM is None:
                directory = Path(os.environ['ASYNCEP_FORWARD_TIMING_DIR'])
                directory.mkdir(parents=True, exist_ok=True)
                STREAM = (directory/f'forward-dp{meta["dp"]}-pid{os.getpid()}.jsonl').open('a', buffering=1)
            STREAM.write(json.dumps(dict(meta, gpu_ms=value, category=self.metadata.get('category')),
                                    separators=(',', ':'))+'\n')
            if any(r.startswith('timer-drain/') for r in meta['rids']):
                import torch
                statistics=torch.cuda.memory_stats()
                p=Path(os.environ['ASYNCEP_DG_RECEIPT_DIR'])/f'allocator-dp{meta["dp"]}.jsonl'
                with p.open('a') as f:f.write(json.dumps(dict(rids=meta['rids'],stats=statistics))+'\n')
        return value
    module._TimingInterval.end = with_identity
    module._TimingInterval.elapsed_time = record_elapsed


def install_backend(module):
    original=module.update_deep_gemm_config
    @functools.wraps(original)
    def initialized(*args,**kwargs):
        result=original(*args,**kwargs)
        import deep_gemm
        import torch
        import hashlib
        directory=Path(os.environ['ASYNCEP_DG_RECEIPT_DIR'])
        directory.mkdir(parents=True,exist_ok=True)
        value=dict(pid=os.getpid(),device_index=torch.cuda.current_device(),alignment=deep_gemm.get_mk_alignment_for_contiguous_layout(),
            SMs=deep_gemm.get_num_sms(),PDL=deep_gemm.get_pdl(),tc_util=deep_gemm.get_tc_util(),
            extension=deep_gemm._C.__file__,
            extension_sha256=hashlib.sha256(Path(deep_gemm._C.__file__).read_bytes()).hexdigest())
        (directory/f'startup-{os.getpid()}.json').write_text(json.dumps(value))
        return result
    module.update_deep_gemm_config=initialized


INSTALL = {'sglang.srt.managers.scheduler': install_scheduler,
           'sglang.srt.utils.device_timer': install_timer,
           'sglang.srt.layers.deep_gemm_wrapper.entrypoint':install_backend}


class Loader(importlib.abc.Loader):
    def __init__(self, original, install): self.original, self.install = original, install
    def create_module(self, spec): return self.original.create_module(spec)
    def exec_module(self, module): self.original.exec_module(module); self.install(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in INSTALL: return
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None: spec.loader = Loader(spec.loader, INSTALL[fullname])
        return spec


if os.environ.get('ASYNCEP_FORWARD_TIMING_DIR'): sys.meta_path.insert(0, Finder())

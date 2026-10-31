"""Opt-in diagnostic metadata, no CUDA events, GPU sync or tensor readbacks.

Prepend this directory to PYTHONPATH and set ASYNCEP_REQUEST_TRACE_DIR only
for a profiled service. Every timestamp used for GPU analysis comes from
Nsight launch correlation; these host NVTX tags provide identities.
"""
from contextvars import ContextVar
import functools
import importlib.abc
import importlib.machinery
import inspect
import json
import os
from pathlib import Path
import sys
import time

ACTIVE=ContextVar('chain_batch',default=None)


def text(value):
    return json.dumps(value,separators=(',',':'))


def install_scheduler(module):
    import torch
    original=module.Scheduler.run_batch
    directory=Path(os.environ['ASYNCEP_REQUEST_TRACE_DIR'])
    directory.mkdir(parents=True,exist_ok=True)
    stream=None
    @functools.wraps(original)
    def run_batch(self,batch,*args,**kwargs):
        nonlocal stream
        if stream is None:
            stream=(directory/f'scheduler-{os.getpid()}.jsonl').open('a',buffering=1)
        record=dict(kind='asyncep_request_batch',pid=os.getpid(),dp=self.ps.dp_rank,
            forward=self.forward_ct+1,mode=str(batch.forward_mode),mode_name=batch.forward_mode.name,
            global_tokens=batch.global_num_tokens,rids=[r.rid for r in batch.reqs],
            extend_lens=batch.extend_lens,prefix_lens=[len(r.prefix_indices) for r in batch.reqs],
            input_lens=[len(r.origin_input_ids) for r in batch.reqs],host_monotonic_ns=time.monotonic_ns())
        stream.write(text(record)+'\n');token=ACTIVE.set(record)
        torch.cuda.nvtx.range_push(text(record))
        try:return original(self,batch,*args,**kwargs)
        finally:
            torch.cuda.nvtx.range_pop();ACTIVE.reset(token)
    module.Scheduler.run_batch=run_batch


def install_waves(module):
    import torch
    original=module._launch_streaming_moe_waves
    signature=inspect.signature(original)
    @functools.wraps(original)
    def waves(*args,**kwargs):
        bound=signature.bind(*args,**kwargs)
        compute=bound.arguments['wave_compute']
        dispatch=bound.arguments['dispatch']
        @functools.wraps(compute)
        def tagged_compute(start,stop,*rest,**kw):
            tag=dict(kind='asyncep_chain_group',sources=list(range(start,stop)),
                group_id=start,generation=dispatch.generation)
            torch.cuda.nvtx.range_push(text(tag))
            try:return compute(start,stop,*rest,**kw)
            finally:torch.cuda.nvtx.range_pop()
        bound.arguments['wave_compute']=tagged_compute
        return original(*bound.args,**bound.kwargs)
    module._launch_streaming_moe_waves=waves


def install_elastic(module):
    import torch
    cls=module.ElasticBuffer
    for name in ('streaming_combine_return','streaming_combine_return_merged'):
        original=getattr(cls,name)
        signature=inspect.signature(original)
        def make(original,signature):
            @functools.wraps(original)
            def tagged(self,*args,**kwargs):
                bound=signature.bind(self,*args,**kwargs)
                tag=dict(kind='asyncep_chain_return',source=bound.arguments['source_rank'],
                    generation=bound.arguments['generation'])
                torch.cuda.nvtx.range_push(text(tag))
                try:return original(self,*args,**kwargs)
                finally:torch.cuda.nvtx.range_pop()
            return tagged
        setattr(cls,name,make(original,signature))
    original=cls.dispatch
    @functools.wraps(original)
    def dispatch(self,*args,**kwargs):
        stats=getattr(self.runtime,'get_streaming_slot_wait_stats',None)
        before=list(stats()) if stats else None
        result=original(self,*args,**kwargs)
        after=list(stats()) if stats else None
        tag=dict(kind='asyncep_chain_dispatch_meta',generation=self.get_streaming_generation(),
            credit_waits_delta=after[0]-before[0] if stats else None,
            shape_waits_delta=after[1]-before[1] if stats else None,
            max_queued=after[2] if stats else None,queued=after[3] if stats else None)
        torch.cuda.nvtx.mark(text(tag))
        return result
    cls.dispatch=dispatch


INSTALLERS={'sglang.srt.managers.scheduler':install_scheduler,
    'sglang.srt.layers.moe.deepep_streaming':install_waves,
    'deep_ep.buffers.elastic':install_elastic}


class Loader(importlib.abc.Loader):
    def __init__(self,original,install):self.original,self.install=original,install
    def create_module(self,spec):return self.original.create_module(spec)
    def exec_module(self,module):
        self.original.exec_module(module);self.install(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname not in INSTALLERS:return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is not None:spec.loader=Loader(spec.loader,INSTALLERS[fullname])
        return spec


if os.environ.get('ASYNCEP_REQUEST_TRACE_DIR'):
    sys.meta_path.insert(0,Finder())

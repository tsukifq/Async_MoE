"""Unchanged native DeviceTimer plus one cold receipt, then native MoE path."""
import functools
import importlib.abc
import json
import os
from pathlib import Path
import runpy
import sys
from asyncep_clock import identity as clock_identity

BASE=Path(__file__).resolve().parents[2]
# The environment is captured before importing Torch or creating a CUDA context.
directory=Path(os.environ['ASYNCEP_DG_RECEIPT_DIR']); directory.mkdir(parents=True,exist_ok=True)
(directory/f'pre-context-{os.getpid()}.json').write_text(json.dumps(dict(pid=os.getpid(),
    CUDA_DEVICE_MAX_CONNECTIONS=os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS'),
    **clock_identity())))
runpy.run_path(str(Path(__file__).resolve().parents[1]/'native_timing.py'),run_name='_stage7_native_timer')


def install(module):
    original=module.FusedMoE._run_deepep_streaming_dispatch
    @functools.wraps(original)
    def run(self,dispatch,*args,**kwargs):
        result=original(self,dispatch,*args,**kwargs)
        import deep_ep
        import torch.distributed as dist
        from sglang.srt.layers.moe import deepep_row_service as service
        from finalize_cold_receipt import snapshot
        value=snapshot(dispatch,rank=dist.get_rank(),service=service,native_path=deep_ep._C.__file__,candidate=os.environ['ASYNCEP_FFN_FINALIZE_CANDIDATE'])
        path=Path(os.environ['ASYNCEP_DG_RECEIPT_DIR'])/f'cold-rank{value["rank"]}-pid{os.getpid()}.json'
        with path.open('x')as receipt:receipt.write(json.dumps(value)+'\n')
        print('ASYNC_FFN_FINALIZE_COLD_RECEIPT '+json.dumps(value),flush=True)
        module.FusedMoE._run_deepep_streaming_dispatch=original
        return result
    module.FusedMoE._run_deepep_streaming_dispatch=run


class Loader(importlib.abc.Loader):
    def __init__(self,previous):self.previous=previous
    def create_module(self,spec):return self.previous.create_module(spec)
    def exec_module(self,module):self.previous.exec_module(module);install(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname!='sglang.srt.layers.moe.fused_moe_triton.layer':return None
        after=False
        for finder in tuple(sys.meta_path):
            if finder is self:after=True;continue
            if after and hasattr(finder,'find_spec'):
                spec=finder.find_spec(fullname,path,target)
                if spec is not None:
                    if spec.loader:spec.loader=Loader(spec.loader)
                    return spec
        return None


if os.environ.get('ASYNCEP_FFN_FINALIZE_CANDIDATE') in ('FG','L2-4s'):
    sys.meta_path.insert(0,Finder())

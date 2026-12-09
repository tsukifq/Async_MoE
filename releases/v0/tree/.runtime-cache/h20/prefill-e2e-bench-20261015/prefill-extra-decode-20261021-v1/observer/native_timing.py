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
import time
import runpy
clock_identity=runpy.run_path(str(Path(__file__).resolve().parent/'model_hook/asyncep_clock.py'))['identity']

ACTIVE = ContextVar('tailfetch_timing_batch', default=None)
STREAM = None
NATIVE_RECORDED = False


def record_native_binary():
    global NATIVE_RECORDED
    if NATIVE_RECORDED:return
    package=sys.modules.get('deep_ep');extension=getattr(package,'_C',None)
    if extension is None:return
    import hashlib
    path=Path(extension.__file__);init=Path(package.__file__)
    value=dict(pid=os.getpid(),path=str(path),SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),
        package=str(init),package_SHA256=hashlib.sha256(init.read_bytes()).hexdigest())
    directory=Path(os.environ['ASYNCEP_DG_RECEIPT_DIR'])
    with (directory/f'deep-ep-pid{os.getpid()}.json').open('x')as stream:stream.write(json.dumps(value)+'\n')
    NATIVE_RECORDED=True


def context_lengths(batch):
    if batch.forward_mode.name in ('EXTEND','MIXED'):
        if batch.prefix_lens is None or batch.extend_lens is None:
            raise ValueError('missing frozen extend batch lengths')
        if len(batch.prefix_lens)!=len(batch.reqs)or len(batch.extend_lens)!=len(batch.reqs):
            raise ValueError('batch request/context length mismatch')
        return [p+e for p,e in zip(batch.prefix_lens,batch.extend_lens)]
    if batch.forward_mode.name=='IDLE':return []
    return [len(r.origin_input_ids)+len(r.output_ids)for r in batch.reqs]


def install_scheduler(module):
    import hashlib
    from sglang.srt.managers import output_budget, schedule_batch
    paths = [module.__file__, schedule_batch.__file__, output_budget.__file__]
    directory = Path(os.environ["ASYNCEP_DG_RECEIPT_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    (directory/f"protocol-loaded-{os.getpid()}.json").write_text(json.dumps(dict(
        pid=os.getpid(), modules={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths})))
    original = module.Scheduler.run_batch
    @functools.wraps(original)
    def run(self, batch, *args, **kwargs):
        meta = dict(run_batch_entry_ns=time.monotonic_ns(),
                    context_lens=context_lengths(batch),
                    full_prompt_lens=[len(r.origin_input_ids)for r in batch.reqs],
                    dp=self.ps.dp_rank,pid=os.getpid(),forward=self.forward_ct+1,
                    mode=batch.forward_mode.name, rids=[r.rid for r in batch.reqs],
                    global_tokens=list(batch.global_num_tokens)if batch.global_num_tokens is not None else None,
                    extend_lens=list(batch.extend_lens)if batch.extend_lens is not None else None,
                    prefix_lens=list(batch.prefix_lens)if batch.prefix_lens is not None else [],
                    decoding_rids=[r.rid for r in (batch.decoding_reqs or [])],
                    intermediate_rid=batch.chunked_req.rid if batch.chunked_req else None,
                    output_budgets=[dict(rid=r.rid, limit=r.sampling_params.max_new_tokens,
                        observed=len(r.output_ids), pending=r.pending_output_tokens) for r in batch.reqs])
        token = ACTIVE.set(meta)
        try:
            result=original(self,batch,*args,**kwargs)
            record_native_binary()
            return result
        finally:ACTIVE.reset(token)
    module.Scheduler.run_batch = run
    if os.environ.get("ASYNCEP_PROTOCOL_JOURNAL_DIR"):
        process = module.Scheduler.process_batch_result
        @functools.wraps(process)
        def processed(self, batch, result):
            requests = tuple(batch.reqs)
            value = process(self, batch, result)
            journal = Path(os.environ["ASYNCEP_PROTOCOL_JOURNAL_DIR"])
            journal.mkdir(parents=True, exist_ok=True)
            with (journal/f"results-dp{self.ps.dp_rank}.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(forward=batch.forward_iter, time_ns=time.monotonic_ns(),
                    requests=[dict(rid=r.rid, outputs=list(r.output_ids),
                        pending=r.pending_output_tokens, finished=r.finished(),
                        req_pool_idx=r.req_pool_idx, aborted=r.to_finish is not None)
                        for r in requests]))+"\n")
            return value
        module.Scheduler.process_batch_result = processed
    get_state=module.Scheduler.get_internal_state
    @functools.wraps(get_state)
    def state(self,*args,**kwargs):
        result=get_state(self,*args,**kwargs)
        result.internal_state['async_ffn_clock']=dict(dp=self.ps.dp_rank,pid=os.getpid(),
            monotonic_ns=time.monotonic_ns(),identity=clock_identity())
        return result
    module.Scheduler.get_internal_state=state


def install_timer(module):
    create = module._TimingInterval.create
    def with_begin_bound():
        before = time.monotonic_ns()
        interval = create()
        interval.host_begin_lower_ns = before
        return interval
    module._TimingInterval.create = staticmethod(with_begin_bound)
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
            STREAM.write(json.dumps(dict(meta, gpu_ms=value, category=self.metadata.get('category'),
                                    host_begin_lower_ns=self.host_begin_lower_ns,
                                    host_end_upper_ns=time.monotonic_ns()),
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
            CUDA_DEVICE_MAX_CONNECTIONS=os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS'),
            **clock_identity(),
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

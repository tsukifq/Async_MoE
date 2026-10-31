"""Default-off, asynchronous preallocated expert-row diagnostics (no NVTX)."""
import atexit
import base64
import ctypes
from contextvars import ContextVar
import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

ACTIVE=ContextVar('expert_row_forward',default=None)
RECORDER=None


def make_histogram():
    import triton
    import triton.language as tl
    @triton.jit
    def histogram(ids,out,N:tl.constexpr,B:tl.constexpr):
        i=tl.arange(0,B)
        values=tl.load(ids+i,i<N,other=-1).to(tl.int32)
        counts=tl.histogram(values,256,mask=(i<N)&(values>=0)&(values<256))
        tl.store(out+tl.arange(0,256),counts)
    return histogram


class Recorder:
    def __init__(self,dp):
        import torch
        self.torch=torch;self.device=torch.cuda.current_device();self.dp=dp
        self.path=Path(os.environ['ASYNCEP_EXPERT_ROWS_DIR']);self.path.mkdir(parents=True,exist_ok=True)
        self.slots=int(os.environ.get('ASYNCEP_EXPERT_ROWS_SLOTS','64'))
        self.gpu=torch.empty((self.slots,43,256),device='cuda',dtype=torch.int32)
        self.host=torch.empty((self.slots,43,256),pin_memory=True,dtype=torch.int32)
        self.zero_rows_b64=base64.b64encode(bytes(43*256*4)).decode('ascii')
        self.copy=torch.cuda.Stream();self.ready=[torch.cuda.Event() for _ in range(self.slots)];self.done=[torch.cuda.Event() for _ in range(self.slots)]
        self.free=queue.SimpleQueue();self.pending=queue.SimpleQueue()
        for i in range(self.slots):self.free.put(i)
        self.clock_meta={};self.clock_end=None;self.clock_end_requested=False;self.clock_report_written=False
        self.clock=self.calibrate_clock('start')
        self.attention=[[torch.cuda.Event(enable_timing=True) for _ in range(43)] for _ in range(self.slots)]
        for events in self.attention:
            for end in events:end.record()
        self.elapsed_library=ctypes.CDLL(os.environ.get('ASYNCEP_EXPERT_ELAPSED_LIBRARY',str(Path(__file__).with_name('elapsed_time.so'))))
        self.elapsed_library.elapsed_time_many.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t,ctypes.POINTER(ctypes.c_float)]
        self.elapsed_library.elapsed_time_many.restype=ctypes.c_int
        self.elapsed_outputs=[(ctypes.c_float*43)() for _ in range(self.slots)]
        self.elapsed_targets=[(ctypes.c_void_p*43)() for _ in range(self.slots)]
        self.hist=make_histogram();self.error=None;self.stop=threading.Event();self.count=0
        self.thread=threading.Thread(target=self.writer,daemon=True);self.thread.start();atexit.register(self.close)
    def calibrate_clock(self,phase):
        # One startup calibration, before measured workloads. No collective in the hot path.
        import torch.distributed as dist
        from sglang.srt.distributed import get_tp_group
        if not hasattr(self,'clock_cpu_group'):
            self.clock_cpu_group=dist.new_group(ranks=get_tp_group().ranks,backend='gloo')
        group=self.clock_cpu_group
        if dist.get_world_size(group)!=8:raise ValueError('Diagnostic clock calibration requires TP/DP/EP8')
        rank=dist.get_rank(group)
        calibration=self.torch.cuda.Stream()
        gate=self.torch.cuda.Event(interprocess=True)
        if rank==0:gate.record()
        handles=[None]*8;dist.all_gather_object(handles,gate.ipc_handle() if rank==0 else None,group=group)
        if rank!=0:gate=self.torch.cuda.Event.from_ipc_handle(self.device,handles[0])
        ref=self.torch.cuda.Event(enable_timing=True)
        done=self.torch.cuda.Event(interprocess=True);done.record(calibration)
        dones=[None]*8;dist.all_gather_object(dones,done.ipc_handle(),group=group)
        remotes=[self.torch.cuda.Event.from_ipc_handle(self.device,h) for h in dones[1:]] if rank==0 else []
        begin=end=None
        if rank==0:
            stream=self.torch.cuda.Stream();join=self.torch.cuda.Stream()
            begin=self.torch.cuda.Event(enable_timing=True);end=self.torch.cuda.Event(enable_timing=True)
            with self.torch.cuda.stream(stream):
                self.torch.cuda._sleep(200000000);begin.record();gate.record()
        dist.barrier(group=group)
        calibration.wait_event(gate);ref.record(calibration);done.record(calibration)
        dist.barrier(group=group)
        if rank==0:
            with self.torch.cuda.stream(join):
                join.wait_event(done)
                for remote in remotes:join.wait_event(remote)
                end.record()
        # Keep IPC event objects alive through the full run.
        self.clock_meta[phase]={'lifetime':(gate,done,begin,end),'streams':(calibration,remotes),'host_ns':time.monotonic_ns()}
        return ref
    def attention_begin(self,meta,layer):
        pass
    def attention_end(self,meta,layer):
        self.attention[meta['slot']][layer].record();meta['attention_layers'].append(layer)
    def begin(self,scheduler,batch):
        if self.error:raise RuntimeError('Expert logger failed') from self.error
        try:slot=self.free.get_nowait()
        except queue.Empty:raise RuntimeError('Expert logger ring exhausted; no silent drops or host GPU waits')
        stream=scheduler.forward_stream if scheduler.enable_overlap else self.torch.cuda.current_stream()
        if batch.forward_mode.name!='IDLE':
            with self.torch.cuda.stream(stream):
                if self.count==0:stream.wait_event(self.clock)
        meta={'pid':os.getpid(),'dp':self.dp,'forward':scheduler.forward_ct+1,'mode':batch.forward_mode.name,
              'global_tokens':batch.global_num_tokens,'rids':[r.rid for r in batch.reqs],'extend_lens':batch.extend_lens,
              'prefix_lens':[len(r.prefix_indices) for r in batch.reqs],'input_lens':[len(r.origin_input_ids) for r in batch.reqs],
              'host_monotonic_ns':time.monotonic_ns(),'slot':slot,'layers':[],'router_shapes':[],'attention_layers':[]}
        return meta,stream
    def record(self,record,layer,ids):
        import triton
        if layer is None or not 0<=layer<43:raise ValueError('Unknown layer in expert logger')
        if layer in record['layers']:raise ValueError('Duplicate router layer in forward')
        if not ids.is_contiguous():raise ValueError('Topk ids must be contiguous, logger does not allocate a copy')
        valid=sum(record.get('extend_lens') or []) if record['mode'] in ['EXTEND','MIXED'] else (0 if record['mode']=='IDLE' else len(record['rids']))
        n=min(ids.numel(),valid*ids.shape[-1]);self.hist[(1,)](ids,self.gpu[record['slot'],layer],N=n,B=max(256,triton.next_power_of_2(n)),num_warps=8)
        record['layers'].append(layer);record['router_shapes'].append([layer,list(ids.shape)])
    def finish(self,meta,stream):
        slot=meta['slot']
        if meta['mode']!='IDLE':
            if len(meta['layers'])!=43:raise ValueError('Non-idle source must overwrite every histogram row')
            self.ready[slot].record(stream)
            self.copy.wait_event(self.ready[slot])
            with self.torch.cuda.stream(self.copy):
                self.host[slot].copy_(self.gpu[slot],non_blocking=True);self.done[slot].record()
        elif meta['layers']:raise ValueError('Idle source unexpectedly routed rows')
        self.pending.put(meta)
    def writer(self):
        import gzip
        self.torch.cuda.set_device(self.device)
        try:
            with (self.path/f'rows-dp{self.dp}-pid{os.getpid()}.jsonl.gz').open('ab') as f:
                while not self.stop.is_set() or not self.pending.empty():
                    try:meta=self.pending.get(timeout=.05)
                    except queue.Empty:
                        self.write_clock_report();continue
                    slot=meta['slot']
                    if meta['mode']!='IDLE':
                        while not self.done[slot].query():time.sleep(.002)
                    meta['expert_rows_encoding']={'dtype':'<i4','shape':[43,256]}
                    meta['expert_rows_b64']=self.zero_rows_b64 if meta['mode']=='IDLE' else base64.b64encode(self.host[slot].numpy().tobytes()).decode('ascii')
                    layers=meta['attention_layers'];targets=self.elapsed_targets[slot];values=self.elapsed_outputs[slot]
                    for i,layer in enumerate(layers):targets[i]=self.attention[slot][layer].cuda_event
                    status=self.elapsed_library.elapsed_time_many(self.clock.cuda_event,targets,len(layers),values)
                    if status:raise RuntimeError('Completed CUDA elapsed-time read failed: '+str(status))
                    meta['attention_ms_from_common_epoch']=[[layer,None,values[i]] for i,layer in enumerate(layers)]
                    begin,end=self.clock_meta['start']['lifetime'][2:]
                    if end is not None and end.query():meta['epoch_alignment_bound_ms']=begin.elapsed_time(end)
                    f.write(gzip.compress((json.dumps(meta,separators=(',',':'))+'\n').encode(),compresslevel=1,mtime=0));f.flush();self.count+=1;self.free.put(slot)
        except BaseException as exc:self.error=exc
    def write_clock_report(self):
        if self.clock_report_written or self.clock_end is None or not self.clock_end.query():return
        start=self.clock_meta['start'];end=self.clock_meta['end']
        report={'dp':self.dp,'elapsed_ms_start_to_end':self.clock.elapsed_time(self.clock_end),
                'start_host_ns':start['host_ns'],'end_host_ns':end['host_ns']}
        for phase,meta in self.clock_meta.items():
            begin,finish=meta['lifetime'][2:]
            if finish is not None:
                if not finish.query():return
                report[phase+'_alignment_bound_ms']=begin.elapsed_time(finish)
        path=self.path/f'clock-dp{self.dp}.json';temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(report));temporary.replace(path)
        self.clock_report_written=True
    def close(self):
        self.stop.set();self.thread.join(30)
        (self.path/f'status-dp{self.dp}-pid{os.getpid()}.json').write_text(json.dumps({'written_forwards':self.count,'writer_alive':self.thread.is_alive(),'error':repr(self.error) if self.error else None,
            'ring_slots':self.slots,'gpu_buffer_bytes':self.gpu.numel()*4,'host_buffer_bytes':self.host.numel()*4}))


def install_scheduler(module):
    original=module.Scheduler.run_batch
    @functools.wraps(original)
    def run_batch(self,batch,*args,**kwargs):
        global RECORDER
        if RECORDER is None:RECORDER=Recorder(self.ps.dp_rank)
        meta,stream=RECORDER.begin(self,batch);token=ACTIVE.set(meta)
        try:return original(self,batch,*args,**kwargs)
        finally:
            ACTIVE.reset(token);RECORDER.finish(meta,stream)
    module.Scheduler.run_batch=run_batch
    get_state=module.Scheduler.get_internal_state
    @functools.wraps(get_state)
    def state(self,*args,**kwargs):
        result=get_state(self,*args,**kwargs)
        if RECORDER is not None:
            if self.forward_ct>64 and not RECORDER.clock_end_requested:
                RECORDER.clock_end_requested=True
                RECORDER.clock_end=RECORDER.calibrate_clock('end')
            result.internal_state['expert_rows_capture']={'dp':RECORDER.dp,'written_forwards':RECORDER.count,'forward_ct':self.forward_ct,
                'pending':RECORDER.pending.qsize(),'free_slots':RECORDER.free.qsize(),'slots':RECORDER.slots,
                'error':repr(RECORDER.error) if RECORDER.error else None}
        return result
    module.Scheduler.get_internal_state=state


def install_topk(module):
    original=module.select_experts
    @functools.wraps(original)
    def select(*args,**kwargs):
        result=original(*args,**kwargs);record=ACTIVE.get()
        if record is not None:RECORDER.record(record,kwargs.get('layer_id'),result.topk_ids)
        return result
    module.select_experts=select


def install_attention(module):
    original=module.MQALayer.forward
    @functools.wraps(original)
    def attention(self,*args,**kwargs):
        record=ACTIVE.get()
        if record is None or record['mode']=='IDLE':return original(self,*args,**kwargs)
        try:return original(self,*args,**kwargs)
        finally:RECORDER.attention_end(record,self.layer_id)
    module.MQALayer.forward=attention


def install_hash_topk(module):
    original=module.HashTopK.forward
    @functools.wraps(original)
    def forward(self,*args,**kwargs):
        result=original(self,*args,**kwargs);record=ACTIVE.get()
        if record is not None:RECORDER.record(record,self.layer_id,result.topk_ids)
        return result
    module.HashTopK.forward=forward


INSTALLERS={'sglang.srt.layers.moe.hash_topk':install_hash_topk,'sglang.srt.models.deepseek_v4':install_attention,'sglang.srt.managers.scheduler':install_scheduler,'sglang.srt.layers.moe.topk':install_topk}
class Loader(importlib.abc.Loader):
    def __init__(self,original,install):self.original,self.install=original,install
    def create_module(self,spec):return self.original.create_module(spec)
    def exec_module(self,module):self.original.exec_module(module);self.install(module)
class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path,target=None):
        if name not in INSTALLERS:return None
        spec=importlib.machinery.PathFinder.find_spec(name,path)
        if spec is not None:spec.loader=Loader(spec.loader,INSTALLERS[name])
        return spec
if os.environ.get('ASYNCEP_EXPERT_ROWS_DIR'):sys.meta_path.insert(0,Finder())

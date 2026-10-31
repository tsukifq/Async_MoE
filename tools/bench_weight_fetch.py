#!/usr/bin/env python3
"""EP8 peer weight reads with actual normal DeepEP interference, no service."""
import argparse, hashlib, json, os, time
from pathlib import Path
import torch
import torch.distributed as dist
import deep_ep


def stats(x):
    x=sorted(x)
    return {'n':len(x),'p50':x[int(.5*(len(x)-1))],'p90':x[int(.9*(len(x)-1))]}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--config',required=True)
    p.add_argument('--repetitions',type=int,default=20);p.add_argument('--copy-loops',type=int,default=16)
    p.add_argument('--conditions',nargs='+');p.add_argument('--topologies',nargs='+');p.add_argument('--sizes',nargs='+',type=int);p.add_argument('--work-loops',type=int,default=64);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.set_num_threads(1)
    dist.init_process_group('gloo');group=dist.new_group(backend='nccl')
    cfg=json.load(open(a.config));dc=deep_ep.Config(**cfg['normal_dispatch']);cc=deep_ep.Config(**cfg['normal_combine'])
    nvl=max(dc.get_nvl_buffer_size_hint(8192,8),cc.get_nvl_buffer_size_hint(8192,8))
    buf=deep_ep.Buffer(group,nvl,0)
    torch.manual_seed(100+rank)
    x=(torch.ones((4096,4096),device='cuda',dtype=torch.float8_e4m3fn),
       torch.ones((32,4096),device='cuda',dtype=torch.float32).T)
    ids=torch.randn((4096,256),device='cuda').topk(6,dim=1).indices.to(deep_ep.topk_idx_t)
    nr,nd,ne,mask,_=buf.get_dispatch_layout(ids,256)
    recv,_,_,_,handle,event=buf.dispatch(x,num_tokens_per_rank=nr,num_tokens_per_expert=ne,is_token_in_rank=mask,topk_idx=ids,topk_weights=torch.ones((4096,6),device="cuda"),config=dc)
    y=torch.ones((recv[0].shape[0],4096),device='cuda',dtype=torch.bfloat16)
    comm=torch.cuda.Stream();cp=torch.cuda.Stream();compute=torch.cuda.Stream()
    lhs=torch.randn((4096,4096),device='cuda',dtype=torch.bfloat16);rhs=lhs.clone();out=torch.empty_like(lhs)
    def work(kind,loops):
        stream=comm if kind=='dispatch' else compute
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            start.record()
            for _ in range(loops):
                if kind=='dispatch':
                    z,*_,ev=buf.dispatch(x,handle=handle,config=dc,async_finish=True,previous_event=buf.capture())
                    ev.current_stream_wait()
                    _,_,ev=buf.combine(y,handle,config=cc,async_finish=True,previous_event=buf.capture());ev.current_stream_wait()
                elif rank==0:torch.mm(lhs,rhs,out=out)
            end.record()
        return start,end
    for _ in range(3):
        b,e=work('dispatch',4);e.synchronize()
        b,e=work('compute',4);e.synchronize()
    for dev in (range(8) if rank==0 else [0]):
        torch.empty((1,),device=f'cuda:{dev}')
    torch.cuda.set_device(rank)
    gate=torch.cuda.Event(interprocess=True)
    if rank==0:gate.record()
    gate_handles=[None]*8;dist.all_gather_object(gate_handles,gate.ipc_handle() if rank==0 else None)
    gate=gate if rank==0 else torch.cuda.Event.from_ipc_handle(rank,gate_handles[0])
    published_done=torch.cuda.Event(interprocess=True);published_done.record(cp)
    done_handles=[None]*8;dist.all_gather_object(done_handles,published_done.ipc_handle())
    remote_done=[published_done]+[torch.cuda.Event.from_ipc_handle(0,h) for h in done_handles[1:]] if rank==0 else []
    coordinator=torch.cuda.Stream(device=0) if rank==0 else None
    join=torch.cuda.Stream(device=0) if rank==0 else None
    results=[];conditions=['idle','dispatch','compute'];sizes=[1,2,8,32]
    if a.smoke:conditions=['dispatch'];sizes=[1]
    if a.conditions:conditions=a.conditions
    if a.sizes:sizes=a.sizes
    for kind in conditions:
        base=[]
        if kind!='idle':
            for _ in range(a.repetitions):
                torch.cuda.synchronize(rank);dist.barrier();b,e=work(kind,a.work_loops);e.synchronize()
                times=[None]*8;dist.all_gather_object(times,b.elapsed_time(e));base.append(max(times) if kind=='dispatch' else times[0])
        for topology in (a.topologies or ['one','partition','replicate']):
            for n in sizes:
                counts=[0]*8
                if topology=='one':counts[1]=n
                elif topology=='replicate':counts[1:]=[n]*7
                else:
                    for i in range(n):counts[i%7+1]+=1
                count=counts[rank]
                src=[];dst=[]
                if count:
                    for shape,dtype in [((count,4096,4096),torch.float8_e4m3fn),((count,4096,2048),torch.float8_e4m3fn),
                                        ((count,32,32),torch.float32),((count,32,16),torch.float32)]:
                        src.append(torch.ones(shape,device='cuda:0',dtype=dtype));dst.append(torch.empty(shape,device=f'cuda:{rank}',dtype=dtype))
                    torch.cuda.synchronize(0)
                    with torch.cuda.stream(cp):
                        for d,s in zip(dst,src):d.copy_(s,non_blocking=True)
                    cp.synchronize()
                    assert all(torch.equal(d.view(torch.uint8).cpu(),s.view(torch.uint8).cpu()) for d,s in zip(dst,src))
                torch.cuda.set_device(rank);samples=[]
                for rep in range(a.repetitions+3):
                    torch.cuda.synchronize(rank);dist.barrier()
                    collective_begin=torch.cuda.Event(enable_timing=True) if rank==0 else None
                    collective_end=torch.cuda.Event(enable_timing=True) if rank==0 else None
                    if rank==0:
                        with torch.cuda.stream(coordinator):
                            torch.cuda._sleep(200000000)
                            collective_begin.record();gate.record()
                    # Gate record is submitted before IPC wait commands. Device delay lets all host submissions queue.
                    dist.barrier()
                    anchor=torch.cuda.Event(enable_timing=True);torch.cuda.current_stream().wait_event(gate);anchor.record();comm.wait_event(anchor);compute.wait_event(anchor);cp.wait_event(anchor)
                    begin=time.monotonic_ns()
                    work_loops=max(a.work_loops,512) if kind=='dispatch' and topology=='replicate' and n==32 else a.work_loops
                    wb,we=work(kind,work_loops) if kind!='idle' else (None,None)
                    cb=torch.cuda.Event(enable_timing=True);ce=torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(cp):
                        cb.record()
                        for _ in range(a.copy_loops):
                            for d,s in zip(dst,src):d.copy_(s,non_blocking=True)
                        ce.record();published_done.record()
                    dist.barrier()
                    if rank==0:
                        with torch.cuda.stream(join):
                            join.wait_event(gate)
                            for g in range(1,8):
                                if counts[g]:join.wait_event(remote_done[g])
                            collective_end.record()
                    ce.synchronize()
                    local={'rank':rank,'copy_ms':cb.elapsed_time(ce) if count else 0,'copy_start_ms':anchor.elapsed_time(cb),
                           'copy_end_ms':anchor.elapsed_time(ce),'work_pending_at_copy_end':we is not None and not we.query(),
                           'host_submit_ns':begin,'count':count,'work_loops':work_loops}
                    if we is not None:
                        we.synchronize();local.update(work_ms=wb.elapsed_time(we)*a.work_loops/work_loops,work_start_ms=anchor.elapsed_time(wb),work_end_ms=anchor.elapsed_time(we))
                    if rank==0:
                        collective_end.synchronize();local['collective_ms']=collective_begin.elapsed_time(collective_end)
                        if kind=='compute':
                            local['owner_compute_overlap_fraction']=max(0,min(local['collective_ms'],collective_begin.elapsed_time(we))-max(0,collective_begin.elapsed_time(wb)))/local['collective_ms']
                    records=[None]*8;dist.all_gather_object(records,local)
                    if rep>=3:
                        total=sum(counts)*(24*1024**2+6144)*a.copy_loops
                        elapsed=records[0]['collective_ms']
                        # Cross-GPU anchors are submitted immediately after a host barrier, not a shared GPU clock.
                        # Collective transfer makespan is qualified by the observed host submission skew.
                        skew=(max(v['host_submit_ns'] for v in records)-min(v['host_submit_ns'] for v in records))/1e6
                        worktime=max(v.get('work_ms',0) for v in records) if kind=='dispatch' else records[0].get('work_ms',0)
                        overlap=[]
                        if kind=='dispatch':
                            for v in records:
                                if v['count']:overlap.append(max(0,min(v['copy_end_ms'],v['work_end_ms'])-max(v['copy_start_ms'],v['work_start_ms']))/v['copy_ms'])
                        samples.append({'rep':rep-3,'transfer_ms':elapsed/a.copy_loops,'GB_s':total/elapsed/1e6,
                                        'host_anchor_skew_ms':skew,'interfered_work_ms':worktime,'local_overlap_fraction':overlap,'ranks':records})
                row={'condition':kind,'topology':topology,'experts':n,'counts':counts,'samples':samples,
                     'transfer_ms':stats([v['transfer_ms'] for v in samples]),'GB_s':stats([v['GB_s'] for v in samples]),
                     'baseline_work_ms':stats(base) if base else None,
                     'work_slowdown_percent':100*(stats([v['interfered_work_ms'] for v in samples])['p50']/stats(base)['p50']-1) if base else None}
                results.append(row)
                if rank==0:
                    Path(a.output).write_text(json.dumps({'schema':'async-moe-weight-fetch-v1','complete':False,'results':results,
                        'copy_loops':a.copy_loops,'work_loops':a.work_loops,'config':cfg,
                        'weights':'FP8 W13[4096,4096], W2[4096,2048], FP32 block128 scales: 25171968 bytes/expert',
                        'timing':'Exact collective CUDA duration on GPU0: IPC gate releases all ranks after an excluded device delay, GPU0 joins helper IPC completion events. Local CUDA events quantify communication overlap.',
                        'transfer_implementation':'torch cross-device non_blocking copy_, same dtype, contiguous tensors; destination CUDA stream.',
                        'deep_ep':deep_ep.__file__,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
                    print(kind,topology,n,row['transfer_ms'],row['GB_s'],'slowdown',row['work_slowdown_percent'],flush=True)
                del src,dst
    if rank==0:
        report=json.load(open(a.output));report['complete']=True;Path(a.output).write_text(json.dumps(report,indent=2))
    dist.destroy_process_group()

if __name__=='__main__':main()

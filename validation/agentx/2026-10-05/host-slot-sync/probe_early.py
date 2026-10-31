"""Controlled EP8 source skew; CUDA timestamps are rank-local, not kernel times."""
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, '/workspace')
from benchmarks.async_deepep.fp8_streaming_layer_smoke import _make_inputs, _check_reference
from benchmarks.common.layer import SMOKE_ENV
SGLANG=Path(os.environ['ASYNCEP_TEST_SGLANG_PYTHON']).resolve()
sys.path.insert(0, str(SGLANG))

def worker(rank, args):
    import torch, torch.distributed as dist, deep_ep
    from deep_ep.utils.envs import init_dist
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    from sglang.srt.layers.moe.deepep_streaming import DeepEPStreamingDispatch, launch_fp8_streaming_moe
    import sglang.srt.layers.moe.deepep_streaming as adapter
    assert Path(adapter.__file__).resolve().is_relative_to(SGLANG)
    _,_,group=init_dist(rank,8,seed=20261005)
    h,i,e=4096,2048,32
    buffer=deep_ep.ElasticBuffer(group,num_max_tokens_per_rank=128,hidden=h,num_topk=6,
        use_fp8_dispatch=True,allow_hybrid_mode=False,allow_multiple_reduction=False,explicitly_destroy=True)
    w13=torch.randn((e,2*i,h),device='cuda').to(torch.float8_e4m3fn)
    w2=torch.randn((e,h,i),device='cuda').to(torch.float8_e4m3fn)
    s13=torch.full((e,2*i//128,h//128),.03125,device='cuda',dtype=torch.float32)
    s2=torch.full((e,h//128,i//128),.03125,device='cuda',dtype=torch.float32)
    # Private allocation per generation, prepared before the experiment.
    inputs=[]
    for g in range(args.generations+2):
        x,ids,weights=_make_inputs(torch,rank,8,32,h,'spread',6)
        x=(x*(1+.125*g)).contiguous();weights=(weights*(1+.0625*g)).contiguous()
        xf=sglang_per_token_group_quant_fp8(x,128,column_major_scales=True,scale_tma_aligned=True)
        inputs.append((xf,ids,weights))
    streams=tuple(torch.cuda.Stream() for _ in range(8));drain=torch.cuda.Stream()
    origin=torch.cuda.Event(enable_timing=True)
    observed=[]
    original=adapter._launch_streaming_moe_waves
    def instrument(dispatch,compute,persistent,**kwargs):
        def measured(start,stop,out):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            a.record();torch.cuda.nvtx.range_push(f'slotprobe:wave:{dispatch.generation}:{start}:{stop}')
            tensors=compute(start,stop,out)
            torch.cuda.nvtx.range_pop();b.record()
            observed.append((dispatch.generation,start,stop,a,b))
            return tensors
        return original(dispatch,measured,persistent,**kwargs)
    adapter._launch_streaming_moe_waves=instrument
    original_return = buffer.streaming_combine_return
    def traced_return(out,metadata,lane,generation):
        torch.cuda.nvtx.range_push(f'slotprobe:return:{generation}:{lane}')
        original_return(out,metadata,lane,generation)
        torch.cuda.nvtx.range_pop()
    buffer.streaming_combine_return = traced_return
    pending=[];host_rows=[];drain_events=[]
    def submit(g,measured):
        xf,ids,weights=inputs[g]
        torch.cuda.nvtx.range_push(f'slotprobe:producer:{g+1}')
        if measured and rank == ((g % 8) if args.rotate_slow else 7):
            torch.cuda._sleep(args.skew_cycles)
        torch.cuda.nvtx.range_pop()
        before=time.monotonic_ns()
        torch.cuda.nvtx.range_push(f'slotprobe:dispatch:{g+1}')
        bulk,_,_,handle,event=buffer.dispatch(xf,topk_idx=ids,topk_weights=weights,num_experts=256,
            num_max_tokens_per_rank=128,expert_alignment=128,previous_event=deep_ep.ElasticBuffer.capture(),
            async_with_compute_stream=True,allocate_on_comm_stream=True,do_handle_copy=True,
            do_cpu_sync=False,do_expand=True,do_zero_padding=False,use_tma_aligned_col_major_sf=True)
        torch.cuda.nvtx.range_pop()
        after=time.monotonic_ns()
        dispatch=DeepEPStreamingDispatch.from_runtime(buffer=buffer,raw=buffer.get_streaming_lane_view(),
            source_topk_idx=ids,transport_handle=handle,transport_event=event)
        result=launch_fp8_streaming_moe(dispatch,w13,w2,s13,s2,(128,128),swiglu_limit=10,
            streams=streams,drain_stream=drain)
        result.source_ready.current_stream_wait()
        output=result.output.clone()
        # Retain every transport/input/result until all GPU work retires.
        pending.append((xf,ids,weights,output,handle,event,result))
        done=torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(drain): done.record()
        drain_events.append((dispatch.generation,done))
        host_rows.append(dict(generation=dispatch.generation,dispatch_host_ms=(after-before)/1e6,
                             submitted_ns=after,slot_stats=buffer.runtime.get_streaming_slot_wait_stats()))
    for g in range(2):submit(g,False)
    torch.cuda.synchronize();dist.barrier(group=group);observed.clear();host_rows.clear();drain_events.clear()
    origin.record();torch.cuda.synchronize()
    if args.capture:torch.cuda.profiler.start()
    for g in range(2,args.generations+2):submit(g,True)
    torch.cuda.synchronize()
    if args.capture:torch.cuda.profiler.stop()
    times=[dict(generation=g,start_lane=a,stop_lane=b,start_ms=origin.elapsed_time(s),done_ms=origin.elapsed_time(t)) for g,a,b,s,t in observed]
    drains={g:origin.elapsed_time(t) for g,t in drain_events}
    early=[r for r in times if r['start_lane']==0]
    cross=[dict(generation=r['generation'],start_ms=r['start_ms'],previous_drain_ms=drains[r['generation']-1],
                advance_ms=drains[r['generation']-1]-r['start_ms']) for r in early if r['generation']-1 in drains]
    checks=[]
    for xf,ids,weights,output,*_ in pending:
        c=_check_reference(torch,dist,group,rank,xf,ids,weights,w13,w2,s13,s2,output,10)
        assert c['pass'],c
        checks.append(c)
    retries=torch.cuda.memory_stats()['num_alloc_retries']
    assert retries==0,retries
    stats=buffer.runtime.get_streaming_slot_wait_stats()
    assert not args.gpu_wait or stats[2]<=args.max_inflight,stats
    row=dict(rank=rank,waves=times,drain_ms=drains,cross_generation=cross,host=host_rows,checks=checks,
             stats=stats,allocator_retries=retries,peak_allocated_bytes=torch.cuda.max_memory_allocated())
    rows=[None]*8;dist.all_gather_object(rows,row,group=group)
    if rank==0:
        args.output.write_text(json.dumps(dict(status='PASS',gpu_wait=args.gpu_wait,lane_drain=args.lane_drain,
            slots=args.slots,max_inflight=args.max_inflight,skew_cycles=args.skew_cycles,scratch_reuse=args.scratch_reuse,rotate_slow=args.rotate_slow,ranks=rows,
            scope='synthetic source skew; event phase envelopes require Nsight kernel cross-check'),indent=2)+'\n')
    dist.barrier(group=group);buffer.destroy();dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu-wait',type=int,default=0);p.add_argument('--lane-drain',type=int,default=0)
    p.add_argument('--slots',type=int,default=1);p.add_argument('--max-inflight',type=int,default=3)
    p.add_argument('--generations',type=int,default=12);p.add_argument('--skew-cycles',type=int,default=30000000)
    p.add_argument('--scratch-reuse',type=int,choices=(0,1),default=1);p.add_argument('--rotate-slow',action='store_true');p.add_argument('--capture',action='store_true');args=p.parse_args()
    assert not args.output.exists();args.output.parent.mkdir(parents=True,exist_ok=True)
    os.environ.update(SMOKE_ENV)
    os.environ.update(EP_STREAMING_SKIP_BULK_ALLOC='1',EP_STREAMING_PACKED_BUFFER_SLOTS=str(args.slots),
        EP_STREAMING_SLOT_GPU_WAIT=str(args.gpu_wait),EP_STREAMING_SLOT_LANE_DRAIN=str(args.lane_drain),
        EP_STREAMING_SLOT_MAX_INFLIGHT=str(args.max_inflight),EP_STREAMING_COPY_NUM_WARPS='8',
        EP_STREAMING_COPY_DEVICE_WAIT='1',EP_STREAMING_COMBINE_RETURN_BLOCKS='8',EP_STREAMING_COMBINE_REDUCE_BLOCKS='64',
        EP_STREAMING_REDUCE_COMPACT_SLOTS='1',SGLANG_DEEPEP_STREAMING_WAVE_SIZE='2',
        SGLANG_DEEPEP_STREAMING_HOPPER_SOURCE_WAVES='1',SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM='1',
        SGLANG_DEEPEP_STREAMING_RANK_MERGE='1',SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION='1',
        SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE=str(args.scratch_reuse),SGLANG_DEEPEP_STREAMING_EXPECTED_M_PER_EXPERT='off',
        SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS='78',SGLANG_DEEPEP_STREAMING_SCALE_PACK='1',
        SGLANG_DEEPEP_STREAMING_X_PACK_ROWS='32',SGLANG_DEEPEP_STREAMING_HOPPER_INBOUND_RETURN_WAIT='1',
        MASTER_ADDR='127.0.0.1',MASTER_PORT='29995')
    import torch.multiprocessing as mp
    mp.spawn(worker,args=(args,),nprocs=8,join=True)

"""Synthetic CUDA stream DAG for event/Nsight cross-checks; not a MoE score."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, '/workspace')
import torch
from profiler.moe_timeline import build_moe_component_profile
p=argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--capture', action='store_true')
a=p.parse_args()
torch.backends.cuda.matmul.allow_tf32=False
x=torch.full((2048,2048), 1/2048, device='cuda', dtype=torch.float32)
y=x.clone()
u=torch.empty_like(x); v=torch.empty_like(x); z=torch.empty_like(x); scratch=torch.empty_like(x)
streams=[torch.cuda.Stream() for _ in range(3)]
torch.cuda.synchronize()
rows=[]
def sample(case,index,record):
    events={name:torch.cuda.Event(enable_timing=True) for name in ('entry','dispatch_start','dispatch_end','compute_start','compute_end','combine_start','output','drain')}
    # Queue the graph behind a gate to keep host launch gaps out of this timer calibration.
    with torch.cuda.stream(streams[0]):
        torch.cuda.nvtx.range_push(f'qualify:{case}:{index}:gate')
        torch.cuda._sleep(50_000_000)
        torch.cuda.nvtx.range_pop()
        events['entry'].record()
        events['dispatch_start'].record()
        torch.cuda.nvtx.range_push(f'qualify:{case}:{index}:dispatch')
        torch.mm(x,y,out=u)
        torch.cuda.nvtx.range_pop()
        events['dispatch_end'].record()
    with torch.cuda.stream(streams[1]):
        streams[1].wait_event(events['dispatch_end'] if case=='serial' else events['entry'])
        events['compute_start'].record()
        torch.cuda.nvtx.range_push(f'qualify:{case}:{index}:compute')
        torch.mm(x,y,out=v)
        torch.cuda.nvtx.range_pop()
        events['compute_end'].record()
    with torch.cuda.stream(streams[2]):
        streams[2].wait_event(events['dispatch_end'])
        streams[2].wait_event(events['compute_end'])
        events['combine_start'].record()
        torch.cuda.nvtx.range_push(f'qualify:{case}:{index}:combine')
        torch.add(u,v,out=z)
        torch.cuda.nvtx.range_pop()
        events['output'].record()
    with torch.cuda.stream(streams[0]):
        streams[0].wait_event(events['output'])
        if case=='delayed_drain':
            torch.cuda.nvtx.range_push(f'qualify:{case}:{index}:drain')
            torch.mm(x,y,out=scratch)
            torch.mm(x,y,out=scratch)
            torch.cuda.nvtx.range_pop()
        events['drain'].record()
    events['drain'].synchronize()
    points={name:events['entry'].elapsed_time(value) for name,value in events.items()}
    profile=build_moe_component_profile(execution_model='streaming',detail='component',events={
        'layer_entry':points['entry'],'layer_output_ready':points['output'],
        'dispatch_input_ready':points['dispatch_start'],
        'dispatch_first_output_ready':points['dispatch_end'],'dispatch_all_output_ready':points['dispatch_end'],
        'compute_first_start':points['compute_start'],'compute_all_done':points['compute_end'],
        'combine_first_start':points['combine_start'],'combine_all_done':points['output']})
    if record:
        rows.append({'case':case,'iteration':index,'event_ms':points,'component_profile':profile})
for case in ('serial','parallel','delayed_drain'):
    for index in range(3):sample(case,-index-1,False)
if a.capture:torch.cuda.cudart().cudaProfilerStart()
for case in ('serial','parallel','delayed_drain'):
    for index in range(8):sample(case,index,True)
if a.capture:torch.cuda.cudart().cudaProfilerStop()
assert torch.all(z==2/2048).item()
Path(a.output).write_text(json.dumps({'schema':'async-moe-profiler-timer-probe-v1',
    'scope':'synthetic single-device event timing and dependency boundaries, not MoE attribution or collector overhead',
    'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
    'captured':a.capture,'rows':rows},indent=2)+'\n')
print('PASS',len(rows),'synthetic CUDA DAG samples',a.output)

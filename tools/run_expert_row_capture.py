#!/usr/bin/env python3
"""Frozen fixed2 diagnostic cohorts, expert logging on/off; profiler disabled."""
import argparse,copy,hashlib,json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmarks.common.gpu_monitor import GpuMonitor
import prefill_load as load
import profile_agentx_cases as probes
import run_agentx_compare as runtime


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--arm',choices=['off','on'],required=True);p.add_argument('--run-id',required=True);a=p.parse_args()
    a.root=a.root.resolve()
    if not all(c.isalnum() or c in '-_' for c in a.run_id):raise ValueError('Unsafe run id')
    if not runtime.gpu_idle():raise RuntimeError('GPUs must be free')
    directory=a.root/'.runtime-cache/h20/m0-m1-20261005'/('expert-'+a.arm+'-'+a.run_id);directory.mkdir(parents=True,exist_ok=False)
    formal=a.root/'.runtime-cache/paired/h20-fixed-source2-agentx64-0p5-20261004/h20-fixed-source2-agentx64-0p5-20261004-0-source2-scale-fixed/plan.json'
    command=list(json.load(open(formal))[0]['command']);runtime.OWNER='asyncep-m1-experts-'+a.arm+'-'+a.run_id;name=runtime.OWNER
    command[command.index('--name')+1]=name;command[command.index('--label')+1]='asyncep.owner='+runtime.OWNER
    hook=Path(__file__).resolve().parents[1]/'benchmarks/hooks/expert_rows'
    source=hook/'elapsed_time.cpp';library=directory/'elapsed_time.so';compile_command=None
    if a.arm=='on':
        compile_command=['docker','exec','asyncep-agentx-build-20261001','g++','-O2','-shared','-fPIC','-I/usr/local/cuda/include','/workspace/'+str(source.relative_to(a.root)),'-o','/cache/m0-m1-20261005/'+directory.name+'/elapsed_time.so','-L/usr/local/cuda/lib64','-lcudart']
        with (directory/'compile.log').open('w') as log:subprocess.run(compile_command,stdout=log,stderr=subprocess.STDOUT,check=True)
    env=next(i for i,v in enumerate(command) if v.startswith('PYTHONPATH='))
    command[env]=command[env].replace('/workspace/third_party/sglang/python','/workspace/.runtime-cache/h20/m0-m1-20261005/sglang/python')
    command[env]=command[env].replace('PYTHONPATH=','PYTHONPATH=/expert-hook:',1)
    additions=['-v',str(hook)+':/expert-hook:ro']
    if a.arm=='on':additions+=['-e','ASYNCEP_EXPERT_ROWS_DIR=/cache/m0-m1-20261005/'+directory.name+'/rows','-e','ASYNCEP_EXPERT_ELAPSED_LIBRARY=/cache/m0-m1-20261005/'+directory.name+'/elapsed_time.so']
    index=command.index(runtime.IMAGE);command[index:index]=additions
    subset=a.root/'.runtime-cache/prefill-agentx64-20261003/subset/requests.json';items=json.load(open(subset))
    model_mount=next(v for v in command if v.endswith(':/model:ro'))
    model_config=Path(model_mount.rsplit(':',2)[0])/'config.json'
    runtime.save(directory/'model-config.json',json.load(open(model_config)))
    runtime.save(directory/'plan.json',{'command':command,'source_formal_plan_sha256':hashlib.sha256(formal.read_bytes()).hexdigest(),
        'model_config_sha256':hashlib.sha256(model_config.read_bytes()).hexdigest(),'subset_sha256':hashlib.sha256(subset.read_bytes()).hexdigest(),'hook_sha256':hashlib.sha256((hook/'sitecustomize.py').read_bytes()).hexdigest(),
        'elapsed_reader_sha256':hashlib.sha256(library.read_bytes()).hexdigest() if a.arm=='on' else None,'elapsed_reader_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'sglang_revision':'08354b72820df77227a01679a1246309efa9226b','compile_command':compile_command,'profiler':'off','diagnostic_only':True})
    cohorts={'wide-staggered':[11,1,4,7,17,12,48,14],'wide-staggered-reversed':[14,48,12,17,7,4,1,11]}
    boundaries=[]
    def replay(case,ids,rate):
        dest=directory/case;dest.mkdir();selected=copy.deepcopy([items[i] for i in ids])
        probes.flush_cache();begin=time.monotonic_ns()
        result=load.run_load(runtime.URL,selected,rate,dest,timeout=240,drain=240)
        boundaries.append({'case':case,'start_host_monotonic_ns':begin,'end_host_monotonic_ns':time.monotonic_ns(),'indices':ids,'rate':rate})
        runtime.save(directory/'case-boundaries.json',boundaries);runtime.save(dest/'summary.json',result)
        if result['statuses']!={'COMPLETED':len(ids)}:raise RuntimeError(result)
        print(case,result['statuses'],'GM',result['latency_geomean_s'],flush=True)
    started=False;follower=None;monitor=None
    try:
        runtime.call(command,capture_output=True);started=True
        with (directory/'server.log').open('w') as log:
            follower=subprocess.Popen(['docker','logs','-f',name],stdout=log,stderr=subprocess.STDOUT)
            runtime.wait_ready(name);print('READY',name,flush=True)
            monitor=GpuMonitor(directory/'gpu-monitor.jsonl',container=name,interval_s=1).start()
            with load.fetch(runtime.URL,'/server_info',timeout=60) as response:info=json.load(response)
            runtime.save(directory/'server-info.json',info)
            if info.get('chunked_prefill_size')!=4096 or info.get('disable_radix_cache') is not True:raise ValueError('Resolved frozen config mismatch')
            for case,ids in cohorts.items():replay('warmup-'+case,ids,1e6)
            replay('wide-staggered',cohorts['wide-staggered'],.5)
            if a.arm=='on':
                replay('wide-staggered-reversed',cohorts['wide-staggered-reversed'],.5)
                replay('agentx64-0p375',list(range(64)),.375)
                replay('agentx64-0p5',list(range(64)),.5)
            else:
                replay('agentx64-0p375',list(range(64)),.375)
            # Host ring writer drains independently. No device synchronize is introduced.
            if a.arm=='on':
                deadline=time.monotonic()+30
                while True:
                    with load.fetch(runtime.URL,'/server_info',timeout=60) as response:final=json.load(response)
                    states=[r['expert_rows_capture'] for r in final['internal_states']]
                    if len(states)!=8:raise ValueError('Missing logger rank')
                    if any(s['error'] for s in states):raise RuntimeError(states)
                    if all(s['written_forwards']==s['forward_ct'] and s['free_slots']==s['slots'] for s in states):break
                    if time.monotonic()>=deadline:raise TimeoutError('Logger did not drain')
                    time.sleep(.1)
                runtime.save(directory/'logger-final-state.json',states)
                deadline=time.monotonic()+30
                while len(list((directory/'rows').glob('clock-dp*.json')))!=8:
                    if time.monotonic()>=deadline:raise TimeoutError('Clock calibration did not drain')
                    time.sleep(.1)
    finally:
        if monitor:runtime.save(directory/'gpu-monitor.json',monitor.stop())
        if started:runtime.owned_stop(name)
        if follower:
            try:follower.wait(30)
            except subprocess.TimeoutExpired:follower.terminate();follower.wait(10)
    print('STOPPED',name,flush=True)

if __name__=='__main__':main()

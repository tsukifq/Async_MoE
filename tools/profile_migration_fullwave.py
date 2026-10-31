#!/usr/bin/env python3
"""One owned formal-revision full-wave trace, containing both staggered cohorts.

Preparation is CPU-only. --execute refuses occupied GPUs and repeated execution.
No runtime source is changed, and no expert-row observer is enabled.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmarks.common.gpu_monitor import GpuMonitor
import prefill_load as load
import profile_agentx_cases as probes
import run_agentx_compare as runtime
from run_chunk_prefill_compare import configure_profile

FORMAL='08354b72820df77227a01679a1246309efa9226b'


def prepare(root,run_id):
    relative='m2-calibration-fix-20261005/'+run_id
    directory=root/'.runtime-cache/h20'/relative
    formal=root/'.runtime-cache/paired/h20-fixed-source2-agentx64-0p5-20261004/h20-fixed-source2-agentx64-0p5-20261004-0-source2-scale-fixed/plan.json'
    sg=root/'.runtime-cache/h20/m0-m1-20261005/sglang'
    revision=runtime.call(['git','-C',str(sg),'rev-parse','HEAD'],capture_output=True).stdout.strip()
    dirty=runtime.call(['git','-C',str(sg),'status','--porcelain'],capture_output=True).stdout.strip()
    if revision!=FORMAL or dirty:raise ValueError('Formal frozen SGLang checkout mismatch')
    audit=json.loads((root/'validation/agentx/2026-10-05/migration-inputs/runtime-source-audit.json').read_text())
    for item in audit['sources']:
        if hashlib.sha256(Path(item['file']).read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Frozen runtime artifact changed: '+item['file'])
    command=list(json.loads(formal.read_text())[0]['command'])
    runtime.OWNER='asyncep-m2-fullwave-'+run_id;name=runtime.OWNER
    command[command.index('--name')+1]=name
    command[command.index('--label')+1]='asyncep.owner='+runtime.OWNER
    hook=Path(__file__).resolve().parents[1]/'profiler/hooks'
    env=next(i for i,v in enumerate(command) if v.startswith('PYTHONPATH='))
    command[env]=command[env].replace('/workspace/third_party/sglang/python',
        '/workspace/.runtime-cache/h20/m0-m1-20261005/sglang/python')
    command[env]=command[env].replace('PYTHONPATH=', 'PYTHONPATH=/workspace/'+str(hook.relative_to(root))+':',1)
    command[command.index('SGLANG_DEEPEP_STREAMING_WAVE_SIZE=2')]='SGLANG_DEEPEP_STREAMING_WAVE_SIZE=8'
    # Formal Hopper source-waves accepts only 2/4. Its existing full-wave
    # implementation requires source-waves off and wave_size == EP size.
    command[command.index('SGLANG_DEEPEP_STREAMING_HOPPER_SOURCE_WAVES=1')]='SGLANG_DEEPEP_STREAMING_HOPPER_SOURCE_WAVES=0'
    i=command.index(runtime.IMAGE)
    command[i:i]=['-e','ASYNCEP_REQUEST_TRACE_DIR=/cache/'+relative+'/batches',
                  '-e','ASYNCEP_EFFECTIVE_SGLANG_REVISION='+FORMAL]
    command=configure_profile(command,relative,'trace')
    subset=root/'.runtime-cache/prefill-agentx64-20261003/subset/requests.json'
    native=root/'.runtime-cache/h20/source-waves-20261004/DeepEP/csrc/kernels/elastic/dispatch.hpp'
    plan={'command':command,'name':name,'relative':relative,'formal_revision':FORMAL,
          'runtime_audit':audit,'source_formal_plan_sha256':hashlib.sha256(formal.read_bytes()).hexdigest(),
          'hook_sha256':hashlib.sha256((hook/'sitecustomize.py').read_bytes()).hexdigest(),
          'subset_sha256':hashlib.sha256(subset.read_bytes()).hexdigest(),
          'rate':.5,'group_size':8,'source_waves':False,'global_chunk':32768,'resolved_dp_chunk':4096,
          'cohorts':{'wide-staggered':[11,1,4,7,17,12,48,14],'wide-staggered-reversed':[14,48,12,17,7,4,1,11]},
          'comparison_caveat':'Archived fixed2/lane diagnostic chains use SGLang 9736c7d and host-slot-sync DeepEP; this formal trace uses 08354b7/source-waves. Difference is not a controlled same-revision A/B.'}
    if (directory/'plan.json').exists():
        if json.loads((directory/'plan.json').read_text())!=plan:raise ValueError('Prepared plan changed')
    else:
        directory.mkdir(parents=True,exist_ok=False);runtime.save(directory/'plan.json',plan)
        runtime.save(directory/'context.json',{'copy_sources_in_launch_order':list(range(8)),
            'copy_order_evidence':{'symbol':'launch_dispatch_streaming_copy','source':str(native),
                                  'sha256':hashlib.sha256(native.read_bytes()).hexdigest()},
            'arm':'fullwave','diagnostic_only':True})
    return directory,plan,subset


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root',type=Path,required=True)
    ap.add_argument('--run-id',default='fullwave-once')
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args();root=a.project_root.resolve()
    runtime.ROOT=root;runtime.CACHE=root/'.runtime-cache/h20'
    directory,plan,subset=prepare(root,a.run_id)
    if not a.execute:print('PREPARED',directory);return 0
    if (directory/'execution-started.json').exists():raise RuntimeError('Exactly one trace execution allowed')
    capture_marker=directory.parent/'capture-started.json'
    if capture_marker.exists():raise RuntimeError('This campaign already armed its single trace')
    if not runtime.gpu_idle():
        runtime.save(directory/'status.json',{'status':'blocked_gpu_occupied','trace_ran':False,'time_ns':time.time_ns()})
        print('BLOCKED: GPUs occupied; no service started');return 3
    runtime.save(directory/'execution-started.json',{'time_ns':time.time_ns()})
    items=json.loads(subset.read_text());name=plan['name'];started=False;follower=None;monitor=None;capture_started=False
    def replay(case,phase):
        dest=directory/phase/case;dest.mkdir(parents=True)
        selected=copy.deepcopy([items[i] for i in plan['cohorts'][case]])
        for i,item in enumerate(selected):
            item['body']['rid']=f'{phase}/{case}/{i}'
            item['body_sha256']=hashlib.sha256(json.dumps(item['body'],ensure_ascii=False).encode()).hexdigest()
        probes.flush_cache()
        result=load.run_load(runtime.URL,selected,.5 if phase=='capture' else 1e6,dest,timeout=600,drain=600)
        runtime.save(dest/'summary.json',result)
        if result['statuses']!={'COMPLETED':8}:raise RuntimeError(result)
        print(phase,case,result['statuses'],flush=True)
    try:
        runtime.call(plan['command'],capture_output=True);started=True
        with (directory/'server.log').open('w') as log:
            follower=subprocess.Popen(['docker','logs','-f',name],stdout=log,stderr=subprocess.STDOUT)
            monitor=GpuMonitor(directory/'gpu-monitor.jsonl',container=name,interval_s=1).start()
            runtime.wait_ready(name);print('READY',name,flush=True)
            with load.fetch(runtime.URL,'/server_info',timeout=60) as response:info=json.load(response)
            runtime.save(directory/'server-info.json',info)
            if info.get('chunked_prefill_size')!=4096 or info.get('disable_radix_cache') is not True:
                raise ValueError('Resolved chunk/cache mismatch')
            for case in plan['cohorts']:replay(case,'warmup')
            with capture_marker.open('x') as marker:
                json.dump({'run_id':a.run_id,'time_ns':time.time_ns()},marker)
            runtime.save(directory/'start-profile.json',probes.request('/start_profile',
                {'activities':['CUDA_PROFILER'],'output_dir':'/cache/'+plan['relative'],'profile_id':'chain'}))
            capture_started=True
            for case in plan['cohorts']:replay(case,'capture')
            runtime.save(directory/'stop-profile.json',probes.request('/stop_profile'))
    except Exception as error:
        runtime.save(directory/'status.json',{'status':'failed','trace_ran':capture_started,
                     'error':str(error),'time_ns':time.time_ns()})
        raise
    finally:
        if monitor:runtime.save(directory/'gpu-monitor.json',monitor.stop())
        if started:runtime.owned_stop(name)
        if follower:
            try:follower.wait(timeout=30)
            except subprocess.TimeoutExpired:follower.terminate();follower.wait(timeout=10)
    runtime.save(directory/'status.json',{'status':'captured','trace_ran':True})
    print('STOPPED',name,flush=True);return 0

if __name__=='__main__':sys.exit(main())

#!/usr/bin/env python3
"""Bounded qualification captures using the previously validated service manifests."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--arm',choices=('fixed2','lane'),required=True)
    p.add_argument('--run-id',required=True)
    args=p.parse_args()
    root=args.project_root.resolve();checkout=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'tools'))
    import prefill_load as load
    import profile_agentx_cases as probes
    import run_agentx_compare as runtime
    from run_chunk_prefill_compare import configure_profile
    if not runtime.gpu_idle():raise RuntimeError('GPUs must be idle')
    relative='async-hardening-20261005/'+args.run_id
    directory=runtime.CACHE/relative;directory.mkdir(parents=True,exist_ok=False)
    manifest=root/'validation/agentx/2026-10-05/host-slot-sync/model'/('host-a' if args.arm=='fixed2' else 'lane-a')/'manifest.json'
    command=copy.deepcopy(json.loads(manifest.read_text())['command'])
    runtime.OWNER='asyncep-chain-'+args.run_id
    name=runtime.OWNER+'-'+args.arm
    command[command.index('--name')+1]=name
    command[command.index('--label')+1]='asyncep.owner='+runtime.OWNER
    env_index=next(i for i,v in enumerate(command) if v.startswith('PYTHONPATH='))
    hook=checkout/'profiler/hooks'
    command[env_index]=command[env_index].replace('PYTHONPATH=',
        'PYTHONPATH=/workspace/'+str(hook.relative_to(root))+':',1)
    i=command.index(runtime.IMAGE);command[i:i]=['-e','ASYNCEP_REQUEST_TRACE_DIR=/cache/'+relative+'/batches']
    command.append('--disable-radix-cache')
    command=configure_profile(command,relative,'trace')
    source=root/'.runtime-cache/prefill-agentx64-20261003/subset/requests.json'
    data=json.loads(source.read_text());wide=[11,1,4,7,17,12,48,14]
    cohorts={'wide-staggered':wide,'wide-staggered-reversed':list(reversed(wide))}
    native=root/'.runtime-cache/h20/host-slot-sync-20261005/DeepEP/csrc/kernels/elastic/dispatch.hpp'
    runtime.save(directory/'context.json',dict(copy_sources_in_launch_order=list(range(8)),
        copy_order_evidence=dict(symbol='launch_dispatch_streaming_copy',source=str(native),
            sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
            build_manifest_sha256=hashlib.sha256((root/'.runtime-cache/h20/host-slot-sync-20261005/runtime/build-manifest.json').read_bytes()).hexdigest()),
        arm=args.arm,diagnostic_only=True))
    runtime.save(directory/'plan.json',dict(command=command,source_manifest=str(manifest),
        source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),rate=.5,
        hook_sha256=hashlib.sha256((hook/'sitecustomize.py').read_bytes()).hexdigest(),
        subset_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        cohorts={c:[{k:data[i][k] for k in ('id','input_tokens','body_sha256')} for i in ids] for c,ids in cohorts.items()}))
    def replay(case,phase):
        dest=directory/phase/case;dest.mkdir(parents=True)
        items=copy.deepcopy([data[i] for i in cohorts[case]])
        for i,item in enumerate(items):
            item['body']['rid']=f'{phase}/{case}/{i}'
            item['body_sha256']=hashlib.sha256(json.dumps(item['body'],ensure_ascii=False).encode()).hexdigest()
        probes.flush_cache()
        result=load.run_load(runtime.URL,items,.5 if phase=='capture' else 1e6,dest,timeout=600,drain=600)
        runtime.save(dest/'summary.json',result)
        if result['statuses']!={'COMPLETED':8}:raise RuntimeError(result)
        print(phase,case,result['statuses'],flush=True)
    started=False;follower=None
    try:
        runtime.call(command,capture_output=True);started=True
        with (directory/'server.log').open('w') as log:
            follower=subprocess.Popen(['docker','logs','-f',name],stdout=log,stderr=subprocess.STDOUT)
            runtime.wait_ready(name);print('READY',name,flush=True)
            for case in cohorts:replay(case,'warmup')
            runtime.save(directory/'start-profile.json',probes.request('/start_profile',
                {'activities':['CUDA_PROFILER'],'output_dir':'/cache/'+relative,'profile_id':'chain'}))
            for case in cohorts:replay(case,'capture')
            runtime.save(directory/'stop-profile.json',probes.request('/stop_profile'))
    finally:
        if started:runtime.owned_stop(name)
        if follower:
            try:follower.wait(timeout=30)
            except subprocess.TimeoutExpired:follower.terminate();follower.wait(timeout=10)
    print('STOPPED',name,flush=True)


if __name__=='__main__':main()

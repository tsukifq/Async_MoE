#!/usr/bin/env python3
"""Verify archived runs, recompute paired H20 results and retain measurement scope."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE/'measurement-source'))
sys.path.insert(0, str(BASE/'measurement-source/tools'))
from analyze_prefill_rate import analyze_run
from benchmarks.common.compare import read_run


def read(path):
    return json.loads(path.read_text())


def verify(directory, expected):
    manifest = read(directory/'manifest.json')
    assert read(directory/'status.json')['status']=='COMPLETE'
    assert manifest['contract']['profile']=='off'
    command = manifest['command']
    for key,value in expected.items():
        assert key+'='+str(value) in command, (directory, key, value)
    for item in ('SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM=1', 'EP_STREAMING_PACKED_BUFFER_SLOTS=1',
                 'EP_STREAMING_SKIP_BULK_ALLOC=1', 'SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS=78',
                 'EP_STREAMING_COPY_NUM_WARPS=8', 'EP_STREAMING_COPY_DEVICE_WAIT=1',
                 'EP_STREAMING_COMBINE_RETURN_BLOCKS=8', 'SGLANG_DEEPEP_STREAMING_SCALE_PACK=1',
                 'SGLANG_DEEPEP_STREAMING_MERGED_RETURN=0'):
        assert item in command, (directory,item)
    for item in manifest['artifacts']:
        path=directory/item['path']
        raw=path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(path.suffix+'.gz').read_bytes())
        assert hashlib.sha256(raw).hexdigest()==item['sha256'], path
    return manifest


def analyze():
    selection=read(BASE/'selection.json')
    single={}
    for stage, arms in selection['single'].items():
        single[stage]={}
        contracts=[]
        for label, expected in arms.items():
            directory=BASE/stage/label/'asyncep'
            manifest=verify(directory,expected)
            read_run(directory)
            contracts.append(manifest['contract']['engine_arguments'])
            raw=read(directory/'cold-prefill.json')
            samples=[r['elapsed_s'] for r in raw['unprofiled']]
            assert len(samples)==3
            assert all(r['usage']['prompt_tokens']==89016 and r['usage']['completion_tokens']==1 for r in raw['unprofiled'])
            short=read(directory.parent/'asyncep-short-output.json')[0]
            single[stage][label]=dict(samples_s=samples,median_s=statistics.median(samples),
                short_output_sha256=short['output_text_sha256'],
                long_output_sha256=[r['output_text_sha256'] for r in raw['unprofiled']],
                long_visible_text_characters=[r['output_text_characters'] for r in raw['unprofiled']],
                gpu_memory_after_warmup_mib=raw['gpu_memory_after_warmup_mib'])
        assert all(c==contracts[0] for c in contracts)
        baseline=single[stage][selection['single_reference'][stage]]['median_s']
        for value in single[stage].values():
            value['change_percent']=100*(value['median_s']/baseline-1)
    cohorts,identities={},[]
    for label,expected in selection['cohorts'].items():
        directory=BASE/'cohorts'/label/'r0-asyncep'
        verify(directory,expected)
        attribution,rows=analyze_run(directory)
        summary=read(directory/'summary.json')
        assert summary['statuses']=={'COMPLETED':24} and summary['sender_qualified']
        assert sum(r['input_tokens'] for r in rows)==1507017
        assert all(dp['request_process_observations']==3 for dp in summary['dp_observations'].values())
        identities.append([[r[k] for k in ('sequence','request_id','body_sha256','planned_send_s','input_tokens')] for r in rows])
        cohorts[label]=dict(summary=summary,requests=rows,request_mean_s=attribution['request_mean_s'])
    assert all(v==identities[0] for v in identities)
    baseline=cohorts['baseline']['summary']
    for dp,obs in baseline['dp_observations'].items():
        for key in ('prefill_compute_tokens','chunked_prefill_observations','prefill_forward_observations'):
            assert all(obs[key]==c['summary']['dp_observations'][dp][key] for c in cohorts.values()), (dp,key)
    for label,value in cohorts.items():
        value['changes_percent']={key:100*(value['summary'][key]/baseline[key]-1)
            for key in ('cohort_input_tokens_s','latency_p50_s','latency_p95_s')}
        value['paired_requests_faster']=sum(a['latency_s']<b['latency_s'] for a,b in zip(value['requests'],cohorts['baseline']['requests']))
    checks=[]
    for path in sorted((BASE/'checks').glob('check*.json')):
        data=read(path)
        assert data['status']=='PASS' and len(data['ranks'])==8
        assert all(r['bitwise_ablation_equal'] for r in data['ranks'])
        refs=[c for r in data['ranks'] for c in r['reference']]
        assert all(c['pass'] for c in refs)
        checks.append(dict(file=path.name,generations=data['ranks'][0]['generations'],
            references=len(refs),max_nrmse=max((c['nrmse'] for c in refs), default=None),
            max_allocator_retries=max(r['allocator_retries'] for r in data['ranks'])))
    for path in sorted((BASE/'checks').glob('reduce-checks*.json')):
        data=read(path)
        assert data['status']=='PASS' and all(c['bitwise_equal'] for r in data['ranks'] for c in r['checks'])
    return dict(scope='Profiler-off 89K/1-output single requests and frozen 24-request AgentX cohort at 0.5 req/s; '
        'independent restart per arm. Kernel microbench uses pre-ready payloads and excludes external protocol waits. '
        'One restart per treatment arm; the first-stage baseline also has a clean independent repeat. '
        'No saturated throughput, full dataset, statistical confidence or full-model quality claim. '
        'Two single-request stages use separate binaries; compare each to its own control.',
        selection=selection,single=single,cohorts=cohorts,numerical=checks,
        short_outputs_equal=len({v['short_output_sha256'] for arms in single.values() for v in arms.values()})==1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    assert not args.output.exists()
    args.output.write_text(json.dumps(analyze(),indent=2)+'\n')

#!/usr/bin/env python3
"""Recompute four-arm H20 ablation and the independently restarted AgentX pair."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'measurement-source'))
sys.path.insert(0, str(BASE / 'measurement-source/tools'))
from analyze_prefill_rate import analyze_run
from benchmarks.common.compare import read_run

FLAGS = {'baseline': (0, 0), 'scale': (1, 0), 'return': (0, 1), 'both': (1, 1)}
FLAGS.update(both8=(1, 1), scale8=(1, 0), scale4=(1, 0))


def read(path):
    return json.loads(path.read_text())


def verify(directory, label):
    manifest = read(directory / 'manifest.json')
    assert read(directory / 'status.json')['status'] == 'COMPLETE'
    assert manifest['contract']['profile'] == 'off'
    command = manifest['command']
    expected_blocks = {'both8': 8, 'scale8': 8, 'scale4': 4}.get(label)
    blocks = [v for v in command if v.startswith('EP_STREAMING_COMBINE_RETURN_BLOCKS=')]
    assert blocks == ([] if expected_blocks is None else [f'EP_STREAMING_COMBINE_RETURN_BLOCKS={expected_blocks}'])
    for key, value in zip(('SGLANG_DEEPEP_STREAMING_SCALE_PACK', 'SGLANG_DEEPEP_STREAMING_MERGED_RETURN'), FLAGS[label]):
        assert key+'='+str(value) in command
    for item in ('SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM=1', 'EP_STREAMING_PACKED_BUFFER_SLOTS=1',
                 'EP_STREAMING_SKIP_BULK_ALLOC=1', 'SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS=78',
                 'EP_STREAMING_COPY_NUM_WARPS=8', 'EP_STREAMING_COPY_DEVICE_WAIT=1',
                 'EP_STREAMING_COMBINE_REDUCE_BLOCKS=16'):
        assert item in command
    for item in manifest['artifacts']:
        path = directory / item['path']
        data = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(path.suffix+'.gz').read_bytes())
        assert hashlib.sha256(data).hexdigest() == item['sha256'], path
    return manifest


def analyze():
    single, contracts = {}, []
    for label in FLAGS:
        directory = BASE / 'single' / label / 'asyncep'
        manifest = verify(directory, label)
        read_run(directory)
        contracts.append(manifest['contract']['engine_arguments'])
        raw = read(directory / 'cold-prefill.json')
        samples = [r['elapsed_s'] for r in raw['unprofiled']]
        assert len(samples) == 3
        assert all(r['usage']['prompt_tokens'] == 89016 and r['usage']['completion_tokens'] == 1
                   for r in raw['unprofiled'])
        short = read(BASE / 'single' / label / 'asyncep-short-output.json')[0]
        single[label] = dict(samples_s=samples, median_s=statistics.median(samples),
            short_output_sha256=short['output_text_sha256'],
            gpu_memory_after_warmup_mib=raw['gpu_memory_after_warmup_mib'])
    assert all(c == contracts[0] for c in contracts)
    selection = read(BASE / 'selection.json')
    selected = selection['candidate']
    cohorts, identities = {}, []
    for label in selection['cohort_labels']:
        directory = BASE / 'cohorts' / label / 'r0-asyncep'
        verify(directory, label)
        attribution, rows = analyze_run(directory)
        summary = read(directory / 'summary.json')
        assert summary['statuses'] == {'COMPLETED': 24} and summary['sender_qualified']
        assert all(dp['request_process_observations'] == 3 for dp in summary['dp_observations'].values())
        identities.append([[r[k] for k in ('sequence', 'request_id', 'body_sha256', 'planned_send_s', 'input_tokens')]
                           for r in rows])
        cohorts[label] = dict(summary=summary, request_rows=rows, request_mean_s=attribution['request_mean_s'])
    assert all(v == identities[0] for v in identities)
    baseline, candidate = (cohorts[k]['summary'] for k in ('baseline', selected))
    for dp, obs in baseline['dp_observations'].items():
        for key in ('prefill_compute_tokens', 'chunked_prefill_observations', 'prefill_forward_observations'):
            assert all(obs[key] == c['summary']['dp_observations'][dp][key] for c in cohorts.values()), (dp, key)
    numerical = []
    for path in sorted((BASE / 'checks').glob('check*.json')):
        value = read(path)
        assert value['status'] == 'PASS'
        assert all(r['bitwise_ablation_equal'] for r in value['ranks'])
        checks = [v for r in value['ranks'] for v in r['reference']]
        assert all(c['pass'] for c in checks)
        numerical.append(dict(file=path.name, reference_checks=len(checks),
            max_nrmse=max((c['nrmse'] for c in checks), default=None),
            ranks=len(value['ranks']), generations=value['ranks'][0]['generations'],
            max_allocator_retries=max(r['allocator_retries'] for r in value['ranks'])))
    ready = read(BASE / 'checks/ready-return-checks.json')
    assert ready['status'] == 'PASS' and len(ready['ranks']) == 8
    assert all(c['bitwise_equal'] for r in ready['ranks'] for c in r['checks'])
    return dict(scope='H20 EP8; same new binaries across all arms; profiler-off 89K/1-output requests and '
                '24-request AgentX subset at 0.5 req/s. One independent restart per arm per workload. '
                'E2E latency includes real dependencies; protocol waits are never classified as kernel work. '
                'Memory snapshots are not peak measurements.',
                single=single, candidate=selected, short_outputs_equal=len({v['short_output_sha256'] for v in single.values()})==1,
                single_change_percent={k:100*(v['median_s']/single['baseline']['median_s']-1) for k,v in single.items()},
                cohorts=cohorts,
                cohort_changes_percent={label:{key:100*(value['summary'][key]/baseline[key]-1)
                    for key in ('cohort_input_tokens_s', 'latency_p50_s', 'latency_p95_s')}
                    for label,value in cohorts.items()},
                cohort_throughput_change_percent=100*(candidate['cohort_input_tokens_s']/baseline['cohort_input_tokens_s']-1),
                cohort_p50_change_percent=100*(candidate['latency_p50_s']/baseline['latency_p50_s']-1),
                cohort_p95_change_percent=100*(candidate['latency_p95_s']/baseline['latency_p95_s']-1),
                paired_requests_faster=sum(a['latency_s'] < b['latency_s'] for a,b in zip(
                    cohorts[selected]['request_rows'], cohorts['baseline']['request_rows'])),
                numerical_checks=numerical)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    args.output.write_text(json.dumps(analyze(), indent=2)+'\n')

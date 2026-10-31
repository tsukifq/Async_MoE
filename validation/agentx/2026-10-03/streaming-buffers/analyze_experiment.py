#!/usr/bin/env python3
"""Recompute the streaming-buffer ablation from registered raw measurements."""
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
from benchmarks.common.compare import read_run
from analyze_prefill_rate import analyze_run

FLAGS = {'baseline78': (0, 0, 0), 'async-nobulk': (1, 1, 0),
         'async-pool2': (1, 1, 2), 'async-pool1': (1, 1, 1)}


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def verify(directory, label):
    manifest = read(directory / 'manifest.json')
    assert read(directory / 'status.json')['status'] == 'COMPLETE'
    assert manifest['contract']['profile'] == 'off'
    command = manifest['command']
    for key, value in zip(('SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM',
                           'EP_STREAMING_SKIP_BULK_ALLOC', 'EP_STREAMING_PACKED_BUFFER_SLOTS'), FLAGS[label]):
        assert key + '=' + str(value) in command
    for item in ('SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS=78',
                 'EP_STREAMING_COPY_NUM_WARPS=8', 'EP_STREAMING_COPY_DEVICE_WAIT=1',
                 'EP_STREAMING_COMBINE_REDUCE_BLOCKS=16'):
        assert item in command
    for artifact in manifest['artifacts']:
        path = directory / artifact['path']
        raw = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(path.suffix + '.gz').read_bytes())
        assert hashlib.sha256(raw).hexdigest() == artifact['sha256'], path
    return manifest


def analyze():
    single, cohorts, contracts = {}, {}, []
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
        single[label] = dict(median_latency_s=statistics.median(samples), samples_s=samples,
                            short_output_sha256=short['output_text_sha256'],
                            gpu_memory_after_warmup_mib=raw['gpu_memory_after_warmup_mib'],
                            memory_snapshot_is_not_peak=True)
    assert all(c == contracts[0] for c in contracts)
    selected = read(BASE / 'selection.json')['candidate']
    assert selected in ('async-pool1', 'async-pool2')
    identities = []
    for label in ('baseline78', selected):
        directory = BASE / 'cohorts' / label / 'r0-asyncep'
        verify(directory, label)
        attribution, rows = analyze_run(directory)
        summary = read(directory / 'summary.json')
        assert summary['statuses'] == {'COMPLETED': 24} and summary['sender_qualified']
        assert all(dp['request_process_observations'] == 3 for dp in summary['dp_observations'].values())
        identities.append([[r[k] for k in ('sequence', 'request_id', 'body_sha256', 'planned_send_s', 'input_tokens')]
                           for r in rows])
        cohorts[label] = dict(summary=summary, request_rows=rows,
                             request_mean_s=attribution['request_mean_s'])
    assert identities[0] == identities[1]
    baseline, pool = (cohorts[k]['summary'] for k in ('baseline78', selected))
    assert baseline['dp_observations'].keys() == pool['dp_observations'].keys()
    for dp, obs in baseline['dp_observations'].items():
        for key in ('prefill_compute_tokens', 'chunked_prefill_observations', 'prefill_forward_observations'):
            assert obs[key] == pool['dp_observations'][dp][key], (dp, key)
    numerical = read(BASE / 'numerical-summary.json')
    assert len(numerical) == 8 and all(r['max_nrmse'] <= .03 and r['min_cosine'] >= .999 for r in numerical)
    result = dict(
        scope='Profiler-off H20 EP8, 89K/1-output single requests and frozen 24-request '
              'AgentX cohort at 0.5 req/s. E2E includes waits; GPU protocol residency '
              'and host blocking are excluded from known kernel work.',
        single_request=single,
        selected_candidate=selected,
        single_latency_change_percent={label:100*(r['median_latency_s']/single['baseline78']['median_latency_s']-1)
                                       for label,r in single.items() if label != 'baseline78'},
        short_outputs_equal=len({r['short_output_sha256'] for r in single.values()}) == 1,
        cohorts=cohorts,
        cohort_throughput_change_percent=100*(pool['cohort_input_tokens_s']/baseline['cohort_input_tokens_s']-1),
        cohort_p50_change_percent=100*(pool['latency_p50_s']/baseline['latency_p50_s']-1),
        cohort_p95_change_percent=100*(pool['latency_p95_s']/baseline['latency_p95_s']-1),
        paired_requests_faster=sum(a['latency_s'] < b['latency_s'] for a,b in zip(
            cohorts[selected]['request_rows'],cohorts['baseline78']['request_rows'])),
        numerical_checks=numerical, independent_cohort_pairs=1,
        confidence_interval_qualified=False, default_enabled=False)
    profile = BASE / 'diagnostic/launches.json.gz'
    if profile.exists():
        launches = read(profile)
        aligned = read(BASE / 'diagnostic/aligned.json.gz')
        assert launches['matched_layer_rank_pairs'] == aligned['matched_layer_rank_pairs'] == 2064
        assert launches['sha256'] == aligned['trace_sha256']
        result['diagnostic'] = dict(
            trace_sha256=launches['sha256'],
            w13_rank_skew_ms=launches['summary']['w13_rank_skew_ms'],
            memory_apis_by_cpu_phase={phase:{name:v for name,v in row['apis'].items()
                if any(word in name for word in ('Malloc', 'Free', 'EventSynchronize'))}
                for phase,row in launches['phase_summary'].items()},
            known_kernel_work_ms=aligned['known_kernel_work_mean_ms_per_layer'],
            kernel_work_scope=aligned['kernel_work_scope'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    args.output.write_text(json.dumps(analyze(), indent=2) + '\n')

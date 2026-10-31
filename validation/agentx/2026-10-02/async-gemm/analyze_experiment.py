#!/usr/bin/env python3
"""Recompute the bounded async-GEMM experiment from verified raw artifacts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys

BASE = Path(__file__).resolve().parent
FROZEN = BASE / 'measurement-source'
sys.path.insert(0, str(FROZEN))
sys.path.insert(0, str(FROZEN / 'tools'))
from benchmarks.common.compare import read_run
from analyze_prefill_rate import analyze_run


def verify(directory, enabled):
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert json.loads((directory / 'status.json').read_text())['status'] == 'COMPLETE'
    command = manifest['command']
    assert 'SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM=' + str(int(enabled)) in command
    assert 'SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS=78' in command
    assert 'EP_STREAMING_COPY_NUM_WARPS=8' in command
    assert 'EP_STREAMING_COPY_DEVICE_WAIT=1' in command
    assert 'EP_STREAMING_COMBINE_REDUCE_BLOCKS=16' in command
    assert manifest['contract']['profile'] == 'off'
    for artifact in manifest['artifacts']:
        path = directory / artifact['path']
        raw = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(path.suffix + '.gz').read_bytes())
        assert hashlib.sha256(raw).hexdigest() == artifact['sha256']
    return manifest


def analyze():
    single = {}
    cohorts = {}
    contracts = []
    identities = []
    for label in ('baseline78', 'async78'):
        enabled = label == 'async78'
        directory = BASE / 'single' / label / 'asyncep'
        manifest = verify(directory, enabled)
        read_run(directory)
        contracts.append(manifest['contract']['engine_arguments'])
        raw = json.loads((directory / 'cold-prefill.json').read_text())
        samples = [row['elapsed_s'] for row in raw['unprofiled']]
        assert len(samples) == 3
        assert all(row['usage']['prompt_tokens'] == 89016 and row['usage']['completion_tokens'] == 1
                   for row in raw['unprofiled'])
        short = json.loads((BASE / 'single' / label / 'asyncep-short-output.json').read_text())[0]
        single[label] = {'median_latency_s': statistics.median(samples), 'samples_s': samples,
                         'short_output_sha256': short['output_text_sha256']}
        directory = BASE / 'cohorts' / label / 'r0-asyncep'
        verify(directory, enabled)
        attribution, rows = analyze_run(directory)
        summary = json.loads((directory / 'summary.json').read_text())
        assert summary['statuses'] == {'COMPLETED': 24} and summary['sender_qualified']
        assert all(dp['request_process_observations'] == 3 for dp in summary['dp_observations'].values())
        identities.append([[row[k] for k in ('sequence', 'request_id', 'body_sha256', 'planned_send_s', 'input_tokens')]
                           for row in rows])
        cohorts[label] = {'summary': summary, 'request_rows': rows,
                          'end_to_end_request_means_s': attribution['request_mean_s']}
    assert contracts[0] == contracts[1]
    assert identities[0] == identities[1]
    p = cohorts['baseline78']['summary']; a = cohorts['async78']['summary']
    assert p['dp_observations'].keys() == a['dp_observations'].keys()
    for dp, obs in p['dp_observations'].items():
        for key in ('prefill_compute_tokens', 'chunked_prefill_observations', 'prefill_forward_observations'):
            assert obs[key] == a['dp_observations'][dp][key]
    checks = json.loads((BASE / 'numerical-summary.json').read_text())
    assert len(checks) == 3
    result = {
        'scope': 'Profiler-off E2E comparison; 89K input / 1 output single requests and '
                 'a frozen 24-request AgentX cohort at 0.5 req/s. E2E latency includes '
                 'waits; no stage interval or polling residency is treated as pure kernel work.',
        'single_request': single,
        'single_latency_change_percent': 100 * (single['async78']['median_latency_s'] /
                                                 single['baseline78']['median_latency_s'] - 1),
        'short_outputs_equal': single['baseline78']['short_output_sha256'] == single['async78']['short_output_sha256'],
        'cohorts': cohorts,
        'cohort_throughput_change_percent': 100 * (a['cohort_input_tokens_s'] / p['cohort_input_tokens_s'] - 1),
        'cohort_elapsed_change_s': a['elapsed_including_drain_s'] - p['elapsed_including_drain_s'],
        'cohort_p50_change_percent': 100 * (a['latency_p50_s'] / p['latency_p50_s'] - 1),
        'cohort_p95_change_percent': 100 * (a['latency_p95_s'] / p['latency_p95_s'] - 1),
        'paired_requests_faster': sum(ar['latency_s'] < pr['latency_s'] for pr, ar in
                                      zip(cohorts['baseline78']['request_rows'], cohorts['async78']['request_rows'])),
        'numerical_checks': checks,
        'independent_pairs': 1, 'confidence_interval_qualified': False,
        'default_enabled': False,
    }
    profile = BASE / 'profile/async78-aligned.json.gz'
    if profile.exists():
        current = json.loads(gzip.decompress(profile.read_bytes()))
        reference = json.loads(gzip.decompress((BASE.parent / 'kernel-work/async16.json.gz').read_bytes()))
        assert current['steady_forwards'] == reference['steady_forwards'] == 6
        assert current['matched_layer_rank_pairs'] == reference['matched_layer_rank_pairs'] == 2064
        result['diagnostic_kernel_work'] = {
            'scope': current['kernel_work_scope'],
            'baseline_trace_sha256': reference['trace_sha256'],
            'async_trace_sha256': current['trace_sha256'],
            'baseline': reference['known_kernel_work_mean_ms_per_layer'],
            'async': current['known_kernel_work_mean_ms_per_layer'],
            'baseline_is_prior_independent_capture': True,
        }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    args.output.write_text(json.dumps(analyze(), indent=2) + '\n')

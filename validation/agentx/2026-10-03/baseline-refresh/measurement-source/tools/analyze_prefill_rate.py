#!/usr/bin/env python3
"""Attribute a completed prefill rate pilot using verified counter deltas."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from prefill_load import parse_metrics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze_run(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    artifacts = {item['path']: item['sha256'] for item in manifest['artifacts']}
    paths = ('metrics-before.txt', 'metrics-after.txt', 'requests.jsonl', 'summary.json')
    for name in paths:
        if sha(directory / name) != artifacts.get(name):
            raise ValueError(f'Unregistered or changed raw artifact: {directory / name}')
    rows = [json.loads(line) for line in (directory / 'requests.jsonl').read_text().splitlines()]
    if not rows or any(r['status'] != 'COMPLETED' for r in rows):
        raise ValueError('Attribution requires the entire scheduled cohort to complete')
    before = parse_metrics((directory / 'metrics-before.txt').read_text())
    after = parse_metrics((directory / 'metrics-after.txt').read_text())

    def delta(name, **labels):
        values = [value - before.get(key, 0) for key, value in after.items()
                  if key[0] == name and all(dict(key[1]).get(k) == v for k,v in labels.items())]
        if not values:
            raise ValueError(f'Missing metric: {name} {labels}')
        return sum(values)

    count = len(rows)
    for name, labels in [('sglang:e2e_request_latency_seconds_count', {}),
                         ('sglang:queue_time_seconds_count', {}),
                         ('sglang:per_stage_req_latency_seconds_count', {'stage': 'prefill_forward'})]:
        if delta(name, **labels) != count:
            raise ValueError(f'Request-count mismatch: {name}')
    inputs = sum(row['input_tokens'] for row in rows)
    for name, expected in [('sglang:prompt_tokens_histogram_sum', inputs),
                           ('sglang:uncached_prompt_tokens_histogram_sum', inputs),
                           ('sglang:generation_tokens_histogram_sum', count)]:
        if delta(name) != expected:
            raise ValueError(f'Token-count mismatch: {name}')
    total = delta('sglang:e2e_request_latency_seconds_sum')
    queue = delta('sglang:queue_time_seconds_sum')
    prefill = delta('sglang:per_stage_req_latency_seconds_sum', stage='prefill_forward')
    residual = total - queue - prefill
    if residual < 0:
        raise ValueError('Overlapping or inconsistent attribution boundaries')
    chunks = delta('sglang:per_stage_req_latency_seconds_count', stage='chunked_prefill')
    chunk_intervals = delta('sglang:per_stage_req_latency_seconds_sum', stage='chunked_prefill')
    return {
        'directory': str(directory), 'artifact_sha256': {name: sha(directory / name) for name in paths},
        'contract': manifest['contract'], 'completed_requests': count, 'input_tokens': inputs,
        'request_cumulative_s': {'server_e2e': total, 'queue_before_first_forward': queue,
                                 'prefill_interval': prefill, 'residual': residual},
        'request_mean_s': {'server_e2e': total / count, 'queue_before_first_forward': queue / count,
                           'prefill_interval': prefill / count, 'residual': residual / count,
                           'client_send_to_stream_end': statistics.mean(r['latency_s'] for r in rows)},
        'chunk_interval_count': chunks, 'mean_chunk_interval_s': chunk_intervals / chunks,
        'short_requests': [{k: row[k] for k in ('sequence', 'request_id', 'input_tokens', 'latency_s')}
                           for row in rows if row['tier'] == 'short'],
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output file')
    result = {'scope': 'Counter-delta attribution of completed request cohort; profiler off',
              'boundaries': {
                  'queue': 'scheduler wait-queue entry to first forward entry',
                  'prefill': 'first forward entry to first prefill completion; includes inter-chunk scheduling and waits',
                  'residual': 'server e2e minus queue minus prefill; not isolated tokenization or HTTP time',
                  'chunk': 'previous chunk completion to next chunk completion, or first forward entry for initial chunk',
              },
              'limitations': 'Cumulative request durations overlap under concurrency; not node wall-time attribution. Means are additive, p50/p95 are not. No new GPU trace.',
              'rates': []}
    for point in sorted(args.run_directory.glob('r*-public')):
        suffix = point.name[:-len('-public')]
        public, public_rows = analyze_run(point)
        optimized, optimized_rows = analyze_run(args.run_directory / (suffix + '-asyncep'))
        keys = ('request_id', 'body_sha256', 'planned_send_s', 'input_tokens')
        if [[row[k] for k in keys] for row in public_rows] != [[row[k] for k in keys] for row in optimized_rows]:
            raise ValueError('Unpaired request cohort')
        if public['contract'] != optimized['contract']:
            raise ValueError('Contract mismatch')
        delta = {k: optimized['request_cumulative_s'][k] - public['request_cumulative_s'][k]
                 for k in public['request_cumulative_s']}
        shares = {k: 100 * delta[k] / delta['server_e2e']
                  for k in ('queue_before_first_forward', 'prefill_interval', 'residual')}
        result['rates'].append({'rate': public['contract']['rate'], 'public': public,
                                'asyncep': optimized, 'cumulative_request_delta_s': delta,
                                'share_of_cumulative_request_increase_percent': shares})
    if not result['rates']:
        raise ValueError('No paired rate runs found')
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for point in result['rates']:
        print(json.dumps({'rate': point['rate'], 'public_mean_s': point['public']['request_mean_s'],
                          'asyncep_mean_s': point['asyncep']['request_mean_s'],
                          'increase_shares': point['share_of_cumulative_request_increase_percent']}, indent=2))


if __name__ == '__main__':
    main()

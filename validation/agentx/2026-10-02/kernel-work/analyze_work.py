#!/usr/bin/env python3
"""Compare measured compute/transform kernels, excluding unresolved transport."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def analyze():
    here = Path(__file__).resolve().parent
    data = {}
    artifacts = {}
    for arm in ('public', 'async16'):
        path = here / (arm + '.json.gz')
        raw = gzip.decompress(path.read_bytes())
        data[arm] = json.loads(raw)
        artifacts[arm] = {'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'uncompressed_sha256': hashlib.sha256(raw).hexdigest()}
        assert data[arm]['steady_forwards'] == 6
        assert data[arm]['matched_layer_rank_pairs'] == 2064
        assert len(data[arm]['kernel_work_layer_samples']) == 258
    means = {arm: data[arm]['known_kernel_work_mean_ms_per_layer'] for arm in data}
    comparisons = {}
    for population in ('active_source', 'average_expert_rank'):
        p = means['public'][population]
        a = means['async16'][population]
        comparisons[population] = {
            'public_ms_per_layer': p, 'async16_ms_per_layer': a,
            'delta_ms_per_layer': {key: a[key] - p[key] for key in p},
            'known_subset_sum_ms_per_layer': {'public': sum(p.values()), 'async16': sum(a.values())},
            'known_subset_delta_ms_per_layer': sum(a.values()) - sum(p.values()),
        }
    return {
        'scope': data['async16']['kernel_work_scope'],
        'artifacts': artifacts,
        'trace_sha256': {arm: trace['trace_sha256'] for arm, trace in data.items()},
        'steady_forwards': 6, 'layers_per_forward': 43, 'expert_ranks': 8,
        'comparisons': comparisons,
        'excluded_from_work_comparison': [
            'All host/kernel submission gaps and request queueing',
            'W13-end to W2-start elapsed interval; actual activation kernels are counted instead',
            'Dispatch/copy/return/reduce/notify/ACK residency with unresolved protocol waits',
            'Unclassified preparation kernels, including common input quantization',
            'Last-return-end to reduce-end timestamp proxy'],
        'complete_wait_free_ffn_total_available': False,
        'complete_wait_free_communication_delta_available': False,
        'measurement_needed_for_transport': 'Device timestamps after ACK/ready polling '
                                             'and around payload/reduction loops, matched '
                                             'per source, generation and CTA on both paths.',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    args.output.write_text(json.dumps(analyze(), indent=2) + '\n')

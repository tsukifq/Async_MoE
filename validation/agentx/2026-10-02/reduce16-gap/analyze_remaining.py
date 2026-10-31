#!/usr/bin/env python3
"""Recompute the remaining gap using archived, source-aligned observations."""
import argparse
import hashlib
import json
from pathlib import Path


def analyze():
    here = Path(__file__).resolve().parent
    paths = {
        'public': here.parent / 'public-gap-detail/public-aligned.json',
        'async4': here.parent / 'public-gap-detail/asyncep-aligned.json',
        'async16': here / 'asyncep-aligned.json',
        'e2e': here.parent / 'reduce-e2e/report.json',
    }
    data = {key: json.loads(path.read_text()) for key, path in paths.items()}
    arms = ('public', 'async4', 'async16')
    for arm in arms:
        trace = data[arm]
        assert trace['steady_forwards'] == 6
        assert trace['matched_layer_rank_pairs'] == 2064
        assert len(trace['source_aligned_layer_samples']) == 258
    stages = data['public']['source_aligned_ms_per_active_dp_forward']
    means = {
        arm: {key: value / 43 for key, value in
              data[arm]['source_aligned_ms_per_active_dp_forward'].items()}
        for arm in arms
    }
    totals = {arm: sum(values.values()) for arm, values in means.items()}
    delta = {key: means['async16'][key] - means['public'][key] for key in stages}
    gap = sum(delta.values())
    cohort = data['e2e']['cohort_pairs']['16']
    public = cohort['public']['mean_request_s']
    async16 = cohort['asyncep']['mean_request_s']
    request_gap = async16['server_e2e'] - public['server_e2e']
    request_parts = {key: async16[key] - public[key] for key in
                     ('queue_before_first_forward', 'prefill_interval', 'residual')}
    assert abs(sum(request_parts.values()) - request_gap) < 1e-9
    returns = data['async16']['source_aligned_layer_samples']
    assert all(row['details']['all_return_kernel_calls'] == 64 for row in returns)
    tails = [-row['details']['last_return_end_relative_to_source_output_ms'] for row in returns]
    return {
        'scope': 'Independent single-active-DP traces, excluding first forward: '
                 '6 steady forwards, 43 layers, 8 ranks; active input FP8 GPU end '
                 'to active source output GPU end. These stages partition the source '
                 'timeline, not the node dependency DAG or concurrent cohort latency.',
        'source_artifact_sha256': {key: hashlib.sha256(path.read_bytes()).hexdigest()
                                   for key, path in paths.items()},
        'trace_sha256': {arm: data[arm]['trace_sha256'] for arm in arms},
        'ms_per_source_layer': means,
        'total_ms_per_source_layer': totals,
        'async16_delta_to_public_ms_per_layer': delta,
        'net_gap_ms_per_layer': gap,
        'net_gap_ms_per_forward': gap * 43,
        'signed_stage_share_of_net_gap_percent': {key: value / gap * 100
                                                 for key, value in delta.items()},
        'details_mean_ms_per_layer': {arm: data[arm]['source_aligned_details_mean_ms_per_layer']
                                      for arm in arms},
        'last_return_end_to_source_output_ms': {
            'mean': sum(tails) / len(tails), 'min': min(tails), 'max': max(tails),
            'all_returns_end_before_output': all(value >= 0 for value in tails)},
        'mean_request_seconds': {'public': public, 'async16': async16},
        'mean_request_gap_seconds': request_gap,
        'mean_request_gap_components_seconds': request_parts,
        'mean_request_gap_components_percent': {key: value / request_gap * 100
                                              for key, value in request_parts.items()},
        'limitations': 'Reduce GPU duration includes waiting for remote readiness; '
                       'last return kernel end is not the precise visibility time '
                       'of the active source ready flag. Request intervals overlap '
                       'and prefill includes scheduling. Profiler-off E2E scores '
                       'come from reduce-e2e, not the new diagnostic run.',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    args.output.write_text(json.dumps(analyze(), indent=2) + '\n')

#!/usr/bin/env python3
"""Compact diagnostic evidence from qualified time chains; no speedup claims."""
from collections import defaultdict
import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profiler.async_chain import summary
from profiler.migration import summarize_migration


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes())


def aggregate_capture(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    if not values:
        return None
    observed = sum(v['observed_gemm_before_latest_publish_ms'] for v in values)
    upper = sum(v['optimistic_same_group_gemm_upper_ms'] for v in values)
    return dict(observed_gpu_ms=observed, conditional_upper_gpu_ms=upper,
                fraction=observed/upper if upper else None,
                eligible_groups=sum(v['eligible_groups'] for v in values),
                w2_completed_groups=sum(v['groups_w2_complete_before_latest_publish'] for v in values))


def summarize(result):
    cases = {}
    violations = []
    eligible_states = {(r['case'], r['forward'], r['layer']) for r in result['layers'] if r['active_dp'] >= 2}
    window_rows = [r for r in result['ranks'] if (r['case'], r['forward'], r['layer']) in eligible_states]
    for row in result['ranks']:
        for group in row['groups'] or []:
            ready = group['transport_ready_ns']
            if ready is not None and group['w13_start_ns'] < ready:
                violations.append([row['case'], row['forward'], row['layer'], row['dp'], group['group_id']])
    for case in result['summaries']:
        rows = [r for r in result['ranks'] if r['case'] == case]
        capture_rows = [r for r in window_rows if r['case'] == case]
        layers = [r for r in result['layers'] if r['case'] == case]
        host = defaultdict(lambda: dict(calls=0, total_ms=0, max_ms=0))
        for row in rows:
            for api in row['host_api_summary']:
                value = host[api['region']+'/'+api['name']]
                value['calls'] += api['calls']
                value['total_ms'] += api['total_ms']
                value['max_ms'] = max(value['max_ms'], api['max_ms'])
        stats = [r['native_dispatch_stats'] for r in rows if r['native_dispatch_stats'] is not None]
        credit = sum(s.get('credit_waits_delta') or 0 for s in stats)
        credit_layers = sum((s.get('credit_waits_delta') or 0)>0 for s in stats)
        gaps = [r['latest_attention_rank_gaps'] for r in layers if r['latest_attention_rank_gaps'] is not None]
        cases[case] = dict(rank_layers=len(rows), window_rank_layers=len(capture_rows), layer_types=result['summaries'][case],
            capture_before_latest_publish=aggregate_capture(capture_rows, 'capture'),
            capture_before_latest_local_copy=aggregate_capture(capture_rows, 'capture_before_latest_local_copy'),
            capture_active_attention_ranks=aggregate_capture([r for r in capture_rows if r['active_prefill']], 'capture'),
            capture_expert_only_ranks=aggregate_capture([r for r in capture_rows if not r['active_prefill']], 'capture'),
            host_apis=dict(host),
            native=dict(observed_rank_layers=len(stats), credit_waits=credit,
                credit_blocked_rank_layers=credit_layers, credit_blocked_fraction=credit_layers/len(stats) if stats else None,
                shape_waits=sum(s.get('shape_waits_delta') or 0 for s in stats),
                maximum_queued=max((s.get('max_queued') or 0 for s in stats), default=None)),
            latest_attention_rank_gaps_ms={k:summary(g[k] for g in gaps) for k in
                ('layer_span_ms', 'gpu_activity_gap_ms', 'no_attributed_compute_ms', 'gap_outside_compute_return_reduce_ms')},
            early_source_windows_ms={k:summary(r['early_arrival_window'][k] for r in rows if 'early_arrival_window' in r) for k in
                ('span_ms', 'gpu_activity_gap_ms', 'no_attributed_compute_ms')})
    progress = result['cross_generation']
    leads = [r['lead_before_previous_slow_return_ms'] for r in progress['rows'] if r['lead_before_previous_slow_return_ms']>0]
    return dict(schema='async-moe-chain-summary-v1', trace_sha256=result['trace_sha256'],
        qualification=result['qualification'], semantics=result['semantics'], cases=cases,
        capture_scope='Only layer states with at least two active prefill DP sources; rank-summed GPU-ms.',
        readiness_order_violations=violations,
        cross_generation={k:v for k,v in progress.items() if k!='rows'} | dict(
            positive_lead_ms=summary(leads), above_10us=sum(v>.01 for v in leads), above_100us=sum(v>.1 for v in leads)),
        aggregate_capture_before_latest_publish=aggregate_capture(window_rows, 'capture'),
        aggregate_capture_before_latest_local_copy=aggregate_capture(window_rows, 'capture_before_latest_local_copy'),
        aggregate_capture_active_attention_ranks=aggregate_capture([r for r in window_rows if r['active_prefill']], 'capture'),
        aggregate_capture_expert_only_ranks=aggregate_capture([r for r in window_rows if not r['active_prefill']], 'capture'),
        migration_input={k:v for k,v in summarize_migration(result).items() if k!='rows'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('chain', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output')
    result = summarize(read(args.chain))
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(readiness_order_violations=len(result['readiness_order_violations']),
                         cross_generation=result['cross_generation']), indent=2))


if __name__ == '__main__':
    main()

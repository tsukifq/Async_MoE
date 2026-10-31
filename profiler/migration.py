"""Measured early-group GEMM on the slowest source's GPU, for migration."""
from collections import defaultdict

from profiler.async_chain import union_ns


def stats(values):
    values = sorted(values)
    if not values:
        return None
    # Same discrete percentile convention as check_straggler_order.py.
    return {'n': len(values), 'sum': sum(values), 'mean': sum(values) / len(values),
            'p50': values[int(.5 * (len(values) - 1))],
            'p90': values[int(.9 * (len(values) - 1))]}


def summarize_migration(chain):
    ranks = {(r['case'], r['forward'], r['layer'], r['dp']): r for r in chain['ranks']}
    rows, missing = [], []
    for layer in chain['layers']:
        if layer['active_dp'] < 2 or layer['layer_type'] == 'C0':
            continue
        source = layer['latest_attention_dp']
        key = (layer['case'], layer['forward'], layer['layer'], source)
        rank = ranks.get(key)
        if not rank or rank['groups'] is None or rank['points_ns']['attention_end'] is None:
            missing.append(key)
            continue
        a = rank['points_ns']['attention_end']
        early = [g for g in rank['groups'] if source not in g['sources'] and g['has_prefill_work']
                 and g['w13_start_ns'] is not None]
        own = [g for g in rank['groups'] if source in g['sources'] and g['w13_start_ns'] is not None]
        if len(own) != 1:
            missing.append(key)
            continue
        own_start = own[0]['w13_start_ns']
        late = [g for g in early if g['w13_start_ns'] >= a]
        before_own = [g for g in late if g['w13_start_ns'] < own_start]
        intervals = [v for g in early for v in g['gemm_intervals_ns']]
        clipped = [(max(x, a), min(y, own_start)) for x, y in intervals
                   if max(x, a) < min(y, own_start)]
        rows.append({'case': layer['case'], 'forward': layer['forward'], 'layer': layer['layer'],
                     'layer_type': layer['layer_type'], 'source': source,
                     'early_group_count': len(early),
                     'all_early_gemm_kernel_sum_ms': sum(g['gemm_busy_ms'] for g in early),
                     'all_early_gemm_union_ms': union_ns(intervals) / 1e6,
                     'early_gemm_queued_after_attention_kernel_sum_ms': sum(g['gemm_busy_ms'] for g in late),
                     'late_early_groups_starting_before_own_w13_kernel_sum_ms': sum(g['gemm_busy_ms'] for g in before_own),
                     'early_gemm_after_attention_before_own_w13_union_ms': union_ns(clipped) / 1e6})
    fields = ('all_early_gemm_kernel_sum_ms', 'all_early_gemm_union_ms',
              'early_gemm_queued_after_attention_kernel_sum_ms',
              'late_early_groups_starting_before_own_w13_kernel_sum_ms',
              'early_gemm_after_attention_before_own_w13_union_ms')
    forwards = defaultdict(list)
    for rank in chain['ranks']:
        forwards[rank['case'], rank['forward']]
    for row in rows:
        forwards[row['case'], row['forward']].append(row)
    return {'schema': 'async-moe-migration-input-v1', 'trace_sha256': chain['trace_sha256'],
            'scope': 'C4/C128, at least two active prefill DP sources, GPU of latest attention source S.',
            'semantics': {
                'all_early': 'Groups not containing S, with active prefill work; W13 and W2 only.',
                'queued_after_attention': 'Whole GEMM time of groups whose W13 starts at/after S attention end; identical to check_straggler_order.py.',
                'starting_before_own': 'Subset of late early groups starting before the group containing S.',
                'clipped_before_own': 'Actual early GEMM interval union between S attention end and own W13 start.',
                'qualification': 'Measured relocation candidates, not end-to-end speedup: excludes weight/token transfer cost, SM contention and downstream dependencies.',
                'percentiles': 'Discrete floor(p*(n-1)), matching the supplied reproducer.'},
            'summary': {f: stats(r[f] for r in rows) for f in fields},
            'eligible_layers_per_forward': stats(len(v) for v in forwards.values()),
            'captured_prefill_forwards': len(forwards),
            'forwards': [{'case': k[0], 'forward': k[1], 'layers': len(v),
                          **{f: sum(r[f] for r in v) for f in fields}} for k, v in sorted(forwards.items())],
            'missing_group_evidence': missing, 'rows': rows}

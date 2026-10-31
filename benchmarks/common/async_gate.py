"""Predeclared async gate checks, reduced from request and resource ledgers."""
from collections import Counter
import math
import statistics


def geomean(values):
    values = list(values)
    return math.exp(statistics.mean(math.log(v) for v in values)) if values else None


def latency_window(rows, begin, end):
    selected = [r for r in rows if begin <= r['planned_send_s'] < end]
    completed = [r for r in selected if r['status'] == 'COMPLETED']
    return {'begin_s': begin, 'end_s': end, 'scheduled': len(selected),
            'completed': len(completed),
            'latency_geomean_s': geomean(r['latency_s'] for r in completed),
            'request_ids': [r['request_id'] for r in selected]}


def memory_trend(samples, duration_s, tolerance_mib=64):
    """Compare late five-minute medians; flag a >64 MiB sustained rise.

    KV/cache reserve high-water marks can rise during initial warmup. A rise
    in every late window with >64 MiB net growth is a failure. Raw samples
    and per-window medians are retained, including plateau/high-water growth.
    """
    result = {}
    for gpu in range(8):
        medians = []
        for begin in range(300, int(duration_s) - 299, 300):
            values = [g['memory_used_mib'] for s in samples if 'error' not in s
                      and begin <= s['time_s'] < begin + 300
                      for g in s['gpus'] if g['index'] == gpu and g['memory_used_mib'] is not None]
            medians.append(statistics.median(values) if values else None)
        known = all(v is not None for v in medians) and len(medians) >= 4
        growth = medians[-1] - medians[0] if known else None
        sustained = known and growth > tolerance_mib and all(b > a for a, b in zip(medians, medians[1:]))
        # A continued rise over the final three complete windows is also a leak signal.
        sustained = sustained or (known and medians[-1] - medians[-3] > tolerance_mib
                                  and medians[-3] < medians[-2] < medians[-1])
        result[str(gpu)] = {'five_minute_medians_mib_after_initial_window': medians,
                            'late_growth_mib': growth, 'qualified': known,
                            'sustained_growth': bool(sustained)}
    return {'tolerance_mib': tolerance_mib, 'per_gpu': result,
            'passed': all(r['qualified'] and not r['sustained_growth'] for r in result.values())}


def soak_verdict(rows, duration_s, gpu_samples, resource_samples, monitor):
    statuses = dict(Counter(r['status'] for r in rows))
    first = latency_window(rows, 0, 300)
    last = latency_window(rows, duration_s - 300, duration_s)
    drift = (last['latency_geomean_s'] / first['latency_geomean_s'] - 1
             if first['latency_geomean_s'] and last['latency_geomean_s'] else None)
    windows = [latency_window(rows, begin, min(begin + 300, duration_s))
               for begin in range(0, int(duration_s), 300)]
    samples = [s for s in resource_samples if 'error' not in s]
    counters = [a for s in samples for a in s['allocators']]
    ranks = {a['dp_rank'] for a in counters}
    allocator_known = bool(samples) and ranks == set(range(8)) and not any('error' in s for s in resource_samples)
    allocator_zero = allocator_known and all(a['num_alloc_retries'] == 0 and a['num_ooms'] == 0 for a in counters)
    memory = memory_trend(gpu_samples, duration_s)
    checks = {
        'continuous_arrivals_at_least_30_min': len(rows) >= 901 and rows[-1]['actual_send_s'] is not None
            and rows[-1]['actual_send_s'] - rows[0]['actual_send_s'] >= 1800,
        'all_requests_completed': bool(rows) and statuses == {'COMPLETED': len(rows)},
        'latency_drift_within_3_percent': drift is not None and abs(drift) <= .03,
        'gpu_memory_no_sustained_growth': memory['passed'],
        'allocator_retries_and_ooms_zero': allocator_zero,
        'environment_qualified': monitor['qualified'],
        'sender_lag_within_100_ms': max((r['actual_send_s'] - r['planned_send_s'] for r in rows
                                       if r['actual_send_s'] is not None), default=math.inf) <= .1,
    }
    return {'passed': all(checks.values()), 'checks': checks, 'statuses': statuses,
            'duration_s': duration_s, 'first_window': first, 'last_window': last,
            'matched_first_last_request_order': first['request_ids'] == last['request_ids'],
            'latency_drift_percent': None if drift is None else drift * 100,
            'five_minute_windows': windows, 'gpu_memory': memory,
            'allocator_samples': len(samples), 'allocator_ranks': sorted(ranks),
            'allocator_retry_max': max((a['num_alloc_retries'] for a in counters), default=None),
            'rss_kib_first': samples[0]['rss_kib_total'] if samples else None,
            'rss_kib_last': samples[-1]['rss_kib_total'] if samples else None,
            'rss_kib_max': max((s['rss_kib_total'] for s in samples), default=None)}


def burst_verdict(public_rows, fixed_rows):
    inputs = lambda rows: [(r['request_id'], r['input_tokens'], r['body_sha256']) for r in rows]
    complete = all(len(rows) == 8 and all(r['status'] == 'COMPLETED' for r in rows)
                   for rows in (public_rows, fixed_rows))
    same = inputs(public_rows) == inputs(fixed_rows)
    public = geomean(r['latency_s'] for r in public_rows if r['status'] == 'COMPLETED')
    fixed = geomean(r['latency_s'] for r in fixed_rows if r['status'] == 'COMPLETED')
    ratio = fixed / public if public and fixed else None
    checks = {'same_verified_inputs': same, 'all_requests_completed': complete,
              'latency_regression_at_most_3_percent': ratio is not None and ratio <= 1.03,
              'burst_sent_within_100_ms': all(max(r['actual_send_s'] for r in rows) < .1
                                             for rows in (public_rows, fixed_rows)) if complete else False}
    return {'passed': all(checks.values()), 'checks': checks,
            'public_latency_geomean_s': public, 'fixed2_latency_geomean_s': fixed,
            'fixed2_regression_percent': (ratio - 1) * 100 if ratio is not None else None,
            'qualification': 'One profiler-off burst block; a collapse gate, not a precise speedup estimate.'}

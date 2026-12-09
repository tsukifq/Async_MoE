"""P0 pilot selection frozen by the user's 2026-10-20 14:50 decision."""
from collections import Counter
import json
from pathlib import Path

import numpy as np


LOW_RATES = (.5, .25)
CACHE_RATES = (.25, .5, 1., 2., 4., 8., 16.)
FLOOR_NOTE = "按用户下限采用，未满足原'基本不排队'条件"


class PilotRejected(ValueError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = dict(report, selected=False, stopped_reason=message)


def queue_stats(client_dir, window):
    """Queue-positive snapshots and per-DP waiting counts, in offered time."""
    directory = Path(client_dir)
    planned = json.loads((directory/'arrival-process.json').read_text())['planned_s']
    begin, end = (planned[i] for i in window)
    snapshots, errors = [], 0
    for line in (directory/'loads.jsonl').read_text().splitlines():
        row = json.loads(line)
        if not begin <= row['t'] < end:
            continue
        loads = row.get('loads', {}).get('loads') if isinstance(row.get('loads'), dict) else None
        if not isinstance(loads, list) or {v.get('dp_rank') for v in loads} != set(range(8)) or len(loads) != 8:
            errors += 1
            continue
        values = {}
        for rank in loads:
            n = rank.get('num_waiting_reqs')
            if type(n) is not int or n < 0:
                raise ValueError('invalid per-DP num_waiting_reqs')
            values[rank['dp_rank']] = n
        snapshots.append(values)
    per_dp = {}
    for d in range(8):
        values = [s[d] for s in snapshots]
        per_dp[str(d)] = dict(samples=len(values), counts={str(k): v for k, v in sorted(Counter(values).items())},
            mean=float(np.mean(values)) if values else None, max=max(values) if values else None,
            p50=float(np.quantile(values, .5)) if values else None,
            p90=float(np.quantile(values, .9)) if values else None,
            p99=float(np.quantile(values, .99)) if values else None)
    return dict(samples=len(snapshots), errors=errors,
        queue_snapshot_fraction=sum(any(s.values()) for s in snapshots)/len(snapshots) if snapshots else None,
        per_DP_waiting_requests=per_dp, offered_window_seconds=[begin, end],
        scope='all8 complete /v1/loads samples at planned window times; fraction with any DP waiting; raw loads retained')


def run_pilot(run_cell, window, *, persist=lambda report: None):
    """No GPU/lifecycle logic here: cells use the controller's audited service."""
    report = dict(selected=False, samples=[], low_floor=.25, low_test_order=list(LOW_RATES),
        cache_test_rates=list(CACHE_RATES),
        low_criterion='.5: valid, not saturated, queue-positive samples<=5%; .25: valid, not saturated, queue recorded',
        high_criterion='highest valid cache-aware point strictly above low, below first invalid/capacity neighbor',
        frozen_from='P0 only, real round_robin/cache_aware_rank; user 2026-10-20 14:50')
    def reject(message):
        failed = PilotRejected(message, report)
        persist(failed.report)
        raise failed
    low = None
    for rate in LOW_RATES:
        metric = run_cell('round_robin', rate, 'pilot-round_robin-'+str(rate))
        q = queue_stats(metric['cell'], window)
        metric.update(queue_snapshot_fraction=q['queue_snapshot_fraction'], queue_statistics=q)
        report['samples'].append(metric)
        valid = metric['valid'] and not metric['saturated']
        original = valid and bool(q['samples']) and q['queue_snapshot_fraction'] <= .05
        metric['original_basic_unqueued_condition'] = original
        if original or (rate == .25 and valid):
            low = rate
            report.update(low=rate, low_queue_statistics=q,
                low_selected_by_user_floor=not original,
                low_selection_note=FLOOR_NOTE if not original else '满足原基本不排队条件')
            persist(report)
            break
        persist(report)
    if low is None:
        reject('round_robin .25 is invalid or saturated; stop at user floor, no lower RPS')
    valid_cache, bracketed = [], False
    for rate in CACHE_RATES:
        if rate < low:
            continue
        metric = run_cell('cache_aware_rank', rate, 'pilot-cache_aware_rank-'+str(rate))
        report['samples'].append(metric)
        if metric['valid'] and not metric['saturated']:
            valid_cache.append(metric)
        else:
            bracketed = True
            break
        persist(report)
    candidates = [m for m in valid_cache if m['rps'] > low]
    if not candidates:
        reject('no valid cache-aware point above low; do not lower round_robin below .25')
    if not bracketed:
        reject('cache-aware knee not bracketed by an invalid/capacity neighbor')
    report.update(selected=True, high=candidates[-1]['rps'], cache_knee_bracketed=True)
    persist(report)
    return report

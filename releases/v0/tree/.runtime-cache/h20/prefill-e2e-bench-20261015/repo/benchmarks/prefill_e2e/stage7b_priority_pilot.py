"""User16:08: observe CA@.5 immediately after RR@.5, without changing gates."""
from benchmarks.prefill_e2e.stage7b_pilot import CACHE_RATES, FLOOR_NOTE, PilotRejected, queue_stats


def key(policy, rate):
    return policy+'@'+format(rate, 'g')


def run_pilot(run_cell, window, *, completed=None, persist=lambda r: None, on_point=lambda m: None):
    completed = completed or {}
    report = dict(selected=False, samples=[], low_floor=.25, low_test_order=[.5,.25],
        priority_order=['round_robin@0.5','cache_aware_rank@0.5'], reused_cells=[], scan_order=[],
        low_criterion='.5: valid, not saturated, queue-positive samples<=5%; .25: valid, not saturated, queue recorded',
        high_criterion='highest valid point strictly above low before first invalid/capacity scan neighbor',
        frozen_from='P0 only; user2026-10-20 16:08 priority order, gates unchanged')
    seen = {}
    def probe(policy, rate):
        name = key(policy, rate)
        if name in seen:
            return seen[name]
        if name in completed:
            m = dict(completed[name])
            if (m['policy'] != policy or m['rps'] != rate or m['window'] != list(window)
                    or not m['JIT_unchanged']):
                raise ValueError('completed pilot cell contract mismatch')
            report['reused_cells'].append(name)
        else:
            m = run_cell(policy, rate, 'pilot-'+policy+'-'+str(rate))
        q = queue_stats(m['cell'], window)
        m.update(queue_snapshot_fraction=q['queue_snapshot_fraction'], queue_statistics=q)
        seen[name] = m
        report['samples'].append(m)
        persist(report)
        on_point(m)
        return m
    def reject(message):
        error = PilotRejected(message, report)
        persist(error.report)
        raise error
    def quiet(m):
        q = m['queue_statistics']
        return m['valid'] and not m['saturated'] and bool(q['samples']) and q['queue_snapshot_fraction'] <= .05
    half = probe('round_robin', .5)
    probe('cache_aware_rank', .5)
    low_metric = half if quiet(half) else probe('round_robin', .25)
    if not low_metric['valid'] or low_metric['saturated']:
        reject('round_robin .25 is invalid or saturated; stop at user floor, no lower RPS')
    low = low_metric['rps']
    original = quiet(low_metric)
    low_metric['original_basic_unqueued_condition'] = original
    report.update(low=low, low_queue_statistics=low_metric['queue_statistics'],
        low_selected_by_user_floor=not original,
        low_selection_note=FLOOR_NOTE if not original else '满足原基本不排队条件')
    persist(report)
    valid, bracketed = [], False
    for rate in CACHE_RATES:
        if rate < low:
            continue
        report['scan_order'].append(key('cache_aware_rank', rate))
        m = probe('cache_aware_rank', rate)
        if m['valid'] and not m['saturated']:
            valid.append(m)
        else:
            bracketed = True
            break
    candidates = [m for m in valid if m['rps'] > low]
    if not candidates:
        reject('no valid cache-aware point above low within the original ascending knee scan; no low/2 fallback')
    if not bracketed:
        reject('cache-aware knee not bracketed by an invalid/capacity neighbor')
    report.update(selected=True, high=candidates[-1]['rps'], cache_knee_bracketed=True)
    persist(report)
    return report

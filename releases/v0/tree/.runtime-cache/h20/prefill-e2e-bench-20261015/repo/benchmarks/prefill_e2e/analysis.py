"""Per-cell validity and metrics, then paired public/AsyncMoE comparison.

The unit of replication is a restart block (one server lifetime per arm); the
requests, ranks and layers inside a cell are not independent samples. Within a
block both arms replay the same frozen requests, so the comparison is the
geometric mean of per-request latency ratios over the measurement window,
aggregated across blocks on the log scale.
"""
import json
import math
from pathlib import Path

import numpy as np
from benchmarks.prefill_e2e.arrivals import window_duration

# Two-sided 95% Student t quantiles for small block counts.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}

DEFAULT_RULES = dict(max_held_fraction=0.01, max_dispatch_lag_p99_s=0.05, saturation_latency_drift=1.5)


def t95(df):
    keys = sorted(T95)
    return T95[max(k for k in keys if k <= df)] if df >= 1 else math.inf


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def quantiles(values, qs=(.5, .9, .95, .99)):
    return {f'p{int(q*100)}': float(np.quantile(values, q)) for q in qs} if len(values) else {}


def geomean(values):
    values = np.asarray(values, dtype=float)
    return float(np.exp(np.log(values).mean())) if values.size else None


def routing_receipt(rows):
    """How the gateway actually routed: ranks used and next-turn rank affinity per chain."""
    by_chain = {}
    for r in rows:
        if r['status'] == 'COMPLETED' and r.get('dp_rank') is not None:
            by_chain.setdefault(r['chain'], []).append(r['dp_rank'])
    follow = [a == b for ranks in by_chain.values() for a, b in zip(ranks, ranks[1:])]
    return dict(ranks_used=sorted({x for v in by_chain.values() for x in v}),
                next_turn_same_rank=sum(follow)/len(follow) if follow else None,
                chains_single_rank=sum(len(set(v)) == 1 for v in by_chain.values())/max(1, len(by_chain)))


def cell_metrics(cell_dir, workload_requests, window, rules=DEFAULT_RULES, expect=None):
    """Metrics of one (arm, block, policy, RPS) cell over the frozen window.

    ``expect`` holds policy invariants from policies.json (e.g. consistent
    hashing must keep every chain on one rank); a violation invalidates the cell.
    """
    rows = read_jsonl(Path(cell_dir)/'requests.jsonl')
    summary = json.loads((Path(cell_dir)/'client-summary.json').read_text())
    rps = summary['rps']
    start, end = window
    expected = {r['id']: r for r in workload_requests}
    if [r['id'] for r in rows] != [r['id'] for r in workload_requests]:
        raise ValueError(f'{cell_dir}: replayed order differs from the frozen workload')
    finished = {r['id']: r.get('finished_s') for r in rows}
    in_window = [r for r in rows if start <= r['sequence'] < end]
    ok = [r for r in in_window if r['status'] == 'COMPLETED']
    latency = np.array([r['finished_s']-r['sent_s'] for r in ok])
    lag = np.array([r['dispatched_s']-r['planned_s'] for r in rows if 'dispatched_s' in r])
    held = [r for r in rows if r.get('held')]
    held_in_window = [r for r in in_window if r.get('held')]
    # A dependency still in flight when its child became due (gate off) or was held (gate on).
    late_parent = sum(any((finished.get(d) or math.inf) > r.get('sent_s', math.inf) for d in r['deps'])
                      for r in rows if r['deps'] and 'sent_s' in r)
    prompt = sum(r['prompt_tokens'] for r in ok)
    cached = sum(r['cached_tokens'] or 0 for r in ok)
    duration = window_duration(rows, start, end, rps)
    ranks = {}
    for r in ok:
        x = ranks.setdefault(str(r.get('dp_rank')), dict(requests=0, uncached_tokens=0, prompt_tokens=0, cached_tokens=0))
        x['requests'] += 1
        x['uncached_tokens'] += r['prompt_tokens']-(r['cached_tokens'] or 0)
        x['prompt_tokens'] += r['prompt_tokens']
        x['cached_tokens'] += r['cached_tokens'] or 0
    for rank in ranks.values():
        rank['hit_ratio'] = rank['cached_tokens']/rank['prompt_tokens'] if rank['prompt_tokens'] else None
    uncached_by_rank = [ranks.get(str(k), {}).get('uncached_tokens', 0) for k in range(8)]
    quarter = max(1, len(ok)//4)
    drift = (float(np.median(latency[-quarter:]))/float(np.median(latency[:quarter]))) if len(ok) >= 8 else None
    theoretical_new = sum(expected[r['id']]['expected_new_tokens'] for r in ok)
    theoretical_hit = 1-theoretical_new/prompt if prompt else None
    problems = []
    if summary.get('saturated_abort'):
        problems.append(f'saturated: more than {summary["saturation_inflight"]} requests outstanding; aborted')
    # Requests after the window may legitimately be skipped once the window drained.
    broken = [r for r in rows if r['status'] not in ('COMPLETED', 'NOT_SENT_AFTER_WINDOW')
              or (r['sequence'] < end and r['status'] != 'COMPLETED')]
    if broken and not summary.get('saturated_abort'):
        problems.append('incomplete: '+json.dumps(summary['statuses']))
    if len(held_in_window)/max(1, len(in_window)) > rules['max_held_fraction']:
        problems.append(f'held {len(held_in_window)}/{len(in_window)} > {rules["max_held_fraction"]:.0%}: '
                        'RPS beyond the dependency-valid range')
    if lag.size and np.quantile(lag, .99) > rules['max_dispatch_lag_p99_s']:
        problems.append(f'client dispatch lag p99 {np.quantile(lag, .99):.3f}s')
    routing = routing_receipt(rows)
    for key, minimum in (expect or {}).items():
        if routing.get(key) is not None and routing[key] < minimum:
            problems.append(f'routing invariant {key}={routing[key]:.3f} < {minimum}')
    saturated = bool(summary.get('saturated_abort')) or (drift is not None and drift > rules['saturation_latency_drift'])
    return dict(cell=str(cell_dir), rps=rps, valid=not problems, problems=problems, saturated=saturated,
                window=[start, end], window_requests=len(in_window), window_completed=len(ok),
                offered_window_seconds=duration,
                latency_geomean_s=geomean(latency), latency_s=quantiles(latency), latency_drift=drift,
                held=len(held), held_in_window=len(held_in_window), late_parent=late_parent, dispatch_lag_p99_s=float(np.quantile(lag, .99)) if lag.size else None,
                held_fraction=len(held_in_window)/max(1, len(in_window)),
                held_seconds=quantiles([r.get('held_seconds', 0) for r in held_in_window]),
                offered_input_tokens_per_s=prompt/duration, uncached_tokens_per_s=(prompt-cached)/duration,
                cache_hit_ratio=cached/prompt if prompt else None,
                theoretical_hit_ratio=theoretical_hit,
                actual_over_theoretical_hit=(cached/prompt)/theoretical_hit if theoretical_hit else None,
                theoretical_new_over_actual_uncached=theoretical_new/max(1, prompt-cached),
                ranks=ranks, routing=routing, uncached_rank_imbalance=(max(uncached_by_rank)/np.mean(uncached_by_rank)) if any(uncached_by_rank) else None,
                latency_by_id={r['id']: r['finished_s']-r['sent_s'] for r in ok})


def pair(base, candidate):
    """Candidate/base per-request latency ratio geomean over requests completed in both windows."""
    common = sorted(set(base['latency_by_id']) & set(candidate['latency_by_id']))
    if not common:
        return None
    logs = [math.log(candidate['latency_by_id'][i]/base['latency_by_id'][i]) for i in common]
    return dict(requests=len(common), log_ratio=float(np.mean(logs)), ratio=math.exp(float(np.mean(logs))),
                valid=base['valid'] and candidate['valid'])


def aggregate(pairs):
    """Across restart blocks: mean log ratio with a t interval (blocks are the replicates)."""
    logs = [p['log_ratio'] for p in pairs if p and p['valid']]
    n = len(logs)
    if not n:
        return dict(blocks=0)
    mean = float(np.mean(logs))
    half = t95(n-1)*float(np.std(logs, ddof=1))/math.sqrt(n) if n > 1 else math.inf
    return dict(blocks=n, ratio=math.exp(mean), latency_change=math.exp(mean)-1,
                ci95=[math.exp(mean-half)-1, math.exp(mean+half)-1] if n > 1 else None,
                invalid_blocks=sum(1 for p in pairs if not (p and p['valid'])))


def markdown(report):
    lines = ['| policy | RPS | public geomean s | AsyncMoE geomean s | latency change (95% CI) | blocks | hit ratio P/A | uncached tok/s P/A | notes |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in report['rows']:
        agg = row['aggregate']
        ci = agg.get('ci95')
        change = f'{agg["latency_change"]:+.1%}' + (f' ({ci[0]:+.1%}, {ci[1]:+.1%})' if ci else '') if agg.get('blocks') else '—'
        def mean(arm, key):
            vals = [c[key] for c in row['cells'].get(arm, []) if c.get(key) is not None]
            return float(np.mean(vals)) if vals else None
        fmt = lambda v, f: format(v, f) if v is not None else '—'
        notes = sorted({p for arm in row['cells'] for c in row['cells'][arm] for p in c['problems']}
                       | ({'saturated'} if any(c['saturated'] for arm in row['cells'] for c in row['cells'][arm]) else set()))
        lines.append(f'| {row["policy"]} | {row["rps"]:g} | {fmt(mean(report["base"], "latency_geomean_s"), ".3f")} | '
                     f'{fmt(mean(report["candidate"], "latency_geomean_s"), ".3f")} | {change} | {agg.get("blocks", 0)} | '
                     f'{fmt(mean(report["base"], "cache_hit_ratio"), ".3f")}/{fmt(mean(report["candidate"], "cache_hit_ratio"), ".3f")} | '
                     f'{fmt(mean(report["base"], "uncached_tokens_per_s"), ",.0f")}/{fmt(mean(report["candidate"], "uncached_tokens_per_s"), ",.0f")} | '
                     f'{"; ".join(notes)} |')
    return '\n'.join(lines)+'\n'

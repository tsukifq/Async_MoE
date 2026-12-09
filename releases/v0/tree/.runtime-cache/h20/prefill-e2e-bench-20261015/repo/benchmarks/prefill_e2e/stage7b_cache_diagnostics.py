"""Route-specific cache references and passive evidence of radix eviction.

References are the user's corrected CPU radix simulation, not new GPU gates.
The existing host KV scraper already fetches /metrics; extend only its filter.
"""
from collections import Counter
import importlib
import json
from pathlib import Path
import time


REFERENCES = {
    'round_robin': dict(hit_ratio=.570, uncached_tokens_per_request=36300,
        assumptions='fixed request k -> DP k mod8, page256, unlimited capacity'),
    'cache_aware_rank': dict(hit_ratio=.939, uncached_tokens_per_request=5100,
        assumptions='ideal cache-aware prefix reuse, page256, unlimited capacity'),
}
REFERENCE_WINDOW = [128, 700]
EVICTION_METRICS = ('evicted_tokens_total', 'eviction_duration_seconds_count')


def configure_monitor(module=None):
    monitor = module or importlib.import_module('kv_usage_receipt')
    before = monitor.METRICS
    monitor.METRICS = tuple(dict.fromkeys((*before, *EVICTION_METRICS)))
    return dict(added_metrics=[m for m in EVICTION_METRICS if m not in before],
        source=getattr(monitor, '__file__', None), poll_interval_unchanged=True,
        extra_HTTP_requests=False, runtime_source_changed=False)


def clock_anchor():
    before = time.monotonic_ns()
    wall = time.time_ns()
    after = time.monotonic_ns()
    return dict(wall_minus_monotonic_lower_s=(wall-after)/1e9,
                wall_minus_monotonic_upper_s=(wall-before)/1e9)


def jsonl(path):
    path = Path(path)
    if not path.exists():
        return
    # A live append may expose the unfinished final line. Fully written lines
    # are never silently skipped if invalid.
    with path.open() as stream:
        for line in stream:
            if line.endswith('\n') and line.strip():
                yield json.loads(line)


def request_interval(client_dir, metric):
    process = json.loads((Path(client_dir)/'arrival-process.json').read_text())
    rows = jsonl(Path(client_dir)/'requests.jsonl')
    start, end = metric['window']
    selected = [r for r in rows if start <= r['sequence'] < end]
    finished = [r['finished_s'] for r in selected if 'finished_s' in r]
    origin = process['origin_monotonic_s']
    return dict(begin=origin+process['planned_s'][start],
                end=origin+max(finished) if finished else None, completed=len([
                    r for r in selected if r['status'] == 'COMPLETED']), selected=len(selected),
                scope='first measured request planned arrival through last measured request completion; request indices [start,end)')


def wait_for_counter_tail(service_dir, end_wall_s, *, timeout=2.):
    """Outside replay, let the existing scraper finish an after-window sample."""
    deadline = time.monotonic()+timeout
    path = Path(service_dir)/'kv-metrics.jsonl'
    while time.monotonic() < deadline:
        if path.exists():
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size-131072))
                lines = stream.read().splitlines()
            for line in reversed(lines[:-1]):
                try:
                    if json.loads(line).get('time', 0) >= end_wall_s:
                        return True
                    break
                except (ValueError, UnicodeDecodeError):
                    continue
        time.sleep(.05)
    return False


def counter_evidence(samples, begin_wall, end_wall):
    """Each serial scrape's actual read is bracketed by consecutive starts.

    Changes between two entirely interior scrapes prove window activity.
    Equal counters bracketing the whole window prove no counter increment.
    Boundary-only changes, missing counters or resets remain unknown.
    """
    records = []
    for i, row in enumerate(samples[:-1]):
        values = {m['key']:m['value'] for m in row.get('metrics', [])
                  if m['key'].split('{')[0] == 'sglang:evicted_tokens_total'}
        if values and not row.get('error'):
            records.append(dict(lower=row['time'], upper=samples[i+1]['time'], values=values))
    reset = any(set(a['values']) != set(b['values']) or any(
        b['values'][k] < v for k, v in a['values'].items() if k in b['values'])
        for a, b in zip(records, records[1:]) if a['upper'] >= begin_wall and b['lower'] <= end_wall)
    inside = [r for r in records if r['lower'] >= begin_wall and r['upper'] <= end_wall]
    before = [r for r in records if r['upper'] <= begin_wall]
    after = [r for r in records if r['lower'] >= end_wall]
    occurred, delta = None, None
    if not reset and len(inside) >= 2 and set(inside[0]['values']) == set(inside[-1]['values']):
        delta = sum(inside[-1]['values'].values())-sum(inside[0]['values'].values())
        if delta > 0:
            occurred = True
    outer = None
    if not reset and before and after and set(before[-1]['values']) == set(after[0]['values']):
        outer = sum(after[0]['values'].values())-sum(before[-1]['values'].values())
        if outer == 0:
            occurred = False
    return dict(occurred=occurred, interior_evicted_counter_delta=delta, enclosing_counter_delta=outer,
        reset_or_series_change=reset, observed_series=sorted({k for r in records for k in r['values']}),
        interior_samples=len(inside), enclosing_samples=bool(before and after),
        scope='pool-token eviction counter; may include auxiliary components; no per-DP labels are invented')


def eviction_evidence(service_dir, interval, anchors, observer):
    if interval['end'] is None:
        return dict(occurred=None, reason='no measured completion')
    lo = min(a['wall_minus_monotonic_lower_s'] for a in anchors)-1e-6
    hi = max(a['wall_minus_monotonic_upper_s'] for a in anchors)+1e-6
    begin_wall, end_wall = interval['begin']+hi, interval['end']+lo
    # Enlarge the interval for a proof of absence, shrink it for a proof of
    # positive interior activity. Preserve the uncertainty in the receipt.
    samples = [dict(time=r['time'], error=r.get('error'), metrics=[m for m in r.get('metrics', [])
        if m['key'].split('{')[0] == 'sglang:evicted_tokens_total'])
        for r in jsonl(Path(service_dir)/'kv-metrics.jsonl')]
    inner = counter_evidence(samples, begin_wall, end_wall)
    outer = counter_evidence(samples, interval['begin']+lo, interval['end']+hi)
    counter = inner
    if inner['occurred'] is not True:
        counter = outer if outer['occurred'] is False else dict(inner, occurred=None)
    nodes = {str(d): dict(BlockRemoved=0, first_publish_time_s=None, last_publish_time_s=None) for d in range(8)}
    boundary = 0
    clear = Counter()
    for row in jsonl(Path(service_dir)/'kv-events.jsonl'):
        timestamp = row['publisher_time']
        removed = row['events'].get('BlockRemoved', 0)
        if begin_wall <= timestamp < end_wall:
            d = str(row['rank'])
            nodes[d]['BlockRemoved'] += removed
            if removed:
                if nodes[d]['first_publish_time_s'] is None:
                    nodes[d]['first_publish_time_s'] = timestamp
                nodes[d]['last_publish_time_s'] = timestamp
            if row['events'].get('AllBlocksCleared', 0):
                clear[d] += row['events']['AllBlocksCleared']
        elif removed and interval['begin']+lo <= timestamp < interval['end']+hi:
            boundary += removed
    total = sum(r['BlockRemoved'] for r in nodes.values())
    # BlockRemoved proves node removal; a flat aggregate pool counter can
    # prove absence. A positive pool counter alone does not identify which
    # component evicted or establish full-node removal.
    nodes_occurred = True if total else (False if counter['occurred'] is False and not boundary else None)
    return dict(occurred=True if total else counter['occurred'], radix_node_removal_observed=nodes_occurred,
        window=interval, wall_minus_monotonic_bounds_s=[lo, hi], counter=counter,
        per_DP_nodes=nodes, BlockRemoved=total, boundary_ambiguous_BlockRemoved=boundary,
        AllBlocksCleared_in_window=dict(clear), observer=observer,
        scope='BlockRemoved counted at publisher batch timestamp, not receive time; node events are not page/token counts; AllBlocksCleared is excluded',
        cause='no inference that capacity/LRU, full KV, or auxiliary-pool pressure caused a given removal')


def attach(metric, policy, service_dir, client_dir, anchors, observer):
    ranks = {str(d): dict(metric.get('ranks', {}).get(str(d), {})) for d in range(8)}
    for rank in ranks.values():
        rank.setdefault('requests', 0)
        rank.setdefault('prompt_tokens', 0)
        rank.setdefault('cached_tokens', 0)
        rank['hit_ratio'] = rank['cached_tokens']/rank['prompt_tokens'] if rank['prompt_tokens'] else None
        rank['uncached_tokens_per_request'] = (rank['prompt_tokens']-rank['cached_tokens'])/rank['requests'] if rank['requests'] else None
    prompt = sum(r['prompt_tokens'] for r in ranks.values())
    cached = sum(r['cached_tokens'] for r in ranks.values())
    count = sum(r['requests'] for r in ranks.values())
    actual = cached/prompt if prompt else None
    reference = REFERENCES.get(policy) if metric['window'] == REFERENCE_WINDOW else None
    interval = request_interval(client_dir, metric)
    evidence = eviction_evidence(service_dir, interval, anchors, observer)
    comparison = dict(window=metric['window'], policy=policy, requests=count, hit_ratio=actual,
        uncached_tokens_per_request=(prompt-cached)/count if count else None, per_DP=ranks,
        route_reference=reference, actual_over_reference=actual/reference['hit_ratio'] if actual is not None and reference else None,
        reference_source='user/Claude corrected token-level CPU radix simulation, 2026-10-20; rounded values; not independently rerun',
        reference_scope='global token-weighted reference only; no per-DP theoretical values supplied; finite capacity can reduce actual hit',
        eviction=evidence)
    metric['cache_diagnostics'] = comparison
    return comparison


def markdown(samples):
    fmt = lambda x: f'{x:.6f}' if isinstance(x, (int, float)) else '—'
    lines = ['', '缓存实测与修正后的路由理论对照（全局按token加权；理论非验收门槛）：', '',
        '|臂|路由|RPS|实测命中|路由理论|实测/理论|每请求未缓存token|淘汰活动|radix节点移除|',
        '|---|---|---:|---:|---:|---:|---:|---|---|']
    for metric in samples:
        d = metric.get('cache_diagnostics')
        if not d:
            continue
        reference = d['route_reference']
        e = d['eviction']
        verdict = lambda value: '是' if value is True else ('否（计数器包围窗口且不增）' if value is False else '无法判定')
        lines.append('|'+ '|'.join([metric.get('report_arm', 'P0'), d['policy'], str(metric['rps']), fmt(d['hit_ratio']),
            fmt(reference['hit_ratio'] if reference else None), fmt(d['actual_over_reference']),
            fmt(d['uncached_tokens_per_request']), verdict(e.get('occurred')),
            verdict(e.get('radix_node_removal_observed'))])+'|')
    for metric in samples:
        d = metric.get('cache_diagnostics')
        if not d:
            continue
        e = d['eviction']
        lines += ['', f"{metric.get('report_arm', 'P0')} {d['policy']} @ {metric['rps']} RPS 的逐DP实测：", '',
                  '|DP|请求|实测命中|每请求未缓存token|BlockRemoved事件|', '|---:|---:|---:|---:|---:|']
        for rank, r in d['per_DP'].items():
            removed = e.get('per_DP_nodes', {}).get(rank, {}).get('BlockRemoved')
            lines.append('|'+ '|'.join([rank, str(r['requests']), fmt(r['hit_ratio']),
                fmt(r['uncached_tokens_per_request']), str(removed) if removed is not None else '—'])+'|')
    lines += ['', 'round_robin参考0.570/36.3K，cache-aware理想参考0.939/5.1K，仅适用于[128,700)。',
        '理论为无限容量、page256；实际KV3125504可能淘汰。逐DP理论未提供，不把全局0.570逐卡当作期望值。',
        'BlockRemoved为节点移除事件，不等于淘汰页数或token数；组件计数器增长不自动等于完整radix节点因LRU容量不足而淘汰。',
        '原通用actual/theory字段仍指依赖前缀理想值，route-specific对照以cache_diagnostics为准。', '']
    return '\n'.join(lines)

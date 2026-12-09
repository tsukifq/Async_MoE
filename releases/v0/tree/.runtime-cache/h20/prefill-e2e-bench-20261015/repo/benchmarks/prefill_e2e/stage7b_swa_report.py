"""CPU-only correction of cache references, using existing observer files.

The active campaign's source hashes and raw metrics stay frozen. This module
produces a separate addendum; the user-supplied SWA numbers are approximations,
not a new simulator, measured values, or qualification gates.
"""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


MODELS = {
    'round_robin': dict(full_KV=.570, SWA_approx_range=[.06, .12],
        parent_only_reference=.117),
    'cache_aware_rank': dict(full_KV=.939, SWA_approx=.656,
        reported_approx_early_late=[.93, .46]),
}
GAUGES = ('swa_available_tokens', 'swa_evictable_tokens', 'swa_used_tokens',
          'swa_token_usage')
RANK = re.compile(r'(?:\{|,)dp_rank="(\d+)"(?:,|\})')


def read_prefix(path, provenance):
    """Read only the initial byte prefix of an append-only observer file."""
    path = Path(path)
    if not path.exists():
        provenance.update(path=str(path), available=False)
        return
    remaining = path.stat().st_size
    size = remaining
    digest = hashlib.sha256()
    truncated = 0
    with path.open('rb') as stream:
        while remaining:
            line = stream.readline(remaining)
            if not line:
                raise ValueError('observer file shrank during prefix read')
            remaining -= len(line)
            digest.update(line)
            if not line.endswith(b'\n'):
                truncated += 1
            elif line.strip():
                yield json.loads(line)
    provenance.update(path=str(path), available=True, prefix_bytes=size,
        prefix_SHA256=digest.hexdigest(), ignored_unfinished_lines=truncated)


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(samples=0, min=None, p50=None, p90=None, max=None)
    def percentile(p):
        position = (len(values)-1)*p
        low, high = math.floor(position), math.ceil(position)
        return values[low]+(values[high]-values[low])*(position-low)
    return dict(samples=len(values), min=values[0], p50=percentile(.5),
        p90=percentile(.9), max=values[-1])


def pools(service):
    service = Path(service)
    path = service/'server-info.json'
    info = json.loads(path.read_text())
    log_path = service/'server.log'
    sizes, lines = {}, []
    # Only startup lines are relevant; stop when all eight pools are known.
    with log_path.open() as stream:
        for row in stream:
            if 'Initialize DeepSeekV4TokenToKVPool' not in row:
                continue
            match = re.search(r'\bDP(\d+)\b.*\bswa_size=(\d+)\b', row)
            if match:
                dp, capacity = match.groups()
                if dp in sizes and sizes[dp] != int(capacity):
                    raise ValueError('SWA pool changed within one service log')
                sizes[dp] = int(capacity)
                lines.append(row.strip())
                if set(sizes) == set(map(str, range(8))):
                    break
    return dict(full_KV_tokens=info.get('max_total_tokens'),
        swa_full_tokens_ratio=info.get('swa_full_tokens_ratio'),
        hybrid_swa_enabled=not info.get('disable_hybrid_swa_memory', False),
        SWA_tokens_per_DP=sizes, all8_pool_sizes_observed=set(sizes)==set(map(str,range(8))),
        startup_lines=lines, server_info=str(path),
        server_info_SHA256=hashlib.sha256(path.read_bytes()).hexdigest())


def swa_gauges(service, eviction):
    proof = {}
    interval = eviction['window']
    lo, hi = eviction['wall_minus_monotonic_bounds_s']
    begin, end = interval['begin']+hi, interval['end']+lo
    values = defaultdict(lambda: defaultdict(list))
    complete, errors, inside = 0, 0, 0
    rows = read_prefix(Path(service)/'kv-metrics.jsonl', proof)
    previous = next(rows, None)
    for following in rows:
        if begin <= previous['time'] and following['time'] <= end:
            inside += 1
            if previous.get('error'):
                errors += 1
            else:
                seen = set()
                for metric in previous.get('metrics', []):
                    name = metric['key'].split('{', 1)[0].removeprefix('sglang:')
                    if name not in GAUGES:
                        continue
                    rank = RANK.search(metric['key'])
                    if not rank:
                        continue
                    key = rank[1], name
                    if key in seen:
                        raise ValueError('ambiguous SWA gauge series for one DP')
                    if not math.isfinite(metric['value']):
                        raise ValueError('non-finite SWA gauge')
                    seen.add(key)
                    values[rank[1]][name].append(metric['value'])
                complete += set(seen) == {(str(d),g) for d in range(8) for g in GAUGES}
        previous = following
    per_dp = {str(d): {g:distribution(values[str(d)][g]) for g in GAUGES} for d in range(8)}
    return dict(per_DP=per_dp, interior_scrapes=inside, all8_complete_scrapes=complete,
        error_scrapes=errors, observer_prefix=proof, wall_interval_s=[begin,end],
        scope='same request interval as cache_diagnostics; only scrapes entirely inside wall-clock bounds',
        semantics='available=free; evictable=cached and reclaimable; used=actively protected; used is not total resident SWA',
        tombstone_count=None, SWA_eviction_count=None,
        missing_reason='frozen server exports no component-specific SWA eviction/tombstone counter; aggregate eviction counters mix components; BlockRemoved misses SWA-only internal tombstones')


def hit_quarters(metric):
    first, end = metric['window']
    quarters = [dict(requests=0, prompt_tokens=0, cached_tokens=0) for _ in range(4)]
    proof = {}
    for row in read_prefix(Path(metric['cell'])/'requests.jsonl', proof):
        if first <= row['sequence'] < end and row['status']=='COMPLETED':
            q = min(3, (row['sequence']-first)*4//(end-first))
            quarters[q]['requests'] += 1
            quarters[q]['prompt_tokens'] += row['prompt_tokens_served']
            quarters[q]['cached_tokens'] += row['cached_tokens']
    for q in quarters:
        q['hit_ratio'] = q['cached_tokens']/q['prompt_tokens'] if q['prompt_tokens'] else None
    return dict(by_sequence_quarter=quarters, request_prefix=proof)


def build(metric_path):
    metric_path = Path(metric_path)
    metric = json.loads(metric_path.read_text())
    if metric['window'] != [128,700]:
        raise ValueError('user reference models are scoped to window [128,700)')
    reference = dict(MODELS.get(metric['policy'], {}))
    actual = metric['cache_hit_ratio']
    full = reference.get('full_KV')
    eviction = metric['cache_diagnostics']['eviction']
    return dict(policy=metric['policy'], rps=metric['rps'], window=metric['window'],
        JIT_unchanged=metric['JIT_unchanged'], valid=metric['valid'],
        cache_hit_ratio=actual, models=reference,
        measured_over_full_KV=actual/full if actual is not None and full else None,
        reference_source='user/Claude correction 2026-10-20; supplied numbers, not independently reproduced',
        reference_assumptions='full KV ignores SWA capacity; SWA model is approximate, not a gate or per-DP prediction',
        pools=pools(metric['service']), SWA=swa_gauges(metric['service'],eviction),
        observed_cache_classes=sorted(set(re.findall(r'cache_type="([^"]+)"',
            ' '.join(eviction.get('counter',{}).get('observed_series',[]))))),
        temporal_hits=hit_quarters(metric), per_DP=metric['ranks'],
        aggregate_eviction=eviction,
        source=dict(metrics=str(metric_path), SHA256=hashlib.sha256(metric_path.read_bytes()).hexdigest()),
        frozen_runtime_and_parameters_unchanged=True, no_extra_HTTP_or_GPU_work=True,
        qualification='report-only addendum; original JIT, validity and whole-unit audit qualification unchanged')


def markdown(report):
    m = report['models']
    approx = (f"{m['SWA_approx']:.3f}（约0.66）" if 'SWA_approx' in m else
              ('0.06–0.12' if 'SWA_approx_range' in m else '未提供'))
    lines = [f"# {report['policy']} @ {report['rps']}：SWA 理论修正", '',
        '|实测命中率|全量 KV 模型|SWA 限制模型（近似）|', '|---:|---:|---:|',
        f"|{report['cache_hit_ratio']:.6f}|{m.get('full_KV', '—')}|{approx}|", '',
        '全量 KV 模型忽略 SWA 容量，不适合作为本系统实际命中率的预测。SWA 参考由用户/Claude提供，未经本工具重跑验证，不作门槛，也不把全局值当逐 DP 预测。',
        'CA 近似模型提供的前后段0.93→0.46也只是预测；下面另列实测按sequence四等分的结果，不混用。', '',
        f"启动日志：SWA ratio={report['pools']['swa_full_tokens_ratio']}，每DP容量={report['pools']['SWA_tokens_per_DP']}，full KV={report['pools']['full_KV_tokens']}。", '',
        '|DP|SWA空闲 min / p50 / max|可淘汰 min / p50 / max|活跃使用 min / p50 / max|', '|---:|---:|---:|---:|']
    def triple(v):
        return ' / '.join('—' if v[k] is None else f'{v[k]:g}' for k in ('min','p50','max'))
    for d,row in report['SWA']['per_DP'].items():
        lines.append('|'+ '|'.join([d, *(triple(row[g]) for g in GAUGES[:3])])+'|')
    lines += ['', '空闲、可淘汰、活跃使用含义不同：活跃使用不包括可淘汰的已缓存token。',
        'SWA tombstone次数与独立SWA淘汰次数不可得，记为null，不能记为0。现有总淘汰计数混合组件；BlockRemoved只显示完整节点移除，漏掉仅SWA内部节点tombstone。',
        '实测按sequence四等分的命中率：`'+json.dumps(report['temporal_hits']['by_sequence_quarter'],ensure_ascii=False)+'`。',
        '本补充报告只读取原有文件，不改服务参数、运行时、原始metrics或历史判定。完整数值、前缀哈希与采样覆盖见report.json。', '']
    return '\n'.join(lines)

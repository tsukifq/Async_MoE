"""Per-point reports use frozen forward IDs, never a later cell's reused RIDs."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from benchmarks.prefill_e2e.stage7b_pilot import queue_stats
from benchmarks.prefill_e2e.stage7b_cache_diagnostics import REFERENCES


def forward_activity(metric):
    kept = set(metric['native_GPU']['forward_ids'])
    groups, sources = defaultdict(dict), []
    for path in sorted((Path(metric['service'])/'forwards').glob('*.jsonl')):
        digest, size = hashlib.sha256(), 0
        with path.open('rb') as stream:
            for line in stream:
                digest.update(line)
                size += len(line)
                if not line.endswith(b'\n'):
                    continue
                row = json.loads(line)
                if row['forward'] in kept:
                    if row['dp'] in groups[row['forward']]:
                        raise ValueError('duplicate forward/rank in point report')
                    groups[row['forward']][row['dp']] = row
        sources.append(dict(path=str(path), prefix_bytes=size, prefix_SHA256=digest.hexdigest()))
    if set(groups) != kept or any(set(v) != set(range(8)) for v in groups.values()):
        raise ValueError('point activity requires all8 for each frozen forward ID')
    requests, prefill = Counter(), Counter()
    for ranks in groups.values():
        requests[sum(bool(r['rids']) for r in ranks.values())] += 1
        prefill[sum(r['mode'] in ('EXTEND','MIXED') and r['global_tokens'][d] > 0 for d,r in ranks.items())] += 1
    return dict(forwards=len(kept), active_request_DP_histogram=dict(sorted(requests.items())),
        active_prefill_DP_histogram=dict(sorted(prefill.items())), sources=sources,
        scope='only metric.native_GPU.forward_ids; all8 complete, wholly window-attributable; later cells with same RIDs excluded')


def build(metric, *, audit, qualification):
    q = queue_stats(metric['cell'], metric['window'])
    activity = forward_activity(metric)
    reference = REFERENCES.get(metric['policy'])
    summary = {k:metric.get(k) for k in ('policy','rps','valid','held_in_window','window_requests',
        'held_fraction','saturated','latency_drift','cache_hit_ratio','JIT_unchanged')}
    summary.update(queue_snapshot_fraction=q['queue_snapshot_fraction'],
        reference_hit_ratio=reference['hit_ratio'] if reference else None)
    rows = {str(d): metric['ranks'].get(str(d),dict(requests=0,uncached_tokens=0,hit_ratio=None)) for d in range(8)}
    busy = metric['native_GPU']['per_DP_busy_fraction']
    fmt = lambda x: '—' if x is None else f'{x:.6f}'
    lines = [f"# P0 {metric['policy']} @ {metric['rps']} RPS", '',
        '当前点报告：'+qualification, '', '```json', json.dumps(summary,indent=1,ensure_ascii=False), '```', '',
        '|DP|窗口请求数|未缓存token|实测命中率|native忙碌比例|', '|---:|---:|---:|---:|---:|']
    for d,r in rows.items():
        lines.append('|'+ '|'.join([d,str(r['requests']),str(r['uncached_tokens']),fmt(r['hit_ratio']),fmt(busy.get(d))])+'|')
    lines += ['', '每个forward有请求的DP数分布：`'+json.dumps(activity['active_request_DP_histogram'])+'`。',
        '每个forward有prefill新token的DP数分布：`'+json.dumps(activity['active_prefill_DP_histogram'])+'`。',
        '分母仅为该点保留的完整窗口forward；native忙碌比例沿用原指标，表示有prefill token的DP计时区间之和/窗口时间，不是SM利用率。',
        '延迟漂移为最后四分之一/最前四分之一请求延迟中位数；理论为全局无限容量参考。',
        '整块结束前审计状态为截至当前的中间结果；后续出现外部GPU进程时撤销整块资格。', '']
    return dict(summary=summary, per_DP=rows, per_DP_native_busy_fraction=busy, activity=activity,
        queue_statistics=q, audit=audit, qualification=qualification, metric=metric, markdown='\n'.join(lines))

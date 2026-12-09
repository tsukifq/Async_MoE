"""Frozen-route preparation and request-paired reports; CPU-only helpers."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.prefill_e2e import extra_decode_analysis as analysis
from benchmarks.prefill_e2e.service import save


def distribution(values):
    values = list(values)
    result = analysis.distribution(values)
    if values:
        result['p90'] = float(np.quantile(values, .9))
    return result


def select_attempt(candidates, *, warmup=False):
    """Select solely by compiler state; contamination never enters candidates."""
    if not candidates or len(candidates) > 3:
        raise ValueError('require one to three clean attempts')
    latest = candidates[-1]
    if warmup or latest['JIT_unchanged'] or latest['request_summary']['capacity_abort']:
        return latest
    if len(candidates) == 3:
        return min(candidates, key=lambda m:(m['JIT_delta']['new_files'],m['clean_attempt']))
    return None


def radix_simulation(work, ranks):
    """Exact page256 prefix trie, unlimited capacity, sequential completion.

    Query excludes the final prompt token, matching the one-token prefill
    requirement. Completion inserts all full prompt pages. Page bytes are
    dictionary keys, so the simulation has no hash-collision assumption.
    """
    tries = [{} for _ in range(8)]
    rows = []
    for request in work.requests[:384]:
        ids = np.asarray(work.input_ids(request), dtype='<i4')
        rank = ranks[request['id']]
        node, matched, missing = tries[rank], 0, False
        for offset in range(0, len(ids) // 256 * 256, 256):
            page = ids[offset:offset + 256].tobytes()
            if page not in node:
                missing = True
                node[page] = {}
            if not missing:
                matched += 256
            node = node[page]
        matched = min(matched, (len(ids) - 1) // 256 * 256)
        rows.append(dict(sequence=request['sequence'], id=request['id'], dp_rank=rank,
                         prompt_tokens=len(ids), cached_tokens=matched))
    def summary(selected):
        prompt = sum(r['prompt_tokens'] for r in selected)
        cached = sum(r['cached_tokens'] for r in selected)
        return dict(requests=len(selected), prompt_tokens=prompt, cached_tokens=cached,
                    uncached_tokens=prompt-cached, hit_rate=cached/prompt if prompt else None)
    return dict(all384=summary(rows), measured256=summary(rows[128:]), rows=rows,
                assumptions='Page256 exact radix; unlimited KV/SWA capacity; prior requests completed in sequence order; no eviction. Prediction, not a cache-control guarantee.')


def freeze_routes(work, source, output):
    rows = [r for r in analysis.read_rows(source) if r['sequence'] < 384]
    expected = work.requests[:384]
    if (len(rows) != 384 or len(expected) != 384 or
        [(r['sequence'],r['id']) for r in rows] != [(r['sequence'],r['id']) for r in expected]):
        raise ValueError('route donor does not cover the exact 384 request prefix')
    if any(r['status'] != 'COMPLETED' or type(r.get('dp_rank')) is not int
           or not 0 <= r['dp_rank'] < 8 for r in rows):
        raise ValueError('route donor incomplete/invalid rank')
    result = dict(source=str(source), source_SHA256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                  count=384, routes=[{k:r[k] for k in ('sequence','id','dp_rank','cached_tokens')} for r in rows])
    save(output/'routes.json', result)
    ranks = {r['id']:r['dp_rank'] for r in rows}
    prediction = radix_simulation(work, ranks)
    prediction['donor_exact_cache_matches'] = sum(a['cached_tokens'] == b['cached_tokens']
                                                for a,b in zip(rows, prediction['rows']))
    prediction['donor_cache_differences'] = [dict(sequence=a['sequence'], actual=a['cached_tokens'],
         predicted=b['cached_tokens']) for a,b in zip(rows, prediction['rows']) if a['cached_tokens'] != b['cached_tokens']]
    save(output/'radix-prediction.json', prediction)
    return result, prediction


def bucket(n):
    return '<2K' if n < 2048 else '2–8K' if n < 8192 else '8–32K' if n <= 32768 else '>32K'


def enrich(metric, route_map=None):
    rows = analysis.read_rows(Path(metric['cell'])/'requests.jsonl')
    selected = [r for r in rows if 128 <= r['sequence'] < 384]
    completed = [r for r in selected if r['status'] == 'COMPLETED']
    summary = metric['request_summary']
    summary['finished_minus_sent'] = distribution(r['finished_s']-r['sent_s'] for r in completed)
    summary['planned_to_finish'] = distribution(r['finished_s']-r['planned_s'] for r in completed)
    metric['uncached_buckets'] = {}
    for label in ('<2K','2–8K','8–32K','>32K'):
        part = [r for r in completed if bucket(r['prompt_tokens']-r['cached_tokens']) == label]
        metric['uncached_buckets'][label] = dict(requests=len(part),
            finished_minus_sent=distribution(r['finished_s']-r['sent_s'] for r in part),
            planned_to_finish=distribution(r['finished_s']-r['planned_s'] for r in part))
    if route_map is not None:
        routed = [r for r in rows if r['sequence'] < 384 and r['status'] == 'COMPLETED']
        wrong = [dict(sequence=r['sequence'], id=r['id'], expected=route_map[r['id']], actual=r.get('dp_rank'))
                 for r in routed if r.get('dp_rank') != route_map[r['id']]]
        metric['frozen_route_check'] = dict(checked=len(routed), mismatches=wrong,
            passed=len(routed) == 384 and not wrong, transport='Direct /generate with routed_dp_rank; gateway restarted but not used to select DP')
        if wrong:
            raise ValueError('frozen routed_dp_rank was not honored: '+repr(wrong[:3]))
    ids = {r['id'] for r in completed}
    groups = defaultdict(dict)
    for path in (Path(metric['service'])/'forwards').glob('*.jsonl'):
        for row in analysis.read_rows(path):
            if metric['forward_floor'] < row['forward'] <= metric['forward_ceiling']:
                groups[row['forward']][row['dp']] = row
    forwards = []
    for number, ranks in sorted(groups.items()):
        rids = {rid for row in ranks.values() for rid in row['rids']}
        if not rids or not rids <= ids:
            continue
        if set(ranks) != set(range(8)):
            raise ValueError('incomplete all8 step')
        forwards.append(dict(forward=number, active_DP=sum(bool(r['rids']) for r in ranks.values()),
            gpu_ms=max(r['gpu_ms'] for r in ranks.values()),
            global_tokens=ranks[0]['global_tokens'],
            run_batch_entry_ns=min(r['run_batch_entry_ns'] for r in ranks.values())))
    metric['steps'] = dict(wholly_window_forwards=len(forwards),
        active_DP_histogram=dict(Counter(r['active_DP'] for r in forwards)),
        gpu_ms=distribution(r['gpu_ms'] for r in forwards), detail=forwards,
        scope='One max-rank GPU duration per all8 forward wholly in measurement window; existing DeviceTimer, no profiler.')
    metric['per_DP_busy_fraction'] = metric['native_GPU']['per_DP_busy_fraction']
    metric['average_step_gpu_ms'] = sum(r['gpu_ms'] for r in forwards)/len(forwards) if forwards else None
    metric['interpretation_labels'] = []
    if summary['held_fraction'] > .01:
        metric['interpretation_labels'].append('held > 1%，仅供参考')
    if summary['capacity_abort']:
        metric['interpretation_labels'].append('384 在途中止，无完整延迟结论')
    if metric.get('JIT_drift'):
        metric['interpretation_labels'].append('JIT 漂移')
    return metric


def pair(base, candidate, part):
    result = analysis.compare(base, candidate)
    for field in ('latency','planned_to_finish'):
        source = 'finished_minus_sent' if field == 'latency' else field
        a,b = base['request_summary'][source],candidate['request_summary'][source]
        result[field]['p90'] = b.get('p90')/a['p90'] if result['all_window_requests'] and a.get('p90') else None
    def request_map(metric):
        return {r['sequence']:r for r in analysis.read_rows(Path(metric['cell'])/'requests.jsonl') if r['sequence'] < 384}
    left,right = request_map(base),request_map(candidate)
    differences = []
    counts = dict(same_DP=0, same_cached_tokens=0, both_complete=0)
    for seq in range(128,384):
        a,b = left[seq],right[seq]
        if a['id'] != b['id'] or a['prompt_tokens'] != b['prompt_tokens']:
            raise ValueError('paired request ID/prompt mismatch')
        complete = a['status'] == b['status'] == 'COMPLETED'
        dp = complete and a.get('dp_rank') == b.get('dp_rank')
        cached = complete and a.get('cached_tokens') == b.get('cached_tokens')
        counts['both_complete'] += complete
        counts['same_DP'] += dp
        counts['same_cached_tokens'] += cached
        if not (dp and cached):
            differences.append(dict(sequence=seq, id=a['id'],
                P0={k:a.get(k) for k in ('dp_rank','cached_tokens','held','sent_s','finished_s','status')},
                L2={k:b.get(k) for k in ('dp_rank','cached_tokens','held','sent_s','finished_s','status')}))
    result['request_match'] = dict(**counts, denominator=256,
        same_DP_fraction=counts['same_DP']/256, same_cached_tokens_fraction=counts['same_cached_tokens']/256,
        differences=differences)
    result['cache_controlled'] = counts['same_cached_tokens']/256 >= .99
    result['labels'] = sorted(set(base['interpretation_labels']+candidate['interpretation_labels']))
    if part == 'B' and not result['cache_controlled']:
        result['labels'].append('缓存未受控')
    if not result['all_window_requests']:
        result['labels'].append('不完整窗口')
    result['paired_uncached_buckets'] = {}
    for label in ('<2K','2–8K','8–32K','>32K'):
        pairs = [(left[k],right[k]) for k in range(128,384)
                 if left[k]['status'] == right[k]['status'] == 'COMPLETED'
                 and bucket(left[k]['prompt_tokens']-left[k]['cached_tokens']) == label]
        result['paired_uncached_buckets'][label] = dict(requests=len(pairs),
            L2_over_P0=distribution((b['finished_s']-b['sent_s'])/(a['finished_s']-a['sent_s']) for a,b in pairs),
            same_cache=sum(a['cached_tokens']==b['cached_tokens'] for a,b in pairs),
            bin_definition='P0 uncached tokens; same request IDs in both arms, no cache-match filtering')
    if part == 'A' and differences:
        orders = {a:sorted(range(384),key=lambda k:rows[k].get('sent_s',math.inf))
                  for a,rows in [('P0',left),('L2',right)]}
        cycles={}
        for arm,rows in [('P0',left),('L2',right)]:
            sequence=[rows[k].get('dp_rank')for k in orders[arm] if 'sent_s'in rows[k]]
            cycle=[Counter(sequence[i::8]).most_common(1)[0][0] if sequence[i::8] else None for i in range(8)]
            cycles[arm]=dict(modal_cycle=cycle,observed=len(sequence),
                cyclic_matches=sum(rank==cycle[i%8]for i,rank in enumerate(sequence)),
                unique_cycle_ranks=len(set(cycle)-{None}))
        reasons=[]
        if orders['P0']!=orders['L2']:
            reasons.append('记录的发送次序不同；held及线程/HTTP到达次序均需核对，详见每条请求及gateway日志。')
        if cycles['P0']['modal_cycle']!=cycles['L2']['modal_cycle']:
            reasons.append('按记录发送次序得到的rank循环不同；记录循环拟合度，结合gateway日志核对rank枚举或初相位。')
        if counts['same_cached_tokens']<counts['both_complete']:
            reasons.append('缓存命中也存在差异；节点移除/SWA证据另列，不能仅凭RR或BlockRemoved断言具体淘汰原因。')
        result['labels'].append('RR 配对存在分配或缓存差异，见诊断')
        result['RR_difference_diagnosis'] = dict(
            held_all384={a:sum(bool(r.get('held')) for r in rows.values()) for a,rows in [('P0',left),('L2',right)]},
            send_order_equal=orders['P0']==orders['L2'],
            send_order_different_positions=sum(a!=b for a,b in zip(orders['P0'],orders['L2'])),
            cyclic_rank_fit=cycles,reasons=reasons,
            DP_sequences={a:[rows[k].get('dp_rank') for k in orders[a]] for a,rows in [('P0',left),('L2',right)]},
            cache_evidence={a:m['cache_diagnostics']['eviction'] for a,m in [('P0',base),('L2',candidate)]},
            explanation='Held/send-order differences and eviction evidence are reported; HTTP arrival ordering and gateway rank registration can also affect RR. No unsupported single-cause attribution.')
    return result


def markdown(report):
    lines = [f'# {report["part"]} 配对块 {report["block"]}', '',
        'P0 BM128/C8；L2-4s BM64/C32；冻结运行时；mem0.7/SWA0.1/KV3125504；384请求，计时[128,384)。',
        '计时不开 profiler。B 为冻结 cache_aware DP 表直连回放，不包含在线 gateway 选 DP 开销。', '',
        '|RPS|臂|GM s|均值|p50|p90|p95|p99|计划→完成 GM|held|hit|发送 RPS|',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    fmt = lambda v: '—' if v is None else f'{v:.5f}'
    for rate in report['rates']:
        for arm in ('P0','L2-4s'):
            m = report['raw'].get(arm,{}).get(str(rate))
            if m is None:
                continue
            s=m['request_summary']; d=s['finished_minus_sent']
            values=[rate,arm,*[fmt(d.get(k)) for k in ('GM','mean','p50','p90','p95','p99')],
                fmt(s['planned_to_finish'].get('GM')),fmt(s['held_fraction']),fmt(s['hit_rate']),fmt(s['actual_sent_RPS'])]
            lines.append('|'+ '|'.join(map(str,values))+'|')
    lines += ['', '|RPS|GM L2/P0|延迟改善|同 DP|同 cached_tokens|标注|',
              '|---:|---:|---:|---:|---:|---|']
    for rate,r in report['ratios'].items():
        ratio=r['latency']['GM']; match=r['request_match']
        lines.append(f'|{rate}|{fmt(ratio)}|{fmt(100*(1-ratio)) if ratio else "—"}%|{match["same_DP_fraction"]:.2%}|{match["same_cached_tokens_fraction"]:.2%}|{", ".join(r["labels"]) or "通过该点门槛"}|')
    lines += ['', '逐DP请求数、未缓存token、忙碌比例、逐forward active DP与GPU时间、GPU ms/1k新token、分桶、全部不一致请求及attempt选择见 report.json。',
        '重启块是独立重复单位；不按请求/rank/层扩大样本数。JIT选取只依赖编译文件变化，不依赖延迟。',
        '计时结果是整个配置对公版默认配置的比较，不是单独异步机制的因果消融。']
    if report.get('skips'):
        lines += ['', '跳过档位：'+json.dumps(report['skips'],ensure_ascii=False)]
    return '\n'.join(lines)+'\n'

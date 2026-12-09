"""Window-parametric reports and raw-data qualification, no runtime changes."""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path

from benchmarks.prefill_e2e import extra_decode_analysis as a
from benchmarks.prefill_e2e import rr_ca_report_20261024 as prior
from benchmarks.prefill_e2e import generalization_stats_20261024 as stats
from benchmarks.prefill_e2e import ca_cell_audit
from tools.recheck_prefill_extra_decode import prefix_binding


def enrich(metric,routes=None):
    rows=a.read_rows(Path(metric['cell'])/'requests.jsonl');lo,hi=metric['window']
    selected=[r for r in rows if lo<=r['sequence']<hi]
    done=[r for r in selected if r['status']=='COMPLETED']
    for label,key in [('finished_minus_sent','sent_s'),('planned_to_finish','planned_s')]:
        metric['request_summary'][label]=prior.distribution(r['finished_s']-r[key] for r in done)
    if routes is not None:
        sent=[r for r in rows if r['sequence']<hi and r['status']=='COMPLETED']
        bad=[dict(id=r['id'],expected=routes[r['id']],actual=r.get('dp_rank'))for r in sent if routes[r['id']]!=r.get('dp_rank')]
        metric['frozen_route_check']=dict(checked=len(sent),expected=hi,mismatches=bad,passed=len(sent)==hi and not bad)
        if bad: raise ValueError('actual fixed DP mismatch')
    groups=defaultdict(dict)
    for path in (Path(metric['service'])/'forwards').glob('*.jsonl'):
        for r in a.read_rows(path):
            if metric['forward_floor']<r['forward']<=metric['forward_ceiling']:
                groups[r['forward']][r['dp']]=r
    ids={r['id'] for r in done};steps=[]
    for number,ranks in sorted(groups.items()):
        rids={rid for row in ranks.values()for rid in row['rids']}
        if not rids or not rids<=ids: continue
        if set(ranks)!=set(range(8)): raise ValueError('all8 missing')
        steps.append(dict(forward=number,active_DP=sum(bool(row['rids'])for row in ranks.values()),
            global_tokens=ranks[0]['global_tokens'],gpu_ms=max(row['gpu_ms']for row in ranks.values()),
            entry_ns=min(row['run_batch_entry_ns']for row in ranks.values())))
    gaps=[(b['entry_ns']-x['entry_ns'])/1e6-x['gpu_ms']for x,b in zip(steps,steps[1:])]
    metric['steps']=dict(wholly_window_forwards=len(steps),detail=steps,
        active_DP_histogram=dict(Counter(r['active_DP']for r in steps)),
        global_tokens=prior.distribution(sum(r['global_tokens'])for r in steps),
        host_gap_proxy_ms=prior.distribution(gaps),
        gap_caveat='run_batch-entry spacing minus prior max-rank DeviceTimer; includes overlap/host/device gaps, not pure CPU causality')
    metric['average_step_gpu_ms']=sum(r['gpu_ms']for r in steps)/len(steps) if steps else None
    metric['held50ms']=stats.delay_counts(metric)
    metric['interpretation_labels']=[]
    if metric['held50ms']['held_requests']/max(1,len(selected))>.01: metric['interpretation_labels'].append('held >1%，仅供参考')
    if metric['JIT_drift']:metric['interpretation_labels'].append('JIT 漂移')
    return metric


def pair(base,candidate):
    result=a.compare(base,candidate)
    left,right=stats.measured_rows(base),stats.measured_rows(candidate)
    if set(left)!=set(right):raise ValueError('different windows')
    differences=[];same_dp=same_cache=complete=0;unheld=[]
    for seq,x in left.items():
        y=right[seq]
        if x['id']!=y['id'] or x['prompt_tokens']!=y['prompt_tokens']:raise ValueError('request/prompt mismatch')
        ok=x['status']==y['status']=='COMPLETED';complete+=ok
        same_dp+=ok and x.get('dp_rank')==y.get('dp_rank')
        match=ok and x.get('cached_tokens')==y.get('cached_tokens');same_cache+=match
        if not(match and x.get('dp_rank')==y.get('dp_rank')):differences.append(dict(sequence=seq,id=x['id'],P0=x,L2=y))
        if ok and max(x['sent_s']-x['planned_s'],y['sent_s']-y['planned_s'])<=.05:
            unheld.append((y['finished_s']-y['sent_s'])/(x['finished_s']-x['sent_s']))
    n=len(left)
    result['request_match']=dict(denominator=n,both_complete=complete,same_DP=same_dp,
        same_cached_tokens=same_cache,same_DP_fraction=same_dp/n,same_cached_tokens_fraction=same_cache/n,differences=differences)
    result['cache_controlled']=same_cache/n>=.99
    result['three_GM_ratios']=dict(sent_to_finish=result['latency']['GM'],planned_to_finish=result['planned_to_finish']['GM'],
        both_unheld_sent_to_finish=math.exp(sum(map(math.log,unheld))/len(unheld))if unheld and complete==n else None)
    result['unheld_subset']=dict(retained=len(unheld),denominator=n)
    result['held50ms']={arm:m['held50ms']for arm,m in [('P0',base),('L2-4s',candidate)]}
    result['labels']=sorted(set(base['interpretation_labels']+candidate['interpretation_labels']))
    if not result['cache_controlled']:result['labels'].append('缓存未受控')
    result['paired_uncached_buckets']={}
    for bucket in ('<2K','2–8K','8–32K','>32K'):
        selected=[(x,right[s])for s,x in left.items()if x['status']==right[s]['status']=='COMPLETED'and prior.bucket(x['prompt_tokens']-x['cached_tokens'])==bucket]
        result['paired_uncached_buckets'][bucket]=dict(requests=len(selected),L2_over_P0=prior.distribution((y['finished_s']-y['sent_s'])/(x['finished_s']-x['sent_s'])for x,y in selected))
    return result


def qualify(report):
    checked=[]
    for arm,cells in report['raw'].items():
        for label,m in cells.items():
            audit=m['cell_audit'];again=ca_cell_audit.window(ca_cell_audit.read_rows(audit['source']),audit['begin'],audit['end'],source=audit['source'])
            if not again['valid'] or again['observations_SHA256']!=audit['observations_SHA256']:raise ValueError('audit changed')
            cell=Path(m['cell']);service=Path(m['service']);stored=json.loads((cell.parent/'forward-accounting.json').read_text())
            bindings=[prefix_binding(p,d)for p,d in stored['source_SHA256'].items()]
            rows=a.read_rows(cell/'requests.jsonl');ids=[r['id']for r in rows if 'sent_s'in r]
            win=[r['id']for r in rows if m['window'][0]<=r['sequence']<m['window'][1]]
            repeated=a.accounting(service,ids,win,floor=m['forward_floor'],ceiling=m['forward_ceiling'],require_metadata=True)
            for key in ('all_work','wholly_window','per_request','forward_detail'):
                if stored[key]!=repeated[key]:raise ValueError('accounting changed: '+key)
            if any(v['decode_submissions']for v in repeated['per_request'].values()):raise ValueError('extra decode')
            for name,key in (('cleanup.json','passed'),('clock-verification.json','passed'),('source-verification.json','unchanged'),
                ('protocol-load-verification.json','passed'),('numerical-gate.json','passed'),('kv-summary.json','valid'),('kv-events-summary.json','valid')):
                if not json.loads((service/name).read_text())[key]:raise ValueError('closing failed '+name)
            candidates=[json.loads((Path(c['cell']).parent/'enriched-metric.json').read_text())for c in m['attempts']]
            for c in candidates:
                jit=json.loads((Path(c['cell']).parent/'jit.json').read_text())
                if not c['cell_audit']['valid'] or jit['delta']!=c['JIT_delta']or jit['unchanged']!=c['JIT_unchanged']:raise ValueError('JIT/audit proof mismatch')
            chosen=prior.select_attempt(candidates)
            if chosen is None or chosen['cell']!=m['cell']:raise ValueError('JIT choice changed')
            if m.get('frozen_route_check')and not m['frozen_route_check']['passed']:raise ValueError('fixed routes incomplete')
            checked.append(dict(arm=arm,cell=label,passed=True,prefix_bindings=bindings))
    return dict(passed=True,cells=checked)


def markdown(report):
    lines=[f'# {report["part"]} 配对块 {report["block"]}', '',
        'P0 BM128/C8；L2 BM64/C32。原始日志路径、审计窗口、数值与时钟门槛、JIT各次attempt及缓存差异见report.json。', '',
        '| cell | P0 GM | L2 GM | 发出→完成比 | 计划→完成比 | 两边未held比 | held P0/L2 | cached相同比例 |',
        '|---|---|---|---|---|---|---|---|']
    for key,p in report['ratios'].items():
        gm=p['three_GM_ratios'];a0=report['raw']['P0'][key];b=report['raw']['L2-4s'][key]
        values=[key,a0['request_summary']['finished_minus_sent'].get('GM'),b['request_summary']['finished_minus_sent'].get('GM'),
            gm['sent_to_finish'],gm['planned_to_finish'],gm['both_unheld_sent_to_finish'],
            str([p['held50ms'][arm]['held_requests']for arm in ('P0','L2-4s')]),p['request_match']['same_cached_tokens_fraction']]
        lines.append('| '+' | '.join(map(str,values))+' |')
    lines+=['','held按 sent−planned>50ms；未held子集只是补充，不替换全窗口主结果。以重启块为独立单位给出log比值t区间。',
        'T1为t=0有限突发引擎容量，held/延迟不是Poisson到达结论；T1主指标是中间80%完成区间吞吐。']
    if report.get('capacity'):lines+=['','T1容量结果：',json.dumps(report['capacity'],ensure_ascii=False,indent=2)]
    return '\n'.join(lines)+'\n'

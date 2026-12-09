"""Default-cache P0/L2 comparison; dependency-affected points remain visible."""
import json
import math
from pathlib import Path
import statistics

import numpy as np

from benchmarks.prefill_e2e.stage7b_point_report import forward_activity


RATES=(.5,1.,2.)
DEPENDENCY_NOTE='到达过程受依赖影响，延迟对比仅供参考'


def arms(block):return ['P0','L2-4s'] if block==0 else ['L2-4s','P0']


def latencies(values):
    values=list(values)
    if not values:return dict(requests=0,geomean_s=None,mean_s=None,p50=None,p90=None,p99=None)
    if any(not math.isfinite(v) or v<=0 for v in values):raise ValueError('invalid request latency')
    return dict(requests=len(values),geomean_s=math.exp(statistics.mean(map(math.log,values))),
        mean_s=statistics.mean(values),**{f'p{q}':float(np.quantile(values,q/100)) for q in (50,90,99)})


def window_rows(metric):
    a,b=metric['window']
    rows={}
    with (Path(metric['cell'])/'requests.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line)
            if a<=r['sequence']<b and r['status']=='COMPLETED':
                if r['id'] in rows:raise ValueError('duplicate request ID')
                rows[r['id']]=r
    return rows


def enrich(metric):
    result=dict(metric)
    rows=window_rows(metric)
    result['request_latency']=latencies(r['finished_s']-r['sent_s'] for r in rows.values())
    native=metric['native_GPU']
    n=native['wholly_window_forwards']
    gpu_ms=native['GPU_ms_per_1k_uncached']
    busy=gpu_ms*native['retained_uncached_tokens']/1000 if gpu_ms is not None else None
    result['native_GPU']=dict(native,busy_ms=busy,average_step_ms=busy/n if n and busy is not None else None,
        average_step_scope='sum(max-rank native GPU ms) / same wholly-window forward count; no sum across8 cards')
    result['forward_activity']=forward_activity(metric)
    summary=json.loads((Path(metric['cell'])/'client-summary.json').read_text())
    result['capacity_abort']=bool(summary.get('saturated_abort'))
    result['dependency_affected']=metric['held_fraction']>.01
    result['comparison_note']=(DEPENDENCY_NOTE if result['dependency_affected'] else
        ('384在途容量中止：完成请求统计为部分数据，不作延迟收益判断' if result['capacity_abort'] else '完整窗口；按原口径报告'))
    return result


def ratio(a,b):return a/b if a is not None and b is not None and b>0 else None


def compare(base,on):
    if any(base[k]!=on[k] for k in ('window','rps','process_SHA256')):
        raise ValueError('paired cells have different frozen contracts')
    a,b=window_rows(base),window_rows(on)
    common=sorted(set(a)&set(b))
    complete=(len(common)==base['window'][1]-base['window'][0] and not
              (base['capacity_abort'] or on['capacity_abort']))
    def subset(ids):
        left=latencies(a[i]['finished_s']-a[i]['sent_s'] for i in ids)
        right=latencies(b[i]['finished_s']-b[i]['sent_s'] for i in ids)
        paired=latencies((b[i]['finished_s']-b[i]['sent_s'])/(a[i]['finished_s']-a[i]['sent_s']) for i in ids)
        return dict(requests=len(ids),P0=left,L2_4s=right,
            paired_request_GM_ratio=paired['geomean_s'],
            ratios={k:ratio(right[k],left[k]) for k in ('geomean_s','mean_s','p50','p90','p99')})
    all_requests=subset(common)
    unheld=[i for i in common if not(a[i].get('held') or b[i].get('held'))]
    return dict(complete_window=complete,
        reference_only=base['dependency_affected'] or on['dependency_affected'] or not complete or base['saturated'] or on['saturated'],
        latency_drift_saturation=base['saturated'] or on['saturated'],
        note=DEPENDENCY_NOTE if base['dependency_affected'] or on['dependency_affected'] else
             ('384在途容量中止或请求集合不全：仅报告观测，不作收益判断' if not complete else '完整窗口配对'),
        all_requests=all_requests,both_unheld=subset(unheld),both_unheld_ids=unheld,
        average_step_ratio=ratio(on['native_GPU']['average_step_ms'],base['native_GPU']['average_step_ms']) if complete else None,
        GPU_ms_per_1k_ratio=ratio(on['native_GPU']['GPU_ms_per_1k_uncached'],base['native_GPU']['GPU_ms_per_1k_uncached']) if complete else None,
        ratio_definition='L2-4s/P0; GM over common per-request ratios; quantiles are ratios of marginal quantiles on the same ID set')


def skip_rate(rate,state):
    return state.get('capacity_cutoff') is not None and rate>state['capacity_cutoff']


def observe_capacity(rate,metric,state):
    # Latency drift and held do not trigger the384-inflight early-stop rule.
    if metric['capacity_abort']:
        state['capacity_cutoff']=min(rate,state.get('capacity_cutoff') or rate)


def point_markdown(arm,m):
    fmt=lambda v:'—' if v is None else f'{v:.6f}'
    l=m['request_latency'];n=m['native_GPU']
    lines=[f'# CA direct {arm} @ {m["rps"]} RPS','',m['comparison_note'],
        f"窗口完成请求={l['requests']} / {m['window'][1]-m['window'][0]}。",'',
        '|GM s|均值 s|p50 s|p90 s|p99 s|held|漂移|饱和|384中止|命中|GPU ms/1k|平均每步ms|',
        '|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|',
        '|'+ '|'.join([*(fmt(l[k]) for k in ('geomean_s','mean_s','p50','p90','p99')),
            fmt(m['held_fraction']),fmt(m['latency_drift']),str(m['saturated']),str(m['capacity_abort']),
            fmt(m['cache_hit_ratio']),fmt(n['GPU_ms_per_1k_uncached']),fmt(n['average_step_ms'])])+'|','',
        '|DP|请求数|未缓存token|命中率|native忙碌比例|','|---:|---:|---:|---:|---:|']
    for d in range(8):
        r=m['ranks'].get(str(d),{})
        lines.append('|'+ '|'.join([str(d),str(r.get('requests',0)),str(r.get('uncached_tokens',0)),
            fmt(r.get('hit_ratio')),fmt(n['per_DP_busy_fraction'].get(str(d)))])+'|')
    lines+=['','有请求DP数分布：`'+json.dumps(m['forward_activity']['active_request_DP_histogram'])+'`。',
        f"GPU忙碌ms={fmt(n['busy_ms'])}，保留forward={n['wholly_window_forwards']}，平均每步以同一集合相除。",
        'TTFT/请求延迟沿用finished-sent，不把依赖门控等待混入；held单独报告。busy比例不是SM利用率。',
        '逐点结果在整块审计结束前为暂定；外部GPU进程使整块作废重跑。','']
    return '\n'.join(lines)


def block_report(block,raw,cutoff,pilot):
    comparisons={}
    lines=[f'# CA direct block {block}','','默认配置；P0与L2-4s；cache_aware_rank；[128,700)，派发700条；冻结泊松时刻。',
        'P0保留BM128/原补齐/8连接，L2-4s为BM64/32连接；本次不拆分这些栈差异。','']
    for arm,data in raw.items():
        for metric in data['cells'].values():lines.append(point_markdown(arm,metric))
    for rate in RATES:
        key=format(rate,'g')
        if all(key in raw[a]['cells'] for a in ('P0','L2-4s')):
            comparisons[key]=compare(raw['P0']['cells'][key],raw['L2-4s']['cells'][key])
    reproducibility=None
    if '.5' in raw['P0']['cells']:raise ValueError('rate keys must use format g')
    if '0.5' in raw['P0']['cells']:
        m=raw['P0']['cells']['0.5']
        reproducibility=dict(pilot_only_reference=True,pilot_not_in_comparison=True,
            same_arrival_process=m['process_SHA256']==pilot['process_SHA256'],
            request_GM_ratio=ratio(m['request_latency']['geomean_s'],pilot['latency_geomean_s']),
            p50_ratio=ratio(m['request_latency']['p50'],pilot['latency_s']['p50']),
            p90_ratio=ratio(m['request_latency']['p90'],pilot['latency_s']['p90']),
            p99_ratio=ratio(m['request_latency']['p99'],pilot['latency_s']['p99']),
            hit_ratio=m['cache_hit_ratio'],pilot_hit_ratio=pilot['cache_hit_ratio'])
    lines+=['','块内L2-4s/P0比值（含双方都未held子集，部分/依赖受影响点有明确标记）：','',
        '```json',json.dumps(comparisons,indent=1,ensure_ascii=False),'```','',
        'P0@0.5与旧pilot的可重复性参考（不计入本对比；block1使用不同到达种子）：','',
        '```json',json.dumps(reproducibility,indent=1,ensure_ascii=False),'```','']
    return dict(block=block,raw=raw,ratios=comparisons,capacity_cutoff=cutoff,
        pilot_reproducibility=reproducibility,markdown='\n'.join(lines))

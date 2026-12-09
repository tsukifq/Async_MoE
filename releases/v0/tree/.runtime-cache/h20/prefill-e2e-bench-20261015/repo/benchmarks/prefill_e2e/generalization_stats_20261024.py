"""Explicit delay definition and block-level log-ratio t intervals (CPU only)."""
import math
from pathlib import Path
import statistics

from scipy.stats import t

from benchmarks.prefill_e2e import extra_decode_analysis as analysis
from benchmarks.prefill_e2e import rr_ca_report_20261024 as previous


def block_interval(values):
    values=list(values)
    if not values or any(v is None or not math.isfinite(v) or v<=0 for v in values):
        return dict(n=len(values),GM=None,CI95=None,incomplete=True)
    logs=[math.log(v) for v in values];mean=statistics.mean(logs)
    half=t.ppf(.975,len(values)-1)*statistics.stdev(logs)/math.sqrt(len(values)) if len(values)>1 else None
    return dict(n=len(values),ratios=values,GM=math.exp(mean),
        CI95=[math.exp(mean-half),math.exp(mean+half)] if half is not None else None,
        method='equal independent units; Student-t interval on log ratios',df=len(values)-1)


def measured_rows(metric):
    return {r['sequence']:r for r in analysis.read_rows(Path(metric['cell'])/'requests.jsonl')
            if metric['window'][0]<=r['sequence']<metric['window'][1]}


def delay_counts(metric):
    rows=measured_rows(metric)
    delayed=[r for r in rows.values() if 'sent_s'in r and r['sent_s']-r['planned_s']>.05]
    return dict(held_definition='sent_s - planned_s > 0.05 seconds',
        held_requests=len(delayed),denominator=len(rows),
        dependency_flag_count=sum(bool(r.get('held')) for r in rows.values()),
        held_IDs=[r['id']for r in delayed],
        delays_s={r['id']:r['sent_s']-r['planned_s']for r in delayed})


def pair(base,candidate,part='B'):
    result=previous.pair(base,candidate,part)
    left,right=measured_rows(base),measured_rows(candidate)
    if set(left)!=set(right):raise ValueError('different measured sequences')
    retained=[]
    for k,a in left.items():
        b=right[k]
        if a['id']!=b['id']:raise ValueError('different request IDs')
        if a['status']==b['status']=='COMPLETED' and max(a['sent_s']-a['planned_s'],b['sent_s']-b['planned_s'])<=.05:
            retained.append((b['finished_s']-b['sent_s'])/(a['finished_s']-a['sent_s']))
    result['held50ms']={'P0':delay_counts(base),'L2-4s':delay_counts(candidate)}
    result['three_GM_ratios']=dict(sent_to_finish=result['latency']['GM'],
        planned_to_finish=result['planned_to_finish']['GM'],
        both_unheld_sent_to_finish=math.exp(statistics.mean(map(math.log,retained)))
            if retained and result['all_window_requests'] else None)
    result['unheld_subset']=dict(retained=len(retained),denominator=len(left),
        rule='remove request if either arm sent-planned >50ms; diagnostic requested by user, primary table retains all requests')
    return result

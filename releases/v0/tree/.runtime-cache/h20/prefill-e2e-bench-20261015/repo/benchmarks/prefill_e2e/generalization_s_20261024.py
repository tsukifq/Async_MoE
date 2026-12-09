"""S: D's unmodified prompts and DP tables, dependency-only closed loop."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

from benchmarks.prefill_e2e import rr_ca_client_20261024 as prior_client
from benchmarks.prefill_e2e import rr_ca_cell_20261024 as prior_cell
from benchmarks.prefill_e2e import extra_decode_analysis as analysis
from benchmarks.prefill_e2e import rr_ca_report_20261024 as prior_report
from benchmarks.prefill_e2e import generalization_stats_20261024 as stats


def process(work,block):
    payload=dict(schema='S-dependency-closed-loop-v1',seed=202610241950+block,
        graph=[dict(id=r['id'],sequence=r['sequence'],deps=r['deps'])for r in work.requests],
        planned_s=[0.]*len(work.requests),dispatch_prefix=384)
    payload['SHA256']=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return payload


def replay(workload,rps,directory,**kwargs):
    definition=importlib.util.spec_from_file_location('_S_private_dependency_client',prior_client.__file__)
    client=importlib.util.module_from_spec(definition);definition.loader.exec_module(client)
    frozen=kwargs.get('frozen_arrivals')
    if (not kwargs.get('gate',True) or not kwargs.get('dispatch_window_only') or
        workload.window[1]!=384 or kwargs.get('route_map')is None):
        raise ValueError('S requires the exact384 prefix, dependencies and explicit DP')
    if not frozen or frozen!=process(workload,frozen['seed']-202610241950):
        raise ValueError('S graph/planned-time receipt mismatch')
    def zero_times(requests,rps,**unused):
        if [r['id']for r in requests]!=[r['id']for r in workload.requests]:raise ValueError('S order changed')
        return [0.]*len(requests),frozen
    client.times=zero_times
    kwargs['arrival']='closed_loop';kwargs['arrival_seed']=frozen['seed']
    result=client.replay(workload,1,directory,**kwargs)
    path=Path(directory)/'client-summary.json'
    result.update(arrival='closed_loop',nominal_rps_not_used=True,
        cache_start='same as D: flush then replay the same384 prefix; first128 naturally populate cache, no extra preseed duplication',
        release_rule='all planned_s=0; roots immediately eligible, successors wait all original dependencies')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n')
    return result


def native_call(cell,*args,**kwargs):
    try:return cell.run(*args,**kwargs)
    except cell.RetryBlock as error:
        # Private module loads define distinct exception classes. Preserve
        # the original controller's cell-local recovery, not a service restart.
        raise prior_cell.RetryBlock(str(error))from error


def completion_duration(rows,start,end,fallback_rps=None):
    selected=[r for r in rows if start<=r['sequence']<end and r['status']=='COMPLETED']
    if not selected:raise ValueError('closed loop has no completed measurement requests')
    duration=max(r['finished_s']for r in selected)-min(r['sent_s']for r in selected)
    if duration<=0:raise ValueError('closed loop has nonpositive actual duration')
    return duration


def closed_cell_metrics(*args,**kwargs):
    # The original open-loop helper uses planned[end]-planned[start]. That
    # interval is intentionally zero in S. Isolate only this CPU denominator;
    # preserve all its request identity, token, rank and completeness checks.
    definition=importlib.util.spec_from_file_location('_S_closed_loop_analysis',
        Path(prior_cell.__file__).with_name('analysis.py'))
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module)
    module.window_duration=completion_duration
    result=module.cell_metrics(*args,**kwargs)
    result['duration_semantics']='Actual first measured send through last measured completion; all planned_s are zero'
    return result


def run_cell(old,svc,recorder,work,campaign,resolved,rate,block,directory,update,stop,**kwargs):
    definition=importlib.util.spec_from_file_location('_S_private_native_cell',prior_cell.__file__)
    cell=importlib.util.module_from_spec(definition);definition.loader.exec_module(cell)
    cell.client=SimpleNamespace(replay=replay)
    proxy=SimpleNamespace(**vars(old));proxy.campaign=SimpleNamespace(**vars(old.campaign))
    proxy.campaign.frozen_arrivals=lambda campaign,work,block:process(work,block)
    proxy.analysis=SimpleNamespace(**vars(old.analysis))
    # These are Poisson admission/arrival proxies, not integrity gates. S is
    # intentionally closed-loop; all numerical/source/audit/accounting gates
    # remain in the unchanged native cell.
    proxy.analysis.DEFAULT_RULES=dict(old.analysis.DEFAULT_RULES,max_held_fraction=1.,
        max_dispatch_lag_p99_s=float('inf'),saturation_latency_drift=float('inf'))
    native_definition=importlib.util.spec_from_file_location('_S_closed_loop_native_metrics',old.native_metrics.__code__.co_filename)
    native=importlib.util.module_from_spec(native_definition);native_definition.loader.exec_module(native)
    native.cell_metrics=closed_cell_metrics
    proxy.native_metrics=native.native_metrics
    metric=native_call(cell,proxy,svc,recorder,work,campaign,resolved,rate,block,directory,update,stop,**kwargs)
    metric['arrival_protocol']='closed loop; no imposed RPS; original dependency graph'
    metric['request_summary']['valid_arrival']=False
    metric['open_loop_arrival_gate']='not applicable to dependency-only closed loop'
    return metric


def throughput(rows):
    if len(rows)!=384 or any(r['status']!='COMPLETED'for r in rows):
        raise ValueError('S requires all384 completions; never drop unfinished requests')
    def measure(selected,begin,end):
        duration=end-begin
        if duration<=0:raise ValueError('nonpositive completion interval')
        prompt=sum(r['prompt_tokens']for r in selected)
        cached=sum(r['cached_tokens']for r in selected)
        return dict(duration_s=duration,requests=len(selected),request_per_s=len(selected)/duration,
            prompt_token_per_s=prompt/duration,uncached_token_per_s=(prompt-cached)/duration,
            prompt_tokens=prompt,cached_tokens=cached,uncached_tokens=prompt-cached,
            completion_IDs=[r['id']for r in selected],bounds_s=[begin,end])
    ordered=sorted(rows,key=lambda r:(r['finished_s'],r['sequence']))
    first=min(r['sent_s']for r in rows);last=ordered[-1]['finished_s']
    lo,hi=len(rows)//10,len(rows)-len(rows)//10
    selected=ordered[lo:hi]
    full=measure(ordered,first,last)
    middle=measure(selected,ordered[lo-1]['finished_s'],selected[-1]['finished_s'])
    return dict(makespan_s=last-first,origin_to_last_completion_s=last,actual_RPS=full['request_per_s'],
        full=full,middle80=middle,hit_rate=full['cached_tokens']/full['prompt_tokens'],
        latency_reference=prior_report.distribution(r['finished_s']-r['sent_s']for r in rows),
        root_submission_span_s=max(r['sent_s']for r in rows if not r['deps'])-min(r['sent_s']for r in rows if not r['deps']),
        completion_rule='trim floor(N/10) at both ends of completion order; credits retained completions over preceding-completion to final-retained-completion interval',
        composition_limit='Middle80 completion IDs may differ across arms; IDs and token totals are retained. Full makespan uses the identical384 cohort.')


def needs_third(reports):
    if len(reports)<2:return dict(required=False,evaluated=False)
    per_map={}
    for name in ('M0','M1','M6'):
        values=[r['S_ratios'][name]['makespan_L2_over_P0']for r in reports[:2]]
        spread=max(values)/min(values)-1
        per_map[name]=dict(values=values,relative_spread=spread,
            exceeds_2pct=spread>.02 and not math.isclose(spread,.02,abs_tol=1e-12))
    return dict(required=any(v['exceeds_2pct']for v in per_map.values()),evaluated=True,per_map=per_map,
        rule='relative spread max/min-1 >2% across first two blocks; at most one extra full paired block')


def after_cell(metric,work,svc,item):
    rows=[r for r in analysis.read_rows(Path(metric['cell'])/'requests.jsonl')if r['sequence']<384]
    metric['S_capacity']=throughput(rows)
    metric['interpretation_labels']=[x for x in metric['interpretation_labels']if not x.startswith('held >1%')]
    metric['interpretation_labels'].append('闭环容量；依赖等待不是无效泊松到达')
    metric['rps']='closed_loop'
    load={str(d):sum(r['prompt_tokens']-r['cached_tokens']for r in rows if r['dp_rank']==d)for d in range(8)}
    busy=metric['native_GPU']['per_DP_busy_fraction'];hot=max(load,key=load.get)
    metric['S_capacity']['per_DP_uncached_tokens']=load
    metric['S_capacity']['per_DP_busy_fraction']=busy
    metric['S_capacity']['hottest_DP']=dict(rank=int(hot),uncached_tokens=load[hot],busy_fraction=busy[hot],
        definition='rank with most actual uncached tokens; busy is native active-duration sum / full wall interval')
    metric['S_capacity']['maximum_native_busy_fraction']=max(busy.values())
    prediction=json.loads(Path(item['prediction']).read_text())
    metric['S_capacity']['radix_comparison']=dict(whole384_theoretical_hit=prediction['all384']['hit_rate'],
        original_D_window_theoretical_hit=prediction['measured256']['hit_rate'],
        actual_original_D_window_hit=sum(r['cached_tokens']for r in rows[128:])/sum(r['prompt_tokens']for r in rows[128:]),
        assumptions=prediction['assumptions'])
    # The historical open-loop offered-duration fallback is not meaningful
    # when every planned_s is zero; use actual completed-work wall rates.
    metric['uncached_tokens_per_s']=metric['S_capacity']['full']['uncached_token_per_s']
    metric['offered_input_tokens_per_s']=metric['S_capacity']['full']['prompt_token_per_s']


def augment(report):
    report['S_ratios']={}
    for name,pair in report['ratios'].items():
        pair['caveat']='Dependency-only closed-loop capacity; Poisson valid_arrival/held gates do not apply. Fixed cache and complete-cohort comparisons remain enforced/reported.'
        a=report['raw']['P0'][name]['S_capacity'];b=report['raw']['L2-4s'][name]['S_capacity']
        old_window={arm:stats.measured_rows(dict(report['raw'][arm][name],window=[128,384]))for arm in('P0','L2-4s')}
        equal=sum(old_window['P0'][i]['cached_tokens']==old_window['L2-4s'][i]['cached_tokens']for i in range(128,384))
        report['S_ratios'][name]=dict(makespan_L2_over_P0=b['makespan_s']/a['makespan_s'],
            middle80_L2_over_P0={key:b['middle80'][key]/a['middle80'][key]for key in('request_per_s','uncached_token_per_s','prompt_token_per_s')},
            full_L2_over_P0={key:b['full'][key]/a['full'][key]for key in('request_per_s','uncached_token_per_s','prompt_token_per_s')},
            actual_RPS={'P0':a['actual_RPS'],'L2-4s':b['actual_RPS']},
            hottest_DP={'P0':a['hottest_DP'],'L2-4s':b['hottest_DP']},cache_controlled=pair['cache_controlled'],
            same_cached_tokens_fraction=pair['request_match']['same_cached_tokens_fraction'],
            original_D_window_same_cached_tokens_fraction=equal/256,labels=pair['labels'])

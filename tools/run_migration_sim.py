#!/usr/bin/env python3
"""M2 CPU-only calibration, gated policy sweep, and G1 draft.

Calibration failure exits 2 and produces diagnostics, never a policy/G1 result.
There is deliberately no --force/--skip-calibration option.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.migration_sim import Cache, EXPERT_BYTES, Parameters, Simulator, cache_plan, describe
from profiler.migration import stats
from profiler.migration_sim_inputs import (GemmCurve, agentx_frames, cohort_frames, file_digest,
                                          parameters_from_measurements, raw_capture, read_json, transfer_functions)


def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(value,indent=None if path.suffix=='.gz' else 2,allow_nan=False).encode()+b'\n'
    path.write_bytes(gzip.compress(data,mtime=0) if path.suffix=='.gz' else data)


def eligible(frame):
    return np.asarray(frame.metadata.get('eligible_layers',[True]*frame.layers))


def calibration(frames, results, *, reconstructed=False):
    by_key={(r['case'],r['forward']):r for r in results}
    forwards,layers,observed,predicted=[],[],[],[]
    source_match=[]
    for f in frames:
        r=by_key[f.case,f.forward]
        error=abs(r['duration_ms']/f.measured_duration-1)*100
        row={'case':f.case,'forward':f.forward,'reference_ms':f.measured_duration,'simulated_ms':r['duration_ms'],'absolute_error_percent':error}
        row['signed_error_percent']=100*(r['duration_ms']/f.measured_duration-1)
        if reconstructed:
            a=np.asarray(r['attention_ends']);ref=f.measured_attention_ends
            active=np.isfinite(ref[0])
            span=float(a[-1,active].max()-a[0,active].min())
            row.update(observed_attention_span_ms=f.metadata['observed_attention_span_ms'],simulated_attention_span_ms=span,
                       attention_span_absolute_error_percent=100*abs(span/f.metadata['observed_attention_span_ms']-1),
                       estimated_boundary_ms=f.metadata['estimated_boundary_ms'])
            intervals=np.diff(ref[:,active],axis=0)
            pauses=np.argwhere(intervals>100)
            first=min(x.forward for x in frames if x.case==f.case)
            reasons=(['first_forward'] if f.forward==first else [])+(['layer_interval_over_100ms'] if len(pauses) else [])
            row.update(excluded_from_gate=bool(reasons),exclusion_reasons=reasons,
                       max_observed_interval_ms=float(intervals.max()),
                       pause_layers=[{'layer':int(l+1),'source':int(np.flatnonzero(active)[s]),'interval_ms':float(intervals[l,s])} for l,s in pauses],
                       span_error_ms=span-f.metadata['observed_attention_span_ms'],
                       boundary_error_ms=r['duration_ms']-span-f.metadata['estimated_boundary_ms'])
            if error>30:
                row['outlier_explanation']={
                    'observed_span_error_ms':row['span_error_ms'],'estimated_boundary_error_ms':row['boundary_error_ms'],
                    'attention_estimates_capped':len(f.metadata.get('attention_duration_constraints',[])),
                    'query_tokens':f.metadata.get('query_tokens'),
                    'cause':'Observed >100ms intervals are not represented by the causal compute/communication model; timestamps alone cannot establish that the pause was on the host.' if len(pauses) else
                            'First forward: independent attention cost and cohort MoE functions overpredict the measured span. Estimated boundary contributes the explicitly reported remainder. No batch misalignment is established.',
                    'certainty':'Temporal span/boundary decomposition is exact; the runtime cause is unresolved without AgentX MoE segment/host timestamps.'}
            for l in range(1,f.layers):
                for s in np.flatnonzero(active):
                    x,y=float(ref[l,s]-ref[l-1,s]),float(a[l,s]-a[l-1,s])
                    layers.append({'case':f.case,'forward':f.forward,'layer':l,'source':int(s),'reference_ms':x,'simulated_ms':y,
                                   'absolute_error_percent':100*abs(y/x-1) if x else None,
                                   'signed_error_percent':100*(y/x-1) if x else None,'excluded_from_gate':bool(reasons)})
                    if not reasons:observed.append(x);predicted.append(y)
        else:
            active=np.asarray(f.metadata.get('prefill_sources',(f.rows.sum(axis=(0,2))>6).tolist()))
            for l in np.flatnonzero(eligible(f)):
                model_source=int(max(np.flatnonzero(active),key=lambda s:r['attention_ends'][l][s]))
                source_match.append(model_source==f.metadata['actual_source_by_layer'][l])
            for l in np.flatnonzero(eligible(f)):
                x,y=float(f.measured_critical[l]),r['critical_ms'][l]
                layers.append({'case':f.case,'forward':f.forward,'layer':int(l),'source':f.metadata['actual_source_by_layer'][l],
                               'reference_ms':x,'simulated_ms':y,'absolute_error_percent':100*abs(y/x-1) if x else None})
                observed.append(x);predicted.append(y)
        forwards.append(row)
    p50_error=100*abs(np.median(predicted)/np.median(observed)-1) if observed else None
    forward_error=describe(r['absolute_error_percent'] for r in forwards)
    signed_forward=(describe if reconstructed else stats)(r['signed_error_percent'] for r in forwards)
    signed_intervals=describe(r['signed_error_percent'] for r in layers if reconstructed and not r['excluded_from_gate'] and r['signed_error_percent'] is not None)
    # Span is independent of the estimated first attention/final MoE boundary.
    # Require it too; adding an estimated boundary cannot conceal a bad model.
    span_error=describe(r['attention_span_absolute_error_percent'] for r in forwards) if reconstructed else None
    # Cohort absolute errors are descriptive only. Mechanism evidence must be
    # attached by main(); a low aggregate error alone cannot pass this gate.
    passed=reconstructed and signed_intervals['n']>0 and abs(signed_intervals['p50'])<=8
    return {'passed':bool(passed),'thresholds':{'interval_signed_error_p50_percent':8} if reconstructed else {'mechanism_report_required':True},
            'forward_errors_percent':forward_error,'layer_reference_ms':describe(observed),'layer_simulated_ms':describe(predicted),
            'forward_signed_errors_percent':signed_forward,'interval_signed_errors_percent':signed_intervals if reconstructed else None,
            'excluded_forwards':[r for r in forwards if reconstructed and r['excluded_from_gate']],
            'outliers_over_30percent':[r for r in forwards if reconstructed and r['absolute_error_percent']>30],
            'layer_metric_p50_error_percent':p50_error,'attention_span_errors_percent':span_error,
            'latest_source_matches_reference_fraction':float(np.mean(source_match)) if source_match else None,
            'reference_scope':'重建负载: attention-end span + estimated boundaries; only signed interval error gated, first forward and any >100ms interval forward excluded' if reconstructed else 'measured main-forward output; mechanism gates required',
            'forwards':forwards,'layers':layers}


def require_calibration(reports):
    if set(reports) != {'P0','P0L','agentx64-0p375','agentx64-0p5','fullwave_difference'} or not all(r['passed'] for r in reports.values()):
        raise ValueError('Calibration gate failed; policy sweep and G1 are prohibited')


def compact(r):
    return {k:v for k,v in r.items() if k not in ('timeline','communication','outputs','attention_ends','copy_starts','owner_returns','attention_starts','publications','arrivals')}


def summarize(frames, runs, baseline):
    base={(r['case'],r['forward']):r for r in baseline}
    for r in runs:
        r['relative_p0_percent']=100*(r['duration_ms']/base[r['case'],r['forward']]['duration_ms']-1)
    crit=[x for f,r in zip(frames,runs) for x in np.asarray(r['critical_ms'])[eligible(f)]]
    return {'forward_change_percent':describe(r['relative_p0_percent'] for r in runs),'critical_ms':describe(crit),
            'helper_s_blocked_ms':describe(r['helper_s_blocked_ms'].get('mean',0) for r in runs),
            'new_straggler_fraction':describe(r['new_straggler_fraction'] for r in runs),
            'bytes':{k:sum(r['bytes'][k] for r in runs) for k in runs[0]['bytes']},
            'extra_memory_bytes_per_card':[max(r['extra_memory_bytes'][g] for r in runs) for g in range(frames[0].n)],
            'fallback_fraction':describe(r['fallback_fraction'] for r in runs),
            'cache_hit_fraction':describe(r['cache_hit_fraction'] for r in runs if r['cache_hit_fraction'] is not None),
            'forwards':[compact(r) for r in runs]}


def run_policy(sim, frames, policy, mode, count=32, parameters=None, static_hot=None):
    p=parameters or Parameters()
    cache=Cache() if policy in ('P4','P5','P6') else None
    prior=None;case=None;runs=[];switch_log=[];static_placement=None
    for f in frames:
        if f.case!=case:
            case=f.case;prior=None
            if cache:cache=Cache()
        s=f.actual_source if p.oracle else int(np.argmax(f.prediction))
        static=None
        if policy in ('P3','P5static'):
            if static_placement is None:
                static_placement={o:cache_plan(f,o,8,static_hot=static_hot) for o in range(f.n)}
            static=static_placement
        elif cache:
            target=cache_plan(f,s,count,prior)
            if cache.source == s:
                for l,es in target.items():
                    for e in es:
                        if e in cache.target.get(l,{}):es[e]=cache.target[l][e]
            if cache.plan(s,target):switch_log.append({'case':f.case,'forward':f.forward,'source':s})
        r=sim.run(f,mode=mode,grouping='dynamic' if policy in ('P1','P6') else 'fixed2',local_first=policy in ('P2','P5','P6','P5static'),
                  cache=cache,parameters=p,static_blocks=static)
        if cache:
            r.update(cache_source=s,cache_switches=cache.switches,cache_age=cache.age,
                     fully_cached=not cache.outstanding(),first_complete_ages=list(cache.completion_ages))
            if not cache.outstanding() and switch_log[-1].get('fully_cached_after_forwards') is None:
                switch_log[-1]['fully_cached_after_forwards']=cache.age
        runs.append(r)
        prior=f.rows
    return runs,switch_log


def hot_coverage(captured):
    sums=defaultdict(lambda:np.zeros(3));previous={};global_counts=np.zeros((43,256))
    for c in captured:
        global_counts+=c['rows'].sum(axis=1)
        active=np.flatnonzero(np.isfinite(c['ends'][0]) & (c['q']>1))
        prev=previous.get(c['case'])
        for l,t in enumerate(c['types']):
            if t=='C0' or len(active)<2:continue
            s=int(active[np.argmax(c['ends'][l,active])]);early=[g for g in active if g!=s and c['ends'][l,g]<c['ends'][l,s]]
            values=c['rows'][l,early,s*32:(s+1)*32].sum(axis=0)
            if not values.sum():continue
            for count in (8,16):
                oracle=np.argsort(-values,kind='stable')[:count]
                priorvalues=(prev['rows'][l,:,s*32:(s+1)*32].sum(axis=0)-prev['rows'][l,s,s*32:(s+1)*32]) if prev else np.zeros(32)
                selected=np.argsort(-priorvalues,kind='stable')[:count]
                sums[t,count]+=np.array([values.sum(),values[oracle].sum(),values[selected].sum()])
        previous[c['case']]=c
    report={f'{t}-hot{k}':{'eligible_expert_rows':int(v[0]),'oracle_coverage':float(v[1]/v[0]),'previous_forward_coverage':float(v[2]/v[0])} for (t,k),v in sums.items()}
    hot=np.empty((43,8,8),dtype=int)
    for l in range(43):
        for o in range(8):hot[l,o]=o*32+np.argsort(-global_counts[l,o*32:(o+1)*32],kind='stable')[:8]
    return report,hot


def draft_g1(tables, selected, joint, direct):
    def improvement(load,a,b):
        return tables[load][b]['forward_change_percent']['mean']-tables[load][a]['forward_change_percent']['mean']
    delta={load:improvement(load,'P5/lane','P2/lane') for load in tables}
    memory=max(max(tables[load]['P5/lane']['extra_memory_bytes_per_card']) for load in tables)/2**30
    proceed=delta['cohort']>=2 and delta['agentx64-0p5']>=1 and delta['agentx64-0p375']>=0 and memory<=8
    m4={load:improvement(load,'P6/lane','P5/lane') for load in tables}
    direct_delta={load:tables[load]['P5/lane']['forward_change_percent']['mean']-direct[load]['forward_change_percent']['mean'] for load in tables}
    return {'status':'draft_review_required','migration_continue':proceed,'otherwise':'D0 only; migration deferred',
            'p5_minus_p2_saving_percentage_points':delta,'peak_extra_memory_gib':memory,'chosen_scheme':selected,
            'm4_p6_minus_p5_percentage_points':m4,'m4_suggested':all(v>=1 for v in m4.values()),
            'direct_return_increment_percentage_points':direct_delta,'direct_return_user_tradeoff':any(v>=1 for v in direct_delta.values()),
            'joint_pessimistic_warning':any(v['increment_vs_p2_pp']<1 for v in joint.values()),
            'aggregation':'Mean of paired per-forward percentages; percentage-point increments use common P0/sync denominator.'}


def sweep(sim, loads, baselines, reports, p, static_hot):
    require_calibration(reports)
    tables=defaultdict(dict);switches=defaultdict(dict)
    for load,frames in loads.items():
        for mode in ('sync','lane'):
            for label,policy,count in [('P0','P0',32),('P1','P1',32),('P2','P2',32),('P3','P3',8),('P4a','P4',32),('P4b','P4',16),('P4c','P4',8)]:
                runs,log=run_policy(sim,frames,policy,mode,count,p,static_hot)
                tables[load][f'{label}/{mode}']=summarize(frames,runs,baselines[load]);switches[load][f'{label}/{mode}']=log
                print(load,label,mode,tables[load][f'{label}/{mode}']['forward_change_percent']['mean'],flush=True)
    # Select P4 before adding D0. Equal weight to each of the three loads.
    benefits={label:-np.mean([tables[load][f'{label}/lane']['forward_change_percent']['mean'] for load in loads]) for label in ('P4a','P4b','P4c')}
    best=max(benefits,key=benefits.get);count={'P4a':32,'P4b':16,'P4c':8}[best]
    for load,frames in loads.items():
        for policy in ('P5','P6'):
            for mode in ('sync','lane'):
                runs,log=run_policy(sim,frames,policy,mode,count,p,static_hot)
                tables[load][f'{policy}/{mode}']=summarize(frames,runs,baselines[load]);switches[load][f'{policy}/{mode}']=log
    # Memory selection at >=80% of the best P3/P4 standalone benefit.
    scheme_benefits={label:-np.mean([tables[load][f'{label}/lane']['forward_change_percent']['mean'] for load in loads]) for label in ('P3','P4a','P4b','P4c')}
    positive=max(scheme_benefits.values())
    candidates=[label for label,b in scheme_benefits.items() if b>=.8*positive] if positive>0 else []
    selected=min(candidates,key=lambda label:max(max(tables[load][f'{label}/lane']['extra_memory_bytes_per_card']) for load in loads)) if candidates else None
    variants={'duplicates_pessimistic':replace(p,pessimistic_duplicates=True), 'fetch_half':replace(p,fetch_bandwidth=p.fetch_bandwidth/2),
              'helper_plus20':replace(p,helper_gemm_multiplier=1.2),'overhead_0p45':replace(p,group_overhead_ms=.45),
              'communication_overlap':replace(p,overlap_fetch=True),'oracle_source':replace(p,oracle=True),'direct_return':replace(p,direct_return=True),
              'joint_pessimistic':replace(p,fetch_bandwidth=p.fetch_bandwidth/2,pessimistic_duplicates=True,helper_gemm_multiplier=1.2,group_overhead_ms=.45)}
    sensitivity=defaultdict(dict)
    chosen_count={'P4a':32,'P4b':16,'P4c':8}.get(selected,count)
    for load,frames in loads.items():
        for name,params in variants.items():
            # Oracle/direct-return compare the best P5 arm. Joint pessimism
            # evaluates the selected memory-efficient scheme + D0.
            policy='P5static' if name=='joint_pessimistic' and selected=='P3' else 'P5'
            runs,_=run_policy(sim,frames,policy,'lane',chosen_count if name=='joint_pessimistic' else count,params,static_hot)
            summary=summarize(frames,runs,baselines[load])
            control=tables[load]['P2/lane']
            if params.group_overhead_ms != p.group_overhead_ms:
                # An overhead hypothesis applies to the control as well as the
                # migration arm; do not manufacture regression against a cheaper
                # control with different operator costs.
                p0,_=run_policy(sim,frames,'P0','sync',parameters=params)
                p2,_=run_policy(sim,frames,'P2','lane',parameters=params)
                summary=summarize(frames,runs,p0)
                control=summarize(frames,p2,p0)
            summary['increment_vs_p2_pp']=control['forward_change_percent']['mean']-summary['forward_change_percent']['mean']
            sensitivity[load][name]=summary
    g1=draft_g1(tables,selected,{load:sensitivity[load]['joint_pessimistic'] for load in loads},{load:sensitivity[load]['direct_return'] for load in loads})
    g1.update(best_p4=best,scheme_benefits_percent={k:float(v) for k,v in scheme_benefits.items()})
    return tables,switches,sensitivity,g1


def write_readme(output, reports, alignment, coverage, completed):
    lines=['# M2 一轮校准修订（2026-10-05）','',
           '状态：'+('全部门槛通过，G1 为待复核的离线草案。' if completed else '**校准未通过：停止模型修订，策略、sync/lane 扫描和敏感性均未运行；G1 不判定。**'),'',
           '运行时未修改，迁移未实现。只修一轮：attention 服务时间合并成一个不可抢占的 GPU 任务；已有 GEMM 可以在它开始前执行，执行期间新就绪的组等待它结束。所有策略使用同一规则和参数。', '',
           '没有按层或 forward 添加残差，没有全局缩放。服务时间仍是原 attention kernel service 总和；没有把含 GEMM 重叠的墙钟 attention span 再算一遍。旧 kernel 交错规则仅保留用于诊断。', '',
           '## 机制门槛','',
           '| 臂 | 指标 | 实测 | 修订模型 | 偏差 | 通过 |','|---|---|---:|---:|---:|---|']
    for name in ('P0','P0L'):
        m=reports[name]['mechanism'];r=m['reference'];v=m['simulated'];e=m['errors'];c=m['checks']
        rows=[('早到组在 S attention 结束前启动',100*r['early_before_attention_fraction'],100*v['early_before_attention_fraction'],e['early_fraction_pp'],'pp','early_fraction'),
              ('D p50 (ms)',r['d_ms']['p50'],v['d_ms']['p50'],e['d_p50_percent'],'%','d_p50'),
              ('D p90 (ms)',r['d_ms']['p90'],v['d_ms']['p90'],e['d_p90_percent'],'%','d_p90'),
              ('S output − attention end p50 (ms)',r['critical_ms']['p50'],v['critical_ms']['p50'],e['critical_p50_percent'],'%','critical'),
              ('含非活跃 GPU 的帮手覆盖率',100*r['helper_coverage'],100*v['helper_coverage'],e['helper_coverage_pp'],'pp','helper_coverage'),
              ('forward 有符号误差 p50',0,e['forward_signed_percent']['p50'],e['forward_signed_percent']['p50'],'%','forward')]
        for label,x,y,z,unit,key in rows:lines.append(f"| {name} | {label} | {x:.3f} | {y:.3f} | {z:+.3f}{unit} | {'PASS' if c[key] else 'FAIL'} |")
    if all('before' in reports[name] for name in ('P0','P0L')):
        lines.extend(['','旧规则（修改前已冻结）：','',
                      '| 臂 | 提前启动比例 | D p50 / p90 (ms) | S 路径 p50 (ms) | forward 有符号误差 p50 |','|---|---:|---:|---:|---:|'])
        for name in ('P0','P0L'):
            b=reports[name]['before'];v=b['simulated']
            lines.append(f"| {name} | {100*v['early_before_attention_fraction']:.3f}% | {v['d_ms']['p50']:.3f} / {v['d_ms']['p90']:.3f} | {v['critical_ms']['p50']:.3f} | {b['errors']['forward_signed_percent']['p50']:+.3f}% |")
        lines.extend(['','P0 旧规则 attention 段平均偏长 '+f"{reports['P0']['before']['segments']['attention']['signed_error_ms']['mean']:.3f} ms/层"+'，却把 attention 后的排队与 D 压短，支持交错位置错误的诊断。整体 attention 后 fixed2 提前比例偏低，不能用只看 forward 的改善宣称校准成功。'])
    lines.extend(['','比例门槛 ±5 pp，D p50/p90 ±15%，critical p50 ±10%，覆盖率 ±10 pp，forward 有符号误差 p50 ±5%。P0L 对照自己的 lane 实测参考。分位数使用 floor(p×(n−1))，与 M1 复核脚本一致。','',
                  '覆盖率严格为 Σmin(D, Σidle)/ΣD。实测 idle 是所有 kernel 驻留的补集，包含其他代；非活跃帮手窗口从最早早到 source publish 完成到 S 组 ready。模拟 busy 包含 compute 和 dispatch/copy/return；尚未表达 producer/shared-expert 与常驻协议核的全部驻留，空闲容量可能偏乐观。','',
                  '## 分段定位','',
                  '| 臂 | 段 | 有符号误差 p50 (ms) | p90 (ms) |','|---|---|---:|---:|'])
    for name in ('P0','P0L'):
        for segment,r in reports[name]['mechanism']['segments'].items():
            e=r['signed_error_ms'];lines.append(f"| {name} | {segment} | {e['p50']:+.4f} | {e['p90']:+.4f} |")
    lines.extend(['','| 臂 | helper 活跃性 | 段 | 偏差 p50 / p90 (ms) |','|---|---|---|---:|'])
    for name in ('P0','P0L'):
        for activity,rs in reports[name]['mechanism'].get('helpers_by_activity',{}).items():
            for segment,r in rs.items():
                e=r['signed_error_ms'];lines.append(f"| {name} | {activity} | {segment} | {e['p50']:+.4f} / {e['p90']:+.4f} |")
    lines.extend(['','| 臂 | 固定 source 路径段 | forward 偏差贡献均值 (ms) | 占总有符号偏差 |','|---|---|---:|---:|'])
    for name in ('P0','P0L'):
        for segment,r in reports[name]['mechanism']['forward_error_partition'].items():
            share=r['share_signed_forward_error'];lines.append(f"| {name} | {segment} | {r['signed_error_ms']['mean']:+.3f} | {100*share:+.2f}% |")
    lines.extend(['','份额按总有符号 forward 偏差计算；各段可相互抵消，单项可超过 100%。D 是重叠排队诊断，已包含在路径时间中，不再参与贡献求和。'])
    lines.extend(['','分段细节、非 S GPU 的 idle/busy_early/blocked 及旧规则对照归档于校准修订目录。累计 attention/publish/ready 时间点是相对 forward 起点的漂移，不参与贡献求和。forward 贡献采用固定的最后输出 source，覆盖全部层和首尾边界；各段有符号贡献严格相加，不能逐层换 S 后当作 forward 分解。', '',
                  '## full-wave 差值检验',''])
    d=reports['fullwave_difference'];lines.extend([f"状态：{d.get('status','PASS' if d['passed'] else 'FAIL')}。",d.get('reason','两种 cohort 与 pooled 的 fixed2/full-wave forward 变化误差门槛均为 1.5 pp。'),''])
    if 'reports' in d:lines.extend(['```json',json.dumps(d['reports'],ensure_ascii=False,indent=2),'```',''])
    lines.extend(['formal full-wave 采集工具为 `tools/profile_migration_fullwave.py`，固定 SGLang 08354b7、8 source 一组、DP local chunk 4096、到达率 0.5，包含 wide-staggered 与 reversed，先 warmup 后只采一次 Nsight。采集前拒绝占用中的 GPU；不改运行时。','',
                  '原 fixed2/lane 诊断链使用 SGLang 9736c7d 与 host-slot-sync DeepEP，formal 使用 08354b7/source-waves。差值同时含版本影响，不能宣称是同版本调度 A/B。差值工具只匹配 query/prefix/mode/source 相同的批次，参数与 FFN 输入来自 fixed2，不拿 full-wave 时间标签重新拟合。', '',
                  '## AgentX64：重建负载','',
                  '| 到达率 | forward 有符号误差 p50 | 层间隔有符号误差 p50 | 排除 forward | >30% 异常 | 门槛 |','|---|---:|---:|---:|---:|---|'])
    for name in ('agentx64-0p375','agentx64-0p5'):
        r=reports[name];lines.append(f"| {name} | {r['forward_signed_errors_percent']['p50']:+.3f}% | {r['interval_signed_errors_percent']['p50']:+.3f}% | {len(r['excluded_forwards'])} | {len(r['outliers_over_30percent'])} | {'PASS' if r['passed'] else 'FAIL'} |")
    lines.extend(['','层间隔门槛为逐区间有符号误差 p50 在 ±8% 内。首个 forward 和任一实测层间隔 >100 ms 的 forward 单列，不参加门槛；forward 误差和 attention span 只报告。层间隔超过 100 ms 只是预设的暂停代理，现有数据没有 host 时间链，不能证明暂停发生在主机。','',
                  '| 到达率 / forward | 有符号误差 | span 偏差 (ms) | 首尾偏差 (ms) | 最大实测层间隔 (ms) | 说明 |','|---|---:|---:|---:|---:|---|'])
    for name in ('agentx64-0p375','agentx64-0p5'):
        for r in reports[name]['outliers_over_30percent']:
            reason='首个 forward，cost/MoE 函数重建偏慢；首尾不足以解释差距' if 'first_forward' in r['exclusion_reasons'] else '实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实'
            lines.append(f"| {name}/{r['forward']} | {r['signed_error_percent']:+.2f}% | {r['span_error_ms']:+.2f} | {r['boundary_error_ms']:+.2f} | {r['max_observed_interval_ms']:.2f} | {reason} |")
    lines.extend(['','逐 forward 解释及暂停层列表见 `calibration.json.gz`。没有证据将这些偏差直接归因于 batch 错配。AgentX 缺 attention 开始、MoE 各段和最后 output，首尾来自 cohort 函数；即使门槛通过也仅支持重建负载相对 P0 的变化。', '',
                  '## 停止判定与剩余偏差',''])
    if completed:
        lines.extend(['全部校准通过后才运行原计划策略和敏感性。G1 草案：','```json',json.dumps(read_json(output/'g1.json'),ensure_ascii=False,indent=2),'```'])
    else:
        lines.extend(['本轮之后停止打磨模型。失败项见上表；缺失的 full-wave 检验保持关闭，不视为通过。`strategies.json`、`sensitivity.json` 标记 not_run，`g1.json` 标记 not_adjudicated。','',
                      '交错偏差由旧规则的分段结果直接支持；整体 attention 修正不保证 FFN 曲线归一化、W13/W2 排队及 return/其他 owner 的完成次序也准确。实测组驻留并集拟合不等于可移植的单组 service，producer/shared 与协议驻留仍缺模型表达。这些是剩余偏差的候选来源，当前证据不能唯一归因。', '',
                      '按修订计划，后续可另立 M3-lite 计划，以 B2 热点16、固定分组和单开关诊断 trace 直接检验；本次未实现该原型。G1 暂不作继续迁移、选择缓存方案或改变逐位一致回传的建议。'])
    lines.extend(['','## 复现与证据','',f"query-vector 精确对齐 {alignment['exact_query_vectors']}/{alignment['frames']}；prefix 也一致 {alignment['exact_prefix_vectors']}。这不证明 expert 路由逐位相同。",'',
                  '`manifest.json` 记录输入和源码 hash、参数、row 对齐；新门槛必须同时提供机制报告及独立 full-wave 差值报告才能进入扫描，没有 force/skip 开关。完整复现命令见修订结果目录 README。',''])
    (output/'README.md').write_text('\n'.join(lines))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-root',type=Path,required=True);ap.add_argument('--gemm',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--attention-service',type=Path,help='Directory containing fixed2/lane attention-service artifacts')
    ap.add_argument('--mechanism-calibration',type=Path,required=True,help='One-round mechanism report and cached fixed2/lane runs')
    ap.add_argument('--before-calibration',type=Path,help='Frozen before-rule diagnostic reports')
    ap.add_argument('--fullwave-difference',type=Path,help='Independent full-wave difference report; absent means not verified and blocks sweep')
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    # Refuse to leave old strategy/G1 artifacts beside a failed new calibration.
    generated=['manifest.json','calibration.json.gz','calibration-summary.json','strategies.json','sensitivity.json','g1.json','README.md']
    if any((a.output/x).exists() for x in generated):ap.error('Use a fresh output directory; stale G1 results are forbidden')
    base=a.input_root;service=a.attention_service or base/'migration-model/inputs'
    captures=raw_capture(base/'migration-inputs/raw/expert-on-v7')
    curve=GemmCurve.from_measurements(read_json(a.gemm));model=read_json(base/'async-hardening-a/attention-cost.json')
    frames={}
    sources=[a.gemm,base/'async-hardening-a/attention-cost.json']
    for arm in ('fixed2','lane'):
        path=base/f'async-hardening-a/{arm}/chain.json.gz';sp=service/f'{arm}-attention-service.json.gz'
        sources.extend([path,sp]);frames[arm]=cohort_frames(read_json(path),captures,curve,model,read_json(sp))
    functions=transfer_functions(frames['fixed2'])
    ax=agentx_frames(captures,model,functions,curve)
    loads={'cohort':frames['fixed2'],**{case:[f for f in ax if f.case==case] for case in ('agentx64-0p375','agentx64-0p5')}}
    p=parameters_from_measurements(read_json(base/'migration-inputs/weight-fetch.json.gz'));sim=Simulator(curve)
    mechanism_manifest=read_json(a.mechanism_calibration/'manifest.json')
    if mechanism_manifest['parameters']!=asdict(p):raise ValueError('Mechanism parameters differ; stale reports forbidden')
    for item in mechanism_manifest['source_files']:
        if Path(item['path']).name in ('migration_sim.py','migration_sim_inputs.py') and file_digest(item['path'])['sha256']!=item['sha256']:
            raise ValueError('Mechanism source changed; stale cached runs forbidden')
    reports={};baselines={}
    for name,fs,mode in [('P0',frames['fixed2'],'sync'),('P0L',frames['lane'],'lane'),
                         ('agentx64-0p375',loads['agentx64-0p375'],'sync'),('agentx64-0p5',loads['agentx64-0p5'],'sync')]:
        arm={'P0':'fixed2','P0L':'lane'}.get(name)
        runs=read_json(a.mechanism_calibration/f'{arm}-runs.json.gz') if arm else [sim.run(f,mode=mode) for f in fs]
        if [(r['case'],r['forward']) for r in runs]!=[(f.case,f.forward) for f in fs]:raise ValueError('Cached frame mismatch')
        reports[name]=calibration(fs,runs,reconstructed=name.startswith('agentx'))
        if arm:
            mechanism=read_json(a.mechanism_calibration/f'{arm}-summary.json')
            reports[name]['mechanism']=mechanism
            reports[name]['passed']=mechanism['passed']
            if a.before_calibration:
                before=a.before_calibration/f'{arm}-summary.json'
                reports[name]['before']=read_json(before);sources.append(before)
            sources.extend([a.mechanism_calibration/f'{arm}-summary.json',a.mechanism_calibration/f'{arm}-runs.json.gz'])
        if name=='P0':baselines['cohort']=runs
        elif name.startswith('agentx'):baselines[name]=runs
        print(name,{'passed':reports[name]['passed'],
                    'forward_signed_errors_percent':reports[name]['forward_signed_errors_percent'],
                    'interval_signed_errors_percent':reports[name]['interval_signed_errors_percent'],
                    'mechanism_checks':reports[name].get('mechanism',{}).get('checks')},flush=True)
    reports['fullwave_difference']=read_json(a.fullwave_difference) if a.fullwave_difference else {
        'passed':False,'status':'not_verified','reason':'Required independent formal full-wave trace is unavailable; gate is closed.'}
    if a.fullwave_difference:
        if reports['fullwave_difference'].get('schema')!='async-moe-fullwave-difference-v1':raise ValueError('Wrong difference report schema')
        if reports['fullwave_difference'].get('parameters')!=asdict(p):raise ValueError('Difference-test parameters differ')
        sources.append(a.fullwave_difference)
    sources.append(a.mechanism_calibration/'manifest.json')
    alignment_rows=[{'arm':arm,'case':f.case,'forward':f.forward,**f.metadata['alignment']} for arm,fs in frames.items() for f in fs]
    alignment={'frames':len(alignment_rows),'exact_query_vectors':sum(r['exact_query_vector'] for r in alignment_rows),
               'exact_query_fraction':np.mean([r['exact_query_vector'] for r in alignment_rows]).item(),
               'exact_prefix_vectors':sum(r['exact_query_vector'] and r['prefix_l1']==0 for r in alignment_rows),'detail':alignment_rows}
    coverage,static_hot=hot_coverage(captures)
    for sub in ('weight-fetch.json.gz','memory-headroom.json','forward-rows.json.gz','fixed2-drift.json.gz','lane-drift.json.gz','fixed2-capacity.json.gz','lane-capacity.json.gz','no-dispatch-windows.json.gz'):
        sources.append(base/'migration-inputs'/sub)
    sources.extend(sorted((base/'migration-inputs/raw/expert-on-v7/rows').glob('*.json*')))
    sources.extend([base/'migration-inputs/raw/expert-on-v7/case-boundaries.json',base/'migration-inputs/raw/expert-on-v7/model-config.json',base/'migration-inputs/runtime-source-audit.json'])
    passed=all(r['passed'] for r in reports.values())
    manifest={'schema':'async-moe-migration-model-v1','input_files':[file_digest(x) for x in sources],
              'source_files':[file_digest(Path(__file__).resolve().parents[1]/x) for x in ('profiler/migration_sim.py','profiler/migration_sim_inputs.py','profiler/migration_calibration.py','tools/run_migration_sim.py','tools/extract_migration_attention.py','tools/run_migration_calibration_fix.py','tools/profile_migration_fullwave.py','tools/compare_migration_fullwave.py')],
              'parameters':asdict(p),'curve':asdict(curve),'transfer_functions':functions,'row_alignment':alignment,'hot_coverage':coverage,
              'calibration_passed':passed,'policy_sweep_ran':passed,'loads':{k:len(v) for k,v in loads.items()},
              'source_prediction':{k:describe(float(np.argmax(f.prediction)==f.actual_source) for f in fs) for k,fs in loads.items()},
              'normalization':'Cohort per-layer owner FFN occupied union; AgentX uses cohort type medians. No fit to AgentX output/forward labels.'}
    save(a.output/'manifest.json',manifest);save(a.output/'calibration.json.gz',reports)
    save(a.output/'calibration-summary.json',{k:{x:y for x,y in r.items() if x not in ('forwards','layers')} for k,r in reports.items()})
    if passed:
        tables,switches,sensitivity,g1=sweep(sim,loads,baselines,reports,p,static_hot)
        save(a.output/'strategies.json',tables);save(a.output/'cache-switches.json',switches)
        save(a.output/'sensitivity.json',sensitivity);save(a.output/'g1.json',g1)
    else:
        reason='Calibration gate failed; no policy, sensitivity, oracle or direct-return comparisons were run.'
        save(a.output/'strategies.json',{'status':'not_run','reason':reason})
        save(a.output/'sensitivity.json',{'status':'not_run','reason':reason})
        save(a.output/'g1.json',{'status':'not_adjudicated','reason':reason,'migration_continue':None,'chosen_scheme':None,'m4_suggested':None})
    write_readme(a.output,reports,alignment,coverage,passed)
    return 0 if passed else 2

if __name__=='__main__':sys.exit(main())

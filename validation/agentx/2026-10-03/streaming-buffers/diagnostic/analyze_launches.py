#!/usr/bin/env python3
"""Inspect launch timing without counting protocol residence as kernel work.

H20 EP8, six common closed steady forwards after excluding the first, 43 layers.
CPU API durations include blocking and cannot be summed into request latency.
Nsight device IDs are reported as GPU IDs; no EP-rank mapping is assumed.
Percentiles use the lower sorted observation at floor(p * (n - 1)).
"""
import argparse
import ast
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import statistics


def stats(values):
    values = sorted(values)
    return dict(n=len(values), mean=statistics.mean(values),
                p50=statistics.median(values), p95=values[int(.95*(len(values)-1))],
                min=values[0], max=values[-1])


def analyze(path):
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    embeds, mods = defaultdict(list), defaultdict(list)
    for a, b, tid, text in db.execute(
        'select n.start,n.end,n.globalTid,coalesce(n.text,s.value) from NVTX_EVENTS n '
        'left join StringIds s on n.textId=s.id where n.end is not null'):
        if not text or not text.startswith("{'Module':"):
            continue
        v = ast.literal_eval(text)
        pid = tid // 2**24 * 2**24
        if v['Module'] == 'model.model.embed_tokens':
            embeds[pid].append((a, v['Inputs'][0][0]))
        if v['Module'].endswith('.mlp.experts'):
            mods[pid].append((a, b, tid, v['Module']))
    for rs in (*embeds.values(), *mods.values()):
        rs.sort()
    es = {p:[r[0] for r in rs] for p,rs in embeds.items()}
    ms = {p:[r[0] for r in rs] for p,rs in mods.items()}
    nf = min(map(len, embeds.values())) - 1
    assert len(embeds) == 8 and nf == 7

    def location(pid, t):
        if pid not in es:
            return None
        f, m = bisect_right(es[pid],t)-1, bisect_right(ms[pid],t)-1
        if 1 <= f < nf and m >= 0 and t < mods[pid][m][1]:
            return pid, f, m

    api, apis, kernels = {}, defaultdict(list), defaultdict(list)
    queries = Counter()
    for a,b,tid,corr,name,ret in db.execute(
        'select start,end,globalTid,correlationId,nameId,returnValue from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid = tid // 2**24 * 2**24
        loc = location(pid,a)
        if not loc:
            continue
        r = dict(start=a,end=b,tid=tid,name=strings[name],ret=ret)
        api[pid,corr] = r
        apis[loc].append(r)
        if 'EventQuery' in r['name']:
            queries['same_nvtx_thread' if tid == mods[pid][loc[2]][2] else 'other_thread'] += 1
    for a,b,pid,gpu,stream,corr,name,full in db.execute(
        'select start,end,globalPid,deviceId,streamId,correlationId,shortName,demangledName '
        'from CUPTI_ACTIVITY_KIND_KERNEL'):
        launch = api.get((pid,corr))
        if launch is None:
            continue
        loc = location(pid,launch['start'])
        name, signature, role = strings[name], strings[full], 'other'
        if 'sm90_fp8_gemm_1d2d_impl' in signature:
            nums = [int(n) for n in re.findall(r'\(unsigned int\)\s*(\d+)',signature)]
            if len(nums) >= 4 and nums[1] == 4096 and nums[3] == 32:
                role = {4096:'w13',2048:'w2'}.get(nums[2],role)
        kernels[loc].append(dict(start=a,end=b,gpu=gpu,stream=stream,name=name,
                                 role=role,launch=launch))
    rows, groups = [], defaultdict(list)
    for (pid,f,m), ks in sorted(kernels.items()):
        gpu = ks[0]['gpu']
        assert len({k['gpu'] for k in ks}) == 1
        w13, w2 = ([k for k in ks if k['role'] == role][0] for role in ['w13','w2'])
        pub, reduce = ([k for k in ks if k['name'] == name][0] for name in [
            'dispatch_streaming_publish_impl','combine_streaming_reduce_impl'])
        copies = sorted((k for k in ks if k['name'] == 'dispatch_streaming_copy_impl'),
                        key=lambda k:k['launch']['start'])
        assert len(copies) == 8
        longest = max(copies,key=lambda k:k['end']-k['start'])
        last = max(copies,key=lambda k:k['end'])
        layout = sorted((k for k in ks if k['end'] <= w13['start'] and (
            k['name'].startswith('_build_rank_merged_expert_layo') or
            k['name'] == '_remap_rank_merged_rows_kernel')),key=lambda k:k['start'])
        active = embeds[pid][f][1] > 0
        qs = [k for k in ks if k['name'] == 'per_token_group_quant_8bit_v2_kernel']
        assert not active or len(qs) == 1
        row = dict(frame=f,layer=mods[pid][m][3],gpu=gpu,pid=pid,active=active,
                   cpu_start=mods[pid][m][0],cpu_end=mods[pid][m][1],
                   w13=w13,w2=w2,publish=pub,reduce=reduce,copies=copies,
                   longest_copy=longest,last_copy=last,layout=layout,
                   quant=qs[0] if active else None, kernels=ks)
        ar = sorted(apis[pid,f,m],key=lambda x:x['start'])
        boundaries = [row['cpu_start'],copies[0]['launch']['start'],
                      copies[-1]['launch']['end'],layout[0]['launch']['start'],
                      row['cpu_end']]
        assert boundaries == sorted(boundaries)
        phases = {}
        for phase,(a,b) in zip(['before_copy_launch','copy_launch_span','copy_to_layout_launch',
                               'after_layout_launch'],zip(boundaries,boundaries[1:])):
            phase_apis = [r for r in ar if a <= r['start'] < b]
            types = defaultdict(list)
            returns = defaultdict(Counter)
            for r in phase_apis:
                types[r['name']].append((r['end']-r['start'])/1e6)
                returns[r['name']][str(r['ret'])] += 1
            phases[phase] = dict(elapsed_ms=(b-a)/1e6,apis={
                name:dict(count=len(v),ms=sum(v),returns=dict(returns[name]))
                for name,v in types.items()})
        row['cpu_phases'] = phases
        row['memory_api_timeline'] = [r for r in ar if
            'Malloc' in r['name'] or 'Free' in r['name'] or
            ('EventSynchronize' in r['name'] and r['end']-r['start'] >= 100000)]
        groups[f,row['layer']].append(row)
        rows.append(row)
    assert len(rows) == 6*43*8 and len(groups) == 6*43
    samples = []
    for (f,layer), rs in sorted(groups.items()):
        active = [r for r in rs if r['active']]
        assert len(rs) == 8 and len(active) == 1
        anchor = active[0]['quant']['end']
        last_pub = max(r['publish']['end'] for r in rs)
        late = max(rs,key=lambda r:r['w13']['start'])
        early = min(rs,key=lambda r:r['w13']['start'])
        metrics = dict(w13_rank_skew_ms=(late['w13']['start']-early['w13']['start'])/1e6,
            last_publish_to_first_w13_ms=(early['w13']['start']-last_pub)/1e6,
            last_publish_to_last_w13_ms=(late['w13']['start']-last_pub)/1e6)
        ranks = []
        for r in sorted(rs,key=lambda r:r['gpu']):
            last, big = r['last_copy'], r['longest_copy']
            v = dict(w13_start=(r['w13']['start']-anchor)/1e6,
                copy_last_end=(last['end']-anchor)/1e6,
                copy_longest_start=(big['start']-anchor)/1e6,
                copy_longest_ms=(big['end']-big['start'])/1e6,
                copy_last_launch=(last['launch']['start']-anchor)/1e6,
                copy_longest_launch=(big['launch']['start']-anchor)/1e6,
                layout_launch=(r['layout'][0]['launch']['start']-anchor)/1e6,
                layout_start=(r['layout'][0]['start']-anchor)/1e6,
                w13_launch=(r['w13']['launch']['start']-anchor)/1e6,
                publish_end=(r['publish']['end']-anchor)/1e6,
                cpu_start=(r['cpu_start']-anchor)/1e6,
                cpu_end=(r['cpu_end']-anchor)/1e6,
                last_publish_to_last_copy_end=(last['end']-last_pub)/1e6,
                last_publish_to_copy_longest_start=(big['start']-last_pub)/1e6,
                last_copy_end_to_w13=(r['w13']['start']-last['end'])/1e6)
            ranks.append(dict(gpu=r['gpu'],active=r['active'],late=r is late,
                              early=r is early,ms=v,cpu_phases=r['cpu_phases']))
        samples.append(dict(frame=f,layer=layer,anchor=anchor,last_publish_ms=(last_pub-anchor)/1e6,
                            metrics=metrics,ranks=ranks))
    allranks = [r for s in samples for r in s['ranks']]
    summary = {k:stats(s['metrics'][k] for s in samples) for k in samples[0]['metrics']}
    rank_summary = {kind:{k:stats([r['ms'][k] for r in allranks if predicate(r)])
                        for k in allranks[0]['ms']}
                    for kind,predicate in [('all',lambda r:True),('active',lambda r:r['active']),
                        ('latest_w13',lambda r:r['late']),('earliest_w13',lambda r:r['early'])]}
    phase_summary = {}
    for p in allranks[0]['cpu_phases']:
        calls, times, returns = Counter(),Counter(),defaultdict(Counter)
        for r in allranks:
            for name, values in r['cpu_phases'][p]['apis'].items():
                calls[name] += values['count']
                times[name] += values['ms']
                returns[name].update(values['returns'])
        phase_summary[p] = dict(elapsed_ms=stats([r['cpu_phases'][p]['elapsed_ms'] for r in allranks]),
             apis={name:dict(count=calls[name],returns=dict(returns[name]),
                            count_per_rank_layer=calls[name]/len(allranks),
                            ms_per_rank_layer=times[name]/len(allranks)) for name in times})
    tail = {}
    for threshold in [1,5,10]:
        chosen = [s for s in samples if s['metrics']['w13_rank_skew_ms'] > threshold]
        latest = [next(r for r in s['ranks'] if r['late']) for s in chosen]
        def has_api(r, name):
            return name in r['cpu_phases']['before_copy_launch']['apis']
        tail[str(threshold)] = dict(layers=len(chosen),
            latest_rank_copy_launch_after_input_ready=sum(r['ms']['copy_longest_launch']>0 for r in latest),
            latest_rank_event_sync_before_copy=sum(has_api(r,'cudaEventSynchronize_v3020') for r in latest),
            latest_rank_cuda_free_before_copy=sum(has_api(r,'cudaFree_v3020') for r in latest),
            latest_rank_malloc_error2_before_copy=sum(
                r['cpu_phases']['before_copy_launch']['apis'].get('cudaMalloc_v3020',{}).get(
                    'returns',{}).get('2',0) > 0 for r in latest))
    worst = max(samples,key=lambda s:s['metrics']['w13_rank_skew_ms'])
    worst_gpu = next(r['gpu'] for r in worst['ranks'] if r['late'])
    row = next(r for r in groups[worst['frame'],worst['layer']] if r['gpu'] == worst_gpu)
    example = dict(frame=worst['frame'],layer=worst['layer'],gpu=worst_gpu,
        selection='Largest W13 rank skew among the 258 matched layers; not a typical layer.',
        anchor_ns=worst['anchor'],
        apis=[dict(name=r['name'],return_value=r['ret'],
                   start_ms=(r['start']-worst['anchor'])/1e6,
                   end_ms=(r['end']-worst['anchor'])/1e6)
              for r in row['memory_api_timeline']])
    db.close()
    with path.open('rb') as stream:
        sha = hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(trace=str(path),sha256=sha,scope=__doc__,queries=dict(queries),
                matched_layer_rank_pairs=len(rows),steady_forwards=nf-1,
                summary=summary,rank_summary=rank_summary,phase_summary=phase_summary,
                tail_correlation_by_skew_threshold_ms=tail,worst_layer_example=example,
                samples=samples), groups


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    if args.output.exists():
        p.error('Use a fresh output file')
    result,_=analyze(args.trace)
    args.output.write_text(json.dumps(result,indent=2)+'\n')

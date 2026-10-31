"""One-round mechanism calibration. No CUDA imports or output residual fitting."""
from collections import defaultdict
import numpy as np

from profiler.async_chain import IntervalIndex
from profiler.migration import stats
from profiler.migration_capacity import clipped_union, idle_ns


def signed_summary(pairs):
    return {'reference_ms': stats(x for x,y in pairs),
            'simulated_ms': stats(y for x,y in pairs),
            'signed_error_ms': stats(y-x for x,y in pairs)}


def measured_view(chain):
    """Keep the common trace clock; later normalize each forward to its start."""
    result = defaultdict(dict)
    for r in chain['ranks']:
        p=r['points_ns']
        result[r['case'],r['forward']][r['layer'],r['dp']]={
            'attention_start':None if p['attention_start'] is None else p['attention_start']/1e6,
            'attention_end':None if p['attention_end'] is None else p['attention_end']/1e6,
            'publish':p['dispatch_publish']/1e6, 'output':p['source_output_end']/1e6,
            'returns':{int(k):v/1e6 for k,v in r['return_end_by_source_ns'].items()},
            'groups':[{'sources':g['sources'], 'prefill':g['has_prefill_work'],
                       'ready':g['transport_ready_ns']/1e6,
                       'w13':g['w13_start_ns']/1e6,'w2':g['w2_end_ns']/1e6,
                       'gemm':[(a/1e6,b/1e6) for a,b in g['gemm_intervals_ns']]}
                      for g in r['groups']]}
    return result


def simulated_view(frame, run, overhead):
    result={};by_group=defaultdict(list)
    for t in run['timeline']:
        if t['kind']=='group':by_group[t['layer'],t['gpu'],tuple(t['sources'])].append(t)
    active=frame.metadata.get('prefill_sources',[True]*frame.n)
    for l in range(frame.layers):
        for s in range(frame.n):
            groups=[]
            for (layer,owner,srcs),ts in by_group.items():
                if layer!=l or owner!=s:continue
                w13=[t for t in ts if t['stage']=='w13'];w2=[t for t in ts if t['stage']=='w2']
                if len(w13)!=1 or len(w2)!=1:raise ValueError('Missing model GEMM stage')
                nonempty=bool(frame.rows[l,list(srcs),s*32:(s+1)*32].sum())
                # The fixed per-stage launch/activation overhead is not GEMM.
                gemm=[(min(t['end'],t['start']+overhead/2),t['end']) for t in ts] if nonempty else []
                groups.append({'sources':list(srcs),'prefill':any(active[x] for x in srcs),
                               'ready':max(run['arrivals'][l][s][x] for x in srcs),
                               'w13':w13[0]['start'],'w2':w2[0]['end'],'gemm':gemm})
            present=bool(frame.attention[l,s]>0)
            result[l,s]={'attention_start':run['attention_starts'][l][s] if present else None,
                         'attention_end':run['attention_ends'][l][s] if present else None,
                         'publish':run['publications'][l][s], 'output':run['outputs'][l][s],
                         'returns':{x:run['owner_returns'][l][s][x] for x in range(frame.n)},'groups':groups}
    return result


def segments(view,l,s,n):
    r=view[l,s];own=[g for g in r['groups'] if s in g['sources']]
    if len(own)!=1:raise ValueError('Expected one S group')
    g=own[0];a,b=r['attention_start'],r['attention_end']
    if a is None or b is None:return None
    last=max(view[l,o]['returns'][s] for o in range(n))
    local=r['returns'][s]
    return {'attention':b-a,'publish':r['publish']-b,'transport':g['ready']-r['publish'],
            'queue':g['w13']-g['ready'], 'own_gemm_span':g['w2']-g['w13'],
            'own_return':local-g['w2'], 'other_owner_wait':last-local,
            'reduce':r['output']-last,
            'next_attention_gap':view[l+1,s]['attention_start']-r['output']
            if (l+1,s) in view and view[l+1,s]['attention_start'] is not None else 0.}


def mechanism(frame,view,indices):
    demand=[];helpers=[];early_count=before_count=0
    layers=frame.metadata['eligible_layers'];sources=frame.metadata['actual_source_by_layer']
    for l,ok in enumerate(layers):
        if not ok:continue
        s=sources[l];r=view[l,s];a=r['attention_end']
        own=next(g for g in r['groups'] if s in g['sources'])
        early=[g for g in r['groups'] if s not in g['sources'] and g['prefill']]
        early_count+=len(early);before_count+=sum(bool(g['w13']<a) for g in early)
        d=clipped_union([z for g in early for z in g['gemm']],a,own['w13'])
        # Helpers use ALL modeled/observed residency, even other generations.
        first=min((view[l,g]['publish'] for g in range(frame.n)
                   if g!=s and view[l,g]['attention_end'] is not None),default=None)
        total=0.
        for h in range(frame.n):
            if h==s:continue
            hr=view[l,h];hg=next(g for g in hr['groups'] if s in g['sources'])
            end=hr['attention_end'];start=end if end is not None else first
            idle=idle_ns(indices[h],start,hg['ready']) if start is not None else 0.
            es=[z for g in hr['groups'] if s not in g['sources'] for z in g['gemm']]
            busy=clipped_union(es,end,hg['ready']) if end is not None else 0.
            blocked=clipped_union(es,hg['ready'],hg['w13']) if end is not None else 0.
            helpers.append({'case':frame.case,'forward':frame.forward,'layer':l,'source':s,'helper':h,'inactive':end is None,
                            'idle':idle,'busy_early':busy,'blocked':blocked})
            total+=idle
        demand.append({'case':frame.case,'forward':frame.forward,'layer':l,'source':s,'d_ms':d,'idle_sum_ms':total,
                       'critical_ms':r['output']-a})
    return demand,helpers,early_count,before_count


def compare(frames,runs,chain,measured_indices,overhead=.3):
    measured=measured_view(chain);by_run={(r['case'],r['forward']):r for r in runs}
    pairs=defaultdict(list);hpairs=defaultdict(list);detail=[];forward_parts=[]
    helper_activity={label:defaultdict(list) for label in ('active','inactive')}
    ds=[[],[]];hs=[[],[]];counts=[[0,0],[0,0]]
    refi={g:IntervalIndex([(a/1e6,b/1e6) for a,b in measured_indices[g].intervals]) for g in measured_indices}
    for f in frames:
        run=by_run[f.case,f.forward];ref=measured[f.case,f.forward]
        mod=simulated_view(f,run,overhead)
        intervals=defaultdict(list)
        for t in run['timeline']:intervals[t['gpu']].append((t['start'],t['end']))
        for g,a,b in run['communication']:intervals[g].append((a,b))
        mi={g:IntervalIndex(intervals[g]) for g in range(f.n)}
        # IntervalIndex stores merged endpoints; the reference window includes
        # kernels from every captured forward, matching the original M1 metric.
        for i,(view,ix) in enumerate(((ref,refi),(mod,mi))):
            d,h,total,before=mechanism(f,view,ix);ds[i].extend(d);hs[i].extend(h)
            counts[i][0]+=total;counts[i][1]+=before
        rh={(x['layer'],x['helper']):x for x in hs[0][-len(h):]}
        for x in h:
            y=rh[x['layer'],x['helper']]
            for name in ('idle','busy_early','blocked'):
                hpairs[name].append((y[name],x[name]))
                helper_activity['inactive' if y['inactive'] else 'active'][name].append((y[name],x[name]))
        origin=min(x['attention_start'] for (l,s),x in ref.items() if l==0 and x['attention_start'] is not None)
        for l,ok in enumerate(f.metadata['eligible_layers']):
            if not ok:continue
            s=f.metadata['actual_source_by_layer'][l];a=segments(ref,l,s,f.n);b=segments(mod,l,s,f.n)
            row={'case':f.case,'forward':f.forward,'layer':l,'source':s,'reference':a,'simulated':b}
            for name in a:pairs[name].append((a[name],b[name]))
            for point in ('attention_start','attention_end','publish'):
                pairs[point+'_offset'].append((ref[l,s][point]-origin,mod[l,s][point]))
            rg=next(g for g in ref[l,s]['groups'] if s in g['sources'])
            mg=next(g for g in mod[l,s]['groups'] if s in g['sources'])
            pairs['transport_ready_offset'].append((rg['ready']-origin,mg['ready']))
            detail.append(row)
        # Telescope a FIXED source path, including C0. Changing S each layer
        # would not partition a forward and would produce misleading shares.
        s=max((g for g in range(f.n) if mod[0,g]['attention_start'] is not None and ref[0,g]['attention_start'] is not None),key=lambda g:run['outputs'][-1][g]);parts=defaultdict(float)
        for l in range(f.layers):
            a=segments(ref,l,s,f.n);b=segments(mod,l,s,f.n)
            if a is None or b is None:continue
            for name in a:parts[name]+=b[name]-a[name]
        parts['initial_offset']=mod[0,s]['attention_start']-(ref[0,s]['attention_start']-origin) if ref[0,s]['attention_start'] is not None else 0.
        parts['final_owner_boundary']=max(x['output'] for (l,g),x in mod.items() if l==f.layers-1)-mod[f.layers-1,s]['output']-(max(x['output'] for (l,g),x in ref.items() if l==f.layers-1)-ref[f.layers-1,s]['output'])
        error=run['duration_ms']-f.measured_duration
        parts['unattributed_inactive_path']=error-sum(parts.values())
        forward_parts.append({'case':f.case,'forward':f.forward,'path_source':s,'forward_error_ms':error,'parts_ms':dict(parts)})
    metrics=[]
    for i in range(2):
        metrics.append({'early_before_attention_fraction':counts[i][1]/counts[i][0] if counts[i][0] else None,
                        'early_groups':counts[i][0],'early_before_attention':counts[i][1],
                        'd_ms':stats(x['d_ms'] for x in ds[i]),
                        'critical_ms':stats(x['critical_ms'] for x in ds[i]),
                        'helper_coverage':sum(min(x['d_ms'],x['idle_sum_ms']) for x in ds[i])/sum(x['d_ms'] for x in ds[i])})
    r,m=metrics
    pairs['D'].extend((x['d_ms'],y['d_ms']) for x,y in zip(ds[0],ds[1]))
    gate={'early_fraction_pp':100*(m['early_before_attention_fraction']-r['early_before_attention_fraction']),
          'd_p50_percent':100*(m['d_ms']['p50']/r['d_ms']['p50']-1),
          'd_p90_percent':100*(m['d_ms']['p90']/r['d_ms']['p90']-1),
          'critical_p50_percent':100*(m['critical_ms']['p50']/r['critical_ms']['p50']-1),
          'helper_coverage_pp':100*(m['helper_coverage']-r['helper_coverage']),
          'forward_signed_percent':stats(100*(r['duration_ms']/f.measured_duration-1) for f,r in zip(frames,runs))}
    checks={'early_fraction':abs(gate['early_fraction_pp'])<=5,'d_p50':abs(gate['d_p50_percent'])<=15,
            'd_p90':abs(gate['d_p90_percent'])<=15,'critical':abs(gate['critical_p50_percent'])<=10,
            'helper_coverage':abs(gate['helper_coverage_pp'])<=10,'forward':abs(gate['forward_signed_percent']['p50'])<=5}
    checks={k:bool(v) for k,v in checks.items()}
    total_error=sum(x['forward_error_ms'] for x in forward_parts)
    names=set().union(*(x['parts_ms'] for x in forward_parts))
    return {'passed':all(checks.values()),'checks':checks,'thresholds':{'early_fraction_pp':5,'d_percent':15,'critical_percent':10,'coverage_pp':10,'forward_percent':5},
            'reference':r,'simulated':m,'errors':gate,'segments':{k:signed_summary(v) for k,v in pairs.items()},
            'helpers':{k:signed_summary(v) for k,v in hpairs.items()},
            'helpers_by_activity':{label:{k:signed_summary(v) for k,v in rows.items()} for label,rows in helper_activity.items()},
            'helper_rows':{'reference':hs[0],'simulated':hs[1]},
            'forward_error_partition':{k:{'sum_error_ms':sum(x['parts_ms'].get(k,0) for x in forward_parts),
                                          'share_signed_forward_error':sum(x['parts_ms'].get(k,0) for x in forward_parts)/total_error if total_error else None,
                                          'signed_error_ms':stats(x['parts_ms'].get(k,0) for x in forward_parts)} for k in sorted(names)},
            'partition_scope':'Fixed final-output source through ALL layers, with initial/final boundaries; cumulative point errors and D are diagnostic and not additive shares.',
            'idle_scope':'Reference ALL kernel residency across captured forwards; model compute plus dispatch/copy/return intervals. Missing producer/shared compute residency remains a model limitation.',
            'layers':detail,'demand':{'reference':ds[0],'simulated':ds[1]},'forward_parts':forward_parts}


def difference_gate(measured_fixed,measured_full,sim_fixed,sim_full):
    """Percent change has a common full-wave denominator, never absolute errors."""
    observed=100*(measured_fixed/measured_full-1)
    predicted=100*(sim_fixed/sim_full-1)
    return {'measured_fixed2_relative_fullwave_percent':observed,
            'predicted_fixed2_relative_fullwave_percent':predicted,
            'error_pp':predicted-observed,'threshold_pp':1.5,'passed':abs(predicted-observed)<=1.5}

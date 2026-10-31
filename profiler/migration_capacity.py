"""Offline M1 capacity and drift measurements on the common Nsight clock."""
from bisect import bisect_right
from collections import Counter, defaultdict
import sqlite3
from profiler.async_chain import IntervalIndex, union_ns
from profiler.migration import stats, summarize_migration


def clipped_union(intervals,a,b):
    if b<=a:return 0
    return union_ns((max(x,a),min(y,b)) for x,y in intervals if max(x,a)<min(y,b))


def idle_ns(index,a,b):
    if b<=a:return 0
    return b-a-index.covered_ns(a,b)


def helper_window(index, attention_end, first_early_publish, ready):
    """Inactive expert owners can work after the first early payload is published."""
    start=attention_end if attention_end is not None else first_early_publish
    if index is None or start is None or ready is None:return 0,None
    return idle_ns(index,start,ready)/1e6,start


def coverage_summary(rows):
    positive=[r for r in rows if r['demand_ms']>0]
    demand=sum(r['demand_ms'] for r in positive)
    result={'layers':len(rows),'positive_demand_layers':len(positive)}
    for variant,key in [('lower_bound','helper_idle_sum_lower_bound_ms'),('including_inactive','helper_idle_sum_including_inactive_ms')]:
        result[variant]={'coverage_ratio':stats(r[key]/r['demand_ms'] for r in positive),
                         'capacity_limited_ms':stats(min(r['demand_ms'],r[key]) for r in rows),
                         'fully_covered_fraction':sum(r[key]>=r['demand_ms'] for r in positive)/len(positive) if positive else None,
                         'demand_time_covered_fraction':sum(min(r['demand_ms'],r[key]) for r in positive)/demand if demand else None}
    return result


def kernel_indices(path,gpu_to_dp):
    db=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True)
    intervals=defaultdict(list);counts=Counter()
    for gpu,a,b in db.execute('select deviceId,start,end from CUPTI_ACTIVITY_KIND_KERNEL'):
        dp=int(gpu_to_dp[str(gpu)]);intervals[dp].append((a,b));counts[dp]+=1
    db.close()
    return {dp:IntervalIndex(v) for dp,v in intervals.items()},dict(counts)


def persistence(layers):
    cases=defaultdict(lambda:defaultdict(list))
    for r in layers:
        if r['layer_type']=='C4' and r['active_dp']>=2:
            cases[r['case']][r['forward']].append(r['latest_attention_dp'])
    results=[]
    for case,fs in sorted(cases.items()):
        seq=[]
        for f,ss in sorted(fs.items()):
            counts=Counter(ss);source=min(counts,key=lambda s:(-counts[s],s))
            seq.append({'forward':f,'source':source,'votes':counts[source],'layers':len(ss),'tie':sum(v==counts[source] for v in counts.values())>1})
        runs=[];same=0;adj=0;previous=None;length=0
        for row in seq:
            # Do not bridge missing/non-long-tail forwards or cohort boundaries.
            contiguous=previous is not None and row['forward']==previous['forward']+1
            if contiguous:
                adj+=1;same+=row['source']==previous['source']
            if contiguous and row['source']==previous['source']:length+=1
            else:
                if length:runs.append(length)
                length=1
            previous=row
        if length:runs.append(length)
        results.append({'case':case,'sequence':seq,'run_lengths':runs,'run_length_summary':stats(runs),
                        'adjacent_long_tail_pairs':adj,'same_source_pairs':same,'same_source_fraction':same/adj if adj else None})
    return results


def analyze(chain,indices):
    ranks={(r['case'],r['forward'],r['layer'],r['dp']):r for r in chain['ranks']}
    demand={(r['case'],r['forward'],r['layer']):r for r in summarize_migration(chain)['rows']}
    capacity=[];helpers=[];missing=[];offsets=defaultdict(list);tracks=defaultdict(list);bounds=defaultdict(lambda:defaultdict(float))
    source_starts=defaultdict(list);global_starts=defaultdict(list)
    for rank in chain['ranks']:
        p=rank['points_ns'];a=p['attention_start']
        if a is not None:
            source_starts[rank['case'],rank['forward'],rank['dp']].append((a,rank['layer']))
            global_starts[rank['case'],rank['dp']].append((a,rank['forward'],rank['layer']))
    for key in source_starts:source_starts[key].sort()
    for key in global_starts:global_starts[key].sort()
    leads=[]
    for layer in chain['layers']:
        key=layer['case'],layer['forward'],layer['layer'];rs=[ranks[key+(g,)] for g in range(8)]
        active=[r for r in rs if r['points_ns']['attention_start'] is not None]
        if active:
            first=min(r['points_ns']['attention_start'] for r in active)
            for r in rs:
                p=r['points_ns'];offset=None if p['attention_start'] is None else (p['attention_start']-first)/1e6
                tracks[key[:2]].append({'layer':key[2],'layer_type':layer['layer_type'],'dp':r['dp'],
                    'start_ns':p['attention_start'],'attention_end_ns':p['attention_end'],
                    'output_end_ns':p['source_output_end'],'start_offset_ms':offset})
                if offset is not None:offsets[layer['layer_type']].append(offset)
        if key not in demand:continue
        source=layer['latest_attention_dp'];s=ranks[key+(source,)];d=demand[key]['early_gemm_after_attention_before_own_w13_union_ms'];total=0;inclusive=0
        publications=[r['points_ns']['dispatch_publish'] for r in active if r['dp']!=source and r['points_ns']['dispatch_publish'] is not None]
        first_publish=min(publications) if publications else None
        sorted_active=sorted(active,key=lambda r:(r['points_ns']['attention_end'],r['dp']))
        order={r['dp']:i for i,r in enumerate(sorted_active)}
        for r in rs:
            g=r['dp']
            if g==source:continue
            own=[group for group in r['groups'] or [] if source in group['sources']]
            a=r['points_ns']['attention_end'];ready=own[0]['transport_ready_ns'] if len(own)==1 else None
            w13=own[0]['w13_start_ns'] if len(own)==1 else None
            if a is None or ready is None or w13 is None or g not in indices:
                missing.append({'case':key[0],'forward':key[1],'layer':key[2],'dp':g,
                                'reason':'inactive source has no attention endpoint' if a is None else 'missing transport/group/kernel evidence'})
                idle=busy=blocked=0;qualified=False
            else:
                idle=idle_ns(indices[g],a,ready)/1e6
                early=[v for group in r['groups'] if source not in group['sources'] for v in group['gemm_intervals_ns']]
                busy=clipped_union(early,a,ready)/1e6;blocked=clipped_union(early,ready,w13)/1e6;qualified=True
            inclusive_idle,window_start=helper_window(indices.get(g),a,first_publish,ready)
            total+=idle;inclusive+=inclusive_idle
            helpers.append({'case':key[0],'forward':key[1],'layer':key[2],'layer_type':layer['layer_type'],'source':source,'helper':g,
                'attention_order':order.get(g),'active_source_count':len(active),'qualified':qualified,
                'idle_ms':idle,'idle_including_inactive_ms':inclusive_idle,'inclusive_window_start_ns':window_start,
                'source_rows_ready_ns':ready,'inactive_source':a is None,'busy_early_ms':busy,'blocked_ms':blocked})
        p=s['points_ns'];s_idle=idle_ns(indices[source],p['attention_start'],p['source_output_end'])/1e6
        row={'case':key[0],'forward':key[1],'layer':key[2],'layer_type':layer['layer_type'],'source':source,
             'active_source_count':len(active),'first_early_publish_end_ns':first_publish,
             'demand_ms':d,'helper_idle_sum_lower_bound_ms':total,'coverage_ratio_lower_bound':total/d if d>0 else None,
             'helper_idle_sum_including_inactive_ms':inclusive,'coverage_ratio_including_inactive':inclusive/d if d>0 else None,
             'capacity_limited_ms':min(d,total),'capacity_including_inactive_ms':min(d,inclusive),'source_layer_idle_ms':s_idle,'reorder_ms':min(d,s_idle)}
        capacity.append(row)
        bounds[key[:2]]['migration_ms']+=d;bounds[key[:2]]['capacity_limited_ms']+=min(d,total);bounds[key[:2]]['reorder_ms']+=min(d,s_idle)
        bounds[key[:2]]['capacity_including_inactive_ms']+=min(d,inclusive)
        at=p['attention_start']
        for r in active:
            if r['dp']==source:continue
            starts=source_starts[key[0],key[1],r['dp']];i=bisect_right([x[0] for x in starts],at)-1
            lead=max(0,starts[i][1]-key[2]) if i>=0 else 0
            starts_global=global_starts[key[0],r['dp']];j=bisect_right([x[0] for x in starts_global],at)-1
            recent=starts_global[j] if j>=0 else None
            across=max(0,(recent[1]-key[1])*43+recent[2]-key[2]) if recent else 0
            leads.append({'case':key[0],'forward':key[1],'layer':key[2],'dp':r['dp'],'source':source,'lead_layers_at_source_start':lead,
                          'lead_layers_across_forwards':across,'most_recent_global_start':recent})
    forward_bounds=[]
    for key,ts in sorted(tracks.items()):
        starts=[r['start_ns'] for r in ts if r['layer']==0 and r['start_ns'] is not None]
        ends=[r['output_end_ns'] for r in ts if r['layer']==42 and r['output_end_ns'] is not None]
        if not starts or len(ends)!=8:raise ValueError('Incomplete forward boundary '+str(key))
        duration=(max(ends)-min(starts))/1e6;b=bounds[key]
        forward_bounds.append({'case':key[0],'forward':key[1],'duration_ms':duration,**dict(b),
             **{name.removesuffix('_ms')+'_fraction':b[name]/duration for name in ['migration_ms','capacity_limited_ms','capacity_including_inactive_ms','reorder_ms']}})
    groups=defaultdict(list)
    for row in helpers:
        if row['qualified']:groups[row['layer_type'],row['attention_order']].append(row)
    capacity_by_active={}
    for n in sorted({r['active_source_count'] for r in capacity}):
        selected=[r for r in capacity if r['active_source_count']==n];sums=defaultdict(lambda:defaultdict(float))
        for r in selected:
            sums[r['case'],r['forward']]['lower_bound']+=r['capacity_limited_ms']
            sums[r['case'],r['forward']]['including_inactive']+=r['capacity_including_inactive_ms']
        capacity_by_active[str(n)]={'participating_forwards':len(sums),'qualification':'Per-forward contribution from layers with this active-source count divided by full forward duration. All-forward distributions include zero contributions; conditional distributions include only participating forwards.',
          'all_forward_upper_fraction':{v:stats(sums.get((r['case'],r['forward']),{}).get(v,0)/r['duration_ms'] for r in forward_bounds) for v in ['lower_bound','including_inactive']},
          'participating_forward_upper_fraction':{v:stats(sums[r['case'],r['forward']][v]/r['duration_ms'] for r in forward_bounds if (r['case'],r['forward']) in sums) for v in ['lower_bound','including_inactive']}}
    return {'capacity':{'scope':'C4/C128, at least two active prefill DP sources',
        'idle_semantics':'Complement of ALL observed kernel residency, including protocol and other generations; no claim about unused SMs during a resident kernel.',
        'inactive_helpers':'Lower bound assigns zero. Including-inactive uses first early source publish kernel END to S-group transport ready, complement of ALL resident kernels. Same window as lower bound for active sources; distinct release convention for inactive owners. No claim that idle time converts to equal work without movement cost.',
        'rows':capacity,'helpers':helpers,'missing':missing,
        'coverage_ratio_lower_bound':stats(r['coverage_ratio_lower_bound'] for r in capacity if r['coverage_ratio_lower_bound'] is not None),
        'coverage_comparison':coverage_summary(capacity),
        'coverage_by_active_source_count':{str(n):coverage_summary([r for r in capacity if r['active_source_count']==n]) for n in sorted({r['active_source_count'] for r in capacity})},
        'capacity_by_active_source_count':capacity_by_active,
        'capacity_limited_ms':stats(r['capacity_limited_ms'] for r in capacity),
        'helper_distributions':[{'layer_type':key[0],'attention_order':key[1],**{f:stats(r[f] for r in rows) for f in ['idle_ms','busy_early_ms','blocked_ms']}} for key,rows in sorted(groups.items())]},
        'bounds':{'qualification':'Timing removal upper estimates, not achievable speedup. No weight/token movement, interference or scheduling cost included. Capacity is conservative for inactive helpers.',
                  'forward_boundary':'First layer attention start to maximum all-source output end on layer 42',
                  'summary_units':'Dimensionless fractions of each forward duration; *_ms fields only in per-forward rows are milliseconds.',
                  'forwards':forward_bounds,'summary':{f:stats(r[f] for r in forward_bounds) for f in ['migration_fraction','capacity_limited_fraction','capacity_including_inactive_fraction','reorder_fraction']}},
        'drift':{'start_offset_ms':{k:stats(v) for k,v in offsets.items()},'lead_layers':stats(r['lead_layers_at_source_start'] for r in leads),
                 'lead_layers_across_forwards':stats(r['lead_layers_across_forwards'] for r in leads),
                 'lead_semantics':'Within-forward and across-forward coordinates both supplied; across =43*(observed_forward-reference_forward)+layer offset. Prefill attention starts only, within the same captured case; missing capture activity cannot establish absence of lead.', 'leads':leads,
                 'tracks':[{'case':k[0],'forward':k[1],'rows':v} for k,v in sorted(tracks.items())]},
        'persistence':persistence(chain['layers'])}

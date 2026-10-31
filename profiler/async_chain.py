"""Nsight-based DP+EP time chains. No runtime, CUDA or model imports.

Timestamps are Nsight nanoseconds; kernel residency is not payload transfer
cost. All source/group identities require NVTX or an explicit audited layout.
"""
from __future__ import annotations

import ast
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import statistics
from typing import Iterable

SCHEMA = "async-moe-nsys-chain-v1"


def prefix_feature(row):
    qs=row.get('query_lens',[])
    ps=row.get('prefix_lens',[])
    total=sum(qs)
    return sum(q*p for q,p in zip(qs,ps))/total if total else max(ps,default=0)


def fit_attention_cost(samples,provenance):
    """Freeze a host-feature lookup model from an independent calibration trace."""
    buckets=defaultdict(list)
    for row in samples:
        if not row['active_prefill'] or not row['query_tokens']:continue
        layer_type=row.get('layer_type','C'+str(row.get('ratio')))
        key=(layer_type,(row['query_tokens']+511)//512,prefix_feature(row))
        buckets[key].append(row)
    return dict(schema='async-moe-attention-cost-v1',provenance=provenance,
        scope='Offline host prefix/query/layer-type predictor. Kernel cost, not CPU allocation or queueing. '
              'Query buckets 512 tokens; prefix interpolation. No runtime grouping policy is installed.',
        bins=[dict(layer_type=k[0],query_bucket=k[1],prefix=k[2],n=len(v),
                   median_query=statistics.median(r['query_tokens'] for r in v),
                   cost_ms=statistics.median(r['gpu_busy_ms'] for r in v)) for k,v in sorted(buckets.items())])


def estimate_attention(row,model):
    bins=[b for b in model['bins'] if b['layer_type']==row['layer_type']]
    if not bins:return None
    query=row['query_tokens'];prefix=prefix_feature(row)
    bucket=(query+511)//512
    selected_bucket=min({b['query_bucket'] for b in bins},key=lambda b:abs(b-bucket))
    bins=sorted([b for b in bins if b['query_bucket']==selected_bucket],key=lambda b:b['prefix'])
    upper=bisect_right([b['prefix'] for b in bins],prefix)
    lo=bins[max(upper-1,0)];hi=bins[min(upper,len(bins)-1)]
    if hi['prefix']!=lo['prefix']:
        w=(prefix-lo['prefix'])/(hi['prefix']-lo['prefix'])
        cost=lo['cost_ms']*(1-w)+hi['cost_ms']*w
        normalizer=lo['median_query']*(1-w)+hi['median_query']*w
    else:cost,normalizer=lo['cost_ms'],lo['median_query']
    return dict(cost_ms=cost*query/normalizer,
        calibrated_query_bucket=selected_bucket==bucket,
        calibrated_prefix_range=bins[0]['prefix']<=prefix<=bins[-1]['prefix'],
        query_weighted_prefix=prefix)


def merge(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    result = []
    for a, b in sorted(intervals):
        if b < a:
            raise ValueError("Negative interval")
        if b == a:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def union_ns(intervals: Iterable[tuple[int, int]]) -> int:
    return sum(b - a for a, b in merge(intervals))


class IntervalIndex:
    def __init__(self, intervals):
        self.intervals = merge(intervals)
        self.ends = [b for _, b in self.intervals]

    def clipped(self, a, b):
        if b < a:
            raise ValueError("Negative window")
        i = bisect_right(self.ends, a)
        result = []
        while i < len(self.intervals) and self.intervals[i][0] < b:
            x, y = self.intervals[i]
            result.append((max(a, x), min(b, y)))
            i += 1
        return result

    def covered_ns(self, a, b):
        return sum(y-x for x,y in self.clipped(a,b))


def summary(values):
    vs = sorted(v for v in values if v is not None)
    if not vs:
        return None
    def p(q):
        x = (len(vs)-1)*q
        lo = int(x)
        hi = min(lo+1,len(vs)-1)
        return vs[lo]+(vs[hi]-vs[lo])*(x-lo)
    return dict(n=len(vs), mean=statistics.mean(vs), p50=p(.5), p95=p(.95), max=vs[-1])


def optimistic_capture(groups, latest_source_ns):
    """Per-rank bound for fixed measured groups/costs, ignoring all contention.

    A group may spend at most its measured GEMM busy time before the late
    source publishes. Union the release windows so simultaneous groups do not
    double-count physical rank time. This is conditional on observed ingress;
    it is neither a global speedup upper bound nor a critical-path reduction.
    """
    windows, work, captured = [], 0, []
    whole_completed, eligible = 0, 0
    for group in groups:
        if group.get('has_prefill_work') is False:
            continue
        ready = group.get("transport_ready_ns")
        if ready is None:
            return None
        intervals = group["gemm_intervals_ns"]
        measured = union_ns(intervals)
        available = max(0,latest_source_ns-ready)
        work += min(measured,available)
        if available and measured:
            windows.append((ready,latest_source_ns))
            eligible += 1
            whole_completed += group["w2_end_ns"] <= latest_source_ns
        captured.extend((max(a,ready),min(b,latest_source_ns)) for a,b in intervals
                        if max(a,ready)<min(b,latest_source_ns))
    bound = min(work, union_ns(windows))
    actual = union_ns(captured)
    return dict(optimistic_same_group_gemm_upper_ms=bound/1e6,
        observed_gemm_before_latest_publish_ms=actual/1e6,
        capture_fraction=actual/bound if bound else None,
        eligible_groups=eligible, groups_w2_complete_before_latest_publish=whole_completed)


@dataclass(slots=True)
class Scope:
    start: int
    end: int
    tid: int
    forward: int
    layer: int
    component: str
    tag: dict | None = None


@dataclass(slots=True)
class Kernel:
    start: int
    end: int
    launch: int
    gpu: int
    stream: int
    name: str
    role: str
    tag: dict | None


def expert_role(signature, name, config):
    if "sm90_fp8_gemm_1d2d_impl" in signature:
        nums = [int(v) for v in re.findall(r"\(unsigned int\)\s*(\d+)",signature)]
        hidden, intermediate = config['hidden_size'], config['moe_intermediate_size']
        experts = config['n_routed_experts']//config['ep_size']
        if len(nums)>=4 and nums[3]==experts:
            if nums[1]==2*intermediate and nums[2]==hidden:
                return 'w13'
            if nums[1]==hidden and nums[2]==intermediate:
                return 'w2'
        return 'unknown_expert_gemm'
    if name=='dispatch_streaming_publish_impl': return 'publish'
    if name=='dispatch_streaming_copy_impl': return 'copy'
    if name=='combine_streaming_return_impl': return 'return'
    if name=='combine_streaming_reduce_impl': return 'reduce'
    if name=='dispatch_impl': return 'source_pack'
    if name=='dispatch': return 'bulk_dispatch'
    if name=='combine': return 'bulk_combine'
    if any(x in name for x in ('notify','dispatch_streaming','combine_streaming')):
        return 'protocol'
    return 'expert_local'


def _point(ks, which='end'):
    if not ks: return None
    return max(k.end for k in ks) if which=='end' else min(k.start for k in ks)


def analyze(path: Path, config: dict, *, context: dict | None=None,
            request_prefix='capture/', allow_partial=False, progress=None) -> dict:
    context = context or {}
    lanes = config['ep_size']
    layers = config['num_hidden_layers']
    ratios = config['compress_ratios'][:layers]
    if config.get('dp_size',lanes)!=lanes:
        raise ValueError('This analyzer currently requires DP == EP on one node')
    db = sqlite3.connect('file:'+str(path.resolve())+'?mode=ro',uri=True)
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    strings=dict(db.execute('select id,value from StringIds'))
    batches, raw_modules, raw_tags = defaultdict(list), [], []
    issues = Counter()
    for a,b,tid,text in db.execute('select n.start,n.end,n.globalTid,coalesce(n.text,s.value) '
            'from NVTX_EVENTS n left join StringIds s on n.textId=s.id'):
        if not text: continue
        pid = tid//2**24*2**24
        if text.startswith('{"kind":"asyncep_request_batch"') and b is not None:
            batches[pid].append((a,b,tid,json.loads(text)))
        elif text.startswith('{"kind":"asyncep_chain_'):
            raw_tags.append((a,b or a,tid,json.loads(text)))
        elif b is not None and text.startswith("{'Module':"):
            v=ast.literal_eval(text)
            match=re.fullmatch(r'model.model.layers\.(\d+)\.(self_attn|mlp|mlp\.experts|mlp\.gate|mlp\.topk|mlp\.shared_experts)',v['Module'])
            if match:
                raw_modules.append((a,b,tid,int(match[1]),match[2]))
    if not batches:
        raise ValueError('Missing explicit scheduler batch NVTX tags; enable the diagnostic hook. Ordinal frame matching is forbidden.')
    for rows in batches.values(): rows.sort()
    starts={p:[r[0] for r in rs] for p,rs in batches.items()}
    def batch(pid,t):
        i=bisect_right(starts.get(pid,[]),t)-1
        if i>=0 and t<=batches[pid][i][1]: return batches[pid][i][3]
        return None
    metadata=defaultdict(dict)
    for pid,rs in batches.items():
        for a,b,tid,v in rs:
            f,dp=v['forward'],v['dp']
            if dp in metadata[f]: raise ValueError(f'Duplicate forward/DP tag: {f}/{dp}')
            metadata[f][dp]=v
    cases={}
    for f,rs in metadata.items():
        selected={r.split('/')[1] if '/' in r else request_prefix.rstrip('-/')
            for v in rs.values() for r in v['rids'] if r.startswith(request_prefix)}
        if len(selected)>1: raise ValueError(f'Forward {f} mixes diagnostic cohorts')
        if selected:
            if set(rs)!=set(range(lanes)) or len({tuple(v['global_tokens']) for v in rs.values()})!=1:
                raise ValueError(f'Incomplete/inconsistent collective metadata at forward {f}')
            modes=[v.get('mode_name',context.get('legacy_forward_modes',{}).get(str(v['mode']),'UNKNOWN')) for v in rs.values()]
            if 'UNKNOWN' in modes:
                raise ValueError('Historical tags require an explicit legacy_forward_modes mapping; token-count stage heuristics are forbidden')
            if not any(mode in ('EXTEND','MIXED') and v['global_tokens'][v['dp']]>0 for mode,v in zip(modes,rs.values())):
                issues['excluded_non_prefill_forward']+=1
                continue
            cases[f]=selected.pop()
    if not cases: raise ValueError('No selected request IDs in scheduler NVTX tags')
    scopes, group_scopes, module_by_key = defaultdict(list),defaultdict(list),{}
    for a,b,tid,layer,component in raw_modules:
        pid=tid//2**24*2**24
        meta=batch(pid,a)
        if meta is None or meta['forward'] not in cases: continue
        scope=Scope(a,b,tid,meta['forward'],layer,component)
        scopes[tid].append(scope)
        key=(meta['forward'],layer,meta['dp'],component)
        if key in module_by_key: raise ValueError(f'Duplicate module: {key}')
        module_by_key[key]=scope
    for rs in scopes.values():rs.sort(key=lambda s:(s.start,-s.end))
    # Component-specific starts let kernel lookup avoid scanning NVTX ranges.
    # Most CUDA launches are in non-overlapping leaf ranges; parent mlp is
    # retained explicitly as fallback for routing and quantization glue.
    by_component={}
    for tid,rs in scopes.items():
        for component in {s.component for s in rs}:
            selected=[s for s in rs if s.component==component]
            by_component[tid,component]=(selected,[s.start for s in selected])
    def locate(tid,t):
        found=[]
        for component in ('self_attn','mlp.experts','mlp.gate','mlp.topk','mlp.shared_experts','mlp'):
            rs,st=by_component.get((tid,component),([],[]));i=bisect_right(st,t)-1
            if i>=0 and t<rs[i].end:found.append(rs[i])
        return min(found,key=lambda s:s.end-s.start) if found else None
    for a,b,tid,v in raw_tags:
        loc=locate(tid,a)
        if loc and b>a and v['kind'] in ('asyncep_chain_group','asyncep_chain_return'):
            group_scopes[tid].append((a,b,v,loc))
    for rs in group_scopes.values():rs.sort()
    if progress:progress('NVTX metadata and identities loaded')
    tag_starts={tid:[r[0] for r in rs] for tid,rs in group_scopes.items()}
    def tag_at(tid,t):
        rs=group_scopes.get(tid,[]);i=bisect_right(tag_starts.get(tid,[]),t)-1
        if i>=0 and rs[i][0]<=t<rs[i][1]:return rs[i][2]
        return None
    native_stats={}
    for a,b,tid,v in raw_tags:
        if v.get('kind')=='asyncep_chain_dispatch_meta':
            loc=locate(tid,a)
            if loc:
                m=batch(tid//2**24*2**24,a)
                native_stats[loc.forward,loc.layer,m['dp']]=v
    # (globalPid,correlation) is the process-qualified Nsight identity. Container
    # PIDs only identify host metadata; never compare their numeric values.
    api={};host=defaultdict(list);host_totals=defaultdict(dict)
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        if table not in tables:continue
        for a,b,tid,corr,name in db.execute(f'select start,end,globalTid,correlationId,nameId from {table}'):
            loc=locate(tid,a)
            if loc is None:continue
            pid=tid//2**24*2**24;m=batch(pid,a)
            key=(pid,corr)
            if key in api and table.endswith('DRIVER'):continue
            name=strings[name]
            if any(s in name for s in ('Launch','Memcpy','Memset')):
                api[key]=(a,loc,m['dp'],tag_at(tid,a))
            if any(x in name for x in ('Synchronize','Malloc','Free','Memcpy','EventQuery','StreamWait','WaitValue')):
                record=dict(name=name,start_ns=a,end_ns=b,
                    duration_ms=(b-a)/1e6,region='attention' if loc.component=='self_attn' else 'moe',
                    blocking_kind='allocation' if 'Malloc' in name or 'Free' in name else
                    'synchronize' if 'Synchronize' in name else 'memory_copy_api' if 'Memcpy' in name else
                    'host_poll' if 'EventQuery' in name else 'gpu_dependency_submission')
                rk=(loc.forward,loc.layer,m['dp']);tk=(record['region'],name)
                total=host_totals[rk].setdefault(tk,dict(name=name,region=record['region'],
                    blocking_kind=record['blocking_kind'],calls=0,total_ms=0,max_ms=0,first_ns=a,last_ns=b))
                total['calls']+=1;total['total_ms']+=record['duration_ms']
                total['max_ms']=max(total['max_ms'],record['duration_ms']);total['last_ns']=max(total['last_ns'],b)
                if record['blocking_kind'] in ('allocation','synchronize','memory_copy_api') or record['duration_ms']>=.1:
                    host[rk].append(record)
    if progress:progress('CUDA API correlation loaded')
    role_cache={};work=defaultdict(list);gpu_map={};activity=defaultdict(list)
    kernel_counts=Counter();unmatched=Counter()
    for a,b,pid,gpu,stream,corr,name,full in db.execute('select start,end,globalPid,deviceId,streamId,correlationId,shortName,demangledName from CUPTI_ACTIVITY_KIND_KERNEL'):
        activity[gpu].append((a,b))
        loc=api.get((pid,corr))
        if loc is None:
            unmatched[strings[name]]+=1;continue
        launch,scope,dp,tag=loc
        if gpu in gpu_map and gpu_map[gpu]!=dp:raise ValueError('GPU/DP mapping changed')
        gpu_map[gpu]=dp
        if scope.component=='self_attn': role='attention'
        elif scope.component=='mlp.shared_experts':role='shared_expert'
        elif scope.component=='mlp.experts':
            if full not in role_cache:role_cache[full]=expert_role(strings[full],strings[name],config)
            role=role_cache[full]
        else:role='producer'
        k=Kernel(a,b,launch,gpu,stream,strings[name],role,tag)
        work[scope.forward,scope.layer,dp].append(k);kernel_counts[role]+=1
    if set(gpu_map.values())!=set(range(lanes)):raise ValueError('Incomplete GPU/DP mapping')
    memory=defaultdict(list)
    for table in ('CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'):
        if table not in tables:continue
        cols={r[1] for r in db.execute(f'pragma table_info({table})')}
        extra=',copyKind,bytes' if 'copyKind' in cols else ',0,bytes'
        for a,b,pid,gpu,corr,kind,nbytes in db.execute(f'select start,end,globalPid,deviceId,correlationId{extra} from {table}'):
            activity[gpu].append((a,b))
            if (pid,corr) in api:
                _,loc,dp,_=api[pid,corr]
                memory[loc.forward,loc.layer,dp].append(dict(start_ns=a,end_ns=b,bytes=nbytes,
                    operation='memcpy' if 'copyKind' in cols else 'memset',copy_kind=kind,
                    region='attention' if loc.component=='self_attn' else 'moe'))
    if progress:progress('GPU kernels and memory activities loaded')
    all_activity={gpu:IntervalIndex(v) for gpu,v in activity.items()}
    compute=defaultdict(list)
    compute_return_reduce=defaultdict(list)
    for (f,l,dp),ks in work.items():
        for k in ks:
            if k.role in ('attention','producer','shared_expert','w13','w2','expert_local'):
                compute[k.gpu].append((k.start,k.end))
                compute_return_reduce[k.gpu].append((k.start,k.end))
            elif k.role in ('return','reduce','bulk_combine'):
                compute_return_reduce[k.gpu].append((k.start,k.end))
    all_compute={gpu:IntervalIndex(v) for gpu,v in compute.items()}
    with_return_reduce={gpu:IntervalIndex(v) for gpu,v in compute_return_reduce.items()}
    records=[];complete_forwards=set();source_layout=context.get('copy_sources_in_launch_order')
    if source_layout is not None:
        if sorted(source_layout)!=list(range(lanes)) or not context.get('copy_order_evidence'):
            raise ValueError('Copy launch order requires a source permutation and audited build/source evidence')
    explicit_groups=context.get('groups')
    if explicit_groups is not None:
        if sorted(s for g in explicit_groups for s in g)!=list(range(lanes)):
            raise ValueError('Groups must partition the sources')
    for f in sorted(cases):
        expected={(f,l,dp,c) for l in range(layers) for dp in range(lanes) for c in ('self_attn','mlp.experts')}
        missing=expected-set(module_by_key)
        if missing:
            if not allow_partial:raise ValueError(f'Forward {f} has missing modules: {sorted(missing)[:4]}')
            issues['partial_forward']+=1;continue
        complete_forwards.add(f)
        for l in range(layers):
            for dp in range(lanes):
                key=(f,l,dp);ks=sorted(work[key],key=lambda k:k.launch)
                by_role=defaultdict(list)
                for k in ks:by_role[k.role].append(k)
                meta=metadata[f][dp];mode=meta.get('mode_name')
                if mode is None:mode=context.get('legacy_forward_modes',{}).get(str(meta['mode']),'UNKNOWN')
                active=mode in ('EXTEND','MIXED') and meta['global_tokens'][dp]>0
                attention=by_role['attention'];expert=[k for k in ks if k.role not in ('attention','producer','shared_expert')]
                streaming=bool(by_role['publish'])
                if by_role['unknown_expert_gemm']:
                    raise ValueError(f'Unrecognized expert GEMM specialization at {key}')
                w13,w2=by_role['w13'],by_role['w2']
                if len(w13)!=len(w2) or not w13:
                    raise ValueError(f'Incomplete expert pair at {key}: {len(w13)}/{len(w2)}')
                output=by_role['reduce'] if streaming else by_role['bulk_combine']
                if len(output)!=1:raise ValueError(f'Expected exactly one source output at {key}')
                copies=by_role['copy'];returns=by_role['return']
                copy_by_source={}
                if source_layout is not None and streaming:
                    if len(copies)!=lanes:raise ValueError(f'Expected {lanes} copies at {key}')
                    copy_by_source={s:k.end for s,k in zip(source_layout,copies)}
                groups=[]
                tagged={}
                for k in w13:
                    if k.tag and k.tag.get('kind')=='asyncep_chain_group':
                        tagged[k.stream]=k.tag
                if tagged and len(tagged)!=len(w13):raise ValueError('Partial group tagging')
                if explicit_groups is not None and streaming and len(explicit_groups)!=len(w13):
                    raise ValueError('Configured groups do not match GEMM count')
                streams={k.stream for k in w13}
                if len(streams)!=len(w13):raise ValueError('Cannot pair multiple groups on one stream without group tags')
                for gi,k13 in enumerate(w13):
                    paired=[k for k in w2 if k.stream==k13.stream]
                    if len(paired)!=1:raise ValueError('W13/W2 stream pairing ambiguous')
                    k2=paired[0]
                    tag=tagged.get(k13.stream)
                    sources=tag['sources'] if tag else explicit_groups[gi] if explicit_groups is not None and streaming else None
                    if not streaming:sources=None
                    ready=max(copy_by_source[s] for s in sources) if sources is not None and copy_by_source else None
                    local=[k for k in expert if k.stream==k13.stream and k.role=='expert_local']
                    pre=[k for k in local if k.launch<k13.launch]
                    mid=[k for k in local if k13.launch<k.launch<k2.launch]
                    post=[k for k in local if k.launch>k2.launch]
                    groups.append(dict(group_id=tag.get('group_id',gi) if tag else gi,sources=sources,
                        has_prefill_work=any(metadata[f][s].get('mode_name',context.get('legacy_forward_modes',{}).get(str(metadata[f][s]['mode']))) in ('EXTEND','MIXED')
                                             and meta['global_tokens'][s]>0 for s in sources) if sources is not None else None,
                        identity_evidence='NVTX' if tag else 'audited-context' if sources is not None else None,
                        generation=tag.get('generation') if tag else None,
                        stream=k13.stream,transport_ready_ns=ready,pack_end_ns=_point(pre),
                        w13_start_ns=k13.start,w13_end_ns=k13.end,w2_start_ns=k2.start,w2_end_ns=k2.end,
                        scatter_end_ns=_point(post),gemm_intervals_ns=[(k13.start,k13.end),(k2.start,k2.end)],
                        gemm_busy_ms=union_ns([(k13.start,k13.end),(k2.start,k2.end)])/1e6,
                        pre_gemm_kernel_busy_ms=union_ns([(k.start,k.end) for k in pre])/1e6,
                        activation_kernel_busy_ms=union_ns([(k.start,k.end) for k in mid])/1e6,
                        post_gemm_kernel_busy_ms=union_ns([(k.start,k.end) for k in post])/1e6))
                if streaming and sources is not None and sorted(s for g in groups for s in g['sources'])!=list(range(lanes)):
                    raise ValueError('Observed groups fail to partition the sources')
                first_dispatch_launch=min(k.launch for k in expert if k.role in ('source_pack','bulk_dispatch','protocol','publish'))
                pre_dispatch=[k for k in expert if k.role=='expert_local' and k.launch<first_dispatch_launch]
                producer=[*[k for k in by_role['producer'] if k.launch<first_dispatch_launch],*pre_dispatch]
                producer_end=max([k.end for k in producer]+[k.end for k in attention],default=None)
                origin=_point(attention,'start')
                end=output[0].end
                next_attention=work.get((f,l+1,dp),[]) if l+1<layers else []
                next_start=_point([k for k in next_attention if k.role=='attention'],'start')
                intervals=defaultdict(list)
                for k in ks:intervals[k.role].append((k.start,k.end))
                gpu=output[0].gpu
                window=(origin,end) if origin is not None else None
                residency={role:union_ns(vals)/1e6 for role,vals in intervals.items()}
                gaps=None
                if window:
                    if end<origin:raise ValueError('Source output precedes attention')
                    span=end-origin
                    gaps=dict(layer_span_ms=span/1e6,
                        gpu_activity_gap_ms=(span-all_activity[gpu].covered_ns(*window))/1e6,
                        no_attributed_compute_ms=(span-all_compute.get(gpu,IntervalIndex([])).covered_ns(*window))/1e6,
                        gap_outside_compute_return_reduce_ms=(span-with_return_reduce.get(gpu,IntervalIndex([])).covered_ns(*window))/1e6)
                return_map={}
                tagged_returns=[k for k in returns if k.tag and k.tag.get('kind')=='asyncep_chain_return']
                if tagged_returns:
                    if len(tagged_returns)!=lanes:raise ValueError('Partial return tagging')
                    return_map={k.tag['source']:k.end for k in tagged_returns}
                elif context.get('return_sources_in_launch_order') is not None and len(returns)==lanes:
                    if not context.get('return_order_evidence'):raise ValueError('Return order needs evidence')
                    return_map={s:k.end for s,k in zip(context['return_sources_in_launch_order'],returns)}
                records.append(dict(case=cases[f],forward=f,layer=l,layer_type='C'+str(ratios[l]),dp=dp,
                    active_prefill=active,mode=mode,query_tokens=meta['global_tokens'][dp],
                    rids=meta['rids'],prefix_lens=meta['prefix_lens'],query_lens=meta['extend_lens'],input_lens=meta['input_lens'],
                    execution='streaming' if streaming else 'staged',
                    points_ns=dict(attention_start=origin,attention_end=_point(attention),
                        producer_input_ready=producer_end,packed_payload_ready=_point(by_role['source_pack']),
                        dispatch_publish=_point(by_role['publish']),bulk_dispatch_end=_point(by_role['bulk_dispatch']),
                        source_output_end=end,next_attention_start=next_start),
                    producer_ready_evidence='last correlated routing/quant/input-layout kernel end; attention end fallback' if producer else 'attention end fallback; unqualified',
                    copy_end_by_source_ns=copy_by_source or None,
                    return_end_by_source_ns=return_map or None,
                    groups=groups if streaming else None,bulk_ffn=dict(w13_start_ns=w13[0].start,w13_end_ns=w13[0].end,
                        w2_end_ns=w2[0].end,gemm_busy_ms=union_ns([(k.start,k.end) for k in w13+w2])/1e6) if not streaming else None,
                    kernel_residency_union_ms=residency,gaps=gaps,host_apis=host[key],host_api_summary=list(host_totals[key].values()),memory_activities=memory[key],
                    native_dispatch_stats=native_stats.get(key)))
    pending=defaultdict(list)
    reverse_gpu={dp:gpu for gpu,dp in gpu_map.items()}
    for row in records:pending[row['forward'],row['layer']].append(row)
    for rs in pending.values():
        active=[r for r in rs if r['active_prefill'] and r['points_ns']['producer_input_ready'] is not None]
        if not active:continue
        latest_ready=max(r['points_ns']['producer_input_ready'] for r in active)
        for row in active:
            a=row['points_ns']['producer_input_ready'];gpu=reverse_gpu[row['dp']]
            row['early_arrival_window']=dict(start_ns=a,end_ns=latest_ready,span_ms=(latest_ready-a)/1e6,
                gpu_activity_gap_ms=(latest_ready-a-all_activity[gpu].covered_ns(a,latest_ready))/1e6,
                no_attributed_compute_ms=(latest_ready-a-all_compute[gpu].covered_ns(a,latest_ready))/1e6)
    db.close()
    if progress:progress('Per-rank chains constructed; deriving windows and progress')
    return derive(records,config,context,dict(complete_forwards=len(complete_forwards),issues=dict(issues),
        gpu_to_dp=gpu_map,classified_kernel_counts=dict(kernel_counts),unmatched_kernel_counts=dict(unmatched)),path)


def derive(records,config,context,qualification,path=None):
    """Compute metrics from measured chains, reusable by synthetic fixtures."""
    rows_by_layer=defaultdict(list)
    for row in records:rows_by_layer[row['case'],row['forward'],row['layer']].append(row)
    metrics=[]
    for (case,f,l),rows in sorted(rows_by_layer.items()):
        active=[r for r in rows if r['active_prefill']]
        if not active:continue
        if any(r['points_ns']['attention_end'] is None for r in active):raise ValueError('Active source lacks attention kernels')
        latest=max(active,key=lambda r:r['points_ns']['attention_end'])
        producer=max(r['points_ns']['producer_input_ready'] for r in active)
        publishes=[r['points_ns']['dispatch_publish'] for r in active]
        latest_publish=max(publishes) if all(v is not None for v in publishes) else None
        slow=latest['dp'];predict=max(max(r['prefix_lens'],default=0) for r in active)
        prediction=[r['dp'] for r in active if max(r['prefix_lens'],default=0)==predict]
        model=context.get('attention_cost_model')
        if model:
            estimates={r['dp']:estimate_attention(r,model) for r in active}
            for r in active:r['predicted_attention']=estimates[r['dp']]
            ranked=[r for r in active if estimates[r['dp']] is not None]
            predicted=max(ranked,key=lambda r:(estimates[r['dp']]['cost_ms'],prefix_feature(r),-r['dp'])) if ranked else None
        else:estimates={};predicted=None
        captures=[]
        for row in rows:
            result=optimistic_capture(row['groups'],latest_publish) if latest_publish is not None and row['groups'] else None
            # Before any source has published, no consumer GEMM may finish.
            row['capture']=result
            if row['copy_end_by_source_ns'] and row['groups']:
                last_copy=max(row['copy_end_by_source_ns'][str(s)] if str(s) in row['copy_end_by_source_ns'] else row['copy_end_by_source_ns'][s]
                              for s in (r['dp'] for r in active))
                row['capture_before_latest_local_copy']=optimistic_capture(row['groups'],last_copy)
            else:row['capture_before_latest_local_copy']=None
            earliest=row['points_ns']['producer_input_ready']
            row['producer_to_latest_ready_window_ms']=(producer-earliest)/1e6 if earliest is not None and row['active_prefill'] else None
            if result:captures.append(result)
            groups=row['groups']
            # Mixed-source GEMM has no row-level timing attribution. Report
            # identifiable groups and bounds instead of proportional guesses.
            if groups and all(g['sources'] is not None for g in groups):
                own=sum(g['gemm_busy_ms'] for g in groups if g['sources']==[row['dp']])
                other=sum(g['gemm_busy_ms'] for g in groups if row['dp'] not in g['sources'])
                mixed=sum(g['gemm_busy_ms'] for g in groups if row['dp'] in g['sources'] and len(g['sources'])>1)
                row['gemm_source_attribution']=dict(own_only_group_kernel_sum_ms=own,
                    other_only_group_kernel_sum_ms=other,mixed_group_kernel_sum_ms=mixed,
                    own_rows_ms=None,other_rows_ms=None,own_rows_kernel_sum_bounds_ms=[own,own+mixed],
                    other_rows_kernel_sum_bounds_ms=[other,other+mixed])
            else:row['gemm_source_attribution']=None
        m=dict(case=case,forward=f,layer=l,layer_type=latest['layer_type'],active_dp=len(active),
            attention_finish_spread_ms=(max(r['points_ns']['attention_end'] for r in active)-min(r['points_ns']['attention_end'] for r in active))/1e6,
            producer_ready_spread_ms=(producer-min(r['points_ns']['producer_input_ready'] for r in active))/1e6,
            publish_spread_ms=(latest_publish-min(publishes))/1e6 if latest_publish is not None else None,
            latest_attention_dp=slow,prefix_prediction_candidates=prediction,prefix_prediction_hit=slow in prediction,
            cost_model_predicted_dp=predicted['dp'] if predicted else None,
            cost_model_prediction_hit=predicted['dp']==slow if predicted else None,
            cost_model_prediction_calibrated=all(v and v['calibrated_query_bucket'] and v['calibrated_prefix_range'] for v in estimates.values()) if estimates else None,
            latest_attention_rank_gaps=latest['gaps'],
            capture_optimistic_upper_rank_sum_ms=sum(c['optimistic_same_group_gemm_upper_ms'] for c in captures) if captures else None,
            capture_observed_rank_sum_ms=sum(c['observed_gemm_before_latest_publish_ms'] for c in captures) if captures else None,
            groups_w2_complete_before_latest_publish=sum(c['groups_w2_complete_before_latest_publish'] for c in captures) if captures else None,
            eligible_groups=sum(c['eligible_groups'] for c in captures) if captures else None)
        metrics.append(m)
    progress=[]
    per_dp=defaultdict(dict)
    for row in records:
        observed={g['generation'] for g in row['groups'] or [] if g['generation'] is not None}
        stats=row.get('native_dispatch_stats')
        if stats and stats.get('generation') is not None:observed.add(stats['generation'])
        if len(observed)>1:raise ValueError('Group and native generations disagree')
        row['generation']=next(iter(observed)) if observed else None
        if observed:
            generation=row['generation']
            if generation in per_dp[row['dp']]:raise ValueError('Duplicate native generation on a DP')
            per_dp[row['dp']][generation]=row
    slow_map={(m['case'],m['forward'],m['layer']):m['latest_attention_dp'] for m in metrics}
    for dp,generations in per_dp.items():
        indexed=sorted((g,max(r['return_end_by_source_ns'].values())) for g,r in generations.items() if r.get('return_end_by_source_ns'))
        gen_order=[g for g,end in indexed];return_ends=[end for g,end in indexed]
        monotonic=all(a<=b for a,b in zip(return_ends,return_ends[1:]))
        for generation,row in generations.items():
            prev=generations.get(generation-1)
            if not prev or not prev.get('return_end_by_source_ns'):continue
            slow=slow_map.get((prev['case'],prev['forward'],prev['layer']))
            if slow is None or slow not in prev['return_end_by_source_ns']:continue
            previous_end=prev['return_end_by_source_ns'][slow]
            for group in row['groups'] or []:
                if not group.get('has_prefill_work'):continue
                hi=bisect_left(gen_order,generation)
                if monotonic:
                    first=bisect_right(return_ends,group['w13_start_ns'],0,hi)
                    unfinished_count=hi-first
                    distance=generation-gen_order[first] if unfinished_count else 0
                else:
                    # This path is needed only if the observed return-stream
                    # FIFO property fails; do not assume transport ordering.
                    unfinished=[g for g,end in indexed[:hi] if end>group['w13_start_ns']]
                    unfinished_count=len(unfinished)
                    distance=generation-min(unfinished) if unfinished else 0
                progress.append(dict(dp=dp,case=row['case'],forward=row['forward'],layer=row['layer'],
                    generation=generation,group_id=group['group_id'],previous_slow_source=slow,
                    w13_start_ns=group['w13_start_ns'],previous_slow_return_end_ns=previous_end,
                    lead_before_previous_slow_return_ms=(previous_end-group['w13_start_ns'])/1e6,
                    observed_unfinished_previous_generations=unfinished_count,
                    observed_generation_distance=distance))
    summaries={}
    for case in sorted({m['case'] for m in metrics}):
        by_type={}
        for layer_type in sorted({m['layer_type'] for m in metrics if m['case']==case}):
            ms=[m for m in metrics if m['case']==case and m['layer_type']==layer_type]
            forward_votes=defaultdict(list)
            for m in ms:
                if m['active_dp']>=2:forward_votes[m['forward']].append(m['latest_attention_dp'])
            by_type[layer_type]=dict(layer_observations=len(ms),multi_active_observations=sum(m['active_dp']>=2 for m in ms),
                metrics={k:summary(m[k] for m in ms if m['active_dp']>=2) for k in
                    ('attention_finish_spread_ms','producer_ready_spread_ms','publish_spread_ms',
                     'capture_optimistic_upper_rank_sum_ms','capture_observed_rank_sum_ms')},
                prediction_hits=sum(m['prefix_prediction_hit'] for m in ms if m['active_dp']>=2),
                cost_model_prediction_hits=sum(m['cost_model_prediction_hit'] is True for m in ms if m['active_dp']>=2),
                cost_model_prediction_observations=sum(m['cost_model_prediction_hit'] is not None for m in ms if m['active_dp']>=2),
                cost_model_fully_calibrated_observations=sum(m['cost_model_prediction_calibrated'] is True for m in ms if m['active_dp']>=2),
                within_forward_last_dp_agreement=summary(max(Counter(v).values())/len(v) for v in forward_votes.values()))
        summaries[case]=by_type
    return dict(schema=SCHEMA,trace=str(path) if path else None,
        trace_sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest() if path else None,
        model_layout=config,context=context,qualification=qualification,summaries=summaries,layers=metrics,ranks=records,
        cross_generation=dict(observations=len(progress),
            early_w13_before_previous_slow_return=sum(r['lead_before_previous_slow_return_ms']>0 for r in progress),
            maximum_observed_generation_distance=max((r['observed_generation_distance'] for r in progress),default=None),
            rows=progress),
        semantics=dict(clock='common Nsight clock; no cross-device CUDA events',
            protocol='dispatch/copy/return residency includes polling. No physical bandwidth or payload attribution.',
            gaps='GPU activity gap excludes every observed kernel/memcpy/memset on this GPU, including other generations. '
                 'No-attributed-compute excludes all correlated attention/producer/shared/FFN/layout work across generations, '
                 'but can include protocol residency, return/reduce, and unknown activity; it is not GPU idle.',
            bound='Conditional on observed source publication and copy completion, fixed groups and measured GEMM costs. '
                  'Ignores pack, scratch, slot credits, competing SM use and other dependencies. Rank-summed bound is GPU-ms, not wall-time speedup.',
            reduction='No idle reduction is inferred without a matched control trace; compare explicitly.',
            prediction='Prefix-only diagnostic tie set; not a trained prefix/query/layer predictor.',
            row_attribution='Mixed-source GEMMs have unknown own/other row durations. Bounds are kernel sums, not additive GPU busy time.'))


def compare_controls(control,candidate):
    """Pair exact observed request/chunk frontiers, never forward ordinals.

    Identical workloads can traverse different frontiers. Unmatched states are
    reported; they must not silently become measured idle reduction.
    """
    def states(result):
        grouped=defaultdict(list)
        for row in result['ranks']:grouped[row['case'],row['forward'],row['layer']].append(row)
        state={};duplicates=set()
        for (case,f,l),rs in grouped.items():
            actors=[]
            for row in sorted(rs,key=lambda r:r['dp']):
                if row['active_prefill']:
                    chunks=tuple(sorted(zip(row['rids'],row['prefix_lens'],row['query_lens'])))
                    actors.append((row['dp'],row['mode'],row['query_tokens'],chunks))
                else:actors.append((row['dp'],row['mode'],row['query_tokens'],()))
            key=(case,l,tuple(actors))
            if key in state:duplicates.add(key)
            state[key]=rs
        for key in duplicates:state.pop(key)
        return state,len(duplicates)
    left,ld=states(control);right,rd=states(candidate)
    pairs=[]
    for key in left.keys() & right.keys():
        a=[r for r in left[key] if r['active_prefill']];b=[r for r in right[key] if r['active_prefill']]
        if not a or not b:continue
        sa=max(a,key=lambda r:r['points_ns']['attention_end']);sb=max(b,key=lambda r:r['points_ns']['attention_end'])
        pairs.append(dict(case=key[0],layer=key[1],control_forward=sa['forward'],candidate_forward=sb['forward'],
            control_slowest_dp=sa['dp'],candidate_slowest_dp=sb['dp'],
            same_slowest_dp=sa['dp']==sb['dp'],
            control_minus_candidate_gap_ms={k:sa['gaps'][k]-sb['gaps'][k] for k in
                ('layer_span_ms','gpu_activity_gap_ms','no_attributed_compute_ms','gap_outside_compute_return_reduce_ms')}
                if sa['gaps'] and sb['gaps'] else None))
    return dict(schema='async-moe-chain-control-comparison-v1',
        matching='Exact cohort/layer/DP/request-ID/prefix/query/mode frontier. No ordinal forward pairing. '
                 'Positive differences mean less candidate gap, not causal speedup; trace overhead and admission differences remain.',
        comparable_layer_states=len(pairs),control_unique_states=len(left),candidate_unique_states=len(right),
        control_ambiguous_states=ld,candidate_ambiguous_states=rd,
        control_unmatched_states=len(left.keys()-right.keys()),candidate_unmatched_states=len(right.keys()-left.keys()),
        rows=sorted(pairs,key=lambda r:(r['case'],r['control_forward'],r['layer'])),
        gap_delta_ms={k:summary(r['control_minus_candidate_gap_ms'][k] for r in pairs if r['control_minus_candidate_gap_ms'])
            for k in ('layer_span_ms','gpu_activity_gap_ms','no_attributed_compute_ms','gap_outside_compute_return_reduce_ms')})

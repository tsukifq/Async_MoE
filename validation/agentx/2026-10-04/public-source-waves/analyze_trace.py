#!/usr/bin/env python3
"""Compare native expert payload kernels. Protocol residency and all waits excluded."""
import argparse, ast, hashlib, json, re, sqlite3, statistics
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

def stats(v):
    v=sorted(v)
    return dict(n=len(v),mean=statistics.mean(v),p50=statistics.median(v),p95=v[int(.95*(len(v)-1))]) if v else None

def union(intervals):
    end=total=0
    for a,b in sorted(intervals):
        total+=max(0,b-max(a,end));end=max(end,b)
    return total/1e6

def analyze(path,arm):
    db=sqlite3.connect(f'file:{path.resolve()}?mode=ro',uri=True)
    strings=dict(db.execute('select id,value from StringIds'))
    modules,embeds=defaultdict(list),defaultdict(list)
    for a,b,tid,text in db.execute('select n.start,n.end,n.globalTid,coalesce(n.text,s.value) from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null'):
        if not text or not text.startswith("{'Module':"):continue
        v=ast.literal_eval(text);pid=tid//2**24*2**24
        if v['Module']=='model.model.embed_tokens':embeds[pid].append((a,v['Inputs'][0][0]))
        if v['Module'].endswith('.mlp.experts'):modules[pid].append((a,b,v['Module']))
    for v in (*modules.values(),*embeds.values()):v.sort()
    assert len(modules)==len(embeds)==8
    starts={p:[r[0] for r in v] for p,v in modules.items()}
    estarts={p:[r[0] for r in v] for p,v in embeds.items()}
    launches={}
    for a,tid,corr in db.execute('select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid=tid//2**24*2**24
        if pid not in starts:continue
        i=bisect_right(starts[pid],a)-1
        if i>=0 and a<modules[pid][i][1]:launches[pid,corr]=(a,i)
    groups=defaultdict(list); signatures=Counter()
    for a,b,pid,gpu,stream,corr,short,full,gx,gy,gz in db.execute('select start,end,globalPid,deviceId,streamId,correlationId,shortName,demangledName,gridX,gridY,gridZ from CUPTI_ACTIVITY_KIND_KERNEL'):
        loc=launches.get((pid,corr))
        if loc is None:continue
        sig=strings[full];role='other';name=strings[short]
        if 'sm90_fp8_gemm_1d2d_impl' in sig:
            nums=[int(n) for n in re.findall(r'\(unsigned int\)\s*(\d+)',sig)]
            if len(nums)>=4 and nums[1]==4096 and nums[3]==32:
                role={4096:'w13',2048:'w2'}.get(nums[2],role)
                signatures[role,sig,gx,gy,gz]+=1
        groups[pid,loc[1]].append(dict(start=a,end=b,gpu=gpu,stream=stream,launch=loc[0],name=name,role=role,grid=[gx,gy,gz],copy_kind=('float' if 'lambda(float)' in sig else 'int' if 'lambda(int)' in sig else 'other') if 'direct_copy_kernel_cuda' in sig else None))
    gpu_to_rank=dict(db.execute('select gpuId,cudaId from TARGET_INFO_CUDA_DEVICE'))
    frame_tokens={f:sum(v[f][1] for v in embeds.values() if f<len(v)) for f in range(min(map(len,embeds.values())))}
    rows=[];rejected=Counter()
    for (pid,i),ks in sorted(groups.items()):
        ks.sort(key=lambda k:k['launch'])
        def select(role):return [k for k in ks if k['role']==role or k['name']==role]
        w13,w2=select('w13'),select('w2')
        output=select('combine_streaming_reduce_impl' if arm=='asyncep' else 'combine')
        copies,returns=select('dispatch_streaming_copy_impl'),select('combine_streaming_return_impl')
        expected=4 if arm=='asyncep' else 1
        if len(w13)!=expected or len(w2)!=expected or len(output)!=1 or (arm=='asyncep' and (len(copies)!=8 or len(returns)!=8)):
            rejected[str([len(w13),len(w2),len(output),len(copies),len(returns)])]+=1;continue
        frame=bisect_right(estarts[pid],modules[pid][i][0])-1
        assert frame>=0 and frame in frame_tokens
        compute_streams={k['stream']:g for g,k in enumerate(w13)}
        known=Counter();counts=Counter();excluded=Counter();other=Counter();payload=[];details=Counter();detail_counts=Counter()
        for k in ks:
            name=k['name'];cat=None;detail=None;dt=(k['end']-k['start'])/1e6
            if k['role'] in ('w13','w2'):cat=k['role']
            elif any(s in name for s in ('rank_merged','merged_expert')):
                g=compute_streams[k['stream']]
                cat='output_layout' if k['launch']>w2[g]['launch'] else 'input_layout'
            elif arm=='asyncep' and k['copy_kind'] in ('float','int'):
                g=compute_streams[k['stream']]
                if k['copy_kind']=='int':
                    assert k['grid']==[1,1,1] and k['launch']<w13[g]['launch']
                    cat='input_layout';detail='psum_metadata_copy'
                elif k['launch']<w13[g]['launch']:
                    assert k['grid']==[7136,1,1]
                    cat='input_layout';detail='input_scale_adapt'
                else:
                    assert w13[g]['launch']<k['launch']<w2[g]['launch'] and k['grid']==[3568,1,1]
                    cat='activation_quant';detail='activation_scale_adapt'
            elif 'ep_scatter' in name:cat='input_layout'
            elif 'ep_gather' in name:cat='output_layout'
            elif 'tma_align_input_scale' in name:
                cat='input_layout' if k['launch']<w13[0]['launch'] else 'activation_quant'
                detail='input_scale_adapt' if cat=='input_layout' else 'activation_scale_adapt'
            elif any(s in name for s in ('silu_mul','act_and_mul')):cat='activation_quant'
            elif arm=='public' and name in ('elementwise_kernel','CatArrayBatchedCopy_vectorized') and w13[0]['launch']<k['launch']<w2[0]['launch'] and k['stream']==w13[0]['stream']:
                # _apply_swiglu_limit: two clamp kernels and torch.cat.
                # Include these payload passes in activation, not just SiLU/quant.
                cat='activation_quant'
            elif 'per_token_group_quant' in name:
                cat='input_quant' if k['launch']<w13[0]['launch'] else 'activation_quant'
            elif any(s in name.lower() for s in ('notify','dispatch','combine','streaming','lane_ready','release_lane')):excluded[name]+=1
            else:other[name]+=dt
            k['category']=cat;k['detail']=detail
            if detail:details[detail]+=dt;detail_counts[detail]+=1
            if cat:known[cat]+=dt;counts[cat]+=1;payload.append((k['start'],k['end']))
        row=dict(pid=pid,gpu=w13[0]['gpu'],rank=gpu_to_rank[w13[0]['gpu']],frame=frame,layer=modules[pid][i][2],tokens=embeds[pid][frame][1],total_tokens=frame_tokens[frame],known_kernel_ms=dict(known),kernel_counts=dict(counts),detail_ms=dict(details),detail_counts=dict(detail_counts),gemm_union_ms=union((k['start'],k['end']) for k in w13+w2),payload_union_ms=union(payload),excluded_protocol_counts=dict(excluded),unclassified_kernel_ms=dict(other),kernels=ks)
        if arm=='asyncep':
            row['groups']=[dict(group=g,copy_end=max(k['end'] for k in copies[g*2:(g+1)*2]),w13_start=a['start'],w13_end=a['end'],w2_start=b['start'],w2_end=b['end'],first_return_start=min(k['start'] for k in returns[g*2:(g+1)*2])) for g,(a,b) in enumerate(zip(w13,w2))]
            assert all(g['w13_start']>=g['copy_end']-1000 and g['first_return_start']>=g['w2_end']-1000 for g in row['groups'])
            row['copy_ends_by_source']=[k['end'] for k in copies]
            row['early_w13']=min(k['start'] for k in w13)<max(k['end'] for k in copies)-1000
            row['early_return']=min(k['start'] for k in returns)<max(k['end'] for k in w2)-1000
            row['early_source_output']=output[0]['end']<max(k['end'] for k in returns)-1000
        rows.append(row)
    assert rows
    per_frame={}
    for r in rows:per_frame.setdefault(r['frame'],{})[r['rank']]=r['tokens']
    def summarize(rs):
        keys=sorted({k for r in rs for k in r['known_kernel_ms']})
        result=dict(layer_rank_pairs=len(rs),frames=sorted({r['frame'] for r in rs}),known_kernel_ms={k:stats(r['known_kernel_ms'].get(k,0) for r in rs) for k in keys},kernel_counts={k:stats(r['kernel_counts'].get(k,0) for r in rs) for k in keys},gemm_union_ms=stats(r['gemm_union_ms'] for r in rs),payload_union_ms=stats(r['payload_union_ms'] for r in rs),unclassified_kernel_ms={k:stats(r['unclassified_kernel_ms'].get(k,0) for r in rs) for k in sorted({k for r in rs for k in r['unclassified_kernel_ms']})})
        result['detail_ms']={k:stats(r['detail_ms'].get(k,0) for r in rs) for k in sorted({k for r in rs for k in r['detail_ms']})}
        result['detail_counts']={k:stats(r['detail_counts'].get(k,0) for r in rs) for k in sorted({k for r in rs for k in r['detail_counts']})}
        if arm=='asyncep':
            for key in ('early_w13','early_return','early_source_output'):result[key]=sum(r[key] for r in rs)
            early=0
            for r in rs:
                active={rank for rank,t in per_frame[r['frame']].items() if t>32}
                first=min(g['w13_start'] for g in r['groups'] if active & {g['group']*2,g['group']*2+1})
                early+=first<max(r['copy_ends_by_source'][rank] for rank in active)-1000
            result['early_w13_populated']=early
        return result
    full=[r for r in rows if r['total_tokens']==32768]
    assert full and all(set(per_frame[r['frame']].values())=={4096} for r in full)
    return dict(arm=arm,trace=str(path),sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),scope='Only GEMM, activation/quantization, layout/scatter payload GPU durations. No CPU/event waits or protocol residency are counted. Concurrent kernel sums are not wall time. GPU duration can include resource contention. Not isolated kernel efficiency; routed expert workloads may differ.',gpu_to_rank=gpu_to_rank,rejected=dict(rejected),frames=per_frame,full_chunk_all_dp=summarize(full),all_prefill=summarize([r for r in rows if r['total_tokens']>32]),kernel_signatures=[dict(role=key[0],signature=key[1],grid=key[2:],count=n) for key,n in signatures.items()],rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trace',type=Path);p.add_argument('output',type=Path);p.add_argument('--arm',choices=('public','asyncep'),required=True);a=p.parse_args();a.output.write_text(json.dumps(analyze(a.trace,a.arm),indent=2)+'\n')

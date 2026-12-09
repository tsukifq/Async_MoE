"""Explicitly approximate page-LRU SWA forecast and dependency sensitivity."""
from collections import defaultdict,OrderedDict

import numpy as np

from benchmarks.prefill_e2e.ca_concurrency import held_sensitivity


def root_lpt(requests):
    costs=defaultdict(int)
    for row in requests:costs[row['root']]+=row['expected_new_tokens']
    loads=[0]*8;roots={}
    for root in sorted(costs,key=lambda k:(-costs[k],k)):
        rank=min(range(8),key=lambda d:(loads[d],d));roots[root]=rank;loads[rank]+=costs[root]
    return {r['id']:roots[r['root']]for r in requests},loads


def swa_forecast(work,ranks,*,swa_tokens=684000,full_tokens=2280000):
    """Sequential page256 model; retained full KV plus SWA tombstones.

    A prefix may traverse SWA tombstones and still match if its final128 tokens
    are resident (frozen SwaRadixCache._match_prefix_helper). A256-token model
    page therefore suffices for the trailing window. Real compressed radix
    nodes, locked inflight requests, chunk scheduling and gateways differ.
    This is a forecast, never a correctness or cache equality gate.
    """
    intern={};full=[set()for _ in range(8)];swa=[OrderedDict()for _ in range(8)]
    cap=swa_tokens//256;evictions=[0]*8;peak=[0]*8;rows=[]
    for row in work.requests[:work.window[1]]:
        tokens=np.asarray(work.input_ids(row),dtype='<i4');path=[];parent=0
        for offset in range(0,len(tokens)//256*256,256):
            key=parent,tokens[offset:offset+256].tobytes()
            if key not in intern:intern[key]=len(intern)+1
            parent=intern[key];path.append(parent)
        d=ranks[row['id']];max_query=(len(tokens)-1)//256;best=0
        for i,node in enumerate(path[:max_query]):
            if node not in full[d]:break
            if node in swa[d]:best=i+1
        cached=best*256
        # Access existing SWA only; do not resurrect tombstones above a hit.
        for node in path[:best]:
            if node in swa[d]:swa[d].move_to_end(node)
        for node in path[best:]:
            swa[d][node]=None;swa[d].move_to_end(node)
        full[d].update(path);peak[d]=max(peak[d],len(swa[d])*256)
        while len(swa[d])>cap:swa[d].popitem(last=False);evictions[d]+=256
        rows.append(dict(sequence=row['sequence'],id=row['id'],dp_rank=d,prompt_tokens=len(tokens),cached_tokens=cached))
    selected=[r for r in rows if work.window[0]<=r['sequence']<work.window[1]]
    prompt=sum(r['prompt_tokens']for r in selected)
    return dict(window=work.window,predicted_hit=sum(r['cached_tokens']for r in selected)/prompt,
        per_DP_evicted_SWA_tokens=evictions,predicted_SWA_eviction=any(evictions),
        per_DP_pre_eviction_peak_tokens=peak,per_DP_full_resident_tokens=[len(x)*256 for x in full],
        full_capacity_pressure=any(len(x)*256>full_tokens for x in full),SWA_capacity=swa_tokens,
        routing_assumption='ideal root-sticky LPT forecast only; runtime online gateway is unchanged',
        limitations='Sequential page LRU, no locks/inflight/allocator compression; unbounded fullKV with pressure flag; approximate, not exact native eviction replay.')


def select_rates(requests,cumulative,window,service_seconds):
    predictions={str(rate):held_sensitivity(requests,cumulative,window,rate,service_seconds)for rate in(1,1.5,2,3,4)}
    valid=[float(rate)for rate,p in predictions.items()if p['held_fraction']<=.02]
    selected=sorted(sorted(valid,reverse=True)[:3])
    return dict(selected=selected,predictions=predictions,service_seconds=service_seconds,
        rule='Highest up to three from{1,1.5,2,3,4} with dependency-model held<=2%; no queue or SWA latency model; measured held still reported.')

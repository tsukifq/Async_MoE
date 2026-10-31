#!/usr/bin/env python3
"""Extract attention kernel service and host release gaps from an existing trace."""
import argparse
import ast
from bisect import bisect_right
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import sqlite3
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.migration_sim_inputs import file_digest, read_json


def extract(path, chain):
    wanted = {(r['forward'],r['layer'],r['dp']) for r in chain['ranks']}
    db = sqlite3.connect('file:'+str(Path(path).resolve())+'?mode=ro',uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    batches, scopes = defaultdict(list), defaultdict(list)
    modules = []
    for a,b,tid,text in db.execute('select n.start,n.end,n.globalTid,coalesce(n.text,s.value) from NVTX_EVENTS n left join StringIds s on n.textId=s.id'):
        if not text or b is None:continue
        if text.startswith('{"kind":"asyncep_request_batch"'):
            batches[tid//2**24*2**24].append((a,b,json.loads(text)))
        elif text.startswith("{'Module':") and '.self_attn' in text:
            v=ast.literal_eval(text)
            m=re.fullmatch(r'model.model.layers\.(\d+)\.self_attn',v['Module'])
            if m:modules.append((a,b,tid,int(m[1])))
    for rows in batches.values():rows.sort()
    starts = {pid:[r[0] for r in rows] for pid,rows in batches.items()}
    for a,b,tid,layer in modules:
        pid=tid//2**24*2**24
        i=bisect_right(starts.get(pid,[]),a)-1
        if i<0 or a>batches[pid][i][1]:continue
        meta=batches[pid][i][2]
        key=meta['forward'],layer,meta['dp']
        if key in wanted:scopes[tid].append((a,b,key))
    for rows in scopes.values():rows.sort()
    scope_starts={tid:[r[0] for r in rows] for tid,rows in scopes.items()}
    launches={}
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        if table not in tables:continue
        for a,b,tid,corr,name in db.execute(f'select start,end,globalTid,correlationId,nameId from {table}'):
            if 'Launch' not in strings[name]:continue
            i=bisect_right(scope_starts.get(tid,[]),a)-1
            if i<0 or a>=scopes[tid][i][1]:continue
            launches.setdefault((tid//2**24*2**24,corr),(a,scopes[tid][i][2]))
    kernels=defaultdict(list)
    gpu_map={}
    for a,b,pid,gpu,corr in db.execute('select start,end,globalPid,deviceId,correlationId from CUPTI_ACTIVITY_KIND_KERNEL'):
        if (pid,corr) not in launches:continue
        launch,key=launches[pid,corr]
        if gpu in gpu_map and gpu_map[gpu]!=key[2]:raise ValueError('Device/rank mapping changed')
        gpu_map[gpu]=key[2]
        kernels[key].append((launch,a,b))
    records=[]
    for (fw,l,dp),ks in sorted(kernels.items()):
        ks.sort()
        origin=min(k[1] for k in ks)
        chunks=[]
        for launch,a,b in ks:
            ready=(launch-origin)/1e6;duration=(b-a)/1e6
            # Adjacent small kernels are coalesced, keeping total service and
            # positive host release gaps. No final attention/output labels used.
            if chunks and chunks[-1][1]+duration<=.25 and ready<=chunks[-1][0]+chunks[-1][1]+.005:
                chunks[-1][1]+=duration
            else:chunks.append([ready,duration])
        records.append({'forward':fw,'layer':l,'dp':dp,'chunks':chunks,'kernel_count':len(ks),
                        'kernel_service_ms':sum((b-a)/1e6 for _,a,b in ks),'span_ms':(max(k[2] for k in ks)-origin)/1e6})
    db.close()
    return {'schema':'async-moe-attention-service-v1','trace':file_digest(path),'gpu_to_dp':gpu_map,'records':records,
            'scope':'Measured kernel service and CUDA API release times; coalesced chunks <=.25ms except indivisible larger kernels. No forward/output target fitting.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--chain',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=extract(a.trace,read_json(a.chain));a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_bytes(gzip.compress(json.dumps(r,separators=(',',':')).encode(),mtime=0))
    print('attention service records',len(r['records']),flush=True)
if __name__=='__main__':main()

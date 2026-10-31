#!/usr/bin/env python3
"""Correlate reduce-ablation NVTX to native GPU kernel duration only."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    assert not args.output.exists()
    db = sqlite3.connect(f'file:{args.sqlite.resolve()}?mode=ro', uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    ranges = defaultdict(list)
    for a,b,tid,label in db.execute('select start,end,globalTid,text from NVTX_EVENTS where end is not null'):
        if label and label.startswith('reduce_ab/'):
            ranges[tid//2**24*2**24].append((a,b,label))
    for rows in ranges.values():
        rows.sort()
    starts = {pid:[v[0] for v in rows] for pid,rows in ranges.items()}
    launches = {}
    for a,tid,corr in db.execute('select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid = tid//2**24*2**24
        if pid in starts:
            i = bisect_right(starts[pid],a)-1
            if i >= 0 and a < ranges[pid][i][1]:
                launches[pid,corr] = ranges[pid][i][2]
    rows, seen = [], set()
    for a,b,pid,corr,name,regs,local,grid in db.execute('select start,end,globalPid,correlationId,shortName,registersPerThread,localMemoryPerThread,gridX from CUPTI_ACTIVITY_KIND_KERNEL'):
        label = launches.get((pid,corr))
        if label and strings[name] == 'combine_streaming_reduce_impl':
            assert label not in seen
            seen.add(label)
            _,case,arm,repeat,rank = label.split('/')
            tokens = 4096 if case == 'full4096' or case == 'single4096' and rank == '0' else 0
            if case == 'ragged':
                tokens = [0,1,17,127,317,1024,2048,4096][int(rank)]
            if case in ('one_dst','two_dst'):
                tokens = 1024
            rows.append(dict(case=case, arm=arm, repeat=int(repeat), rank=int(rank), tokens=tokens,
                             us=(b-a)/1000, registers=regs, local_bytes=local, grid=grid))
    assert len(seen) == sum(len(v) for v in ranges.values())
    groups = defaultdict(list)
    for r in rows:
        if r['repeat'] >= 2 and (r['tokens'] > 0 or r['case'] == 'empty'):
            key = f"{r['case']}/{r['arm']}" + (f"/t{r['tokens']}" if r['case']=='ragged' else '')
            groups[key].append(r)
    summary = {key:dict(n=len(v), mean_us=statistics.mean(r['us'] for r in v),
        median_us=statistics.median(r['us'] for r in v),
        registers=sorted({r['registers'] for r in v}), local_bytes=sorted({r['local_bytes'] for r in v}),
        grid=sorted({r['grid'] for r in v})) for key,v in sorted(groups.items())}
    with args.sqlite.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    args.output.write_text(json.dumps(dict(scope='Pre-ready native reduce duration; fresh generation per arm; first two repeats excluded',
        sqlite_sha256=sha, kernel_count=len(rows), groups=summary, rows=rows), indent=2)+'\n')
    for key,v in summary.items():
        if key.startswith(('single4096/', 'full4096/')):
            print(key, round(v['mean_us'],3), v['registers'], flush=True)


if __name__ == '__main__':
    main()

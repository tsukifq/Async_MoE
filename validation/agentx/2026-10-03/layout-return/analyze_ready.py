#!/usr/bin/env python3
"""Native kernel durations inside the pre-ready return/reduce experiment."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics


def stats(values):
    values = sorted(values)
    return dict(n=len(values), mean_us=statistics.mean(values), p50_us=statistics.median(values),
                p95_us=values[int(.95*(len(values)-1))], max_us=values[-1]) if values else None


def analyze(path):
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    ranges = defaultdict(list)
    for a,b,tid,text in db.execute('select start,end,globalTid,text from NVTX_EVENTS where end is not null'):
        if text and text.startswith(('ready_return/', 'ready_reduce/')):
            ranges[tid//2**24*2**24].append((a,b,text))
    for rows in ranges.values():
        rows.sort()
    starts = {p:[v[0] for v in rows] for p,rows in ranges.items()}
    launches = {}
    for a,tid,corr in db.execute('select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid = tid//2**24*2**24
        if pid not in starts:
            continue
        i = bisect_right(starts[pid],a)-1
        if i >= 0 and a < ranges[pid][i][1]:
            launches[pid,corr] = (ranges[pid][i][2],a)
    kernels = defaultdict(list)
    for a,b,pid,corr,name,regs,local in db.execute('select start,end,globalPid,correlationId,shortName,registersPerThread,localMemoryPerThread from CUPTI_ACTIVITY_KIND_KERNEL'):
        loc = launches.get((pid,corr))
        if loc:
            kernels[loc[0]].append(dict(start=a,end=b,launch=loc[1],name=strings[name],registers=regs,local_bytes=local))
    values = defaultdict(lambda: defaultdict(list))
    configurations = defaultdict(set)
    for label,ks in kernels.items():
        phase, case, blocks, merged, repeat, rank = label.split('/')
        if int(repeat) < 2:
            continue
        key = f'{case}/cta{blocks}/merged{merged}'
        returns = sorted((k for k in ks if k['name']=='combine_streaming_return_impl'), key=lambda k:k['launch'])
        if phase == 'ready_return':
            assert len(returns) == 8
            chosen = returns[:1] if case == 'single' else returns
            for k in chosen:
                values[key]['return_kernel'].append((k['end']-k['start'])/1000)
                configurations[key].add((k['registers'],k['local_bytes']))
            scatter = [k for k in ks if k['name']=='_remap_rank_merged_rows_kernel']
            assert len(scatter) == (1 if merged=='0' else 0)
            values[key]['scatter_kernel'].append(sum(k['end']-k['start'] for k in scatter)/1000)
        elif case == 'full' or rank == '0':
            reduce = [k for k in ks if k['name']=='combine_streaming_reduce_impl']
            assert len(reduce) == 1
            values[key]['reduce_kernel'].append((reduce[0]['end']-reduce[0]['start'])/1000)
    assert len(values) == 12
    db.close()
    with path.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    return dict(scope='Synthetic return/reduce with payload and previous ACK ready, all returns complete before reduce. '
                'Last two of four paired repeats. Nonempty return lanes only; each return is a separate source kernel, '
                'not an additive end-to-end cost. External protocol and host waits excluded; intrinsic memory dependencies remain.',
                sqlite_sha256=sha, groups={k:{stage:stats(v) for stage,v in sorted(stages.items())}
                                          for k,stages in sorted(values.items())},
                return_registers_and_local_bytes={k:sorted(v) for k,v in sorted(configurations.items())})


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    assert not args.output.exists()
    args.output.write_text(json.dumps(analyze(args.sqlite),indent=2)+'\n')

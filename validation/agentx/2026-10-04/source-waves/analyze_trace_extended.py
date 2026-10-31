#!/usr/bin/env python3
"""Native kernel evidence for source waves; protocol residency is not work."""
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
    return dict(n=len(values), mean=statistics.mean(values), p50=statistics.median(values),
                p95=values[int(.95 * (len(values)-1))], min=values[0], max=values[-1]) if values else None


def analyze(path, wave):
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    modules, embeds = defaultdict(list), defaultdict(list)
    for start, end, tid, text in db.execute('select n.start,n.end,n.globalTid,coalesce(n.text,s.value) '
            'from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null'):
        if not text or not text.startswith("{'Module':"):
            continue
        value = ast.literal_eval(text)
        pid = tid // 2**24 * 2**24
        if value['Module'] == 'model.model.embed_tokens':
            embeds[pid].append((start, value['Inputs'][0][0]))
        if value['Module'].endswith('.mlp.experts'):
            modules[pid].append((start, end, value['Module']))
    for rows in (*modules.values(), *embeds.values()):
        rows.sort()
    starts = {p: [r[0] for r in rows] for p, rows in modules.items()}
    estarts = {p: [r[0] for r in rows] for p, rows in embeds.items()}
    assert len(modules) == len(embeds) == 8

    def location(pid, time):
        if pid not in starts:
            return None
        index = bisect_right(starts[pid], time) - 1
        return (pid, index) if index >= 0 and time < modules[pid][index][1] else None

    api, kernels = {}, defaultdict(list)
    for start, tid, corr in db.execute('select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid = tid // 2**24 * 2**24
        loc = location(pid, start)
        if loc is not None:
            api[pid, corr] = (start, loc)
    for start, end, pid, gpu, stream, corr, short, full in db.execute('select start,end,globalPid,deviceId,streamId,'
            'correlationId,shortName,demangledName from CUPTI_ACTIVITY_KIND_KERNEL'):
        launch = api.get((pid, corr))
        if launch is None:
            continue
        role, signature = 'other', strings[full]
        if 'sm90_fp8_gemm_1d2d_impl' in signature:
            nums = [int(n) for n in re.findall(r'\(unsigned int\)\s*(\d+)', signature)]
            if len(nums) >= 4 and nums[1] == 4096 and nums[3] == 32:
                role = {4096: 'w13', 2048: 'w2'}.get(nums[2], role)
        kernels[launch[1]].append(dict(start=start, end=end, gpu=gpu, stream=stream,
            name=strings[short], role=role, launch=launch[0]))
    rows, rejected = [], Counter()
    for (pid, index), ks in sorted(kernels.items()):
        def select(name):
            return sorted((k for k in ks if k['name'] == name or k['role'] == name), key=lambda k:k['launch'])
        w13, w2 = select('w13'), select('w2')
        copies, returns, reduce = (select(name) for name in ('dispatch_streaming_copy_impl',
            'combine_streaming_return_impl', 'combine_streaming_reduce_impl'))
        if [len(x) for x in (w13,w2,copies,returns,reduce)] != [8//wave,8//wave,8,8,1]:
            rejected[str([len(x) for x in (w13,w2,copies,returns,reduce)])] += 1
            continue
        frame = bisect_right(estarts[pid], modules[pid][index][0])-1
        if frame < 0:
            rejected['missing embedding'] += 1
            continue
        known, counts = Counter(), Counter()
        for k in ks:
            category = None
            if k['role'] in ('w13','w2'):
                category = k['role']
            elif k['name'] == 'silu_mul_quant_psum_kernel':
                category = 'activation_quant'
            elif k['name'].startswith('_build_rank_merged_expert_layo') or 'rank_merged' in k['name']:
                group = next(g for g, x in enumerate(w13) if x['stream'] == k['stream'])
                category = 'output_scatter' if k['launch'] > w2[group]['launch'] else 'input_layout'
            if category:
                known[category] += (k['end']-k['start'])/1e6
                counts[category] += 1
        groups = []
        for g in range(8//wave):
            own_copies = copies[g*wave:(g+1)*wave]
            own_returns = returns[g*wave:(g+1)*wave]
            ready = max(k['end'] for k in own_copies)
            assert w13[g]['start'] >= ready - 1000, (pid,index,g,'GEMM before ingress')
            assert min(k['start'] for k in own_returns) >= w2[g]['end'] - 1000
            groups.append(dict(group=g, copy_end=ready, w13_start=w13[g]['start'], w13_end=w13[g]['end'],
                w2_start=w2[g]['start'], w2_end=w2[g]['end'],
                first_return_start=min(k['start'] for k in own_returns)))
        all_copy_end = max(k['end'] for k in copies)
        first_w13 = min(k['start'] for k in w13)
        rows.append(dict(pid=pid, gpu=w13[0]['gpu'], frame=frame, layer=modules[pid][index][2],
            tokens=embeds[pid][frame][1], known_kernel_ms=dict(known), kernel_counts=dict(counts), groups=groups,
            all_copy_end=all_copy_end, copy_ends_by_source=[k['end'] for k in copies], copy_work_ms=[(k['end']-k['start'])/1e6 for k in copies], reduce_end=reduce[0]['end'],
            input_ready=max((k['end'] for k in ks if k['name'] == 'per_token_group_quant_8bit_v2_kernel' and k['launch'] < w13[0]['launch']), default=None),
            publish_end=max(k['end'] for k in ks if k['name'] == 'dispatch_streaming_publish_impl'),
            w13_lead_before_last_copy_ms=(all_copy_end-first_w13)/1e6,
            first_return_lead_before_last_w2_ms=(max(k['end'] for k in w2)-min(k['start'] for k in returns))/1e6,
            source_output_lead_before_local_returns_ms=(max(k['end'] for k in returns)-reduce[0]['end'])/1e6))
    assert rows, rejected
    frame_tokens = {f:sum(e[f][1] for e in embeds.values() if f < len(e))
                    for f in range(max(map(len,embeds.values())))}
    prefill = [r for r in rows if frame_tokens[r['frame']] > 32]
    def summary(rs):
        keys = ('w13_lead_before_last_copy_ms', 'first_return_lead_before_last_w2_ms',
                'source_output_lead_before_local_returns_ms')
        return dict(layer_rank_pairs=len(rs),
            known_kernel_ms={k:stats(r['known_kernel_ms'].get(k,0) for r in rs)
                             for k in ('w13','w2','activation_quant','input_layout','output_scatter')},
            dependency_intervals={k:stats(r[k] for r in rs) for k in keys},
            early_w13_count=sum(r[keys[0]] > .001 for r in rs),
            early_return_count=sum(r[keys[1]] > .001 for r in rs),
            early_source_output_count=sum(r[keys[2]] > .001 for r in rs))
    return dict(wave=wave, trace=str(path), sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),
        scope='Diagnostic GPU durations of W13/W2, activation, layout/scatter only; excludes protocol waits. '
              'Durations may include resource contention; sums of concurrent kernels are not wall time. '
              'Signed dependency intervals are overlap evidence, not standalone kernel costs.',
        frame_tokens=frame_tokens, frame_tokens_by_process={str(p):[r[1] for r in e] for p,e in embeds.items()},
        rejected=dict(rejected), prefill=summary(prefill),
        full_chunk_all_dp=summary([r for r in prefill if frame_tokens[r['frame']] == 8*4096]), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wave', type=int, choices=(2,4,8), required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.trace,args.wave),indent=2)+'\n')

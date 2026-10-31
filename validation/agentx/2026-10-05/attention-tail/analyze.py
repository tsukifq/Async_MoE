#!/usr/bin/env python3
"""Attribute attention kernels by launch correlation and explicit scheduler NVTX tags."""
import argparse
import ast
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import statistics


def stats(values):
    values = sorted(values)
    if not values:
        return None
    def percentile(p):
        x = (len(values) - 1) * p
        lo = int(x)
        hi = min(lo + 1, len(values) - 1)
        return values[lo] + (values[hi] - values[lo]) * (x - lo)
    return dict(n=len(values), mean=statistics.mean(values), p50=percentile(.5),
                p95=percentile(.95), max=values[-1])


def union_ns(intervals):
    end, total = -1, 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path, default=Path('/home/o_qinjin/models/DeepSeek-V4-Flash-FP8/config.json'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output file')
    db = sqlite3.connect('file:' + str(args.trace.resolve()) + '?mode=ro', uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    batches, modules = defaultdict(list), defaultdict(list)
    pid_info = {}
    for a, b, tid, value in db.execute('select n.start,n.end,n.globalTid,coalesce(n.text,s.value) '
            'from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null'):
        if not value:
            continue
        pid = tid // 2**24 * 2**24
        if value.startswith('{"kind":"asyncep_request_batch"'):
            record = json.loads(value)
            # NVTX global process IDs use the Nsight/host namespace; the tag
            # records the scheduler PID in its Docker namespace.
            identity = (record['pid'], record['dp'])
            if pid in pid_info:
                assert pid_info[pid] == identity
            pid_info[pid] = identity
            batches[pid].append((a, b, record))
        elif value.startswith("{'Module':"):
            record = ast.literal_eval(value)
            match = re.fullmatch(r'model.model.layers.(\d+).self_attn', record['Module'])
            if match:
                modules[pid].append((a, b, int(match[1])))
    assert len(batches) == len(modules) == 8, (len(batches), len(modules))
    for rows in (*batches.values(), *modules.values()):
        rows.sort()
    batch_starts = {p: [r[0] for r in rs] for p, rs in batches.items()}
    module_starts = {p: [r[0] for r in rs] for p, rs in modules.items()}
    locations = {}
    forwards = defaultdict(dict)
    for pid, rows in batches.items():
        for a, b, record in rows:
            assert record['dp'] not in forwards[record['forward']]
            forwards[record['forward']][record['dp']] = record
    cases = {}
    for forward, records in forwards.items():
        assert set(records) == set(range(8)), (forward, records.keys())
        assert len({tuple(r['global_tokens']) for r in records.values()}) == 1
        names = {rid.split('/')[1] for r in records.values() for rid in r['rids'] if rid.startswith('capture/')}
        assert len(names) <= 1, (forward, names)
        if names:
            cases[forward] = names.pop()
    coverage = defaultdict(list)
    request_inputs = {}
    for forward in cases:
        for record in forwards[forward].values():
            if record['mode_name'] not in ('EXTEND','MIXED') or record['global_tokens'][record['dp']] == 0:
                continue
            assert len(record['rids']) == len(record['extend_lens']) == len(record['prefix_lens']) == len(record['input_lens'])
            assert sum(record['extend_lens']) == record['global_tokens'][record['dp']]
            for rid, q, prefix, total in zip(record['rids'], record['extend_lens'], record['prefix_lens'], record['input_lens']):
                assert rid.startswith('capture/')
                if rid in request_inputs:
                    assert request_inputs[rid] == total
                request_inputs[rid] = total
                coverage[rid].append((prefix,prefix+q))
    for rid, intervals in coverage.items():
        cursor = 0
        for a,b in sorted(intervals):
            assert a == cursor and b > a, (rid, intervals)
            cursor = b
        assert cursor == request_inputs[rid], (rid,cursor,request_inputs[rid])
    for pid, rows in modules.items():
        for i, (a, b, layer) in enumerate(rows):
            j = bisect_right(batch_starts[pid], a) - 1
            assert j >= 0 and b <= batches[pid][j][1]
            record = batches[pid][j][2]
            if record['forward'] in cases:
                locations[pid, i] = record
    api = {}
    host_api_ms, host_api_counts = defaultdict(Counter), defaultdict(Counter)
    host_max_api = {}
    for a, b, tid, corr, name in db.execute('select start,end,globalTid,correlationId,nameId from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid = tid // 2**24 * 2**24
        if pid not in module_starts:
            continue
        i = bisect_right(module_starts[pid], a) - 1
        if (pid, i) in locations and a < modules[pid][i][1]:
            loc = (pid, i)
            api[pid, corr] = loc
            duration = (b-a)/1e6
            if loc not in host_max_api or duration > host_max_api[loc]['duration_ms']:
                host_max_api[loc] = dict(name=strings[name],duration_ms=duration,start_ns=a,end_ns=b)
            if any(k in strings[name] for k in ('Malloc','Free','Synchronize')):
                host_api_counts[loc][strings[name]] += 1
                host_api_ms[loc][strings[name]] += duration
    kernels = defaultdict(list)
    gpu_map = {}
    for a, b, pid, gpu, corr, name in db.execute('select start,end,globalPid,deviceId,correlationId,shortName from CUPTI_ACTIVITY_KIND_KERNEL'):
        loc = api.get((pid, corr))
        if loc is None:
            continue
        dp = locations[loc]['dp']
        if gpu in gpu_map:
            assert gpu_map[gpu] == dp
        gpu_map[gpu] = dp
        kernels[loc].append((a, b, strings[name]))
    ratios = json.loads(args.config.read_text())['compress_ratios']
    samples = []
    for loc, record in locations.items():
        pid, i = loc
        a, b, layer = modules[pid][i]
        ks = kernels[loc]
        active = record['mode_name'] in ('EXTEND', 'MIXED') and record['global_tokens'][record['dp']] > 0
        if active:
            assert ks, (loc, record)
            assert any(n == 'sparse_attn_fwd_kernel' for _, _, n in ks), (layer, Counter(k[2] for k in ks))
        busy = union_ns([(a, b) for a, b, _ in ks]) / 1e6
        work = sum(b - a for a, b, _ in ks) / 1e6
        lo, hi = (min(k[0] for k in ks), max(k[1] for k in ks)) if ks else (None, None)
        core = union_ns([(a, b) for a, b, n in ks if n == 'sparse_attn_fwd_kernel']) / 1e6
        indexer = union_ns([(a, b) for a, b, n in ks if n == 'sm90_fp8_paged_mqa_logits' or n.startswith('topk_transform_kernel')]) / 1e6
        samples.append(dict(case=cases[record['forward']], forward=record['forward'], layer=layer,
            ratio=ratios[layer], dp=record['dp'], mode=record['mode_name'], active_prefill=active,
            rids=record['rids'], query_tokens=record['global_tokens'][record['dp']],
            query_lens=record['extend_lens'] if active else [], prefix_lens=record['prefix_lens'] if active else [],
            input_lens=record['input_lens'], cpu_ms=(b-a)/1e6, kernel_sum_ms=work,
            host_api_ms=dict(host_api_ms[loc]),host_api_counts=dict(host_api_counts[loc]),
            longest_host_api=host_max_api.get(loc),
            gpu_busy_ms=busy, core_ms=core, indexer_ms=indexer,
            gpu_span_ms=(hi-lo)/1e6 if ks else 0, gpu_start_ns=lo, gpu_end_ns=hi,
            kernel_count=len(ks), kernel_ms=dict(Counter({n: sum(b-a for a,b,name in ks if name == n)/1e6 for n in {k[2] for k in ks}}))))
    assert len(samples) == len(cases) * 8 * 43, (len(samples), len(cases))
    groups = defaultdict(list)
    for r in samples:
        groups[r['case'], r['forward'], r['layer']].append(r)
    rounds = []
    for (case, forward, layer), rows in sorted(groups.items()):
        assert {r['dp'] for r in rows} == set(range(8))
        active = [r for r in rows if r['active_prefill']]
        if not active:
            continue
        slow = max(active, key=lambda r: r['gpu_end_ns'])
        rounds.append(dict(case=case, forward=forward, layer=layer, ratio=ratios[layer],
            active_dp=len(active), full_chunk_all_dp=len(active)==8 and all(r['query_tokens']==4096 for r in active),
            same_query=len({r['query_tokens'] for r in active})==1,
            query_min=min(r['query_tokens'] for r in active), query_max=max(r['query_tokens'] for r in active),
            prefix_min=min(v for r in active for v in r['prefix_lens']),
            prefix_max=max(v for r in active for v in r['prefix_lens']),
            start_spread_ms=(max(r['gpu_start_ns'] for r in active)-min(r['gpu_start_ns'] for r in active))/1e6,
            finish_spread_ms=(max(r['gpu_end_ns'] for r in active)-min(r['gpu_end_ns'] for r in active))/1e6,
            busy_spread_ms=max(r['gpu_busy_ms'] for r in active)-min(r['gpu_busy_ms'] for r in active),
            core_spread_ms=max(r['core_ms'] for r in active)-min(r['core_ms'] for r in active),
            busy_max_over_median=max(r['gpu_busy_ms'] for r in active)/statistics.median(r['gpu_busy_ms'] for r in active),
            last_dp=slow['dp'], last_rids=slow['rids'],
            longest_busy_dp=max(active,key=lambda r:r['gpu_busy_ms'])['dp']))
    summaries = {}
    for case in sorted(set(cases.values())):
        rs = [r for r in samples if r['case']==case and r['active_prefill']]
        gs = [g for g in rounds if g['case']==case]
        def group_stats(gs):
            return dict(n=len(gs), metrics={k:stats(g[k] for g in gs) for k in
                ('start_spread_ms','finish_spread_ms','busy_spread_ms','core_spread_ms','busy_max_over_median')},
                last_dp_counts=dict(Counter(g['last_dp'] for g in gs)),
                longest_busy_is_last=sum(g['last_dp']==g['longest_busy_dp'] for g in gs))
        summaries[case] = dict(prefill_forwards=len({r['forward'] for r in rs}), active_layer_rank_pairs=len(rs),
            metrics={k:stats(r[k] for r in rs) for k in ('gpu_busy_ms','gpu_span_ms','core_ms','indexer_ms','cpu_ms')},
            by_ratio={str(ratio):dict(metrics={k:stats(r[k] for r in rs if r['ratio']==ratio) for k in
                ('gpu_busy_ms','core_ms','indexer_ms')},groups=group_stats([g for g in gs if g['ratio']==ratio]))
                for ratio in sorted({r['ratio'] for r in rs})},
            all_groups=group_stats(gs), full_chunk_all_dp=group_stats([g for g in gs if g['full_chunk_all_dp']]),
            same_query=group_stats([g for g in gs if g['same_query'] and g['active_dp']>=2]))
    result = dict(schema='agentx-attention-tail-v1', trace_sha256=hashlib.file_digest(args.trace.open('rb'),'sha256').hexdigest(),
        scope='Full prefill kernels correlated to CPU launch inside self_attn; explicit request/DP/forward tags. '
            'GPU busy is interval union; span includes kernel gaps and scheduling; core is sparse_attn_fwd_kernel. '
            'GPU completion spread uses common Nsight timestamps, not CUDA-event clock differences. '
            'Nsight overhead is included. Last source means attention completion, not transport-ready token publication. '
            'Within-forward/layer comparisons condition on active prefill ranks; empty/decode ranks excluded. '
            'Percentiles describe correlated layer observations, not independent request population estimates.',
        kernel_device_to_dp=gpu_map, global_pid_to_container_pid_dp=pid_info,
        request_coverage={rid:dict(input_tokens=request_inputs[rid],chunks=len(intervals),
            contiguous_full_prefill=True) for rid,intervals in coverage.items()},
        captured_forwards=len(cases), summaries=summaries,
        groups=rounds, samples=sorted(samples,key=lambda r:(r['forward'],r['layer'],r['dp'])))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(result,separators=(',',':')).encode(),mtime=0))
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()

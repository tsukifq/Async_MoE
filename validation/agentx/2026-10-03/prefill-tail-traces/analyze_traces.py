#!/usr/bin/env python3
"""Analyze full H20 prefill captures, separating dependency intervals from kernel work."""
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
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return dict(n=len(values), mean=statistics.mean(values), p50=statistics.median(values),
                p95=values[int(.95 * (len(values) - 1))], max=values[-1], min=values[0])


def analyze(path, rank_map):
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    mapping_evidence = json.loads(rank_map.read_text())
    gpu_to_rank = {int(k):int(v) for k,v in mapping_evidence['kernel_device_to_source_rank'].items()}
    assert len(gpu_to_rank) == 8 and set(gpu_to_rank.values()) == set(range(8))
    embeds, modules = defaultdict(list), defaultdict(list)
    for a, b, tid, text in db.execute('select n.start,n.end,n.globalTid,coalesce(n.text,s.value) '
            'from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null'):
        if not text or not text.startswith("{'Module':"):
            continue
        value = ast.literal_eval(text)
        pid = tid // 2**24 * 2**24
        if value['Module'] == 'model.model.embed_tokens':
            embeds[pid].append((a, value['Inputs'][0][0]))
        if value['Module'].endswith('.mlp.experts'):
            modules[pid].append((a, b, value['Module']))
    for rows in (*embeds.values(), *modules.values()):
        rows.sort()
    assert len(embeds) == len(modules) == 8
    counts = [len(r) for r in embeds.values()]
    assert len(set(counts)) == 1, counts
    nf = counts[0]
    assert all(len(r) == nf * 43 for r in modules.values())
    es = {p: [r[0] for r in rs] for p, rs in embeds.items()}
    ms = {p: [r[0] for r in rs] for p, rs in modules.items()}
    def location(pid, t):
        if pid not in es:
            return None
        f, m = bisect_right(es[pid], t) - 1, bisect_right(ms[pid], t) - 1
        if 0 <= f < nf and m >= 0 and t < modules[pid][m][1]:
            return pid, f, m
    api, apis, kernels = {}, defaultdict(list), defaultdict(list)
    all_memory = Counter()
    for a, b, tid, corr, name, ret in db.execute('select start,end,globalTid,correlationId,nameId,returnValue '
                                               'from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid = tid // 2**24 * 2**24
        name = strings[name]
        if 'Malloc' in name or 'Free' in name:
            all_memory[name + ':return=' + str(ret)] += 1
        loc = location(pid, a)
        if loc is None:
            continue
        row = dict(start=a, end=b, name=name, ret=ret)
        api[pid, corr] = row
        apis[loc].append(row)
    for a, b, pid, gpu, stream, corr, name, full, grid in db.execute('select start,end,globalPid,deviceId,streamId,'
            'correlationId,shortName,demangledName,gridX from CUPTI_ACTIVITY_KIND_KERNEL'):
        launch = api.get((pid, corr))
        if launch is None:
            continue
        signature, name, role = strings[full], strings[name], 'other'
        if 'sm90_fp8_gemm_1d2d_impl' in signature:
            nums = [int(n) for n in re.findall(r'\(unsigned int\)\s*(\d+)', signature)]
            if len(nums) >= 4 and nums[1] == 4096 and nums[3] == 32:
                role = {4096: 'w13', 2048: 'w2'}.get(nums[2], role)
        kernels[location(pid, launch['start'])].append(dict(start=a, end=b, gpu=gpu,
            stream=stream, name=name, role=role, launch=launch, grid=grid))
    groups = defaultdict(list)
    for (pid, f, m), ks in sorted(kernels.items()):
        def only(predicate):
            selected = [k for k in ks if predicate(k)]
            assert len(selected) == 1, (f, modules[pid][m][2], [k['name'] for k in selected])
            return selected[0]
        w13, w2 = (only(lambda k: k['role'] == role) for role in ('w13', 'w2'))
        output = only(lambda k: k['name'] == 'combine_streaming_reduce_impl')
        publish = only(lambda k: k['name'] == 'dispatch_streaming_publish_impl')
        assert w13['grid'] == w2['grid'] == 78
        copies = sorted([k for k in ks if k['name'] == 'dispatch_streaming_copy_impl'], key=lambda k: k['launch']['start'])
        returns = [k for k in ks if k['name'] == 'combine_streaming_return_impl']
        assert len(copies) == len(returns) == 8
        layout = [k for k in ks if k['launch']['start'] < w13['launch']['start'] and
                  (k['name'].startswith('_build_rank_merged_expert_layo') or k['name'] == '_remap_rank_merged_rows_kernel')]
        assert layout
        first_layout, last_layout = min(k['start'] for k in layout), max(k['end'] for k in layout)
        copy_ends = sorted(k['end'] for k in copies)
        assert copy_ends[-1] <= first_layout <= last_layout
        assert last_layout <= w13['start'] + 1000, 'More than 1 us adjacent-kernel timestamp overlap'
        active = embeds[pid][f][1] > 0
        quant = only(lambda k: k['name'] == 'per_token_group_quant_8bit_v2_kernel' and k['end'] <= w13['start']) if active else None
        known, memory, host_sync = Counter(), Counter(), []
        for k in ks:
            category = None
            if k['role'] in ('w13', 'w2'):
                category = k['role']
            elif w13['launch']['start'] < k['launch']['start'] < w2['launch']['start'] and k['name'] in (
                    'elementwise_kernel', 'CatArrayBatchedCopy_vectorized', 'act_and_mul_kernel',
                    'per_token_group_quant_8bit_v2_kernel', '_tma_align_input_scale_kernel', 'silu_mul_quant_psum_kernel'):
                category = 'activation_quant_transform'
            elif k['name'].startswith('_build_rank_merged_expert_layo') or k['name'] == '_remap_rank_merged_rows_kernel':
                category = 'layout_pack' if k['launch']['start'] < w13['launch']['start'] else 'output_scatter'
            if category:
                known[category] += (k['end'] - k['start']) / 1e6
        assert known['activation_quant_transform'] > 0
        for a in apis[pid, f, m]:
            if 'Malloc' in a['name'] or 'Free' in a['name']:
                memory[a['name'] + ':return=' + str(a['ret'])] += 1
            if 'EventSynchronize' in a['name']:
                host_sync.append((a['end'] - a['start']) / 1e6)
        # Copy launches are ordered by source_rank_idx in the qualified native build.
        half_ready = [max(k['end'] for k in copies[a:a+4]) for a in (0, 4)]
        elapsed = dict(copy_end_to_layout=(first_layout-copy_ends[-1])/1e6,
                       layout_span=(last_layout-first_layout)/1e6,
                       layout_end_to_w13=(w13['start']-last_layout)/1e6,
                       copy_end_to_w13=(w13['start']-copy_ends[-1])/1e6,
                       all_lane_copy_completion_spread=(copy_ends[-1]-copy_ends[0])/1e6,
                       earliest_four_to_all_copies=(copy_ends[-1]-copy_ends[3])/1e6,
                       earlier_contiguous_half_to_all=(max(half_ready)-min(half_ready))/1e6,
                       layout_cpu_launch_relative_to_copy_end=(min(k['launch']['start'] for k in layout)-copy_ends[-1])/1e6)
        groups[f, modules[pid][m][2]].append(dict(gpu=w13['gpu'], source_rank=gpu_to_rank[w13['gpu']], active=active,
            tokens=embeds[pid][f][1], elapsed_ms=elapsed, known_kernel_ms=dict(known),
            memory_apis=dict(memory), host_event_sync_ms=host_sync,
            times=dict(w13_start=w13['start'], w13_end=w13['end'], w2_end=w2['end'],
                       input_ready=quant['end'] if quant else None, publish_end=publish['end'],
                       copy_ends=copy_ends, copy_ends_by_source=[k['end'] for k in copies], output_end=output['end'],
                       last_return_end=max(k['end'] for k in returns))))
    assert len(groups) == nf * 43
    samples = []
    for (f, layer), rows in sorted(groups.items()):
        assert len(rows) == 8 and len({r['gpu'] for r in rows}) == 8
        assert {r['source_rank'] for r in rows} == set(range(8))
        active = [r for r in rows if r['active']]
        assert active
        prefill_sources = {r['source_rank'] for r in rows if r['tokens'] > 32}
        for row in rows:
            ends = row['times']['copy_ends_by_source']
            data_ends = sorted(ends[s] for s in prefill_sources)
            both_halves_have_prefill = bool(prefill_sources & set(range(4))) and bool(prefill_sources & set(range(4,8)))
            row['elapsed_ms'].update(
                prefill_lane_copy_spread=(data_ends[-1]-data_ends[0])/1e6 if data_ends else None,
                half_prefill_sources_to_last=(data_ends[-1]-data_ends[(len(data_ends)-1)//2])/1e6 if data_ends else None,
                earlier_populated_half_to_all=row['elapsed_ms']['earlier_contiguous_half_to_all'] if both_halves_have_prefill else None)
        times = [r['times'] for r in rows]
        first_q = min(r['times']['input_ready'] for r in active)
        last_q = max(r['times']['input_ready'] for r in active)
        last_output = max(r['times']['output_end'] for r in active)
        global_ms = dict(input_ready_rank_spread=(last_q-first_q)/1e6,
            w13_start_rank_spread=(max(t['w13_start'] for t in times)-min(t['w13_start'] for t in times))/1e6,
            w2_end_rank_spread=(max(t['w2_end'] for t in times)-min(t['w2_end'] for t in times))/1e6,
            last_input_ready_to_last_active_output=(last_output-last_q)/1e6,
            last_w2_end_to_last_active_output=(last_output-max(t['w2_end'] for t in times))/1e6,
            last_return_end_to_last_active_output=(last_output-max(t['last_return_end'] for t in times))/1e6)
        samples.append(dict(frame=f, layer=layer, active_dp=len(active),
            total_tokens=sum(r['tokens'] for r in rows), elapsed_ms=global_ms, ranks=rows))
    def summarize(samples):
        ranks = [r for s in samples for r in s['ranks']]
        return dict(layers=len(samples), layer_rank_pairs=len(ranks),
            layer_elapsed_ms={k:stats(s['elapsed_ms'][k] for s in samples) for k in samples[0]['elapsed_ms']},
            rank_elapsed_ms={k:stats(r['elapsed_ms'][k] for r in ranks) for k in ranks[0]['elapsed_ms']},
            known_kernel_ms={k:stats(r['known_kernel_ms'].get(k,0) for r in ranks) for k in ranks[0]['known_kernel_ms']},
            memory_apis=dict(sum((Counter(r['memory_apis']) for r in ranks), Counter())),
            host_event_sync_ms=stats(v for r in ranks for v in r['host_event_sync_ms']))
    frames = [dict(index=f, tokens=sum(rs[f][1] for rs in embeds.values()),
                   active_dp=sum(rs[f][1] > 0 for rs in embeds.values()),
                   tokens_by_process={str(p):rs[f][1] for p,rs in embeds.items()}) for f in range(nf)]
    prefill = [s for s in samples if s['total_tokens'] > 32]
    decode = [s for s in samples if s['total_tokens'] <= 32]
    full = [s for s in prefill if all(r['tokens'] == 4096 for r in s['ranks'])]
    assert prefill
    result = dict(trace=str(path), trace_sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),
        scope='All complete request forwards, including last forward, matched by NVTX and runtime launch correlation; '
              '43 expert layers and eight ranks required for every forward. GPU IDs are Nsight IDs. '
              'Prefill/mixed means aggregate embedding tokens >32; final <=32-token output forwards are separate. '
              'This stage heuristic applies to these bounded one-output-token requests only.',
        elapsed_scope='Dependency/arrival intervals only, not pure kernel work or additive request costs. '
            'Half-wave readiness is an observed window, not a speedup prediction; partial-DP frames include empty lanes. '
            'Prefill-source metrics select source tokens >32; populated halves each contain at least one such source.',
        gpu_to_source_rank=gpu_to_rank,
        source_rank_mapping=mapping_evidence,
        known_work_scope='W13/W2, activation/quant, layout and scatter GPU durations only; '
            'excludes host blocking, protocol polling and dispatch/return/reduce residency. '
            'Classification uses CPU launch order because adjacent GPU timestamps can overlap by sub-microseconds; '
            'raw interval signs are retained, not clamped.',
        forwards=nf, frames=frames, capture_memory_apis=dict(all_memory), all=summarize(samples),
        prefill=summarize(prefill),
        steady=summarize([s for s in prefill if s['frame'] > 0]) if any(s['frame'] > 0 for s in prefill) else None,
        output_forwards=summarize(decode) if decode else None,
        full_chunk_all_dp=summarize(full) if full else None,
        by_active_dp={str(n):summarize([s for s in prefill if s['active_dp']==n])
                      for n in sorted({s['active_dp'] for s in prefill})}, samples=samples)
    db.close()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rank-map', type=Path, required=True,
                        help='Kernel device to source rank mapping independently matched to service metrics')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    value = json.dumps(analyze(args.trace, args.rank_map), separators=(',', ':')).encode()
    args.output.write_bytes(gzip.compress(value, mtime=0) if args.output.suffix == '.gz' else value)

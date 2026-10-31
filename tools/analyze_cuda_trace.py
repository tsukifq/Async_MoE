#!/usr/bin/env python3
"""Summarize the fixed eight-rank AgentX profiling captures.

GPU durations include waits and overlaps; they are not critical-path wall time.
Only common, closed forward intervals across all ranks are retained. These
cases use B1/B4 decode and prefills above 32 aggregate tokens, so embedding
NVTX shapes identify their stages. This heuristic is not a general scheduler
stage detector. Python/CPU durations are inclusive and must not be added.
"""
import ast
import bisect
import collections
import gzip
import json
import re
import sqlite3
from pathlib import Path

def analyze(path):
    c = sqlite3.connect(f'file:{Path(path).resolve()}?mode=ro', uri=True)
    strings = dict(c.execute('select id,value from StringIds'))
    embeds = collections.defaultdict(list)
    experts = collections.defaultdict(list)
    module_ranges = []
    for st, en, tid, txt in c.execute('SELECT n.start,n.end,n.globalTid,COALESCE(n.text,s.value) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end IS NOT NULL'):
        if not txt or not txt.startswith("{'Module':"):
            continue
        try:
            d = ast.literal_eval(txt)
        except (ValueError, SyntaxError):
            continue
        pid = tid // (1 << 24) * (1 << 24)
        if d.get('Module') == 'model.model.embed_tokens':
            embeds[pid].append((st, en, d['Inputs'][0][0]))
        if d.get('Module', '').endswith('.mlp.experts'):
            experts[pid].append((st, en))
        for suffix in ('.mlp.experts', '.mlp.shared_experts', '.self_attn'):
            if d.get('Module', '').endswith(suffix):
                module_ranges.append((pid, st, en, suffix))
    for x in embeds.values():
        x.sort()
    for x in experts.values():
        x.sort()
    starts = {pid: [x[0] for x in rows] for pid, rows in embeds.items()}
    estarts = {pid: [x[0] for x in rows] for pid, rows in experts.items()}
    if len(embeds) != 8:
        raise ValueError(f'Expected eight ranks, found {len(embeds)}')
    n = min(len(x) for x in embeds.values()) - 1
    if n <= 0:
        raise ValueError('No common closed forward intervals')
    stages = ['decode' if sum((rows[i][2] for rows in embeds.values())) <= 32 else 'prefill' for i in range(n)]
    frames = [{'stage': stages[i], 'input_tokens': sum((rows[i][2] for rows in embeds.values())),
               'active_dp_ranks': sum(rows[i][2] > 0 for rows in embeds.values()),
               'host_interval_ms': max(((rows[i + 1][0] - rows[i][0]) / 1000000.0 for rows in embeds.values()))} for i in range(n)]
    module_sums = collections.defaultdict(lambda: collections.defaultdict(float))
    api = {}
    api_sums = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    api_returns = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    frame_allocations = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0]))

    def frame(pid, t):
        x = starts.get(pid)
        if x is None:
            return -1
        i = bisect.bisect_right(x, t) - 1
        return i if 0 <= i < n else -1
    for pid, st, en, suffix in module_ranges:
        i = frame(pid, st)
        if i >= 0:
            module_sums[stages[i]][suffix] += (en - st) / 1000000.0
    for st, en, tid, corr, name, status in c.execute('select start,end,globalTid,correlationId,nameId,returnValue from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid = tid // (1 << 24) * (1 << 24)
        i = frame(pid, st)
        api[pid, corr] = (st, i)
        if i >= 0:
            v = api_sums[stages[i]][strings[name]]
            v[0] += 1
            v[1] += (en - st) / 1000000.0
            api_returns[stages[i]][strings[name]][status] += 1
            if strings[name] in ('cudaMalloc_v3020', 'cudaFree_v3020'):
                a = frame_allocations[i][strings[name]]
                a[0] += 1
                a[1] += (en - st) / 1000000.0
                a[2] += status != 0
    for i, values in frame_allocations.items():
        frames[i]['allocation_api_per_rank'] = {k: {'calls': v[0] / 8, 'ms': v[1] / 8,
            'failed_calls': v[2] / 8} for k, v in values.items()}
    sums = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    ranks = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(float)))
    grids = collections.defaultdict(collections.Counter)

    def category(name, expert):
        low = name.lower()
        if 'gemm' in low:
            return 'expert_gemm' if expert else 'other_gemm'
        if 'rank_merged' in low or 'merged_expert' in low:
            return 'rank_merge_layout_pack_scatter'
        if any((s in low for s in ['notify', 'dispatch', 'combine', 'lane_ready', 'release_lane', 'wait_lane', 'streaming'])):
            return 'ep_transport_or_wait'
        if any((s in low for s in ['silu', 'act_and_mul', 'quant', 'tma_align_input_scale', 'elementwise_kernel'])):
            return 'expert_activation_quant' if expert else 'other_activation_quant'
        if 'ep_gather' in low or 'ep_scatter' in low:
            return 'legacy_expert_pack'
        if 'attn' in low or 'flash_fwd' in low or 'gather_kv' in low:
            return 'attention'
        return 'other'
    for st, en, pid, dev, corr, short, full, gx, gy, gz in c.execute('select start,end,globalPid,deviceId,correlationId,shortName,demangledName,gridX,gridY,gridZ from CUPTI_ACTIVITY_KIND_KERNEL'):
        launch, i = api.get((pid, corr), (st, frame(pid, st)))
        if i < 0:
            continue
        rows = experts.get(pid, [])
        eidx = bisect.bisect_right(estarts.get(pid, []), launch) - 1
        expert = eidx >= 0 and launch < rows[eidx][1]
        name = strings[short]
        cat = category(name, expert)
        dur = (en - st) / 1000000.0
        v = sums[stages[i]][cat]
        v[0] += 1
        v[1] += dur
        ranks[stages[i]][dev][cat] += dur
        grids[stages[i], cat, name][gx, gy, gz] += 1
    result = {'file': str(path), 'closed_forward_count': n, 'frames': frames, 'stages': {}}
    for stage in sorted(set(stages)):
        count = stages.count(stage)
        norm = count * 8
        result['stages'][stage] = {
            'forward_count': count,
            'mean_host_interval_ms': sum(
                f['host_interval_ms'] for f in frames if f['stage'] == stage
            ) / count,
            'cpu_module_inclusive_ms_per_rank_forward': {
                k: round(v / norm, 6) for k, v in module_sums[stage].items()
            },
            'gpu_ms_per_rank_forward': {
                k: round(v[1] / norm, 6) for k, v in sums[stage].items()
            },
            'kernel_calls_per_rank_forward': {
                k: round(v[0] / norm, 3) for k, v in sums[stage].items()
            },
            'cuda_api': {
                k: {'calls_per_rank_forward': round(v[0] / norm, 3),
                    'ms_per_rank_forward': round(v[1] / norm, 6),
                    'return_value_counts': {str(status): count
                        for status, count in api_returns[stage][k].items()}}
                for k, v in api_sums[stage].items()
            },
            'gpu_by_rank_ms_per_forward': {
                str(dev): {k: round(v / count, 6) for k, v in cats.items()}
                for dev, cats in ranks[stage].items()
            },
            'kernel_grids': [
                {'category': cat, 'kernel': name, 'distinct_grids': len(vals),
                 'grids': [{'grid': list(g), 'calls': calls}
                           for g, calls in vals.most_common(8)]}
                for (s, cat, name), vals in grids.items() if s == stage
            ],
        }
    return result

def analyze_cpu(path):
    p = Path(path)
    x = json.load(gzip.open(p))
    ops = collections.defaultdict(lambda: [0, 0])
    py = collections.defaultdict(lambda: [0, 0])
    allocs = collections.defaultdict(lambda: [0, 0])
    quant = collections.Counter()
    batches = []
    for e in x['traceEvents']:
        if e.get('ph') != 'X':
            continue
        name = e.get('name', '')
        cat = e.get('cat')
        dur = e.get('dur', 0) / 1000
        if cat == 'cpu_op':
            v = ops[name]
            v[0] += 1
            v[1] += dur
            if name in ('aten::empty', 'aten::empty_strided'):
                inp = e.get('args', {}).get('Concrete Inputs', [''])[0]
                v = allocs[inp]
                v[0] += 1
                v[1] += dur
            if 'quant' in name:
                quant[str(e.get('args', {}).get('Input Dims'))] += 1
        if cat == 'python_function' and ('deepep_streaming.py' in name or 'deepep.py' in name or 'query' in name or ('record_stream' in name)):
            v = py[name]
            v[0] += 1
            v[1] += dur
        if cat == 'user_annotation' and name == 'scheduler.run_batch':
            batches.append({'start_us': e['ts'], 'duration_ms': dur})
    res = {'file': str(p), 'scope': 'inclusive CPU durations, overlapping Python call nesting; not additive', 'events': len(x['traceEvents']), 'scheduler_batches': batches, 'operators': dict(sorted(ops.items(), key=lambda z: -z[1][1])[:40]), 'streaming_python_functions': dict(sorted(py.items(), key=lambda z: -z[1][1])[:40]), 'allocation_shapes': dict(sorted(allocs.items(), key=lambda z: -z[1][1])[:30]), 'quant_input_shapes': dict(quant)}
    return res
def analyze_expert_pipeline(path):
    """Split H20 DeepSeek-V4 expert W13/W2 and local GPU pipeline intervals. Kernel roles use N/K/group-count template parameters. Only complete one-W13/one-W2/one-output-combine layer instances contribute elapsed intervals; decode may have unequal pair counts. First expert-associated GPU kernel and output combine/reduce define the endpoints; CPU preparation before the first kernel and node-level critical path are excluded."""
    c = sqlite3.connect(f'file:{Path(path).resolve()}?mode=ro', uri=True)
    strings = dict(c.execute('select id,value from StringIds'))
    emb = collections.defaultdict(list)
    mods = collections.defaultdict(list)
    for st, en, tid, txt in c.execute('SELECT n.start,n.end,n.globalTid,COALESCE(n.text,s.value) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end IS NOT NULL'):
        if not txt or not txt.startswith("{'Module':"):
            continue
        try:
            d = ast.literal_eval(txt)
        except (ValueError, SyntaxError):
            continue
        pid = tid // 2 ** 24 * 2 ** 24
        if d['Module'] == 'model.model.embed_tokens':
            emb[pid].append((st, d['Inputs'][0][0]))
        if d['Module'].endswith('.mlp.experts'):
            mods[pid].append((st, en, d['Module']))
    for rows in emb.values():
        rows.sort()
    for rows in mods.values():
        rows.sort()
    if len(emb) != 8:
        raise ValueError(f'Expected eight ranks, found {len(emb)}')
    n = min(map(len, emb.values())) - 1
    if n <= 0:
        raise ValueError('No common closed forward intervals')
    starts = {p: [v[0] for v in rows] for p, rows in emb.items()}
    ms = {p: [v[0] for v in rows] for p, rows in mods.items()}
    stage = ['decode' if sum((r[i][1] for r in emb.values())) <= 32 else 'prefill' for i in range(n)]
    api = {(tid // 2 ** 24 * 2 ** 24, co): st for st, tid, co in c.execute('select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME')}
    layers = collections.defaultdict(list)
    execs = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
    sig = collections.Counter()
    for st, en, pid, corr, short, full, stream in c.execute('select start,end,globalPid,correlationId,shortName,demangledName,streamId from CUPTI_ACTIVITY_KIND_KERNEL'):
        launch = api.get((pid, corr))
        if launch is None or pid not in ms:
            continue
        i = bisect.bisect_right(starts[pid], launch) - 1
        e = bisect.bisect_right(ms[pid], launch) - 1
        if not 0 <= i < n or e < 0 or launch >= mods[pid][e][1]:
            continue
        role = 'other'
        name = strings[short]
        d = strings[full]
        if 'sm90_fp8_gemm_1d2d_impl' in d:
            nums = [int(x) for x in re.findall('\\(unsigned int\\)\\s*(\\d+)', d)]
            if len(nums) >= 4 and nums[1] == 4096 and nums[3] == 32 and (nums[2] in (4096, 2048)):
                role = 'w13' if nums[2] == 4096 else 'w2'
                v = execs[stage[i]][role]
                v[0] += 1
                v[1] += (en - st) / 1000000.0
                sig[stage[i], role, d] += 1
        if name in ('combine', 'combine_streaming_reduce_impl'):
            role = 'output_combine'
        layers[pid, e, i].append({'start': st, 'end': en, 'role': role, 'name': name, 'stream': stream})
    result = {'path': str(path), 'scope': 'Observed GPU elapsed intervals, from first expert-associated kernel start to output combine/reduce completion, includes waiting and host submission gaps. Not isolated communication bandwidth or a node-level critical path.', 'stages': {}}
    for s in sorted(set(stage)):
        norm = 8 * stage.count(s)
        total = collections.Counter()
        perframe = collections.defaultdict(collections.Counter)
        framepairs = collections.Counter()
        complete = 0
        missing = collections.Counter()
        maxneg = []
        for (pid, e, i), ks in layers.items():
            if stage[i] != s:
                continue
            r = {role: [k for k in ks if k['role'] == role] for role in ('w13', 'w2', 'output_combine')}
            if any((len(r[role]) != 1 for role in r)):
                missing[str({role: len(v) for role, v in r.items()})] += 1
                continue
            a, b, z = (r[k][0] for k in ('w13', 'w2', 'output_combine'))
            first = min((k['start'] for k in ks))
            vals = {'before_w13': a['start'] - first, 'w13': a['end'] - a['start'], 'between_w13_w2': b['start'] - a['end'], 'w2': b['end'] - b['start'], 'after_w2_to_output': z['end'] - b['end'], 'total': z['end'] - first}
            if min(vals.values()) < 0:
                maxneg.append((mods[pid][e], vals))
                continue
            assert a['stream'] == b['stream']
            complete += 1
            framepairs[i] += 1
            for k, v in vals.items():
                total[k] += v / 1000000.0
                perframe[i][k] += v / 1000000.0
        result['stages'][s] = {'forward_count': stage.count(s), 'matched_layer_pairs': complete, 'matched_layer_pairs_per_rank_forward': complete / norm, 'missing_pair_patterns': dict(missing), 'negative_intervals': maxneg, 'gemm_gpu_exec_ms_per_rank_forward': {k: v[1] / norm for k, v in execs[s].items()}, 'gemm_calls_per_rank_forward': {k: v[0] / norm for k, v in execs[s].items()}, 'gpu_elapsed_ms_per_rank_forward_over_matched_pairs': {k: v / norm for k, v in total.items()}, 'gpu_elapsed_by_forward': [{'forward_index': i, 'matched_pairs': framepairs[i], 'ms_per_rank': {k: v / 8 for k, v in sums.items()}} for i, sums in sorted(perframe.items())], 'kernel_signatures': [{'role': role, 'signature': d, 'calls': count} for (st, role, d), count in sig.items() if st == s]}
    return result

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--expert-pipeline', action='store_true',
                        help='Split W13/W2 and local expert GPU elapsed intervals for H20 DeepSeek-V4')
    args = parser.parse_args()
    if args.expert_pipeline:
        result = analyze_expert_pipeline(args.trace)
    else:
        result = analyze_cpu(args.trace) if args.trace.name.endswith('.json.gz') else analyze(args.trace)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print('Wrote', args.output)

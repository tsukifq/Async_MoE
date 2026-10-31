#!/usr/bin/env python3
"""Split layout payload work in the eight archived complete H20 captures.

Use NVTX + runtime correlation; cross-check every row against the previous
complete-request analysis. Never report return/reduce residency as useful work.
"""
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


ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = ROOT / 'validation/agentx/2026-10-03/prefill-tail-traces'
STAGES = ('build_offsets', 'pack_x', 'pack_scales', 'weighted_scatter')


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def stats(values):
    values = sorted(values)
    return dict(n=len(values), mean=statistics.mean(values),
                p50=statistics.median(values), p95=values[int(.95 * (len(values)-1))],
                min=values[0], max=values[-1]) if values else None


def capture(number, provenance, index):
    reference_path = ARCHIVE / f'analysis/trace-{number:02}.json.gz'
    assert digest(reference_path) == index[str(reference_path.relative_to(ARCHIVE))]
    reference = json.loads(gzip.decompress(reference_path.read_bytes()))
    record = next(r for r in provenance['raw_traces']
                  if r['capture'] == number and r['path'].endswith('.sqlite'))
    path = ROOT / record['path']
    assert digest(path) == record['sha256'] == reference['trace_sha256']
    expected = {(s['frame'], s['layer'], r['gpu']): (s, r)
                for s in reference['samples'] for r in s['ranks']}
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    signatures = sorted({strings[name] for (name,) in db.execute(
        'select distinct demangledName from CUPTI_ACTIVITY_KIND_KERNEL')
        if 'combine_streaming_return_impl<' in strings[name]})
    assert len(signatures) == 1
    return_parameters = [int(n) for n in re.findall(r'\(int\)\s*(\d+)', signatures[0])]
    assert return_parameters[:8] == [2, 4, 8, 4096, 4096, 256, 6, 17]
    modules, embeds = defaultdict(list), defaultdict(list)
    for a, b, tid, text in db.execute(
            'select n.start,n.end,n.globalTid,coalesce(n.text,s.value) '
            'from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null'):
        if not text or not text.startswith("{'Module':"):
            continue
        value = ast.literal_eval(text)
        pid = tid // 2**24 * 2**24
        if value['Module'] == 'model.model.embed_tokens':
            embeds[pid].append(a)
        if value['Module'].endswith('.mlp.experts'):
            modules[pid].append((a, b, value['Module']))
    for values in (*modules.values(), *embeds.values()):
        values.sort()
    starts = {p: [r[0] for r in values] for p, values in modules.items()}
    launches = {}
    for a, tid, corr in db.execute('select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid = tid // 2**24 * 2**24
        if pid not in starts:
            continue
        m = bisect_right(starts[pid], a) - 1
        f = bisect_right(embeds[pid], a) - 1
        if m >= 0 and f >= 0 and a < modules[pid][m][1]:
            launches[pid, corr] = (f, modules[pid][m][2], a)
    groups = defaultdict(list)
    for row in db.execute('select start,end,globalPid,deviceId,correlationId,shortName,'
                          'gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,'
                          'staticSharedMemory,dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL'):
        a, b, pid, gpu, corr, name, *configuration = row
        loc = launches.get((pid, corr))
        if loc is not None:
            f, layer, launch = loc
            groups[f, layer, gpu].append(dict(start=a, end=b, launch=launch,
                                              name=strings[name], configuration=configuration))
    assert groups.keys() == expected.keys()
    records, configurations = [], defaultdict(Counter)
    for key, kernels in sorted(groups.items()):
        s, r = expected[key]
        w13 = [k for k in kernels if k['start'] == r['times']['w13_start']]
        w2 = [k for k in kernels if k['end'] == r['times']['w2_end']]
        assert len(w13) == len(w2) == 1
        work, counts = {}, Counter()
        for k in kernels:
            stage = None
            if k['name'].startswith('_build_rank_merged_expert_layo'):
                stage = 'build_offsets'
            elif k['name'] == '_remap_rank_merged_rows_kernel':
                if k['launch'] < w13[0]['launch']:
                    stage = {1: 'pack_scales', 16: 'pack_x'}[k['configuration'][1]]
                else:
                    assert k['launch'] > w2[0]['launch']
                    stage = 'weighted_scatter'
            elif k['name'] in ('combine_streaming_return_impl', 'combine_streaming_reduce_impl'):
                stage = 'return' if k['name'].endswith('return_impl') else 'reduce'
            if stage is not None:
                counts[stage] += 1
                configurations[stage][tuple(k['configuration'])] += 1
                if stage in STAGES:
                    work[stage] = (k['end']-k['start']) / 1e6
        assert counts == Counter({'build_offsets': 1, 'pack_x': 1, 'pack_scales': 1,
                                  'weighted_scatter': 1, 'return': 8, 'reduce': 1})
        assert abs(sum(work[k] for k in STAGES[:3]) - r['known_kernel_ms']['layout_pack']) < 1e-9
        assert abs(work['weighted_scatter'] - r['known_kernel_ms']['output_scatter']) < 1e-9
        tokens = [v['tokens'] for v in s['ranks']]
        records.append(dict(capture=number, frame=key[0], layer=key[1], gpu=key[2],
                            total_tokens=sum(tokens), source_tokens=tokens,
                            work_ms=work))
    db.close()
    return records, dict(capture=number, sqlite=record, reference_sha256=digest(reference_path),
                        return_signature=signatures[0],
                        matched_layer_rank_pairs=len(records),
                        kernel_configurations={stage: [dict(configuration=list(c), count=n)
                                                       for c, n in sorted(values.items())]
                                               for stage, values in sorted(configurations.items())})


def summarize(rows):
    return dict(layer_rank_pairs=len(rows),
                work_ms={k: stats(r['work_ms'][k] for r in rows) for k in STAGES},
                layout_plus_scatter_ms=stats(sum(r['work_ms'].values()) for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    provenance = json.loads((ARCHIVE / 'provenance.json').read_text())
    index = {r['path']: r['sha256'] for r in json.loads((ARCHIVE / 'artifact-index.json').read_text())['files']}
    assert digest(ARCHIVE / 'provenance.json') == index['provenance.json']
    rows, evidence = [], []
    for number in range(1, 9):
        records, source = capture(number, provenance, index)
        rows.extend(records)
        evidence.append(source)
        print(f'capture {number}: {len(records)} complete layer/rank matches', flush=True)
    steady = [r for r in rows if r['frame'] > 0 and r['total_tokens'] > 32]
    cases = {'medium_b1': (1, 2), 'long_b1': (3, 4), 'medium_b8': (5, 6), 'mixed_b8': (7, 8)}
    regimes = dict(single_source_4096=[r for r in steady if sorted(r['source_tokens']) == [0]*7+[4096]],
                   all_eight_sources_4096=[r for r in steady if r['source_tokens'] == [4096]*8])
    hidden, topk, ranks, tokens, experts, alignment = 4096, 6, 8, 4096, 32, 128
    lane_capacity = (tokens * topk + (experts-1)*(alignment-1) + alignment-1) // alignment * alignment
    source_paths = [
        'third_party/sglang/python/sglang/srt/layers/moe/deepep_streaming.py',
        'third_party/sglang/python/sglang/srt/layers/moe/deepep_streaming_kernels.py',
        'third_party/DeepEP/csrc/elastic/buffer.hpp',
        'third_party/DeepEP/csrc/kernels/elastic/combine.hpp',
        'third_party/DeepEP/deep_ep/include/deep_ep/impls/combine_streaming.cuh',
        'third_party/DeepEP/deep_ep/include/deep_ep/impls/combine_utils.cuh',
        'third_party/DeepEP/deep_ep/include/deep_ep/impls/dispatch_streaming_copy.cuh',
        'third_party/DeepEP/deep_ep/include/deep_ep/common/comm.cuh',
    ]
    result = dict(scope='Existing complete-request diagnostic captures only; no runtime change or new performance run. '
                  'Work is GPU duration of four non-polling transform kernels; no host waits, protocol residency, '
                  'return/reduce duration, dependency intervals or end-to-end speedup attribution. '
                  'Small expert-psum contiguous metadata copy is outside this four-kernel subtotal.',
                  inspected_source_sha256={p: digest(ROOT / p) for p in source_paths},
                  capture_submodule_commits={k: provenance[k] for k in ('sglang_commit', 'deepep_commit')},
                  configuration_fields=['gridX', 'gridY', 'gridZ', 'blockX', 'blockY', 'blockZ',
                                        'registersPerThread', 'staticSharedMemory', 'dynamicSharedMemory'],
                  total_matched_layer_rank_pairs=len(rows),
                  selection='Steady: frame > 0, aggregate tokens >32; full-chunk regimes additionally select exact source token shapes.',
                  cases={name: summarize([r for r in steady if r['capture'] in ids]) for name, ids in cases.items()},
                  regimes={name: summarize(selected) for name, selected in regimes.items()},
                  logical_bytes=dict(assumption='Six valid routed experts per token, H=4096, FP8 X, FP32 scales per128, '
                                     'BF16 output. Logical local payload traffic only; not measured HBM or NVLink traffic. '
                                     'Savings omit small added row-map traffic. Capacity is per scratch slot, not observed peak savings.',
                                     output_roundtrip_removed_per_source_4096=2*tokens*topk*hidden*2,
                                     output_roundtrip_removed_all_sources_4096=2*ranks*tokens*topk*hidden*2,
                                     input_roundtrip_removed_all_sources_4096=2*ranks*tokens*topk*(hidden+hidden//128*4),
                                     lane_capacity_rows=lane_capacity,
                                     lane_output_capacity_per_gpu_per_slot=ranks*lane_capacity*hidden*2,
                                     int32_row_map_capacity_per_gpu_per_slot=ranks*lane_capacity*4),
                  provenance=evidence)
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()

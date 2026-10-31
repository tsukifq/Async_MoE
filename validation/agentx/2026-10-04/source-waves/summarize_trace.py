#!/usr/bin/env python3
"""Recompute overlap summaries from the archived native-kernel rows."""
import gzip
import json
from pathlib import Path
import statistics
import sys

BASE = Path(__file__).resolve().parent


def analyze():
    mapping = json.loads((BASE / 'populated-summary.json').read_text())
    result = {}
    for wave in (8, 2):
        rows = json.loads(gzip.decompress((BASE / f'traces/wave{wave}/extended.json.gz').read_bytes()))
        full = [r for r in rows['rows'] if rows['frame_tokens'][str(r['frame'])] == 32768]
        assert len(full) == 344
        unions, gaps, windows = [], [], []
        for r in full:
            intervals = sorted((g[k + '_start'], g[k + '_end']) for g in r['groups'] for k in ('w13', 'w2'))
            stop, total = 0, 0
            for a, b in intervals:
                total += max(0, b - max(a, stop))
                stop = max(stop, b)
            unions.append(total / 1e6)
            gaps.extend((g['w2_start'] - g['w13_end']) / 1e6 for g in r['groups'])
            pair_ready = [max(r['copy_ends_by_source'][i:i + 2]) for i in range(0, 8, 2)]
            windows.append((max(pair_ready) - min(pair_ready)) / 1e6)
        gpu_to_rank = {int(k): v for k, v in mapping[str(wave)]['gpu_to_source_rank'].items()}
        frames = {}
        for r in rows['rows']:
            frames.setdefault(r['frame'], {})[gpu_to_rank[r['gpu']]] = r['tokens']
        early, total = 0, 0
        for r in rows['rows']:
            tokens = frames[r['frame']]
            assert len(tokens) == 8
            active = {rank for rank, count in tokens.items() if count > 32}
            if not active:
                continue
            first = min(g['w13_start'] for g in r['groups']
                        if active & set(range(g['group'] * wave, (g['group'] + 1) * wave)))
            last = max(r['copy_ends_by_source'][i] for i in active)
            early += last - first > 1000
            total += 1
        result[wave] = dict(full_chunk_samples=len(full),
            kernel_mean_ms={k: statistics.mean(r['known_kernel_ms'][k] for r in full)
                            for k in full[0]['known_kernel_ms']},
            gemm_union_ms=statistics.mean(unions), w13_end_to_w2_start_ms=statistics.mean(gaps),
            first_pair_to_all_copy_ms=statistics.mean(windows),
            prefill_populated_early_w13=early, prefill_layer_rank_pairs=total,
            full_early_return=sum(r['first_return_lead_before_last_w2_ms'] > .001 for r in full),
            full_early_source_output=sum(r['source_output_lead_before_local_returns_ms'] > .001 for r in full))
    return result


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(analyze(), indent=2) + '\n')

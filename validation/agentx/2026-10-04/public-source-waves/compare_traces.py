"""Use the intersection of complete all-eight-DP 4096-token capture frames."""
import gzip,json,statistics,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
traces={arm:json.loads(gzip.decompress((BASE/f'traces/{arm}/analysis.json.gz').read_bytes())) for arm in ('public','asyncep')}
full={a:set(t['full_chunk_all_dp']['frames']) for a,t in traces.items()}
common=sorted(set.intersection(*full.values()));assert common
out=dict(scope='Diagnostic only; common forward indices with 8 DP × 4096 tokens. Per-expert routes are not verified identical. No protocol residency or waiting is counted as kernel work.',common_full_frames=common,arms={})
for arm,t in traces.items():
    rows=[r for r in t['rows'] if r['frame'] in common]
    assert len(rows)==344*len(common)
    assert all(r['total_tokens']==32768 and r['tokens']==4096 for r in rows)
    assert all(s['grid']==[78,1,1] for s in t['kernel_signatures'] if s['role'] in ('w13','w2'))
    result=dict(layer_rank_pairs=len(rows),frames=common,known_kernel_ms={k:dict(mean=statistics.mean(r['known_kernel_ms'].get(k,0) for r in rows)) for k in sorted({k for r in rows for k in r['known_kernel_ms']})},kernel_counts={k:dict(mean=statistics.mean(r['kernel_counts'].get(k,0) for r in rows)) for k in sorted({k for r in rows for k in r['kernel_counts']})},gemm_union_ms=dict(mean=statistics.mean(r['gemm_union_ms'] for r in rows)),payload_union_ms=dict(mean=statistics.mean(r['payload_union_ms'] for r in rows)))
    result['detail_ms']={k:dict(mean=statistics.mean(r['detail_ms'].get(k,0) for r in rows)) for k in sorted({k for r in rows for k in r['detail_ms']})}
    result['detail_counts']={k:dict(mean=statistics.mean(r['detail_counts'].get(k,0) for r in rows)) for k in sorted({k for r in rows for k in r['detail_counts']})}
    if arm=='asyncep':
        for key in ('early_w13','early_return','early_source_output'):result[key]=sum(r[key] for r in rows)
    out['arms'][arm]=result
Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n')

"""Exact request-local conservation; mixed/foreign GPU intervals stay excluded."""
from collections import defaultdict
import json
import math
from pathlib import Path

from benchmarks.prefill_e2e.analysis import cell_metrics


def native_metrics(service_dir, client_dir, workload, rules, *, forward_floor=-1):
    result = cell_metrics(client_dir, workload.requests, workload.window, rules)
    rows = [json.loads(s) for s in (Path(client_dir)/'requests.jsonl').read_text().splitlines()]
    start, end = workload.window
    selected = {r['id'] for r in rows if start <= r['sequence'] < end}
    all_ids = {r['id'] for r in rows}
    completed = [r for r in rows if r['id'] in selected and r['status'] == 'COMPLETED']
    groups = defaultdict(dict)
    for path in (Path(service_dir)/'forwards').glob('*.jsonl'):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r['forward'] <= forward_floor:
                continue
            if r['dp'] in groups[r['forward']]:
                raise ValueError('duplicate native timer rank')
            groups[r['forward']][r['dp']] = r
    kept, mixed = [], []
    total_tokens = 0
    all_native_tokens = 0
    per_dp_ms = [0.]*8
    for forward, ranks in sorted(groups.items()):
        rids = {rid for r in ranks.values() for rid in r['rids']}
        if not rids.intersection(all_ids):
            continue
        if set(ranks) != set(range(8)):
            raise ValueError('native timers require all8 ranks')
        if len({tuple(r['global_tokens']) for r in ranks.values()}) != 1:
            raise ValueError('all8 global token vector mismatch')
        if any(not math.isfinite(r['gpu_ms']) or r['gpu_ms'] < 0 for r in ranks.values()):
            raise ValueError('native GPU duration invalid')
        n = [ranks[d]['global_tokens'][d] if ranks[d]['mode'] in ('EXTEND', 'MIXED') else 0 for d in range(8)]
        if not sum(n):
            continue
        # The native forward can straddle the window boundary. Do not divide
        # its shared GPU duration proportionally between unrelated requests.
        # Conservation is request-local and separate from timing eligibility.
        # A foreign/health request elsewhere in this forward must still exclude
        # its whole GPU interval below, without hiding the workload's own rows.
        for d in range(8):
            row=ranks[d]
            if row['mode'] not in ('EXTEND','MIXED'):
                continue
            lengths=row.get('extend_lens')
            if (lengths is None or len(lengths)!=len(row['rids']) or
                    any(type(v) is not int or v<0 for v in lengths) or sum(lengths)!=n[d]):
                raise ValueError('request extend lengths do not match local DP token count')
            all_native_tokens += sum(length for rid,length in zip(row['rids'],lengths) if rid in all_ids)
        if not rids <= selected:
            mixed.append(forward)
            continue
        kept.append(dict(forward=forward, gpu_ms=max(r['gpu_ms'] for r in ranks.values()), tokens=sum(n)))
        total_tokens += sum(n)
        for d in range(8):
            if n[d]:
                per_dp_ms[d] += ranks[d]['gpu_ms']
    expected_all = sum(r['prompt_tokens']-(r.get('cached_tokens') or 0) for r in rows if r['status'] == 'COMPLETED')
    aborted = json.loads((Path(client_dir)/'client-summary.json').read_text()).get('saturated_abort', False)
    if not aborted and all_native_tokens != expected_all:
        raise ValueError(f'native workload token conservation: {all_native_tokens} != {expected_all}')
    if result['valid'] and not total_tokens:
        raise ValueError('no wholly window-attributable native GPU interval')
    elapsed = max((r['finished_s'] for r in completed), default=0)-min((r['sent_s'] for r in completed), default=0)
    result['native_GPU'] = dict(GPU_ms_per_1k_uncached=1000*sum(r['gpu_ms'] for r in kept)/total_tokens if total_tokens else None,
        wholly_window_forwards=len(kept), retained_uncached_tokens=total_tokens, excluded_boundary_forwards=len(mixed),
        forward_ids=[r['forward'] for r in kept], all_workload_token_conservation=all_native_tokens == expected_all,
        expected_all=expected_all, captured_all=all_native_tokens,
        per_DP_busy_fraction={str(d):per_dp_ms[d]/(elapsed*1000) if elapsed > 0 else None for d in range(8)},
        busy_denominator_seconds=elapsed,
        scope='All8 native DeviceTimer; max-rank time once per complete forward; entire forward must contain only measurement-window request IDs. Busy=sum active native DP durations/window first send through last completion.')
    return result


def last_forward(directory):
    values = []
    for path in (Path(directory)/'forwards').glob('*.jsonl'):
        for line in path.read_text().splitlines():
            values.append(json.loads(line)['forward'])
    return max(values, default=-1)

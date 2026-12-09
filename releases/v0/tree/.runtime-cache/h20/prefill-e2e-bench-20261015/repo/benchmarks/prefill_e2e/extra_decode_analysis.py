"""All-eight-forward accounting; never subtract decode as a counterfactual."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import re

import numpy as np


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def local_kind(row):
    if not row['rids']:
        return 'idle', [], []
    if row['mode'] == 'DECODE':
        return 'decode', [], row['rids']
    if row['mode'] not in ('EXTEND', 'MIXED'):
        return 'unknown', [], []
    if row['mode'] == 'MIXED' and 'decoding_rids' not in row:
        return 'unknown', [], []
    decode = row.get('decoding_rids', [])
    prefill = [rid for rid in row['rids'] if rid not in decode]
    return ('mixed' if decode and prefill else 'decode' if decode else 'prefill'), prefill, decode


def forward_kind(ranks):
    kinds = {local_kind(row)[0] for row in ranks.values()} - {'idle'}
    if not kinds:
        return 'idle'
    if 'unknown' in kinds:
        return 'unknown'
    if 'mixed' in kinds:
        return 'local_mixed'
    return 'global_mixed' if len(kinds) > 1 else next(iter(kinds))


def accounting(service, ids, measured=None, *, floor=-1, ceiling=None,
               entry_ns=None, require_metadata=False):
    ids, measured = set(ids), set(measured if measured is not None else ids)
    groups = defaultdict(dict)
    files = {}
    for path in sorted((Path(service)/'forwards').glob('*.jsonl')):
        data = path.read_bytes()
        files[str(path)] = hashlib.sha256(data).hexdigest()
        for line in data.splitlines():
            row = json.loads(line)
            if row['forward'] <= floor or (ceiling is not None and row['forward'] > ceiling):
                continue
            if row['dp'] in groups[row['forward']]:
                raise ValueError('duplicate rank/forward')
            groups[row['forward']][row['dp']] = row
    totals = defaultdict(lambda: dict(forwards=0, gpu_ms=0., tokens=0))
    selected = defaultdict(lambda: dict(forwards=0, gpu_ms=0., tokens=0))
    requests = defaultdict(lambda: dict(prefill_chunks=0, prefill_tokens=0, decode_submissions=0, final_outputs=0))
    excluded, unknown, detail = [], [], []
    for number, ranks in sorted(groups.items()):
        rids = {rid for row in ranks.values() for rid in row['rids']}
        if not rids.intersection(ids):
            continue
        if entry_ns is not None:
            active = [r['run_batch_entry_ns'] for r in ranks.values() if set(r['rids']) & ids]
            if max(active) < entry_ns[0] or min(active) > entry_ns[1]:
                continue
        if set(ranks) != set(range(8)):
            raise ValueError(f'incomplete all8 forward {number}')
        vectors = {tuple(row['global_tokens']) for row in ranks.values()}
        if len(vectors) != 1:
            raise ValueError('global token vector mismatch')
        kind = forward_kind(ranks)
        if kind == 'unknown':
            unknown.append(number)
        ms = max(row['gpu_ms'] for row in ranks.values())
        if not math.isfinite(ms) or ms < 0:
            raise ValueError('invalid GPU duration')
        tokens = 0
        for row in ranks.values():
            _, prefill, decode = local_kind(row)
            if require_metadata and row['rids'] and not all(k in row for k in (
                    'decoding_rids', 'intermediate_rid', 'output_budgets')):
                raise ValueError('missing protocol metadata')
            lengths = dict(zip(row['rids'], row.get('extend_lens') or [])) if prefill else {}
            if prefill and (len(lengths) != len(row['rids']) or any(r not in lengths for r in prefill)):
                raise ValueError('missing per-request prefill length')
            for rid in prefill:
                if rid not in ids:
                    continue
                value = requests[rid]
                value['prefill_chunks'] += 1
                value['prefill_tokens'] += lengths[rid]
                tokens += lengths[rid]
                if 'intermediate_rid' in row and rid != row['intermediate_rid']:
                    value['final_outputs'] += 1
            for rid in decode:
                if rid in ids:
                    requests[rid]['decode_submissions'] += 1
        totals[kind]['forwards'] += 1
        totals[kind]['gpu_ms'] += ms
        totals[kind]['tokens'] += tokens
        if rids <= measured:
            selected[kind]['forwards'] += 1
            selected[kind]['gpu_ms'] += ms
            selected[kind]['tokens'] += tokens
        else:
            excluded.append(number)
        detail.append(dict(forward=number, kind=kind, gpu_ms=ms, new_tokens=tokens,
                           wholly_window=rids <= measured))
    if require_metadata and unknown:
        raise ValueError('unknown forward classification')
    def finish(values):
        return {k:dict(v, GPU_ms_per_1k_new_tokens=1000*v['gpu_ms']/v['tokens'] if v['tokens'] else None)
                for k,v in values.items()}
    selected_tokens=sum(v['tokens'] for v in selected.values())
    selected_ms=sum(v['gpu_ms'] for v in selected.values())
    return dict(all_work=finish(totals), wholly_window=finish(selected),
        all_GPU_ms=sum(v['gpu_ms'] for v in totals.values()),
        wholly_window_GPU_ms=sum(v['gpu_ms'] for v in selected.values()),
        wholly_window_all_GPU_ms_per_1k_new_tokens=1000*selected_ms/selected_tokens if selected_tokens else None,
        excluded_boundary_or_foreign=excluded, unknown_forwards=unknown,
        per_request=dict(requests), forward_detail=detail, source_SHA256=files,
        forward_floor=floor, forward_ceiling=ceiling, run_batch_entry_bounds_ns=entry_ns,
        caveat='max-rank once per all8 forward; intervals may overlap other work; no decode subtraction or proportional allocation')


def distribution(values):
    values = list(values)
    if not values:
        return dict(n=0)
    return dict(n=len(values), mean=statistics.mean(values),
        GM=math.exp(statistics.mean(math.log(v) for v in values)) if all(v>0 for v in values) else None,
        **{f'p{q}':float(np.quantile(values,q/100)) for q in (50,95,99)})


def request_summary(client, window):
    rows = [r for r in read_rows(Path(client)/'requests.jsonl') if window[0] <= r['sequence'] < window[1]]
    done = [r for r in rows if r['status']=='COMPLETED']
    summary = json.loads((Path(client)/'client-summary.json').read_text())
    sent = [r['sent_s'] for r in rows if 'sent_s' in r]
    finished = [r['finished_s'] for r in done]
    first_due = min((r['planned_s'] for r in rows), default=0)
    duration = max(finished, default=first_due)-first_due
    last_send = max(sent, default=0)
    return dict(requests=len(rows), completed=len(done), statuses=dict(Counter(r['status'] for r in rows)),
        finished_minus_sent=distribution(r['finished_s']-r['sent_s'] for r in done),
        planned_to_finish=distribution(r['finished_s']-r['planned_s'] for r in done),
        held_seconds=distribution(r.get('held_seconds',0) for r in rows),
        held_fraction=sum(bool(r.get('held')) for r in rows)/len(rows),
        actual_sent_RPS=(len(sent)-1)/(max(sent)-min(sent)) if len(sent)>1 else None,
        completion_RPS_wall=len(done)/duration if duration>0 else None,
        completion_wall_denominator_s=duration,
        drain_after_last_send_s=max(finished,default=last_send)-last_send,
        capacity_abort=summary['saturated_abort'],
        valid_arrival=(len(done)==len(rows) and not summary['saturated_abort'] and
                       sum(bool(r.get('held')) for r in rows)/len(rows)<=.01),
        hit_rate=sum(r.get('cached_tokens') or 0 for r in done)/sum(r['prompt_tokens'] for r in done) if done else None)


def compare(base, candidate):
    for key in ('window','rps','process_SHA256','measurement_ID_SHA256'):
        if key in base or key in candidate:
            if base.get(key)!=candidate.get(key):
                raise ValueError('paired cells have different '+key)
    if not (base['request_summary']['valid_arrival'] and candidate['request_summary']['valid_arrival']):
        valid = False
    else:
        valid = True
    a,b=base['request_summary'],candidate['request_summary']
    complete=(a.get('completed')==a.get('requests') and b.get('completed')==b.get('requests')
              and a.get('requests')==b.get('requests'))
    def ratios(key):
        left,right=a[key],b[key]
        return {field:right.get(field)/left[field] if complete and left.get(field) else None
                for field in ('GM','mean','p50','p95','p99')}
    return dict(valid_arrival=valid and complete, all_window_requests=complete,
        latency=ratios('finished_minus_sent'), planned_to_finish=ratios('planned_to_finish'),
        hit_rate=dict(P0=a['hit_rate'],L2=b['hit_rate']),
        caveat='整栈配对；不筛除held或不同缓存请求。无效到达点仅为边界观测。')


def swa_observation(service, client, window, phase):
    """Pressure is a conjunction; occupancy or BlockRemoved alone proves no harm."""
    rows=[r for r in read_rows(Path(client)/'requests.jsonl')
          if window[0]<=r['sequence']<window[1] and r['status']=='COMPLETED']
    quarters=[]
    for part in np.array_split(np.array(rows,dtype=object),4):
        prompt=sum(r['prompt_tokens']for r in part)
        quarters.append(dict(n=len(part),hit=sum(r.get('cached_tokens')or 0 for r in part)/prompt if prompt else None))
    gauges=defaultdict(lambda:defaultdict(list))
    path=Path(service)/'kv-metrics.jsonl'
    if path.exists():
        for sample in read_rows(path):
            if sample['phase']!=phase:continue
            for metric in sample['metrics']:
                key=metric['key']
                rank=re.search(r'dp_rank="(\d+)"',key)
                name=key.split('{',1)[0].split(':',1)[-1]
                if rank and name.startswith('swa_'):
                    gauges[rank[1]][name].append(metric['value'])
    per_dp={rank:{name:dict(samples=len(v),minimum=min(v),maximum=max(v))
                 for name,v in values.items()} for rank,values in gauges.items()}
    low_free=any(v.get('swa_available_tokens',{}).get('minimum',math.inf)<=256*8
                 for v in per_dp.values())
    decline=(quarters[0]['hit']-quarters[-1]['hit'] if quarters[0]['hit']is not None and quarters[-1]['hit']is not None else None)
    return dict(quarters=quarters,per_DP_SWA_gauges=per_dp,hit_decline=decline,
        low_free_observed=low_free,capacity_pressure_reproduced=low_free and decline is not None and decline>=.05,
        trigger_definition='first-minus-last window-quarter hit >=5 percentage points AND sampled SWA free <=2048 tokens on a rank; same threshold on both arms; capacity diagnostic only',
        unobservable='Native events/counters cannot independently identify every SWA tombstone; occupancy does not prove harmful eviction.')

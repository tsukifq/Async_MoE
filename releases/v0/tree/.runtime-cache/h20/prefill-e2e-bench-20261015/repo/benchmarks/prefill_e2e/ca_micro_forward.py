"""Frozen closed-loop shapes and exact request-to-native-forward accounting."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from benchmarks.prefill_e2e.ca_direct import latencies


def shapes():
    return [dict(name=f'c{context}-n{new}-dp{active}', context=context, new=new,
                 ranks=list(range(active)))
            for context in (32768, 98304)
            for active, sizes in ((1, (128, 512, 1024, 2048)), (8, (128,)))
            for new in sizes]


def suffix(shape, trial, rank, *, phase):
    # Disjoint leading tokens ensure no earlier suffix becomes a cached parent.
    index = shapes().index(shape)
    first = 1000 + index * 2000 + (0 if phase == 'timing' else 1000) + trial * 8 + rank
    rng = random.Random(first)
    return [first] + [rng.randrange(30000, 120000) for _ in range(shape['new'] - 1)]


def prefix_receipt(tokens):
    return dict(tokens=len(tokens), SHA256=hashlib.sha256(
        json.dumps(tokens, separators=(',', ':')).encode()).hexdigest())


def native_rows(directory, request_rows):
    """Count each complete all-eight forward once; never apportion shared time."""
    wanted = {r['rid']: r for r in request_rows}
    if len(wanted) != len(request_rows):
        raise ValueError('duplicate micro request')
    groups = defaultdict(dict)
    for path in (Path(directory) / 'forwards').glob('*.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['dp'] in groups[row['forward']]:
                raise ValueError('duplicate forward rank')
            groups[row['forward']][row['dp']] = row
    out, accounted = [], defaultdict(int)
    for forward, ranks in sorted(groups.items()):
        rids = {rid for row in ranks.values() for rid in row['rids']}
        if not rids.intersection(wanted):
            continue
        if set(ranks) != set(range(8)):
            raise ValueError('micro timer ranks incomplete')
        if not rids <= wanted.keys():
            raise ValueError('foreign request mixed into micro forward')
        vectors = {tuple(r['global_tokens']) for r in ranks.values()}
        if len(vectors) != 1:
            raise ValueError('inconsistent all-eight token vector')
        vector = next(iter(vectors))
        prefill_tokens, decode_tokens = 0, 0
        for row in ranks.values():
            mode = row['mode']
            if mode in ('EXTEND', 'MIXED'):
                lengths = row['extend_lens'] if row['extend_lens'] is not None else []
                if len(lengths) != len(row['rids']) or sum(lengths) != vector[row['dp']]:
                    raise ValueError('missing per-request extend lengths')
                for rid, length in zip(row['rids'], lengths):
                    accounted[rid] += length
                prefill_tokens += sum(lengths)
            elif mode == 'DECODE':
                # Overlap may submit one unused decode despite max_new_tokens=1.
                # extend_lens is stale here; it must never enter prefill accounting.
                if len(row['rids']) != vector[row['dp']]:
                    raise ValueError('decode token count differs from request count')
                decode_tokens += len(row['rids'])
            elif mode != 'IDLE' or row['rids'] or vector[row['dp']]:
                raise ValueError('unqualified micro forward mode')
        phase = ('mixed_prefill_decode' if prefill_tokens and decode_tokens else
                 'prefill' if prefill_tokens else 'decode')
        labels = {wanted[r]['shape'] for r in rids}
        if len(labels) != 1:
            raise ValueError('different closed-loop shapes co-batched')
        out.append(dict(forward=forward, shape=labels.pop(), rids=sorted(rids),
                        global_tokens=list(vector), active_DPs=sum(n > 0 for n in vector),
                        tokens=sum(vector), prefill_tokens=prefill_tokens, decode_tokens=decode_tokens,
                        phase=phase, gpu_ms=max(r['gpu_ms'] for r in ranks.values()),
                        per_rank_gpu_ms={str(d): r['gpu_ms'] for d, r in ranks.items()}))
    expected = {rid: r['prompt_tokens'] - r['cached_tokens'] for rid, r in wanted.items()}
    if dict(accounted) != expected:
        raise ValueError('micro request token conservation incomplete')
    return out


def summarize(request_rows, forwards):
    by_shape = {}
    for shape in shapes():
        name = shape['name']
        requests = [r for r in request_rows if r['shape'] == name]
        all_forwards = [f for f in forwards if f['shape'] == name]
        fs = [f for f in all_forwards if f['phase'] == 'prefill']
        if not requests:
            continue
        if any(r['cached_tokens'] != shape['context'] for r in requests):
            raise ValueError('micro prefix did not hit exactly')
        by_shape[name] = dict(shape=shape, requests=len(requests),
            trials=len({r['trial'] for r in requests}), forwards=len(fs),
            latency_seconds=latencies(r['finished_s'] - r['sent_s'] for r in requests),
            forward_gpu_ms=latencies(f['gpu_ms'] for f in fs),
            additional_decode_gpu_ms=latencies(f['gpu_ms'] for f in all_forwards if f['phase'] == 'decode'),
            mixed_prefill_decode_gpu_ms=latencies(f['gpu_ms'] for f in all_forwards if f['phase'] == 'mixed_prefill_decode'),
            phase_forward_counts={phase: sum(f['phase'] == phase for f in all_forwards)
                                  for phase in ('prefill','decode','mixed_prefill_decode')},
            actual_active_DP_histogram={str(d): sum(f['active_DPs'] == d for f in fs)
                                       for d in range(1, 9)},
            gpu_ms_by_actual_active_DPs={str(d): latencies(f['gpu_ms'] for f in fs if f['active_DPs'] == d)
                                       for d in range(1, 9)},
            cached_tokens=shape['context'], new_tokens_per_request=shape['new'])
    return by_shape

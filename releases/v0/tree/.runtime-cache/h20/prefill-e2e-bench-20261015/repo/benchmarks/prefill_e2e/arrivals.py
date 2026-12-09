"""Frozen rate-independent arrival process. Policies never enter this module."""
import hashlib
import json
import math
from pathlib import Path
import random


def sequence_digest(requests):
    return hashlib.sha256(json.dumps([r['id'] for r in requests], separators=(',', ':')).encode()).hexdigest()


def generate(count, seed, sequence_sha256):
    rng = random.Random(seed)
    intervals = [rng.expovariate(1.0) for _ in range(count)]
    cumulative, total = [], 0.
    for interval in intervals:
        total += interval
        cumulative.append(total)
    payload = dict(schema='prefill-poisson-unit-v1', seed=seed, count=count,
                   sequence_sha256=sequence_sha256, intervals_unit=intervals, cumulative_unit=cumulative)
    payload['SHA256'] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return payload


def freeze(path, requests, seed):
    """Create once, or reject any byte-level decoded contract change."""
    path = Path(path)
    expected = generate(len(requests), seed, sequence_digest(requests))
    if path.exists():
        actual = json.loads(path.read_text())
        if actual != expected:
            raise ValueError('frozen Poisson arrival process changed: '+str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            stream.write(json.dumps(expected, indent=1)+'\n')
    return expected


def times(requests, rps, *, arrival='fixed', arrival_seed=None, frozen=None):
    if not math.isfinite(rps) or rps <= 0:
        raise ValueError('RPS must be positive and finite')
    if arrival == 'fixed':
        if frozen is not None:
            raise ValueError('Poisson payload cannot be applied to fixed arrivals')
        return [r['sequence']/rps for r in requests], None
    if arrival != 'poisson' or not isinstance(arrival_seed, int):
        raise ValueError('Poisson requires an explicit frozen integer seed')
    expected = generate(len(requests), arrival_seed, sequence_digest(requests))
    if frozen is not None and frozen != expected:
        raise ValueError('Poisson seed/order/payload mismatch')
    return [t/rps for t in expected['cumulative_unit']], expected


def window_duration(rows, start, end, fallback_rps):
    # Preserve the original fixed schedule convention at the right boundary.
    return rows[end]['planned_s']-rows[start]['planned_s'] if end < len(rows) else (
        rows[-1]['planned_s']-rows[start]['planned_s']+1/fallback_rps)

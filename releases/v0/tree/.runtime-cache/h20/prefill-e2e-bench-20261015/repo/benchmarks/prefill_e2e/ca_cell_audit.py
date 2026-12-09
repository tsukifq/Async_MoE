"""Cell-local qualification of immutable GPU audit observations."""
import bisect
import datetime
import hashlib
import json
from pathlib import Path


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def clean(row):
    return (not row.get('error') and not row.get('invalidation_reason')
            and not row.get('external_gpu_pids')
            and {r['index'] for r in row.get('cards', [])} == set(range(8))
            and len(row.get('cards', [])) == 8
            and all(p.get('owned') is True for p in row.get('processes', [])))


def iso(seconds):
    return datetime.datetime.fromtimestamp(seconds, datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def window(rows, begin, end, *, source=None):
    """Include bracketing samples; later foreign activity cannot retract a clean cell."""
    if end < begin:
        raise ValueError('reversed audit window')
    stamps = [r['time'] for r in rows]
    if stamps != sorted(stamps):
        raise ValueError('audit timestamps are not monotonic')
    lo = max(0, bisect.bisect_right(stamps, begin) - 1)
    hi = min(len(rows), bisect.bisect_left(stamps, end) + 1)
    selected = rows[lo:hi]
    covered = bool(selected and selected[0]['time'] <= begin and selected[-1]['time'] >= end)
    bad = [r for r in selected if not clean(r)]
    return dict(valid=covered and not bad, coverage=covered, source=str(source) if source else None,
        begin=begin, end=end, begin_iso=iso(begin), end_iso=iso(end),
        sampled_begin=selected[0]['time'] if selected else None,
        sampled_end=selected[-1]['time'] if selected else None, samples=len(selected),
        observations_SHA256=hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        max_sample_gap_s=max((b['time']-a['time'] for a,b in zip(selected,selected[1:])), default=None),
        external_process_observations=sum(len(r.get('external_gpu_pids', [])) for r in selected),
        coverage_error_samples=sum(bool(r.get('error')) or r.get('invalidation_reason')=='GPU_AUDIT_COVERAGE_ERROR' for r in selected),
        bad_observations=bad,
        outside_window_external_observations=sum(len(r.get('external_gpu_pids', [])) for r in rows[:lo]+rows[hi:]),
        rule='all8; includes bracketing samples; cell start minus30s through metrics write; CPU-only allowed')


def legacy_window(metric, *, pilot=False):
    service = Path(metric['service'])
    directory = Path(metric['cell']).parent
    audit_path = service.parent / 'gpu-processes.jsonl'
    rows = read_rows(audit_path)
    contract_time = (directory / 'cell-contract.json').stat().st_mtime
    # The last completed metric is a proven lower bound before the next flush.
    # For the first cell, the preflight receipt is written before action()/flush.
    anchors = [p for p in service.glob('KV-event-preflight.json')]
    anchors += [p for p in service.glob('numerical-gate.json')]
    anchors += [p for p in (service / 'cells').glob('*/attempt-*/metrics.json')
                if p.parent != directory]
    anchors = [p for p in anchors if p.stat().st_mtime < contract_time]
    if not anchors:
        raise ValueError('no proven pre-flush anchor for saved cell')
    anchor = max(anchors, key=lambda p:p.stat().st_mtime)
    begin = anchor.stat().st_mtime - 30
    # The default pilot's old analyzer failed; its later CPU-only repaired
    # metric is a noise reference, with GPU audit ending at controller teardown.
    end = rows[-1]['time'] if pilot else (directory / 'metrics.json').stat().st_mtime
    receipt = window(rows, begin, end, source=audit_path)
    receipt.update(anchor=str(anchor), anchor_time=anchor.stat().st_mtime,
        conservative_pre_flush_lower_bound=True, legacy=True,
        cell_attempt=str(directory), pilot_CPU_repaired_reference_only=pilot)
    if not receipt['valid']:
        raise ValueError('saved cell audit window is not clean: '+str(directory))
    return receipt


def require_integrity(metric):
    problems=[p for p in metric['problems'] if not(p.startswith('held ') or p.startswith('saturated:'))]
    if problems or (not metric['JIT_unchanged'] and not metric['capacity_abort']) or not metric['KV_events']['valid']:
        raise ValueError('cell integrity failed: '+repr(problems))


def repetitions(points):
    """Repeated P0 cells are a noise reference, never substitutes for official P0."""
    import statistics
    result={}
    for rate, entries in points.items():
        metrics={name:m['request_latency'] for name,m in entries.items()}
        names=list(metrics)
        ratio={a+'/'+b:{k:metrics[a][k]/metrics[b][k] for k in ('geomean_s','mean_s','p50','p90','p99')}
               for i,a in enumerate(names) for b in names[:i]}
        result[rate]=dict(repeats=metrics,pairwise_ratios=ratio,
            GM_max_min_ratio=max(m['geomean_s'] for m in metrics.values())/min(m['geomean_s'] for m in metrics.values()),
            GM_population_CV=statistics.pstdev(m['geomean_s'] for m in metrics.values())/statistics.mean(m['geomean_s'] for m in metrics.values()),
            reference_only=True, independent_restart_count=len({m['service'] for m in entries.values()}))
    return result

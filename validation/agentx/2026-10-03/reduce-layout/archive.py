#!/usr/bin/env python3
"""Copy completed runs and preserve manifest bytes with reversible telemetry gzip."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[3]
CACHE = ROOT / '.runtime-cache/h20/reduce-layout-20261003/measure'


def copy_run(source, target, records):
    if target.exists():
        return
    statuses = list(source.rglob('status.json'))
    assert statuses and all(json.loads(p.read_text())['status']=='COMPLETE' for p in statuses)
    shutil.copytree(source, target)
    for path in target.rglob('metrics-samples.jsonl'):
        raw = path.read_bytes()
        packed = path.with_suffix(path.suffix+'.gz')
        packed.write_bytes(gzip.compress(raw, mtime=0))
        assert gzip.decompress(packed.read_bytes()) == raw
        records.append(dict(path=str(path.relative_to(BASE)), bytes=len(raw),
                            sha256=hashlib.sha256(raw).hexdigest()))
        path.unlink()


def main():
    record = BASE/'compressed-artifacts.json'
    records = json.loads(record.read_text()) if record.exists() else []
    for prefix in ('', 'direct-x-'):
        plans = CACHE/(prefix+'single-plan.json')
        if plans.exists():
            shutil.copy2(plans, BASE/plans.name)
            for plan in json.loads(plans.read_text()):
                source = ROOT/'.runtime-cache'/('agentx-chunk-32768-'+plan['run_id'])
                if (source/'asyncep-results.json').exists():
                    copy_run(source, BASE/(prefix+'single')/plan['label'], records)
    plans = CACHE/'cohort-plan.json'
    if plans.exists():
        shutil.copy2(plans, BASE/plans.name)
        for plan in json.loads(plans.read_text()):
            source = Path(plan['output'])
            if (source/'results.json').exists():
                copy_run(source, BASE/'cohorts'/plan['label'], records)
    record.write_text(json.dumps(records, indent=2)+'\n')
    checks = BASE/'checks'
    checks.mkdir(exist_ok=True)
    for pattern in ('check*.json', '*-checks*.json', 'reduce-report*.json', 'x-pack.json'):
        for path in CACHE.glob(pattern):
            shutil.copy2(path, checks/path.name)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Archive completed cohort arms, losslessly compressing duplicate telemetry."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[3]
CACHE = ROOT / '.runtime-cache/h20/layout-return-20261003'


def main():
    record = BASE / 'compressed-artifacts.json'
    compressed = json.loads(record.read_text()) if record.exists() else []
    plans = json.loads((CACHE/'cohort-plan.json').read_text())
    for plan in plans:
        source = Path(plan['output'])
        target = BASE/'cohorts'/plan['label']
        if not (source/'results.json').exists() or target.exists():
            continue
        assert json.loads((source/'r0-asyncep/status.json').read_text())['status']=='COMPLETE'
        shutil.copytree(source,target)
        for path in target.rglob('metrics-samples.jsonl'):
            raw = path.read_bytes()
            packed = path.with_suffix(path.suffix+'.gz')
            packed.write_bytes(gzip.compress(raw,mtime=0))
            assert gzip.decompress(packed.read_bytes()) == raw
            compressed.append(dict(path=str(path.relative_to(BASE)),
                original_bytes=len(raw), original_sha256=hashlib.sha256(raw).hexdigest(),
                compressed_sha256=hashlib.sha256(packed.read_bytes()).hexdigest()))
            path.unlink()
        print('ARCHIVED',plan['label'],flush=True)
    record.write_text(json.dumps(compressed,indent=2)+'\n')
    shutil.copy2(CACHE/'cohort-plan.json',BASE/'cohort-plan.json')


if __name__ == '__main__':
    main()

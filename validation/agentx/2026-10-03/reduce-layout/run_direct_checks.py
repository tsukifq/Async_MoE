#!/usr/bin/env python3
"""Run direct-X numerical/lifecycle checks after all stage-one services stop."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'.runtime-cache/h20/reduce-layout-20261003/measure'


def main():
    results=json.loads((BASE/'single-results.json').read_text())
    assert len(results)==5
    for row in results:
        assert json.loads((Path(row['directory'])/'asyncep/status.json').read_text())['status']=='COMPLETE'
    overlay=ROOT/'.runtime-cache/h20/direct-x-v2-20261003/runtime'
    manifest=overlay/'build-manifest.json'
    if not manifest.exists():
        print('BUILD direct-X overlay with initialized pinned fmt submodule',flush=True)
        subprocess.run([sys.executable,'tools/build_h20_deepep.py','--directory','direct-x-v2-20261003',
            '--source','.runtime-cache/h20/direct-x-source/DeepEP'],cwd=ROOT,check=True)
    build=json.loads(manifest.read_text())
    revision=subprocess.check_output(['git','-C',str(ROOT/'.runtime-cache/h20/direct-x-source/DeepEP'),
                                      'rev-parse','HEAD'],text=True).strip()
    assert build['source_revision']==revision
    for name,digest in build['package_sha256'].items():
        assert hashlib.sha256((overlay/'deps/deep_ep'/name).read_bytes()).hexdigest()==digest,name
    print('Verified direct-X overlay',revision,flush=True)
    plans=[]
    for label,flags in (
        ('slots1',['--slots','1','--vary-routing']),
        ('slots2',['--slots','2','--vary-routing']),
        ('no-pool',['--slots','0','--scratch-reuse','0','--vary-routing']),
        ('full',['--slots','1','--tokens','4096','--max-tokens','4096','--groups','2','--skip-reference'])):
        command=['docker','exec','-e','LOGNAME=o_qinjin','-e','EP_STREAMING_COMBINE_RETURN_BLOCKS=8',
            '-e','ASYNCEP_TEST_SGLANG_PYTHON=/cache/direct-x-source/sglang/python',
            '-e','PYTHONPATH=/cache/direct-x-source/sglang/python:/cache/direct-x-v2-20261003/runtime/deps:/runtime/deps:/cache/agentx-deps',
            '-w','/workspace','asyncep-agentx-build-20261001','timeout','--kill-after=10s','300s',
            '/cache/venv/bin/python','validation/agentx/2026-10-03/reduce-layout/check_direct_x.py',
            '--output',f'/cache/reduce-layout-20261003/measure/check-direct-x-{label}.json']+flags
        plans.append(dict(label=label,command=command))
    assert not (BASE/'direct-check-plan.json').exists()
    (BASE/'direct-check-plan.json').write_text(json.dumps(plans,indent=2)+'\n')
    for plan in plans:
        print('START',plan['label'],flush=True)
        with (BASE/f"check-direct-x-{plan['label']}.log").open('w') as log:
            subprocess.run(plan['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        value=json.loads((BASE/f"check-direct-x-{plan['label']}.json").read_text())
        assert value['status']=='PASS'
        print('PASS',plan['label'],flush=True)


if __name__=='__main__':
    main()

"""Extend the frozen-source pilot to five pairs, then run two cold-request pairs."""
import json
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, '/home/o_qinjin/Async_MoE/tools')
import run_paired_restarts as paired
import run_agentx_compare as runtime
from benchmarks.common.compare import compare_runs
from benchmarks.common.records import write_json
root=runtime.ROOT
work=root/'.runtime-cache/h20/source-waves-20261004'
base=root/'.runtime-cache/paired/h20-source-waves-cohort-20261004'
deadline=time.monotonic()+1500
while not (base/'comparison.json').exists():
    if time.monotonic()>deadline: raise TimeoutError('Initial two pairs did not finish')
    ledger=json.loads((base/'ledger.json').read_text())
    if any(s['returncode'] for s in ledger['steps']): raise RuntimeError('Pilot failed')
    time.sleep(10)
ledger=json.loads((base/'ledger.json').read_text())
assert len(ledger['steps'])==4 and all(s['returncode']==0 for s in ledger['steps'])
assert all(len(s)==40 for s in [ledger['plan']['baseline']['args'][3],ledger['plan']['candidate']['args'][3]])
(base/'comparison-pilot.json').write_bytes((base/'comparison.json').read_bytes())
ledger['initial_repeats']=2
ledger['repeats']=5
ledger['extension_reason']='The first completed pair showed benefit; extend to five total independent pairs, retain all pilot samples and report this sequential expansion.'
write_json(base/'ledger.json',ledger)
for step in paired.schedule(ledger['plan'],5,base)[4:]:
    paired.wait_idle(runtime.gpu_idle,900)
    record={**step,'started_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    with (base/(step['run_id']+'.log')).open('x') as log:
        record['returncode']=subprocess.run(step['command'],cwd=root,stdout=log,stderr=subprocess.STDOUT).returncode
    record['finished_at']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
    ledger['steps'].append(record)
    if record['returncode']:
        write_json(base/'ledger.json',ledger)
        raise RuntimeError('Failed '+step['run_id'])
    record['run_directory']=str(paired.run_directory(ledger['plan'],step,base))
    write_json(base/'ledger.json',ledger)
    print('DONE',step['run_id'],flush=True)
runs={side:[s['run_directory'] for s in ledger['steps'] if s['side']==side] for side in ('baseline','candidate')}
comparison=compare_runs(runs['baseline'],runs['candidate'],allow=ledger['plan']['allow_differences'],threshold=.01,min_pairs=5)
write_json(base/'comparison.json',comparison)
print('COHORT COMPLETE',json.dumps(comparison['cases']),flush=True)
with (work/'cold-suite.log').open('x') as log:
    subprocess.run([sys.executable,'tools/run_paired_restarts.py','--plan',str(work/'cold-plan.json'),'--repeats','2','--run'],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
print('COLD COMPLETE',flush=True)

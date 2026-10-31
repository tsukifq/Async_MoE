import json,subprocess,sys
from pathlib import Path
w=Path('/cache/host-slot-sync-20261005')
jobs=[
 ('hash-host','check_slot_sync.py',['--slots','1','--groups','12','--vary-routing']),
 ('hash-lane','check_slot_sync.py',['--slots','1','--gpu-wait','1','--lane-drain','1','--groups','12','--vary-routing']),
 ('pressure-no-scratch','probe_early.py',['--gpu-wait','1','--lane-drain','1','--max-inflight','3','--scratch-reuse','0','--generations','24']),
 ('pressure-rotate','probe_early.py',['--gpu-wait','1','--lane-drain','1','--max-inflight','3','--scratch-reuse','0','--generations','24','--rotate-slow']),
]
results=[]
for label,script,args in jobs:
 out=w/(label+'.json');assert not out.exists();print('START',label,flush=True)
 with (w/(label+'.log')).open('x') as log:
  p=subprocess.run(['timeout','--kill-after=20s','600s',sys.executable,str(w/script),'--output',str(out),*args],stdout=log,stderr=subprocess.STDOUT)
 results.append(dict(label=label,returncode=p.returncode));(w/'final-checks-progress.json').write_text(json.dumps(results,indent=2)+'\n')
 print('DONE',label,p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
a=json.loads((w/'hash-host.json').read_text());b=json.loads((w/'hash-lane.json').read_text())
assert [r['output_sha256'] for r in a['ranks']]==[r['output_sha256'] for r in b['ranks']]
(w/'hash-comparison.json').write_text(json.dumps({'bitwise_identical':True,'outputs':8*12*3,'method':'SHA256 of every output BF16 storage byte; original vs new same seeded input and weights'},indent=2)+'\n')
print('HOST_LANE_OUTPUTS_BITWISE_IDENTICAL',flush=True)

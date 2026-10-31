import subprocess,sys,json
from pathlib import Path
w=Path('/cache/host-slot-sync-20261005')
jobs=[
 ('probe-slot2','probe_early.py',['--slots','2']),
 ('probe-gpu-whole','probe_early.py',['--gpu-wait','1']),
 ('probe-lane-k1','probe_early.py',['--gpu-wait','1','--lane-drain','1','--max-inflight','1']),
 ('probe-lane-k2','probe_early.py',['--gpu-wait','1','--lane-drain','1','--max-inflight','2']),
 ('small-lane-slot2','check_slot_sync.py',['--gpu-wait','1','--lane-drain','1','--slots','2','--groups','12','--vary-routing']),
 ('small-lane-unpooled-scratch','check_slot_sync.py',['--gpu-wait','1','--lane-drain','1','--slots','1','--scratch-reuse','0','--groups','12','--vary-routing']),
 ('small-default','check_slot_sync.py',['--slots','1','--groups','12','--vary-routing']),
]
results=[]
for label,script,args in jobs:
 out=w/(label+'.json');assert not out.exists()
 print('START',label,flush=True)
 with (w/(label+'.log')).open('x') as log:
  p=subprocess.run(['timeout','--kill-after=20s','600s',sys.executable,str(w/script),'--output',str(out),*args],stdout=log,stderr=subprocess.STDOUT)
 results.append(dict(label=label,returncode=p.returncode))
 (w/'controls-progress.json').write_text(json.dumps(results,indent=2)+'\n')
 print('DONE',label,p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)

import json
from pathlib import Path
import subprocess
root=Path('/home/o_qinjin/Async_MoE')
base=root/'.runtime-cache/h20/streaming-buffers-20261003'
p=json.loads((base/'diagnostic-plan.json').read_text())
with (base/'queued-checks/slots1-vary-routing.log').open('w') as log:
    subprocess.run(p['queued_check'],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
r=json.loads((base/'queued-checks/slots1-vary-routing.json').read_text())
assert r['status']=='PASS'
print('PASS alternating routing and empty sources',flush=True)
subprocess.run(p['profile'],cwd=root,check=True)

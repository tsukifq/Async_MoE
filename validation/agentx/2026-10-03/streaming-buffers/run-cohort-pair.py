import json
from pathlib import Path
import subprocess
root=Path('/home/o_qinjin/Async_MoE')
plans=json.loads((root/'.runtime-cache/h20/streaming-buffers-20261003/cohort-plan.json').read_text())
for plan in plans:
    print('COHORT',plan['label'],flush=True)
    subprocess.run(plan['command'],cwd=root,check=True)
    rows=json.loads((Path(plan['output'])/'results.json').read_text())
    assert len(rows)==1 and rows[0]['statuses']=={'COMPLETED':24} and rows[0]['sender_qualified']
    print('COHORT_COMPLETE',plan['label'],flush=True)

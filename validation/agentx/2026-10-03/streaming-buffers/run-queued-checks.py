import json
from pathlib import Path
import subprocess

root = Path('/home/o_qinjin/Async_MoE')
base = root / '.runtime-cache/h20/streaming-buffers-20261003'
checks = base / 'queued-checks'
checks.mkdir(exist_ok=False)
pythonpath = '/workspace/third_party/sglang/python:/cache/streaming-buffer-pool-20261003/runtime/deps:/runtime/deps:/cache/agentx-deps'
plans = []
for slots, routing, source in [(2, 'spread', None), (1, 'spread', 0), (2, 'single-destination', None)]:
    name = f'slots{slots}-{routing}-source{source}'
    command = ['docker', 'exec', '-e', 'PYTHONPATH=' + pythonpath, '-e', 'LOGNAME=o_qinjin',
               'asyncep-agentx-build-20261001', 'timeout', '300', '/cache/venv/bin/python',
               '/workspace/benchmarks/async_deepep/streaming_buffer_reuse_smoke.py',
               '--output', '/cache/streaming-buffers-20261003/queued-checks/' + name + '.json',
               '--slots', str(slots), '--routing', routing]
    if source is not None:
        command += ['--active-source', str(source)]
    plans.append(dict(name=name, command=command))
(checks / 'plan.json').write_text(json.dumps(plans, indent=2) + '\n')
for plan in plans:
    print('START', plan['name'], flush=True)
    with (checks / (plan['name'] + '.log')).open('w') as log:
        subprocess.run(plan['command'], cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads((checks / (plan['name'] + '.json')).read_text())
    assert result['status'] == 'PASS'
    print('PASS', plan['name'], flush=True)

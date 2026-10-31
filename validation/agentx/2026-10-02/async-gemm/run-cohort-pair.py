import json
from pathlib import Path
import subprocess

root = Path('/home/o_qinjin/Async_MoE')
base = root / '.runtime-cache/h20/async-gemm-20261002'
python = '/home/o_qinjin/.venvs/llm-base/bin/python'
plans = []
# Reverse the single-request order for the bounded concurrent replay.
for label in ('async78', 'baseline78'):
    output = root / ('.runtime-cache/prefill-rps-gemm-' + label + '-20261002-a')
    command = [python, 'tools/run_prefill_rate_compare.py',
               '--subset', '.runtime-cache/prefill-rps-20261002/subset',
               '--output', str(output), '--rates', '.5', '--arms', 'asyncep',
               '--asyncep-revision', 'de8a23c175f20922fb509226bc645e28fff6b73a',
               '--gemm-num-sms', '78', '--copy-warps', '8', '--copy-device-wait',
               '--combine-reduce-blocks', '16', '--deepep-overlay',
               '.runtime-cache/h20/copy-submit-gated-v2-20261002/runtime', '--run']
    if label == 'async78':
        command += ['--async-gemm']
    plans.append({'label': label, 'output': str(output), 'command': command})
(base / 'cohort-plan.json').write_text(json.dumps(plans, indent=2) + '\n')
for plan in plans:
    print('COHORT', plan['label'], flush=True)
    subprocess.run(plan['command'], cwd=root, check=True)
    result = json.loads((Path(plan['output']) / 'results.json').read_text())
    assert len(result) == 1 and result[0]['statuses'] == {'COMPLETED': 24}
    assert result[0]['sender_qualified']
    print('COHORT_COMPLETE', plan['label'], flush=True)

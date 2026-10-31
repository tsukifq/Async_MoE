#!/usr/bin/env python3
"""Three independent profiler-off service arms on the frozen 24-request subset."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / '.runtime-cache/h20/reduce-layout-20261003/measure'
PYTHON = '/home/o_qinjin/.venvs/llm-base/bin/python'


def main():
    assert not (BASE/'cohort-plan.json').exists()
    revision = subprocess.check_output(['git', '-C', 'third_party/sglang', 'rev-parse', '4c67794af'], cwd=ROOT, text=True).strip()
    plans = []
    for label, flags in (
        ('direct', ['--combine-reduce-blocks', '64', '--reduce-compact-slots', '--x-pack-rows', '32', '--direct-merged-x']),
        ('compact64x32', ['--combine-reduce-blocks', '64', '--reduce-compact-slots', '--x-pack-rows', '32']),
        ('baseline', ['--combine-reduce-blocks', '16'])):
        output = ROOT/f'.runtime-cache/prefill-rps-reduce-layout-{label}-20261003-a'
        command = [PYTHON, 'tools/run_prefill_rate_compare.py', '--subset',
            '.runtime-cache/prefill-rps-20261002/subset', '--output', str(output), '--rates', '.5',
            '--arms', 'asyncep', '--asyncep-revision', revision, '--gemm-num-sms', '78',
            '--copy-warps', '8', '--copy-device-wait', '--scale-pack', '--combine-return-blocks', '8',
            '--deepep-overlay', '.runtime-cache/h20/direct-x-v2-20261003/runtime',
            '--async-gemm', '--skip-streaming-bulk', '--streaming-buffer-slots', '1', '--run'] + flags
        plans.append(dict(label=label, output=str(output), command=command))
    (BASE/'cohort-plan.json').write_text(json.dumps(plans, indent=2)+'\n')
    for plan in plans:
        print('COHORT', plan['label'], flush=True)
        subprocess.run(plan['command'], cwd=ROOT, check=True)
        results = json.loads((Path(plan['output'])/'results.json').read_text())
        assert len(results) == 1 and results[0]['statuses'] == {'COMPLETED':24} and results[0]['sender_qualified']
        print('COHORT_COMPLETE', plan['label'], json.dumps(results[0]), flush=True)


if __name__ == '__main__':
    main()

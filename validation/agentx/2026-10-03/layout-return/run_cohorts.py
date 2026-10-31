#!/usr/bin/env python3
"""Replay the frozen AgentX subset on fused, two unfused CTA counts and original arms."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / '.runtime-cache/h20/layout-return-20261003'
PYTHON = '/home/o_qinjin/.venvs/llm-base/bin/python'
REVISION = '54b451c9236b280a4fca36010ab1b04a11fdce3f'


def main():
    assert not (BASE/'cohort-plan.json').exists()
    single = json.loads((BASE/'cta-results.json').read_text())
    assert len(single) == 3
    plans = []
    for label in ('both8', 'scale4', 'scale8', 'baseline'):
        output = ROOT / f'.runtime-cache/prefill-rps-layout-return-{label}-20261003-a'
        flags = [] if label == 'baseline' else ['--scale-pack', '--combine-return-blocks', label[-1]]
        if label == 'both8':
            flags.append('--merged-return')
        command = [PYTHON, 'tools/run_prefill_rate_compare.py', '--subset',
            '.runtime-cache/prefill-rps-20261002/subset', '--output', str(output), '--rates', '.5',
            '--arms', 'asyncep', '--asyncep-revision', REVISION, '--gemm-num-sms', '78',
            '--copy-warps', '8', '--copy-device-wait', '--combine-reduce-blocks', '16',
            '--deepep-overlay', '.runtime-cache/h20/merged-return-20261003/runtime',
            '--async-gemm', '--skip-streaming-bulk', '--streaming-buffer-slots', '1', '--run'] + flags
        plans.append(dict(label=label, output=str(output), command=command))
    (BASE/'cohort-plan.json').write_text(json.dumps(plans,indent=2)+'\n')
    for plan in plans:
        print('COHORT', plan['label'], flush=True)
        subprocess.run(plan['command'], cwd=ROOT, check=True)
        results = json.loads((Path(plan['output'])/'results.json').read_text())
        assert len(results) == 1 and results[0]['statuses'] == {'COMPLETED':24} and results[0]['sender_qualified']
        print('COHORT_COMPLETE',plan['label'],json.dumps(results[0]),flush=True)


if __name__ == '__main__':
    main()

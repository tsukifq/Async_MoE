#!/usr/bin/env python3
"""Matched profiler-off direct-input ablation on the same qualified binaries."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / '.runtime-cache/h20/reduce-layout-20261003/measure'
PYTHON = '/home/o_qinjin/.venvs/llm-base/bin/python'
REVISION = '4c67794af'  # resolved and recorded as a full hash before launch


def main():
    for label in ('slots1', 'slots2', 'no-pool', 'full'):
        assert json.loads((BASE/f'check-direct-x-{label}.json').read_text())['status'] == 'PASS'
    revision = subprocess.check_output(['git', '-C', 'third_party/sglang', 'rev-parse', REVISION], cwd=ROOT, text=True).strip()
    assert subprocess.check_output(['git', '-C', 'third_party/sglang', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == revision
    assert not (BASE/'direct-x-single-plan.json').exists()
    plans = []
    for label, flags in (('baseline', []), ('direct', ['--direct-merged-x'])):
        run_id = '20261003-direct-x-' + label + '-a'
        command = [PYTHON, 'tools/run_chunk_prefill_compare.py', '--arm', 'asyncep',
            '--global-chunk', '32768', '--repetitions', '3', '--profile', 'off',
            '--ffn-variant', 'active-pool', '--gemm-num-sms', '78', '--asyncep-revision', revision,
            '--copy-warps', '8', '--copy-device-wait', '--scale-pack', '--combine-return-blocks', '8',
            '--deepep-overlay', '.runtime-cache/h20/direct-x-v2-20261003/runtime', '--verify-short-output',
            '--async-gemm', '--skip-streaming-bulk', '--streaming-buffer-slots', '1',
            '--combine-reduce-blocks', '64', '--reduce-compact-slots', '--x-pack-rows', '32',
            '--pair-id', 'direct-x-20261003', '--repeat-id', '0', '--run-id', run_id] + flags
        plans.append(dict(label=label, run_id=run_id, command=command))
    (BASE/'direct-x-single-plan.json').write_text(json.dumps(plans, indent=2)+'\n')
    for plan in plans:
        print('START', plan['label'], flush=True)
        subprocess.run(plan['command'], cwd=ROOT, check=True)
        directory = ROOT/'.runtime-cache'/('agentx-chunk-32768-'+plan['run_id'])
        result = json.loads((directory/'asyncep-results.json').read_text())
        print('RESULT', plan['label'], result['median_one_token_request_latency_s'], flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Three CTA follow-up arms with independent H20 service restarts."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / '.runtime-cache/h20/layout-return-20261003'
PYTHON = '/home/o_qinjin/.venvs/llm-base/bin/python'
REVISION = '54b451c9236b280a4fca36010ab1b04a11fdce3f'


def main():
    assert not (BASE / 'cta-plan.json').exists()
    plans = []
    for label, flags in [('both8', ['--scale-pack', '--merged-return', '--combine-return-blocks', '8']),
                         ('scale8', ['--scale-pack', '--combine-return-blocks', '8']),
                         ('scale4', ['--scale-pack', '--combine-return-blocks', '4'])]:
        run_id = '20261003-layout-return-' + label + '-a'
        command = [PYTHON, 'tools/run_chunk_prefill_compare.py', '--arm', 'asyncep',
                   '--global-chunk', '32768', '--repetitions', '3', '--profile', 'off',
                   '--ffn-variant', 'active-pool', '--gemm-num-sms', '78',
                   '--asyncep-revision', REVISION, '--copy-warps', '8', '--copy-device-wait',
                   '--combine-reduce-blocks', '16', '--deepep-overlay',
                   '.runtime-cache/h20/merged-return-20261003/runtime', '--verify-short-output',
                   '--async-gemm', '--skip-streaming-bulk', '--streaming-buffer-slots', '1',
                   '--pair-id', 'layout-return-20261003', '--repeat-id', '0', '--run-id', run_id] + flags
        plans.append(dict(label=label, run_id=run_id, command=command))
    (BASE / 'cta-plan.json').write_text(json.dumps(plans, indent=2)+'\n')
    results = []
    for plan in plans:
        print('START', plan['label'], flush=True)
        subprocess.run(plan['command'], cwd=ROOT, check=True)
        directory = ROOT / '.runtime-cache' / ('agentx-chunk-32768-' + plan['run_id'])
        result = json.loads((directory / 'asyncep-results.json').read_text())
        short = json.loads((directory / 'asyncep-short-output.json').read_text())[0]
        assert result['profile_mode'] == 'off'
        results.append(dict(label=plan['label'], directory=str(directory),
                            samples_s=[r['elapsed_s'] for r in result['unprofiled']],
                            median_s=result['median_one_token_request_latency_s'],
                            short_output_sha256=short['output_text_sha256']))
        (BASE / 'cta-results.json').write_text(json.dumps(results, indent=2)+'\n')
        print('RESULT', results[-1], flush=True)


if __name__ == '__main__':
    main()

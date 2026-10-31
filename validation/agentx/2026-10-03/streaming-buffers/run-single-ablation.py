import json
from pathlib import Path
import subprocess

root = Path('/home/o_qinjin/Async_MoE')
base = root / '.runtime-cache/h20/streaming-buffers-20261003'
python = '/home/o_qinjin/.venvs/llm-base/bin/python'
revision = 'de8a23c175f20922fb509226bc645e28fff6b73a'
plans = []
for label, flags in [('baseline78', []), ('async-nobulk', ['--async-gemm', '--skip-streaming-bulk']),
                     ('async-pool2', ['--async-gemm', '--skip-streaming-bulk', '--streaming-buffer-slots', '2'])]:
    run_id = '20261003-buffers-' + label + '-a'
    command = [python, 'tools/run_chunk_prefill_compare.py', '--arm', 'asyncep',
               '--global-chunk', '32768', '--repetitions', '3', '--profile', 'off',
               '--ffn-variant', 'active-pool', '--gemm-num-sms', '78',
               '--asyncep-revision', revision, '--copy-warps', '8', '--copy-device-wait',
               '--combine-reduce-blocks', '16', '--deepep-overlay',
               '.runtime-cache/h20/streaming-buffer-pool-20261003/runtime',
               '--verify-short-output', '--pair-id', 'streaming-buffers-20261003',
               '--repeat-id', '0', '--run-id', run_id] + flags
    plans.append(dict(label=label, run_id=run_id, command=command))
(base / 'single-plan.json').write_text(json.dumps(plans, indent=2) + '\n')
results = []
for plan in plans:
    print('CONFIG', plan['label'], flush=True)
    subprocess.run(plan['command'], cwd=root, check=True)
    directory = root / '.runtime-cache' / ('agentx-chunk-32768-' + plan['run_id'])
    raw = json.loads((directory / 'asyncep-results.json').read_text())
    short = json.loads((directory / 'asyncep-short-output.json').read_text())[0]
    assert raw['profile_mode'] == 'off'
    assert all(row['usage']['prompt_tokens'] == 89016 and row['usage']['completion_tokens'] == 1
               for row in raw['unprofiled'])
    results.append(dict(label=plan['label'], raw_directory=str(directory),
                        median_latency_s=raw['median_one_token_request_latency_s'],
                        samples_s=[row['elapsed_s'] for row in raw['unprofiled']],
                        short_output_sha256=short['output_text_sha256']))
    (base / 'single-results.json').write_text(json.dumps(results, indent=2) + '\n')
    print('RESULT', json.dumps(results[-1]), flush=True)

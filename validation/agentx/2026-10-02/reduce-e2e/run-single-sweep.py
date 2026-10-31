import json
from pathlib import Path
import subprocess

root = Path('/home/o_qinjin/Async_MoE')
base = root / '.runtime-cache/h20/reduce-e2e-20261002'
python = '/home/o_qinjin/.venvs/llm-base/bin/python'
plans = []
for blocks in (4, 8, 16):
    run_id = f'20261002-reduce-r{blocks}-a'
    command = [python, 'tools/run_chunk_prefill_compare.py', '--arm', 'asyncep',
               '--global-chunk', '32768', '--repetitions', '3', '--profile', 'off',
               '--ffn-variant', 'active-pool', '--gemm-num-sms', '78',
               '--asyncep-revision', '6073226e002e617051e87961c3c4c9fac0b17577',
               '--copy-warps', '8', '--copy-device-wait', '--combine-reduce-blocks', str(blocks),
               '--deepep-overlay', '.runtime-cache/h20/copy-submit-gated-v2-20261002/runtime',
               '--verify-short-output', '--pair-id', 'reduce-e2e-20261002',
               '--repeat-id', '0', '--run-id', run_id]
    plans.append({'arm': 'asyncep', 'reduce_blocks': blocks, 'run_id': run_id, 'command': command})
plans.append({'arm': 'public', 'reduce_blocks': None, 'run_id': '20261002-reduce-public-a',
              'command': [python, 'tools/run_chunk_prefill_compare.py', '--arm', 'public',
                          '--global-chunk', '32768', '--repetitions', '3', '--profile', 'off',
                          '--verify-short-output', '--pair-id', 'reduce-e2e-20261002',
                          '--repeat-id', '0', '--run-id', '20261002-reduce-public-a']})
(base / 'single-plan.json').write_text(json.dumps(plans, indent=2) + '\n')
results = []
for plan in plans:
    print('SWEEP', plan['arm'], plan['reduce_blocks'], flush=True)
    subprocess.run(plan['command'], cwd=root, check=True)
    directory = root / '.runtime-cache' / ('agentx-chunk-32768-' + plan['run_id'])
    raw = json.loads((directory / (plan['arm'] + '-results.json')).read_text())
    short = json.loads((directory / (plan['arm'] + '-short-output.json')).read_text())[0]
    if plan['arm'] == 'asyncep':
        assert short['output_text_sha256'] == 'a2482ce086421acfb922c2559777218332c88b0c6448281f0c6e71cf4b4499ca'
    assert raw['profile_mode'] == 'off'
    assert all(row['usage']['prompt_tokens'] == 89016 and row['usage']['completion_tokens'] == 1 for row in raw['unprofiled'])
    results.append({'arm': plan['arm'], 'reduce_blocks': plan['reduce_blocks'], 'raw_directory': str(directory),
                    'median_latency_s': raw['median_one_token_request_latency_s'],
                    'samples_s': [row['elapsed_s'] for row in raw['unprofiled']],
                    'short_output_sha256': short['output_text_sha256']})
    (base / 'single-results.json').write_text(json.dumps(results, indent=2) + '\n')
    print('SWEEP_RESULT', json.dumps(results[-1]), flush=True)

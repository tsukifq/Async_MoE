import json
from pathlib import Path
import subprocess

root = Path('/home/o_qinjin/Async_MoE')
base = root / '.runtime-cache/h20/streaming-buffers-20261003'
plans = json.loads((base / 'single-plan.json').read_text())
results = json.loads((base / 'single-results.json').read_text())
assert len(plans) == len(results) == 3
command = plans[-1]['command'].copy()
command[command.index('--streaming-buffer-slots') + 1] = '1'
run_id = '20261003-buffers-async-pool1-a'
command[command.index('--run-id') + 1] = run_id
plan = dict(label='async-pool1', run_id=run_id, command=command)
plans.append(plan)
(base / 'single-plan.json').write_text(json.dumps(plans, indent=2) + '\n')
subprocess.run(command, cwd=root, check=True)
directory = root / '.runtime-cache' / ('agentx-chunk-32768-' + run_id)
raw = json.loads((directory / 'asyncep-results.json').read_text())
short = json.loads((directory / 'asyncep-short-output.json').read_text())[0]
assert raw['profile_mode'] == 'off'
assert all(row['usage']['prompt_tokens'] == 89016 and row['usage']['completion_tokens'] == 1
           for row in raw['unprofiled'])
result = dict(label='async-pool1', raw_directory=str(directory),
              median_latency_s=raw['median_one_token_request_latency_s'],
              samples_s=[row['elapsed_s'] for row in raw['unprofiled']],
              short_output_sha256=short['output_text_sha256'])
results.append(result)
(base / 'single-results.json').write_text(json.dumps(results, indent=2) + '\n')
print('RESULT', json.dumps(result), flush=True)

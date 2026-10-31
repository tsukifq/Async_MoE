import json
from pathlib import Path
import subprocess

root = Path('/home/o_qinjin/Async_MoE')
base = root / '.runtime-cache/h20/reduce-e2e-20261002'
rows = json.loads((base / 'single-results.json').read_text())
assert len(rows) == 4 and {r['reduce_blocks'] for r in rows if r['arm'] == 'asyncep'} == {4, 8, 16}
candidates = [row for row in rows if row['arm'] == 'asyncep']
best = min(candidates, key=lambda row: row['median_latency_s'])['reduce_blocks']
blocks_order = [4] if best == 4 else [4, best]
plans = []
for index, blocks in enumerate(blocks_order):
    output = root / ('.runtime-cache/prefill-rps-reduce-r' + str(blocks) + '-20261002-a')
    command = ['/home/o_qinjin/.venvs/llm-base/bin/python', 'tools/run_prefill_rate_compare.py',
               '--subset', '.runtime-cache/prefill-rps-20261002/subset', '--output', str(output),
               '--rates', '.5', '--asyncep-revision', '6073226e002e617051e87961c3c4c9fac0b17577',
               '--gemm-num-sms', '78', '--copy-warps', '8', '--copy-device-wait',
               '--combine-reduce-blocks', str(blocks),
               '--deepep-overlay', '.runtime-cache/h20/copy-submit-gated-v2-20261002/runtime',
               '--arm-order', 'public-first' if index == 0 else 'asyncep-first', '--run']
    plans.append({'reduce_blocks': blocks, 'output': str(output), 'command': command})
(base / 'cohort-plan.json').write_text(json.dumps(plans, indent=2) + '\n')
for plan in plans:
    print('COHORT_PAIR', plan['reduce_blocks'], flush=True)
    subprocess.run(plan['command'], cwd=root, check=True)
    results = json.loads((Path(plan['output']) / 'results.json').read_text())
    assert len(results) == 2
    assert all(row['statuses'] == {'COMPLETED': 24} and row['sender_qualified'] for row in results)
    print('COHORT_PAIR_COMPLETE', plan['reduce_blocks'], flush=True)

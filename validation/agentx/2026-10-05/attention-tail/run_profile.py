#!/usr/bin/env python3
"""Replay frozen AgentX cohorts through public DP8+EP8 and capture full prefill."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tools'))
import prefill_load as load
import profile_agentx_cases as probes
import run_agentx_compare as runtime
from run_chunk_prefill_compare import configure_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=('burst', 'staggered'), default='burst')
    parser.add_argument('--rate', type=float, default=.5)
    parser.add_argument('--run-id', help='Fresh suffix for a repeat; existing artifacts are never overwritten')
    args = parser.parse_args()
    if args.rate <= 0:
        parser.error('rate must be positive')
    if args.run_id and not re.fullmatch(r'[a-z0-9-]+',args.run_id):
        parser.error('run-id must contain lowercase letters, digits or hyphens')
    relative = 'attention-tail-20261005/public-' + ('cohorts' if args.scenario == 'burst' else 'staggered')
    if args.run_id:
        relative += '-' + args.run_id
    directory = runtime.CACHE / relative
    directory.mkdir(parents=True, exist_ok=False)
    if not runtime.gpu_idle():
        raise RuntimeError('GPUs must be idle before this bounded diagnostic')
    source = ROOT / '.runtime-cache/prefill-agentx64-20261003/subset/requests.json'
    items = json.loads(source.read_text())
    short = [19, 44, 39, 6, 9, 47, 0, 2]
    matched = [30, 49, 28, 8, 5, 20, 21, 1]
    wide = [11, 1, 4, 7, 17, 12, 48, 14]
    cohorts = {'short': short, 'matched-long': matched, 'wide-long': wide,
               'mixed': short[:4] + wide[-4:], 'wide-reversed': list(reversed(wide))}
    if args.scenario == 'staggered':
        cohorts = {'wide-staggered': wide, 'wide-staggered-reversed': list(reversed(wide))}
    runtime.OWNER = 'asyncep-attention-tail-20261005-' + args.scenario
    if args.run_id:
        runtime.OWNER += '-' + args.run_id
    name, command = runtime.server_command('public')
    command[command.index('--chunked-prefill-size') + 1] = '32768'
    command += ['--disable-radix-cache', '--deepep-config',
                '/workspace/benchmarks/configs/deepep-normal-h20.json']
    hook = Path(__file__).parent / 'hooks/sitecustomize.py'
    index = next(i for i, x in enumerate(command) if x.startswith('PYTHONPATH='))
    command[index] = command[index].replace('PYTHONPATH=',
        'PYTHONPATH=/workspace/' + str(hook.parent.relative_to(ROOT)) + ':', 1)
    index = command.index(runtime.IMAGE)
    command[index:index] = ['-e', 'ASYNCEP_REQUEST_TRACE_DIR=/cache/' + relative + '/batches']
    command = configure_profile(command, relative, 'trace')
    runtime.save(directory / 'plan.json', dict(command=command,
        public_revision=runtime.call(['git', '-C', str(runtime.PUBLIC), 'rev-parse', 'HEAD'], capture_output=True).stdout.strip(),
        subset_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        hook_sha256=hashlib.sha256(hook.read_bytes()).hexdigest(),
        diagnostic_only=True, max_tokens=1, global_chunk=32768, per_dp_chunk=4096,
        capture_arrival_rate=args.rate if args.scenario == 'staggered' else 1e6,
        cohorts={key: [dict(subset_index=i, id=items[i]['id'], input_tokens=items[i]['input_tokens'],
                           body_sha256=items[i]['body_sha256']) for i in indices]
                 for key, indices in cohorts.items()}))

    def replay(key, phase):
        selected = copy.deepcopy([items[i] for i in cohorts[key]])
        for i, item in enumerate(selected):
            item['body']['rid'] = f'{phase}/{key}/{i}'
            item['body_sha256'] = hashlib.sha256(json.dumps(item['body'], ensure_ascii=False).encode()).hexdigest()
        destination = directory / phase / key
        destination.mkdir(parents=True)
        probes.flush_cache()
        rate = args.rate if args.scenario == 'staggered' and phase == 'capture' else 1e6
        result = load.run_load(runtime.URL, selected, rate, destination, timeout=600, drain=600)
        runtime.save(destination / 'summary.json', result)
        print(phase, key, json.dumps(result), flush=True)
        if result['statuses'] != {'COMPLETED': 8}:
            raise RuntimeError('Every request must complete with verified input/output token usage')

    started = False
    follower = None
    try:
        runtime.call(command, capture_output=True)
        started = True
        with (directory / 'server.log').open('w') as log:
            follower = subprocess.Popen(['docker', 'logs', '-f', name], stdout=log, stderr=subprocess.STDOUT)
            runtime.wait_ready(name)
            print('READY', name, flush=True)
            for key in cohorts:
                replay(key, 'warmup')
            runtime.save(directory / 'start-profile.json', probes.request('/start_profile',
                {'activities': ['CUDA_PROFILER'], 'output_dir': '/cache/' + relative,
                 'profile_id': 'attention-tail'}))
            for key in cohorts:
                replay(key, 'capture')
            runtime.save(directory / 'stop-profile.json', probes.request('/stop_profile'))
    finally:
        if started:
            runtime.owned_stop(name)
        if follower:
            try:
                follower.wait(timeout=30)
            except subprocess.TimeoutExpired:
                follower.terminate()
                follower.wait(timeout=10)
    print('STOPPED', name, flush=True)


if __name__ == '__main__':
    main()

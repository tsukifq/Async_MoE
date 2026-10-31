#!/usr/bin/env python3
"""Replay the frozen formal configuration for soak and wide-long burst gates."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.common.async_gate import burst_verdict, soak_verdict
from benchmarks.common.gpu_monitor import GpuMonitor
import prefill_load as load
import run_agentx_compare as runtime

WIDE = [11, 1, 4, 7, 17, 12, 48, 14]
FORMAL = 'h20-fixed-source2-agentx64-0p5-20261004'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate_revision(source, expected):
    actual = runtime.call(['git', '-C', str(source), 'rev-parse', 'HEAD'], capture_output=True).stdout.strip()
    if actual != expected:
        raise ValueError(f'Formal revision mismatch: {source}: {actual} != {expected}')
    runtime.call(['git', '-C', str(source), 'diff', '--exit-code', 'HEAD', '--'], capture_output=True)
    untracked = runtime.call(['git', '-C', str(source), 'ls-files', '--others', '--exclude-standard'],
                             capture_output=True).stdout.strip()
    if untracked:
        raise ValueError(f'Unfrozen runtime source: {source}')


def prepare(root, directory):
    base = root / '.runtime-cache/paired' / FORMAL
    plan_files = {
        'fixed2': base / (FORMAL + '-0-source2-scale-fixed') / 'plan.json',
        'public': base / (FORMAL + '-1-public-best') / 'plan.json',
    }
    subset_dir = root / '.runtime-cache/prefill-agentx64-20261003/subset'
    subset = json.loads((subset_dir / 'manifest.json').read_text())
    payload = subset_dir / 'requests.json'
    if sha(payload) != subset['payload_sha256']:
        raise ValueError('Frozen AgentX64 subset hash mismatch')
    items = json.loads(payload.read_text())
    if len(items) != 64:
        raise ValueError('Gate requires the original frozen 64-request cohort')
    for item in items:
        if hashlib.sha256(json.dumps(item['body'], ensure_ascii=False).encode()).hexdigest() != item['body_sha256']:
            raise ValueError('Frozen request body hash mismatch')
    plans = {}
    hook = Path(__file__).resolve().parents[1] / 'benchmarks/hooks/allocator'
    hook_container = '/async-gate-hook'
    for arm, path in plan_files.items():
        original = json.loads(path.read_text())[0]
        source = root / ('third_party/sglang' if arm == 'fixed2' else '.runtime-cache/agentx/public-sglang')
        validate_revision(source, original['revision'])
        command = list(original['command'])
        runtime.OWNER = 'asyncep-gate-' + directory.name + '-' + arm
        name = runtime.OWNER
        command[command.index('--name') + 1] = name
        command[command.index('--label') + 1] = 'asyncep.owner=' + runtime.OWNER
        env = next(i for i, v in enumerate(command) if v.startswith('PYTHONPATH='))
        command[env] = command[env].replace('PYTHONPATH=', 'PYTHONPATH=' + hook_container + ':', 1)
        index = command.index(runtime.IMAGE)
        command[index:index] = ['-v', str(hook) + ':' + hook_container + ':ro',
                                '-e', 'ASYNCEP_GATE_ALLOCATOR=1']
        if '--disable-radix-cache' not in command or command[command.index('--chunked-prefill-size') + 1] != '32768':
            raise ValueError('Unexpected frozen cache/chunk configuration')
        if arm == 'fixed2':
            env_values = dict(command[i + 1].split('=', 1) for i in range(index) if command[i] == '-e')
            if env_values.get('SGLANG_DEEPEP_STREAMING_WAVE_SIZE') != '2':
                raise ValueError('Formal configuration is not fixed 2-source')
            if any('SLOT_GPU_WAIT=' in v or 'STRAGGLER_PRIORITY=' in v or 'LOCAL_PRIORITY=' in v for v in command):
                raise ValueError('Gate must not use optional lane/priority treatments')
            overlay = root / '.runtime-cache/h20/source-waves-20261004/runtime/deps/deep_ep'
            for relative, expected in original['deepep_overlay_build']['package_sha256'].items():
                if sha(overlay / relative) != expected:
                    raise ValueError(f'Formal DeepEP overlay changed: {relative}')
        else:
            config = root / original['server_overrides']['deepep_config']['path']
            if sha(config) != original['server_overrides']['deepep_config']['sha256']:
                raise ValueError('Tuned public DeepEP configuration changed')
        plans[arm] = {'command': command, 'container': name, 'owner': runtime.OWNER,
                      'formal_plan': str(path), 'formal_plan_sha256': sha(path),
                      'revision': original['revision'], 'deepep_overlay_build': original.get('deepep_overlay_build')}
    runtime.save(directory / 'plan.json', {
        'schema': 'async-moe-gate-plan-v1', 'gate_plan': 'async-gate-plan-20261005.md',
        'arms': plans, 'subset_sha256': sha(payload), 'allocator_hook_sha256': sha(hook / 'sitecustomize.py'),
        'soak': {'rate': .5, 'requests': 918, 'arrival_window_s': 1836, 'last_send_s': 1834,
                 'order': 'Frozen 64-request order repeated; no flush between cycles.',
                 'first_last_windows': '0..300 and 1536..1836 have identical 150-request order.',
                 'latency_drift_limit_percent': 3, 'memory_growth_tolerance_mib': 64},
        'burst': {'subset_indices': WIDE, 'rate': 1e6, 'requests': 8,
                  'timing_boundary': 'actual send to verified SSE stream end',
                  'statistic': 'request latency geometric mean', 'regression_limit_percent': 3},
        'profile': 'off', 'monitor_interval_s': 1, 'allocator_rss_interval_s': 30,
        'request_timeout_s': 180, 'drain_timeout_s': 240,
        'command_changes_from_formal': ['Owned container name/label', 'Read-only allocator hook mount, import path and enable flag'],
    })
    return plans, items


def resources(url, name):
    with load.fetch(url, '/server_info', timeout=60) as response:
        info = json.load(response)
    allocators = [state['async_gate_allocator'] for state in info['internal_states']]
    if {a['dp_rank'] for a in allocators} != set(range(8)):
        raise ValueError('Missing allocator counters from one or more DP workers')
    top = runtime.call(['docker', 'top', name, '-eo', 'pid,rss,comm'], capture_output=True).stdout
    rss = []
    for line in top.splitlines()[1:]:
        pid, kib, process = line.split(None, 2)
        rss.append({'pid': int(pid), 'rss_kib': int(kib), 'process': process})
    return {'allocators': allocators, 'processes': rss, 'rss_kib_total': sum(r['rss_kib'] for r in rss)}


class ResourceMonitor:
    def __init__(self, directory, name):
        self.directory, self.name = directory, name
        self.stop_event = threading.Event()
        self.rows = []

    def start(self):
        origin = time.monotonic()
        def loop():
            with (self.directory / 'resources.jsonl').open('x') as stream:
                while True:
                    row = {'time_s': time.monotonic() - origin}
                    try:
                        row.update(resources(runtime.URL, self.name))
                        with load.fetch(runtime.URL, '/metrics', timeout=30) as response:
                            row['metrics'] = response.read().decode()
                    except Exception as exc:
                        row['error'] = str(exc)
                    self.rows.append(row)
                    stream.write(json.dumps(row) + '\n'); stream.flush()
                    if self.stop_event.wait(30):
                        return
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        self.thread.join(100)
        if self.thread.is_alive():
            raise RuntimeError('Resource monitor did not stop')


def replay(directory, name, items, rate):
    directory.mkdir(parents=True)
    gpu = GpuMonitor(directory / 'gpu-monitor.jsonl', container=name, interval_s=1).start()
    resource = ResourceMonitor(directory, name).start()
    try:
        result = load.run_load(runtime.URL, items, rate, directory, timeout=180, drain=240)
        runtime.save(directory / 'summary.json', result)
    finally:
        resource.stop()
        monitor = gpu.stop()
        runtime.save(directory / 'gpu-monitor.json', monitor)
    # Include an explicit final cumulative counter sample; never reset counters.
    resource.rows.append({'time_s': result['runner_exit_s'], **resources(runtime.URL, name)})
    runtime.save(directory / 'final-resources.json', resource.rows[-1])
    if rate == .5:
        verdict = soak_verdict(read_rows(directory / 'requests.jsonl'), result['window_s'],
                               read_rows(directory / 'gpu-monitor.jsonl'), resource.rows, monitor)
        runtime.save(directory / 'verdict.json', verdict)
        print('SOAK', json.dumps(verdict['checks']), flush=True)
    print('COMPLETE', directory.name, result['statuses'], flush=True)


def run_arm(plan, arm, directory, items):
    deadline = time.monotonic() + 120
    while not runtime.gpu_idle() and time.monotonic() < deadline:
        time.sleep(2)
    if not runtime.gpu_idle():
        raise RuntimeError('GPUs must be idle; refusing to compete with another task')
    runtime.OWNER = plan['owner']
    name = plan['container']
    started, follower = False, None
    session = directory / arm
    session.mkdir()
    try:
        runtime.call(plan['command'], capture_output=True)
        started = True
        with (session / 'server.log').open('w') as log:
            follower = subprocess.Popen(['docker', 'logs', '-f', name], stdout=log, stderr=subprocess.STDOUT)
            runtime.wait_ready(name)
            print('READY', name, flush=True)
            initial = resources(runtime.URL, name)
            runtime.save(session / 'initial-resources.json', initial)
            with load.fetch(runtime.URL, '/server_info', timeout=60) as response:
                info = json.load(response)
            runtime.save(session / 'server-info.json', info)
            if info.get('disable_radix_cache') is not True or info.get('chunked_prefill_size') != 4096:
                raise ValueError('Resolved cache/per-DP chunk configuration mismatch')
            # Match formal warmup, then compile the wide cohort before measurement.
            warm = sorted(items, key=lambda x: x['input_tokens'])[::3][:8]
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda x: load.request(runtime.URL,
                    json.dumps(x['body'], ensure_ascii=False).encode(), x['input_tokens'], 180), warm))
            runtime.save(session / 'warmup.json', results)
            replay(session / 'warmup-wide', name, [items[i] for i in WIDE], 1e6)
            replay(session / 'burst', name, [items[i] for i in WIDE], 1e6)
            if arm == 'fixed2':
                runtime.save(directory / 'status.json', {'phase': 'soak', 'container': name,
                             'started_at': time.strftime('%Y-%m-%d %H:%M:%S %z'), 'duration_s': 1836})
                print('SOAK_START', time.strftime('%Y-%m-%d %H:%M:%S %z'), flush=True)
                replay(session / 'soak', name, [items[i % 64] for i in range(918)], .5)
    finally:
        if started:
            runtime.owned_stop(name)
        if follower:
            try:
                follower.wait(timeout=30)
            except subprocess.TimeoutExpired:
                follower.terminate(); follower.wait(timeout=10)
    print('STOPPED', name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--run', action='store_true', help='Default is a frozen dry-run plan.')
    args = p.parse_args()
    if not re.fullmatch(r'[a-z0-9-]+', args.run_id):
        p.error('Use a simple unique lowercase run ID')
    root = args.project_root.resolve()
    runtime.ROOT = root
    directory = root / '.runtime-cache/h20/async-gate-20261005' / args.run_id
    directory.mkdir(parents=True, exist_ok=False)
    plans, items = prepare(root, directory)
    if not args.run:
        print(directory / 'plan.json'); return
    try:
        for arm in ('fixed2', 'public'):
            run_arm(plans[arm], arm, directory, items)
        burst = burst_verdict(read_rows(directory / 'public/burst/requests.jsonl'),
                              read_rows(directory / 'fixed2/burst/requests.jsonl'))
        burst['checks']['environment_qualified'] = all(
            json.loads((directory / arm / 'burst/gpu-monitor.json').read_text())['qualified']
            for arm in ('public', 'fixed2'))
        burst['passed'] = all(burst['checks'].values())
        soak = json.loads((directory / 'fixed2/soak/verdict.json').read_text())
        result = {'passed': burst['passed'] and soak['passed'], 'burst': burst, 'soak': soak,
                  'reused_evidence': ['Full-wave bitwise/oracle/logprob correctness',
                                      'Early W13/return trace mechanism', 'Formal 0.25/0.375/0.5 and single-request controls']}
        runtime.save(directory / 'verdict.json', result)
        runtime.save(directory / 'status.json', {'phase': 'complete', 'passed': result['passed']})
        print('GATE', json.dumps({'passed': result['passed'], 'burst': burst}), flush=True)
        if not result['passed']:
            sys.exit(2)
    except Exception as exc:
        runtime.save(directory / 'status.json', {'phase': 'error', 'error': repr(exc)})
        raise


if __name__ == '__main__':
    main()

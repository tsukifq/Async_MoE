#!/usr/bin/env python3
"""Finite paired DP8/EP8 AgentX-derived prefill arrival-rate exploration."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

import prefill_load as load
import run_agentx_compare as runtime
import h20_copy_submit_config as copy_submit
import service_overrides as overrides
import profile_agentx_cases as probes

sys.path.insert(0, str(runtime.ROOT))
from benchmarks.common.gpu_monitor import GpuMonitor
from benchmarks.common.records import create_manifest, digest, register_artifact, write_json


def container_environment(command):
    index = command.index(runtime.IMAGE)
    return dict(command[i + 1].split('=', 1) for i in range(index) if command[i] == '-e')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rates', type=float, nargs='+', default=[.25, .375, .5],
                   help='Ordered rates measured in one service process; flush cache between points')
    p.add_argument('--arms', choices=('public', 'asyncep'), nargs='+',
                   default=['public', 'asyncep'], help='Service arms to measure')
    p.add_argument('--arm-order', choices=('public-first', 'asyncep-first'),
                   help='Explicit order for a counterbalanced independent comparison')
    p.add_argument('--asyncep-revision', default='abe0f2c526a31ef7941fca7bb9cc273e22ae4495')
    p.add_argument('--gemm-m-hint', default='off', help='off, auto, or positive rows per expert')
    p.add_argument('--gemm-num-sms', type=int, help='Explicit streaming GEMM SM quota')
    copy_submit.add_arguments(p)
    overrides.add_arguments(p)
    p.add_argument('--pair-id', help='Shared ID across arms of one counterbalanced block; default output name')
    p.add_argument('--repeat-id', default='0', help='Independent restart block ID')
    p.add_argument('--arm-label', help='Manifest arm name for a single --arms run; distinct labels allow A/A')
    p.add_argument('--monitor-interval', type=float, default=1.0, help='GPU sampling period while sending load')
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    if len(set(args.arms)) != len(args.arms):
        p.error('--arms must not contain duplicates')
    copy_submit.validate_arguments(args, p, 'asyncep')
    overrides.validate(args, p, runtime.ROOT)
    if args.arm_label is not None and (len(args.arms) != 1 or not re.fullmatch(r'[A-Za-z0-9_.-]+', args.arm_label)):
        p.error('--arm-label needs exactly one --arms value and a simple name')
    if args.monitor_interval <= 0:
        p.error('--monitor-interval must be positive')
    if not re.fullmatch(r'[0-9a-f]{40}', args.asyncep_revision):
        p.error('--asyncep-revision must be a full commit SHA')
    args.gemm_m_hint = args.gemm_m_hint.strip().lower()
    if args.gemm_m_hint not in ('off', 'auto') and not (
            args.gemm_m_hint.isascii() and args.gemm_m_hint.isdecimal() and int(args.gemm_m_hint) > 0):
        p.error('--gemm-m-hint must be off, auto, or a positive integer')
    if args.gemm_num_sms is not None and args.gemm_num_sms <= 0:
        p.error('--gemm-num-sms must be positive')
    if args.output.exists() or any(not math.isfinite(r) or r <= 0 for r in args.rates):
        p.error('Use a fresh output directory and positive finite rates')
    if len(set(args.rates)) != len(args.rates):
        p.error('--rates must not contain duplicates')
    subset = json.loads((args.subset / 'manifest.json').read_text())
    if digest(args.subset / 'requests.json') != subset['payload_sha256']:
        raise ValueError('Subset hash mismatch')
    items = json.loads((args.subset / 'requests.json').read_text())
    for item in items:
        if hashlib.sha256(json.dumps(item['body'], ensure_ascii=False).encode()).hexdigest() != item['body_sha256']:
            raise ValueError('Request hash mismatch')
    revisions = {arm: revision for arm, revision in
                 {'public': 'f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb',
                  'asyncep': args.asyncep_revision}.items() if arm in args.arms}
    for arm, revision in revisions.items():
        source = runtime.PUBLIC if arm == 'public' else runtime.ROOT / 'third_party/sglang'
        actual = runtime.call(['git', '-C', str(source), 'rev-parse', 'HEAD'], capture_output=True).stdout.strip()
        if actual != revision:
            raise ValueError(f'Unqualified {arm} revision {actual}')
        runtime.call(['git', '-C', str(source), 'diff', '--exit-code', 'HEAD', '--'])
    args.output.mkdir(parents=True)
    write_json(args.output / 'subset-manifest.json', subset)
    plans = []
    order = ['asyncep', 'public'] if args.arm_order == 'asyncep-first' else ['public', 'asyncep']
    for arm in order:
        if arm not in args.arms:
            continue
        runtime.OWNER = 'asyncep-prefill-' + args.output.name
        name, command = runtime.server_command(arm)
        command, overlay_build = copy_submit.configure(command, args, arm=arm, cache=runtime.CACHE, image=runtime.IMAGE)
        command[command.index('--chunked-prefill-size') + 1] = '32768'
        key = 'SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024'
        command[command.index(key)] = key.split('=')[0] + ('=4096' if arm == 'asyncep' else '=1024')
        index = command.index(runtime.IMAGE)
        flags = {'SGLANG_DEEPEP_TIMELINE': 0,
                 'SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION': int(arm == 'asyncep'),
                 'SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE': int(arm == 'asyncep')}
        if arm == 'asyncep':
            flags['SGLANG_DEEPEP_STREAMING_EXPECTED_M_PER_EXPERT'] = args.gemm_m_hint
            if args.gemm_num_sms is not None:
                flags['SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS'] = args.gemm_num_sms
        command[index:index] = [part for key, value in flags.items() for part in ('-e', f'{key}={value}')]
        command.append('--disable-radix-cache')
        # The contract fixes the measured workload; server variants are treatments.
        engine_arguments = command[command.index('sglang.launch_server') + 1:]
        command, server_overrides = overrides.apply(command, args, root=runtime.ROOT, image=runtime.IMAGE)
        plans.append({'rates': args.rates, 'arm': arm, 'name': name, 'owner': runtime.OWNER,
                      'command': command, 'revision': revisions[arm], 'deepep_overlay_build': overlay_build,
                      'engine_arguments': engine_arguments, 'server_overrides': server_overrides})
    write_json(args.output / 'plan.json', plans)
    if not args.run:
        print('DRY RUN:', args.output, flush=True)
        return
    results = []
    for plan in plans:
        results.extend(run_session(args, plan, subset, items))
        write_json(args.output / 'results.json', results)


def point_contract(args, plan, subset, items, point, rate):
    return {'adapter': 'prefill_open_loop', 'benchmark_level': 'end_to_end',
            'benchmark_scope': 'agentx_subset_dp8_ep8_prefill', 'profile': 'off',
            'timing_boundary': 'actual_send_to_stream_end', 'cache_state': 'radix_disabled',
            'image_digest': runtime.IMAGE, 'model_config_sha256': digest(runtime.MODEL / 'config.json'),
            'engine_arguments': plan['engine_arguments'],
            'subset_sha256': subset['payload_sha256'], 'schedule': 'fixed interval, frozen order',
            # Prevent comparisons against independently restarted points or a different warm history.
            'process_reuse': {'rate_sequence': plan['rates'], 'point': point,
                             'warmup': 'eight representative requests once per arm startup',
                             'boundary': 'complete cohort, then successful flush before next rate'},
            'rate': rate, 'requests': len(items), 'max_inflight': 32, 'request_timeout_s': 180,
            'final_drain_s': 240, 'sender_lag_budget_s': .1, 'slo': None,
            'environment_monitor': {'interval_s': args.monitor_interval, 'window': 'load_send_and_drain'},
            'cases': [{'id': 'cohort', 'rate': rate, 'requests': len(items),
                       'subset_sha256': subset['payload_sha256']}]}


def measure_point(args, plan, items, rate, directory):
    """Measure only this rate. Never allow timed-out workers to leak into the next rate."""
    flush_started = time.monotonic()
    probes.flush_cache()  # Retries only while the server still has pending cleanup.
    write_json(directory / 'cache-reset.json', {'successful': True,
                                               'elapsed_s': time.monotonic() - flush_started})
    with load.fetch(runtime.URL, '/metrics') as response:
        before = response.read().decode()
    (directory / 'metrics-before.txt').write_text(before)
    metrics, stop_metrics = [], threading.Event()

    def sample_metrics():
        with (directory / 'metrics-samples.jsonl').open('w') as stream:
            while not stop_metrics.is_set():
                try:
                    with load.fetch(runtime.URL, '/metrics') as response:
                        raw = response.read().decode()
                    metrics.append(raw)
                    stream.write(json.dumps({'monotonic_s': time.monotonic(), 'metrics': raw}) + '\n')
                    stream.flush()
                except Exception as exc:
                    stream.write(json.dumps({'error': str(exc)}) + '\n')
                stop_metrics.wait(2)

    metrics_thread = threading.Thread(target=sample_metrics, daemon=True)
    monitor = None
    metrics_thread.start()
    try:
        print('MEASURING', plan['arm'], rate, flush=True)
        monitor = GpuMonitor(directory / 'gpu-monitor.jsonl', container=plan['name'],
                             interval_s=args.monitor_interval).start()
        summary = load.run_load(runtime.URL, items, rate, directory)
    finally:
        stop_metrics.set()
        if monitor is not None:
            gpu_monitor = monitor.stop()
            write_json(directory / 'gpu-monitor.json', gpu_monitor)
        metrics_thread.join(12)
    if metrics_thread.is_alive():
        raise RuntimeError('Metrics sampler did not stop; refusing to reuse service')
    with load.fetch(runtime.URL, '/metrics') as response:
        after = response.read().decode()
    (directory / 'metrics-after.txt').write_text(after)
    summary['dp_observations'] = load.dp_observations(before, after, metrics)
    summary['ep_workload_verified'] = False
    summary['sender_qualified'] = summary['sender_lag_max_s'] is not None and summary['sender_lag_max_s'] <= .1
    write_json(directory / 'summary.json', summary)
    write_json(directory / 'cohort.json', {
        'schema': 'async-moe-prefill-cohort-v1', 'rate': rate,
        'subset_sha256': args.subset_sha256, 'summary': summary,
        'requests': [json.loads(line) for line in (directory / 'requests.jsonl').read_text().splitlines()],
        'gpu_monitor': gpu_monitor})
    if summary['statuses'] != {'COMPLETED': len(items)}:
        raise RuntimeError('Cohort did not fully complete; refusing to reuse service')
    return {'arm': plan['arm'], 'rate': rate, 'environment_qualified': gpu_monitor['qualified'],
            'environment_problems': gpu_monitor['problems'], **summary}


def run_session(args, plan, subset, items):
    """One service start, one warmup, then ordered and separately scored rate points."""
    runtime.OWNER = plan['owner']
    if not runtime.gpu_idle():
        raise RuntimeError('GPUs occupied; refusing to launch')
    args.subset_sha256 = subset['payload_sha256']
    session = args.output / ('session-' + plan['arm'])
    session.mkdir()
    results, started, follower, directory = [], False, None, None
    timing = {'rates': plan['rates'], 'points': []}
    begin = time.monotonic()
    try:
        runtime.call(plan['command'], capture_output=True)
        started = True
        print('STARTED', plan['arm'], plan['rates'], flush=True)
        with (session / 'server.log').open('w') as log:
            follower = subprocess.Popen(['docker', 'logs', '-f', plan['name']], stdout=log, stderr=subprocess.STDOUT)
            runtime.wait_ready(plan['name'])
            timing['startup_s'] = time.monotonic() - begin
            with load.fetch(runtime.URL, '/get_server_info') as response:
                info = json.load(response)
            effective_args = info.get('server_args', info)
            if effective_args.get('disable_radix_cache') is not True:
                raise ValueError('Could not verify radix cache disabled')
            if effective_args.get('chunked_prefill_size') != 4096 or effective_args.get('dp_size') != 8:
                raise ValueError('Unexpected resolved DP/chunk configuration')
            warm_started = time.monotonic()
            warm_items = sorted(items, key=lambda x: x['input_tokens'])[::3][:8]
            with ThreadPoolExecutor(max_workers=8) as pool:
                warm = list(pool.map(lambda x: load.request(runtime.URL,
                                json.dumps(x['body'], ensure_ascii=False).encode(), x['input_tokens'], 180), warm_items))
            timing['warmup_s'] = time.monotonic() - warm_started
            write_json(session / 'warmup.json', warm)
            write_json(session / 'server-info.json', info)
            for point, rate in enumerate(plan['rates']):
                directory = args.output / f"r{point}-{plan['arm']}"
                manifest = create_manifest(directory, root=runtime.ROOT, arm=args.arm_label or plan['arm'],
                    pair_id=(args.pair_id or args.output.name) + '-r' + str(point), repeat_id=args.repeat_id,
                    contract=point_contract(args, plan, subset, items, point, rate),
                    treatment={'revision': plan['revision'],
                               'environment': container_environment(plan['command']),
                               'server_overrides': plan['server_overrides'],
                               'deepep_overlay_build': plan['deepep_overlay_build']}, command=plan['command'])
                write_json(directory / 'server-info.json', info)
                write_json(directory / 'warmup.json', warm)
                write_json(directory / 'session.json', {'session': session.name, 'point': point,
                    'rates': plan['rates'], 'warmup_shared': True, 'independent_restart_id': args.repeat_id})
                point_started = time.monotonic()
                result = measure_point(args, plan, items, rate, directory)
                timing['points'].append({'point': point, 'rate': rate, 'elapsed_s': time.monotonic() - point_started})
                # Copy a stable prefix; the live session log must not mutate a registered artifact.
                shutil.copyfile(session / 'server.log', directory / 'server.log')
                for path in sorted(directory.iterdir()):
                    if path.is_file() and path.name not in ('manifest.json', 'status.json'):
                        register_artifact(directory, manifest, 'cohort' if path.name == 'cohort.json' else 'raw', path)
                write_json(directory / 'status.json', {'status': 'COMPLETE', 'all_requests_completed': True,
                                                       'qualification': 'EXPLORATORY'})
                results.append(result)
                write_json(session / 'results.json', results)
                write_json(session / 'timing.json', timing)
                print('RESULT', json.dumps(result), flush=True)
                directory = None
    except Exception as exc:
        failure = {'status': 'FAILED', 'error': str(exc)}
        write_json(session / 'status.json', failure)
        if directory is not None and directory.exists():
            write_json(directory / 'status.json', failure)
        raise
    finally:
        stop_started = time.monotonic()
        try:
            if started:
                runtime.owned_stop(plan['name'])
        finally:
            if follower:
                try:
                    follower.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    follower.terminate()
                    follower.wait(timeout=5)
            timing['stop_s'] = time.monotonic() - stop_started
            timing['total_s'] = time.monotonic() - begin
            write_json(session / 'timing.json', timing)
    write_json(session / 'status.json', {'status': 'COMPLETE'})
    return results


if __name__ == '__main__':
    main()

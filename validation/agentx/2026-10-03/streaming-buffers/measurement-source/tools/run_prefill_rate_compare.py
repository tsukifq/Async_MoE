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
import subprocess
import sys
import threading
import time

import prefill_load as load
import run_agentx_compare as runtime
import h20_copy_submit_config as copy_submit
import profile_agentx_cases as probes

sys.path.insert(0, str(runtime.ROOT))
from benchmarks.common.records import create_manifest, digest, register_artifact, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rates', type=float, nargs='+', default=[.125, .5])
    p.add_argument('--arms', choices=('public', 'asyncep'), nargs='+',
                   default=['public', 'asyncep'], help='Service arms to measure')
    p.add_argument('--arm-order', choices=('public-first', 'asyncep-first'),
                   help='Explicit order for a counterbalanced independent comparison')
    p.add_argument('--asyncep-revision', default='abe0f2c526a31ef7941fca7bb9cc273e22ae4495')
    p.add_argument('--gemm-m-hint', default='off', help='off, auto, or positive rows per expert')
    p.add_argument('--gemm-num-sms', type=int, help='Explicit streaming GEMM SM quota')
    copy_submit.add_arguments(p)
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    if len(set(args.arms)) != len(args.arms):
        p.error('--arms must not contain duplicates')
    copy_submit.validate_arguments(args, p, 'asyncep')
    if not re.fullmatch(r'[0-9a-f]{40}', args.asyncep_revision):
        p.error('--asyncep-revision must be a full commit SHA')
    args.gemm_m_hint = args.gemm_m_hint.strip().lower()
    if args.gemm_m_hint not in ('off', 'auto') and not (
            args.gemm_m_hint.isascii() and args.gemm_m_hint.isdecimal() and int(args.gemm_m_hint) > 0):
        p.error('--gemm-m-hint must be off, auto, or a positive integer')
    if args.gemm_num_sms is not None and args.gemm_num_sms <= 0:
        p.error('--gemm-num-sms must be positive')
    if args.output.exists() or any(not math.isfinite(r) or r <= 0 for r in args.rates):
        p.error('Use a fresh output directory and positive rates')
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
    for point, rate in enumerate(args.rates):
        order = ['public', 'asyncep'] if point % 2 == 0 else ['asyncep', 'public']
        if args.arm_order:
            order = ['public', 'asyncep'] if args.arm_order == 'public-first' else ['asyncep', 'public']
        for arm in order:
            if arm not in args.arms:
                continue
            runtime.OWNER = 'asyncep-prefill-' + args.output.name + '-r' + str(point)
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
            plans.append({'point': point, 'rate': rate, 'arm': arm, 'name': name, 'owner': runtime.OWNER,
                          'command': command, 'revision': revisions[arm], 'deepep_overlay_build': overlay_build})
    write_json(args.output / 'plan.json', plans)
    if not args.run:
        print('DRY RUN:', args.output, flush=True)
        return
    results = []
    for plan in plans:
        arm, rate = plan['arm'], plan['rate']
        runtime.OWNER = plan['owner']
        if not runtime.gpu_idle():
            raise RuntimeError('GPUs occupied; refusing to launch')
        directory = args.output / f"r{plan['point']}-{arm}"
        contract = {'adapter': 'prefill_open_loop', 'benchmark_level': 'end_to_end',
                    'benchmark_scope': 'agentx_subset_dp8_ep8_prefill', 'profile': 'off',
                    'timing_boundary': 'actual_send_to_stream_end', 'cache_state': 'radix_disabled',
                    'image_digest': runtime.IMAGE, 'model_config_sha256': digest(runtime.MODEL / 'config.json'),
                    'engine_arguments': plan['command'][plan['command'].index('sglang.launch_server') + 1:],
                    'subset_sha256': subset['payload_sha256'], 'schedule': 'fixed interval, frozen order',
                    'rate': rate, 'requests': len(items), 'max_inflight': 32, 'request_timeout_s': 180,
                    'final_drain_s': 240, 'sender_lag_budget_s': .1, 'slo': None}
        manifest = create_manifest(directory, root=runtime.ROOT, arm=arm,
                                   pair_id=args.output.name + '-r' + str(plan['point']), repeat_id='0',
                                   contract=contract, treatment={'revision': plan['revision'], 'command': plan['command'],
                                                                 'deepep_overlay_build': plan['deepep_overlay_build']},
                                   command=plan['command'])
        started, follower = False, None
        stop_metrics = threading.Event()
        metrics_thread = None
        try:
            runtime.call(plan['command'], capture_output=True)
            started = True
            print('STARTED', arm, rate, flush=True)
            with (directory / 'server.log').open('w') as log:
                follower = subprocess.Popen(['docker', 'logs', '-f', plan['name']], stdout=log, stderr=subprocess.STDOUT)
                runtime.wait_ready(plan['name'])
                with load.fetch(runtime.URL, '/get_server_info') as response:
                    info = json.load(response)
                write_json(directory / 'server-info.json', info)
                effective_args = info.get('server_args', info)
                if effective_args.get('disable_radix_cache') is not True:
                    raise ValueError('Could not verify radix cache disabled')
                if effective_args.get('chunked_prefill_size') != 4096 or effective_args.get('dp_size') != 8:
                    raise ValueError('Unexpected resolved DP/chunk configuration')
                # Eight concurrent representative requests warm every DP without generated history.
                warm_items = sorted(items, key=lambda x: x['input_tokens'])[::3][:8]
                with ThreadPoolExecutor(max_workers=8) as pool:
                    warm = list(pool.map(lambda x: load.request(runtime.URL,
                                    json.dumps(x['body'], ensure_ascii=False).encode(), x['input_tokens'], 180), warm_items))
                write_json(directory / 'warmup.json', warm)
                probes.flush_cache()
                time.sleep(2)
                with load.fetch(runtime.URL, '/metrics') as response:
                    before = response.read().decode()
                (directory / 'metrics-before.txt').write_text(before)
                metrics = []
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
                metrics_thread.start()
                print('MEASURING', arm, rate, flush=True)
                summary = load.run_load(runtime.URL, items, rate, directory)
                stop_metrics.set()
                metrics_thread.join(12)
                time.sleep(2)
                with load.fetch(runtime.URL, '/metrics') as response:
                    after = response.read().decode()
                (directory / 'metrics-after.txt').write_text(after)
                summary['dp_observations'] = load.dp_observations(before, after, metrics)
                summary['ep_workload_verified'] = False
                summary['sender_qualified'] = summary['sender_lag_max_s'] is not None and summary['sender_lag_max_s'] <= .1
                write_json(directory / 'summary.json', summary)
                results.append({'arm': arm, 'rate': rate, **summary})
                print('RESULT', json.dumps(results[-1]), flush=True)
        except Exception as exc:
            write_json(directory / 'status.json', {'status': 'FAILED', 'error': str(exc)})
            raise
        finally:
            stop_metrics.set()
            if started:
                runtime.owned_stop(plan['name'])
            if follower:
                follower.wait(timeout=30)
            if metrics_thread:
                metrics_thread.join(12)
        for path in directory.iterdir():
            if path.is_file() and path.name not in ('manifest.json', 'status.json'):
                register_artifact(directory, manifest, 'prefill-rate', path)
        write_json(directory / 'status.json', {
            'status': 'COMPLETE' if summary['statuses'] == {'COMPLETED': len(items)} else 'INCOMPLETE',
            'qualification': 'EXPLORATORY'})
        write_json(args.output / 'results.json', results)
        time.sleep(5)


if __name__ == '__main__':
    main()

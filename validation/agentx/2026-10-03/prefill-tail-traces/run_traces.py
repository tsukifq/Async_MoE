#!/usr/bin/env python3
"""Capture complete, bounded prefill requests with the qualified single-slot build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
import h20_copy_submit_config as tuning
import prefill_load as load
import profile_agentx_cases as probes
import run_agentx_compare as runtime
from benchmarks.common.records import create_manifest, digest, register_artifact, write_json


def cases():
    subset = ROOT / '.runtime-cache/prefill-rps-20261002/subset'
    manifest = json.loads((subset / 'manifest.json').read_text())
    assert digest(subset / 'requests.json') == manifest['payload_sha256']
    items = json.loads((subset / 'requests.json').read_text())
    for item in items:
        assert hashlib.sha256(json.dumps(item['body'], ensure_ascii=False).encode()).hexdigest() == item['body_sha256']
    prompts = ROOT / '.runtime-cache/agentx-prof/prompts.json'
    prompt = json.loads(prompts.read_text())['long']
    body = dict(model='deepseek-v4-flash-fp8', messages=prompt['messages'], max_tokens=1,
                temperature=0, ignore_eos=True, reasoning_effort='none', stream=True,
                stream_options={'include_usage': True})
    long = dict(id='original-89016', input_tokens=89016, body=body,
                body_sha256=hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest())
    return [('medium-b1', [items[3]]), ('long-b1', [long]),
            ('medium-b8', [items[3]] * 8),
            ('mixed-b8', [items[i] for i in (13, 2, 3, 5, 7, 8, 15, 0)])], {
                str(subset / 'requests.json'): digest(subset / 'requests.json'), str(prompts): digest(prompts)}


def generate(items):
    barrier = threading.Barrier(len(items))
    origin = time.monotonic()
    def one(pair):
        i, item = pair
        payload = json.dumps(item['body'], ensure_ascii=False).encode()
        barrier.wait(timeout=30)
        sent = time.monotonic() - origin
        value = load.request(runtime.URL, payload, item['input_tokens'], 600)
        return dict(sequence=i, request_id=item['id'], body_sha256=item['body_sha256'],
                    input_tokens=item['input_tokens'], sent_s=sent,
                    stream_end_s=time.monotonic() - origin, **value)
    with ThreadPoolExecutor(max_workers=len(items)) as executor:
        rows = list(executor.map(one, enumerate(items)))
    return dict(requests=rows, elapsed_s=time.monotonic() - origin,
                send_spread_s=max(r['sent_s'] for r in rows) - min(r['sent_s'] for r in rows),
                timing_qualification='Diagnostic profiler process; not a profiler-off score')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error('Use a fresh output directory')
    data, source_hashes = cases()
    runtime.OWNER = 'asyncep-' + output.name
    name, command = runtime.server_command('asyncep')
    config = argparse.Namespace(copy_warps=8, copy_device_wait=True, combine_reduce_blocks=16,
        async_gemm=True, skip_streaming_bulk=True, streaming_buffer_slots=1,
        deepep_overlay=ROOT / '.runtime-cache/h20/streaming-buffer-pool-20261003/runtime')
    command, overlay = tuning.configure(command, config, arm='asyncep', cache=runtime.CACHE, image=runtime.IMAGE)
    command[command.index('--chunked-prefill-size') + 1] = '32768'
    k = 'SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024'
    command[command.index(k)] = k.split('=')[0] + '=4096'
    flags = dict(SGLANG_DEEPEP_TIMELINE=0, SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION=1,
                 SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE=1,
                 SGLANG_DEEPEP_STREAMING_EXPECTED_M_PER_EXPERT='off',
                 SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS=78)
    i = command.index(runtime.IMAGE)
    command[i:i] = [x for k, v in flags.items() for x in ('-e', f'{k}={v}')]
    trace_dir = runtime.CACHE / output.name
    i = command.index(runtime.IMAGE) + 1
    command[i:i] = ['nsys', 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
                   '--capture-range=cudaProfilerApi', '--capture-range-end=repeat:8:async',
                   '--output=/cache/' + output.name + '/nsys', '--force-overwrite=false']
    command += ['--enable-layerwise-nvtx-marker', '--disable-radix-cache']
    for submodule, expected in [('sglang', 'de8a23c175f20922fb509226bc645e28fff6b73a'),
                                 ('DeepEP', '51bacc7e4d78eae169fb06aaad77341661d7c24d')]:
        source = ROOT / 'third_party' / submodule
        assert runtime.call(['git', '-C', str(source), 'rev-parse', 'HEAD'], capture_output=True).stdout.strip() == expected
        runtime.call(['git', '-C', str(source), 'diff', '--exit-code', 'HEAD', '--'])
    contract = dict(adapter='prefill_tail_trace', benchmark_level='end_to_end', profile='trace',
        cache_state='radix_disabled', image_digest=runtime.IMAGE,
        model_config_sha256=digest(runtime.MODEL / 'config.json'), input_sources=source_hashes,
        engine_arguments=command[command.index('sglang.launch_server') + 1:],
        capture_boundary='start before request send, stop after every request completed and cache flush succeeded',
        cases=[dict(id=k, input_tokens=[x['input_tokens'] for x in v],
                    body_sha256=[x['body_sha256'] for x in v], repetitions=2) for k, v in data])
    manifest = create_manifest(output, root=ROOT, arm='async-pool1', pair_id=output.name,
                               repeat_id='0', contract=contract,
                               treatment=dict(deepep_overlay_build=overlay), command=command)
    write_json(output / 'plan.json', dict(command=command, contract=contract, trace_dir=str(trace_dir)))
    if not args.run:
        write_json(output / 'status.json', dict(status='PLANNED'))
        return
    if trace_dir.exists():
        raise FileExistsError(trace_dir)
    if not runtime.gpu_idle():
        raise RuntimeError('GPUs occupied; refusing to launch')
    trace_dir.mkdir()
    started, follower, profiling = False, None, False
    results = []
    try:
        runtime.call(command, capture_output=True)
        started = True
        print('STARTED', name, flush=True)
        with (output / 'server.log').open('w') as log:
            follower = subprocess.Popen(['docker', 'logs', '-f', name], stdout=log, stderr=subprocess.STDOUT)
            runtime.wait_ready(name)
            info = probes.request('/get_server_info')
            write_json(output / 'server-info.json', info)
            effective = info.get('server_args', info)
            assert effective['disable_radix_cache'] and effective['chunked_prefill_size'] == 4096
            print('READY', flush=True)
            capture = 0
            for case, items in data:
                probes.flush_cache()
                write_json(output / (case + '-warmup.json'), generate(items))
                print('WARMED', case, flush=True)
                for repetition in range(2):
                    probes.flush_cache()
                    before = probes.request('/metrics')
                    capture += 1
                    label = f'{capture:02d}-{case}-r{repetition}'
                    write_json(output / 'progress.json', dict(capture=capture, case=case, repetition=repetition))
                    print('CAPTURING', label, flush=True)
                    probes.request('/start_profile', dict(activities=['CUDA_PROFILER'],
                                   output_dir='/cache/' + output.name, profile_id=label))
                    profiling = True
                    value = generate(items)
                    probes.flush_cache()
                    probes.request('/stop_profile')
                    profiling = False
                    after = probes.request('/metrics')
                    value.update(case=case, repetition=repetition, capture=capture,
                                 trace=str(trace_dir / f'nsys.{capture}.nsys-rep'),
                                 dp_observations=load.dp_observations(before, after, []))
                    (output / (label + '-metrics-before.txt')).write_text(before)
                    (output / (label + '-metrics-after.txt')).write_text(after)
                    write_json(output / (label + '.json'), value)
                    results.append(value)
                    write_json(output / 'results.json', results)
                    print('CAPTURED', label, value['elapsed_s'], flush=True)
                    # Async Nsight exports must finish before the next range.
                    deadline = time.monotonic() + 120
                    while not Path(value['trace']).exists():
                        if time.monotonic() > deadline:
                            raise TimeoutError(value['trace'])
                        time.sleep(2)
                    time.sleep(2)
            print('ALL_CAPTURES_COMPLETE', flush=True)
    except BaseException as error:
        write_json(output / 'status.json', dict(status='FAILED', error=str(error)))
        raise
    finally:
        if profiling:
            try:
                probes.request('/stop_profile')
            except Exception:
                pass
        if started:
            runtime.owned_stop(name)
        if follower:
            try:
                follower.wait(timeout=30)
            except subprocess.TimeoutExpired:
                follower.terminate()
                follower.wait(timeout=10)
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name not in ('manifest.json', 'status.json'):
            register_artifact(output, manifest, 'prefill-tail-trace', path)
    write_json(output / 'status.json', dict(status='COMPLETE', captures=len(results)))
    print('STOPPED', name, flush=True)


if __name__ == '__main__':
    main()

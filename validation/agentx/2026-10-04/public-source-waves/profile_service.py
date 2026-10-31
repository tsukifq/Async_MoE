#!/usr/bin/env python3
"""Bounded, eight-request native GPU trace; diagnostic timings only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/home/o_qinjin/Async_MoE')
sys.path.insert(0, str(ROOT / 'tools'))
import h20_copy_submit_config as tuning
import service_overrides
import prefill_load as load
import profile_agentx_cases as probes
import run_agentx_compare as runtime
from run_chunk_prefill_compare import configure_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gemm-num-sms', type=int, choices=(78,), default=78)
    tuning.add_arguments(parser)
    service_overrides.add_arguments(parser)
    parser.add_argument("--arm", choices=("public", "asyncep"), required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    tuning.validate_arguments(args, parser, args.arm)
    service_overrides.validate(args, parser, ROOT)
    checkout = ROOT / ('third_party/sglang' if args.arm == 'asyncep' else '.runtime-cache/agentx/public-sglang')
    assert runtime.call(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], capture_output=True).stdout.strip() == args.revision
    runtime.call(['git', '-C', str(checkout), 'diff', '--exit-code', 'HEAD'])
    assert runtime.gpu_idle(), 'GPUs occupied'
    relative = 'public-source-waves-20261004/' + args.name
    directory = runtime.CACHE / relative
    directory.mkdir()
    runtime.OWNER = 'asyncep-public-source-waves-' + args.name
    name, command = runtime.server_command(args.arm)
    command, overlay = tuning.configure(command, args, arm=args.arm, cache=runtime.CACHE, image=runtime.IMAGE)
    command[command.index('--chunked-prefill-size') + 1] = '32768'
    key = 'SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024'
    if args.arm == 'asyncep' and key in command:
        command[command.index(key)] = key.replace('1024', '4096')
    if args.arm == 'asyncep':
        index = command.index(runtime.IMAGE)
        command[index:index] = [p for k, v in {
            'SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION': '1',
            'SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE': '1',
            'SGLANG_DEEPEP_STREAMING_EXPECTED_M_PER_EXPERT': 'off',
            'SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS': '78',
        }.items() for p in ('-e', k + '=' + v)]
    command, overrides = service_overrides.apply(command, args, root=ROOT, image=runtime.IMAGE)
    command.append('--disable-radix-cache')
    command = configure_profile(command, relative, 'trace')
    request_file = ROOT / '.runtime-cache/prefill-rps-20261002/subset/requests.json'
    items = sorted(json.loads(request_file.read_text()), key=lambda r: (-r['input_tokens'], r['id']))[:8]
    runtime.save(directory / 'plan.json', dict(command=command, arm=args.arm, revision=args.revision, overlay=overlay, overrides=overrides,
        subset_sha256=hashlib.sha256(request_file.read_bytes()).hexdigest(),
        request_ids=[r['id'] for r in items], input_tokens=[r['input_tokens'] for r in items], diagnostic_only=True, steps=8, selection='Eight longest frozen subset requests, selected before capture to retain multiple fully populated chunks'))

    def run():
        probes.flush_cache()
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda item: load.request(runtime.URL,
                json.dumps(item['body'], ensure_ascii=False).encode(), item['input_tokens'], 300), items))

    started, follower = False, None
    try:
        runtime.call(command, capture_output=True)
        started = True
        with (directory / 'server.log').open('w') as log:
            follower = subprocess.Popen(['docker', 'logs', '-f', name], stdout=log, stderr=subprocess.STDOUT)
            runtime.wait_ready(name)
            print('READY', args.name, flush=True)
            runtime.save(directory / 'warmup.json', run())
            print('WARMED', args.name, flush=True)
            probes.flush_cache()
            probes.request('/start_profile', {'activities': ['CUDA_PROFILER'], 'num_steps': 8,
                'output_dir': '/cache/' + relative, 'profile_id': 'eight-source-prefill'})
            runtime.save(directory / 'captured.json', run())
            print('CAPTURED', args.name, flush=True)
    finally:
        if started:
            runtime.owned_stop(name)
        if follower:
            follower.terminate()
            follower.wait(timeout=30)


if __name__ == '__main__':
    main()

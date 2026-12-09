"""Server and gateway lifecycle for one arm-block.

An arm is data, not code: image, mounts, PYTHONPATH/env and optional extra
server flags (``benchmarks/configs/prefill_e2e/arms``). The harness owns every
shared server flag (topology, KV capacity, chunking, admission, radix cache,
KV events), so public SGLang and any AsyncMoE candidate differ only in what
their arm spec declares. A new candidate is imported from the docker command
its own launcher recorded (``tools/prefill_e2e.py import-arm``).
"""
import hashlib
import json
from pathlib import Path
import random
import re
import shlex
import subprocess
import threading
import time
import urllib.request

from benchmarks.prefill_e2e.client import OPENER, get, post

HOST_ROOT = Path('/home/o_qinjin/Async_MoE')
CACHE = HOST_ROOT/'.runtime-cache/h20'
OWNER_PREFIX = 'asyncep-prefill-e2e'


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1)+'\n')
    tmp.replace(path)


def call(argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, capture_output=True, **kwargs)


def container_path(host_path, mounts):
    """Map a host path through the arm's bind mounts (longest prefix wins)."""
    host_path = str(Path(host_path).resolve())
    best = max((h for h in mounts if host_path == h or host_path.startswith(h.rstrip('/')+'/')), key=len, default=None)
    if best is None:
        raise ValueError(f'{host_path} is not visible inside the container')
    return mounts[best].split(':')[0]+host_path[len(best):]


def tree_digest(paths):
    """Digest of every file under the arm's declared source paths (code must not change mid-arm)."""
    h = hashlib.sha256()
    count = 0
    for root in sorted(paths):
        root = Path(root)
        files = sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts) if root.is_dir() else [root]
        for p in files:
            h.update(str(p).encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
            count += 1
    return dict(sha256=h.hexdigest(), files=count)


def flag_names(args):
    return [a for a in args if a.startswith('--')]


def server_command(arm, common, *, name, run_dir, port, gateway_port):
    shared = common['server_args']
    overlap = set(flag_names(arm.get('extra_server_args', []))) & set(flag_names(shared))
    if overlap:
        raise ValueError(f'Arm {arm["name"]} overrides harness-owned server flags: {sorted(overlap)}')
    if '--disable-radix-cache' in arm.get('extra_server_args', []):
        raise ValueError('Radix cache is part of the workload; arms cannot disable it')
    mounts = arm['mounts']
    run_container = container_path(run_dir, mounts)
    env = {k: str(v).format(run_dir=run_container) for k, v in arm['env'].items()}
    env['PYTHONPATH'] = ':'.join(arm['pythonpath'])
    cmd = ['docker', 'run', '-d', '--name', name, '--label', f'asyncep.owner={name}', '--gpus', 'all',
           '--shm-size', '32g', '--ulimit', 'memlock=-1', '--user', arm.get('user', '1076:1077'),
           '-p', f'127.0.0.1:{port}:30000', '-p', f'127.0.0.1:{gateway_port}:30001']
    for host, target in mounts.items():
        cmd += ['-v', f'{host}:{target}']
    for k, v in env.items():
        cmd += ['-e', f'{k}={v}']
    cmd += [arm['image'], arm['python'], '-m', 'sglang.launch_server', *shared, *arm.get('extra_server_args', [])]
    return cmd


class Service:
    """One arm's server for one block; reused across that block's (policy, RPS) cells."""

    def __init__(self, arm, common, run_dir, *, port, gateway_port, audit=None):
        self.arm, self.common, self.run_dir = arm, common, Path(run_dir)
        self.name = f'{OWNER_PREFIX}-{hashlib.sha256(str(self.run_dir).encode()).hexdigest()[:10]}-{arm["name"]}'
        self.url = f'http://127.0.0.1:{port}'
        self.gateway_url = f'http://127.0.0.1:{gateway_port}'
        self.port, self.gateway_port = port, gateway_port
        self.audit = audit
        self.started = False
        self.follower = None
        self.gateway_policy = None
        self.abort = lambda: False

    # ------------------------------------------------------------------ server
    def prepare_cache(self):
        """Optional host-side cache preparation before creating a CUDA context."""

    def start(self):
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.prepare_cache()
        self.sources_before = tree_digest(self.arm.get('source_paths', []))
        cmd = server_command(self.arm, self.common, name=self.name, run_dir=self.run_dir,
                             port=self.port, gateway_port=self.gateway_port)
        save(self.run_dir/'command.json', cmd)
        save(self.run_dir/'arm.json', self.arm)
        try:
            call(cmd)
        except BaseException:
            # docker run may leave an owned CREATED container after a bind
            # failure. Let the same finally path remove only that container.
            inspect = subprocess.run(['docker', 'inspect', self.name, '--format',
                '{{index .Config.Labels "asyncep.owner"}}'], capture_output=True, text=True)
            self.started = inspect.returncode == 0 and inspect.stdout.strip() == self.name
            raise
        self.started = True
        self.log = (self.run_dir/'server.log').open('w')
        self.follower = subprocess.Popen(['docker', 'logs', '-f', self.name], stdout=self.log, stderr=subprocess.STDOUT)
        self.wait_ready()
        info = get(self.url+'/server_info', timeout=60)
        save(self.run_dir/'server-info.json', info)
        self.check_info(info)
        return info

    def wait_ready(self, limit_s=3600):
        deadline = time.monotonic()+limit_s
        while time.monotonic() < deadline:
            self.check_audit()
            state = call(['docker', 'inspect', self.name, '--format', '{{.State.Running}}']).stdout.strip()
            if state != 'true':
                raise RuntimeError('Server exited during startup; see server.log')
            try:
                with OPENER.open(self.url+'/health', timeout=5) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(5)
        raise TimeoutError('Server readiness timeout')

    def check_info(self, info):
        wrong = {k: (info.get(k), v) for k, v in self.common['expected_server_info'].items() if info.get(k) != v}
        if wrong:
            raise ValueError(f'Server controls differ from the harness contract: {wrong}')
        if not info.get('kv_events'):
            raise ValueError('KV events publisher is not active; cache-aware policies would route blind')

    def check_audit(self):
        if self.abort():
            raise RuntimeError('STOP_REQUESTED_BY_OWNER')
        if self.audit is not None and self.audit.bad:
            raise RuntimeError('INVALID_EXTERNAL_PROCESS')

    def loads(self):
        return get(self.url+'/v1/loads?include=core')

    def flush(self):
        """Clear the radix cache between cells; refuses while any request is resident."""
        for _ in range(60):
            self.check_audit()
            try:
                with OPENER.open(urllib.request.Request(self.url+'/flush_cache', method='POST'), timeout=60) as r:
                    text = r.read().decode(errors='replace')
                    if r.status == 200:
                        deadline = time.monotonic()+30
                        while time.monotonic() < deadline:
                            self.check_audit()
                            sample = self.loads()
                            ranks = sample.get('loads', [])
                            if len(ranks) == 8 and {x['dp_rank'] for x in ranks} == set(range(8)) and all(
                                x.get('num_running_reqs', 0) == 0 and x.get('num_waiting_reqs', 0) == 0 and
                                x.get('num_total_tokens', 0) == 0 for x in ranks):
                                receipt = dict(response=text, verified_empty_all8=True, loads=sample, time=time.time())
                                with (self.run_dir/'flush-receipts.jsonl').open('a') as stream:
                                    stream.write(json.dumps(receipt)+'\n')
                                return receipt
                            time.sleep(.2)
                        raise ValueError('flush returned200 but all8 retained KV/load did not clear')
            except Exception as e:
                text = str(e)
            time.sleep(2)
        raise RuntimeError(f'flush_cache did not succeed: {text}')

    def warmup(self, spec, seed):
        """Kernel/JIT warmup on random tokens that share no prefix with the workload, then flush."""
        rng = random.Random(seed)
        record = []
        for length in spec['lengths']:
            prefix = [rng.randrange(spec['token_low'], spec['token_high']) for _ in range(length)]
            for extend in (0, spec['cached_extend']):
                ids = prefix+[rng.randrange(spec['token_low'], spec['token_high']) for _ in range(extend)]
                threads = []
                results = {}
                errors = []

                def one(rank, ids=ids):
                    try:
                        body = dict(input_ids=ids, routed_dp_rank=rank, sampling_params=dict(max_new_tokens=1, temperature=0))
                        t0 = time.monotonic()
                        meta = post(self.url+'/generate', json.dumps(body).encode(), 1800)['meta_info']
                        if meta.get('prompt_tokens') != len(ids) or meta.get('completion_tokens') != 1:
                            raise ValueError('warmup accounting mismatch')
                        results[rank] = dict(seconds=time.monotonic()-t0, cached=meta.get('cached_tokens'))
                    except BaseException as error:
                        errors.append(repr(error))

                for rank in range(8):
                    threads.append(threading.Thread(target=one, args=(rank,)))
                    threads[-1].start()
                for t in threads:
                    t.join()
                if errors or set(results) != set(range(8)):
                    raise ValueError('warmup failed on at least one DP: '+repr(errors))
                record.append(dict(length=len(ids), ranks=results))
        flushed = self.flush()
        save(self.run_dir/'warmup.json', dict(spec=spec, seed=seed, requests=record, flush=flushed))

    # ------------------------------------------------------------------ gateway
    def start_gateway(self, policy, policy_args, cell_dir):
        g = self.common['gateway']
        args = [g['binary'], '--host', '0.0.0.0', '--port', '30001', '--worker-urls', 'http://127.0.0.1:30000',
                '--dp-aware', '--policy', policy, *policy_args, *g['args']]
        save(Path(cell_dir)/'gateway-command.json', args)
        log = container_path(Path(cell_dir)/'gateway.log', self.arm['mounts'])
        env = ['-e', f'RUST_LOG={g.get("rust_log", "info,async_moe::dp_rank_decision=debug")}']
        call(['docker', 'exec', '-d', *env, self.name, 'bash', '-c', f'exec {shlex.join(args)} > {shlex.quote(log)} 2>&1'])
        self.gateway_policy = policy
        deadline = time.monotonic()+300
        while time.monotonic() < deadline:
            self.check_audit()
            try:
                with OPENER.open(self.gateway_url+'/readiness', timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise TimeoutError('Gateway readiness timeout; see gateway.log')
        # Load snapshots and KV-event subscriptions start after readiness.
        time.sleep(g['settle_s'])

    def stop_gateway(self):
        if self.gateway_policy is not None:
            subprocess.run(['docker', 'exec', self.name, 'pkill', '-TERM', '-f', 'sgl-model-gateway'], capture_output=True)
            time.sleep(3)
            self.gateway_policy = None

    # ------------------------------------------------------------------ teardown
    def stop(self):
        try:
            self.stop_gateway()
        finally:
            if self.started:
                owner = call(['docker', 'inspect', self.name, '--format', '{{index .Config.Labels "asyncep.owner"}}']).stdout.strip()
                if owner != self.name:
                    raise RuntimeError('Refusing to stop a container this run does not own')
                subprocess.run(['docker', 'stop', '-t', '10', self.name], capture_output=True)
                subprocess.run(['docker', 'rm', self.name], capture_output=True)
            if self.follower:
                try:
                    self.follower.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.follower.terminate()
                self.log.close()
            if self.started:
                after = tree_digest(self.arm.get('source_paths', []))
                save(self.run_dir/'source-verification.json', dict(before=self.sources_before, after=after,
                                                                   unchanged=after == self.sources_before))
                if after != self.sources_before:
                    raise RuntimeError('Arm sources changed during the run')

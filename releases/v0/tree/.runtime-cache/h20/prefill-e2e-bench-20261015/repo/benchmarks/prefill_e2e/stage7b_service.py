"""Reuse the unchanged 7a runtime/observer, add host-side receipts only."""
import importlib.util
import json
from pathlib import Path
import sys
import time

from benchmarks.prefill_e2e.service import Service, call, get, post, save
from benchmarks.prefill_e2e.kv_observer import KVObserver

BASE = Path('/home/o_qinjin/Async_MoE/.runtime-cache/h20/dynamic-pair-control-cost-20261012')
OLD_TOOLS = BASE/'repo/tools'
PREP = BASE/'async-ffn-stage7-v1'
sys.path[:0] = [str(PREP), str(OLD_TOOLS), str(BASE/'async-ffn-finalize-e2e-v3')]
import stage7_clock
from kv_usage_receipt import KVReceipt
from cold_files import load as load_cold
from timing_receipts import validate as validate_cold
from command import native_source, verify_native_loaded
from compare_deepgemm_tail_logprobs import evaluate
import logprob_probe
from config import COHORT


def verify_capacities(info):
    # /server_info's top-level resolved value is max_total_num_tokens;
    # individual scheduler states retain the ServerArgs spelling.
    records = info.get('internal_states', [])
    if len(records) != 8 or any(r.get('max_total_tokens') != 3125504 or
        r.get('memory_usage', {}).get('token_capacity') != 3125504 for r in records):
        raise ValueError('KV3125504 must hold on each of eight schedulers')


class StageService(Service):
    def prepare_cache(self):
        if getattr(self, 'cache_seed_spec', None):
            from benchmarks.prefill_e2e.stage7b_cache import seed
            self.cache_seed_receipt = seed(self.arm, self.run_dir/'cache', self.cache_seed_spec)
            save(self.run_dir/'cache-seed.json', self.cache_seed_receipt)

    def start(self):
        self.kv = None
        self.tap = None
        self.clock_begin = None
        info = super().start()
        verify_capacities(info)
        receipts = [json.loads(p.read_text()) for p in (self.run_dir/'backend').glob('startup-*.json')]
        if len(receipts) != 8:
            raise ValueError('all8 frozen backend receipts missing')
        seed = getattr(self, 'cache_seed_receipt', {})
        if seed.get('seeded') and {(r['extension'], r['extension_sha256']) for r in receipts} != {
                (seed['DeepGEMM_binary'], seed['DeepGEMM_SHA256'])}:
            raise ValueError('loaded DeepGEMM binary differs from same-arm cache donor')
        for r in receipts:
            pre = json.loads((self.run_dir/'backend'/f"pre-context-{r['pid']}.json").read_text())
            wanted = '8' if self.arm['name'] == 'P0' else '32'
            if r['CUDA_DEVICE_MAX_CONNECTIONS'] != wanted or pre['CUDA_DEVICE_MAX_CONNECTIONS'] != wanted:
                raise ValueError('pre-context CUDA connection mismatch')
            if r['alignment'] != (128 if self.arm['name'] == 'P0' else 64) or r['SMs'] != 78 or not r['PDL']:
                raise ValueError('7a actual BM/SM/PDL changed')
            host = stage7_clock.identity()
            if r['time_namespace'] != host['time_namespace'] or r['timens_offsets'] != host['timens_offsets']:
                raise ValueError('worker/host time namespace differs')
        self.native = native_source(json.loads((self.run_dir/'command.json').read_text()))
        actual_image = call(['docker', 'image', 'inspect', self.arm['image'], '--format', '{{.Id}}']).stdout.strip()
        if actual_image != self.arm['image']:
            raise ValueError('image differs from frozen7a')
        save(self.run_dir/'native-binary.json', verify_native_loaded(self.run_dir/'backend', self.native))
        self.clock_begin = stage7_clock.calibrate(self.url, self.run_dir/'clock-map.json', abort=self.abort)
        self.kv = KVReceipt(self.run_dir, self.url, info).__enter__()
        ip = call(['docker', 'inspect', self.name, '--format', '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}']).stdout.strip()
        kv_events = info['kv_events']
        if kv_events.get('dp_size') != 8 or kv_events.get('block_size') != 256:
            raise ValueError('all8 KV event topology/page mismatch')
        self.tap = KVObserver(ip, kv_events['endpoint_port_base'], self.run_dir/'kv-events.jsonl').start()
        return info

    def drain(self):
        for d in range(8):
            post(self.url+'/generate', json.dumps(dict(text='Timer drain.', routed_dp_rank=d,
                rid=f'timer-drain/{time.monotonic_ns()}/{d}', sampling_params=dict(max_new_tokens=1, temperature=0))).encode(), 120)

    def numerical(self):
        source = json.loads((BASE.parents[1]/'prefill-agentx64-20261003/subset/requests.json').read_text())
        prompts = []
        import hashlib
        for i in COHORT:
            text = '\n\n'.join(filter(None, (logprob_probe.text_of(m) for m in source[i]['body']['messages'])))
            prompts.append(dict(id=source[i]['id'], text=text, sha256=hashlib.sha256(text.encode()).hexdigest()))
        ranks = {p['sha256']:d for d, p in enumerate(prompts)}
        coverage = []
        for repeat in ('a', 'b'):
            self.flush()
            def request(path, body):
                self.check_audit()
                key = hashlib.sha256(body['text'].encode()).hexdigest()
                d = ranks[key]
                value = post(self.url+path, json.dumps(dict(body, routed_dp_rank=d,
                    rid=f'stage7b-numerical/{repeat}/{d}')).encode(), 1800)
                if body.get('return_logprob'):
                    meta = value['meta_info']
                    if meta.get('cached_tokens', 0) < 256:
                        raise ValueError('numerical probe did not exercise prefix_lens>0')
                    coverage.append(dict(DP=d, repeat=repeat, cached=meta['cached_tokens']))
                return value
            save(self.run_dir/f'smoke-{repeat}.json', logprob_probe.collect(request, prompts, tail=4096))
        save(self.run_dir/'prefix-probe-coverage.json', coverage)
        self.drain()

    def stop(self):
        errors = []
        def attempt(label, action):
            try:
                action()
            except BaseException as error:
                errors.append(label+': '+repr(error))
        if self.started and self.clock_begin and not (self.audit and self.audit.bad):
            def clock_end():
                self.drain()
                after = stage7_clock.calibrate(self.url, self.run_dir/'clock-map-end.json', abort=self.abort)
                save(self.run_dir/'clock-verification.json', stage7_clock.verify_end(self.clock_begin, after))
            attempt('clock end', clock_end)
            if self.arm['name'] != 'P0':
                attempt('cold treatment', lambda: save(self.run_dir/'actual-treatment.json',
                    validate_cold(load_cold(self.run_dir/'backend'), self.arm['name'])))
        if self.tap:
            def tap_end():
                receipt = self.tap.stop()
                save(self.run_dir/'kv-events-summary.json', receipt)
                if not receipt['valid']:
                    raise ValueError('KV event observer failed')
            attempt('KV events', tap_end)
        if self.kv:
            attempt('KV monitoring', lambda: self.kv.__exit__(None, None, None))
        attempt('owned service teardown', super().stop)
        if self.kv:
            def monitor_valid():
                if not json.loads((self.run_dir/'kv-summary.json').read_text())['valid']:
                    raise ValueError('KV monitoring incomplete')
            attempt('KV monitor qualification', monitor_valid)
        save(self.run_dir/'cleanup.json', dict(passed=not errors, errors=errors))
        if errors:
            raise RuntimeError('service integrity/cleanup: '+repr(errors))

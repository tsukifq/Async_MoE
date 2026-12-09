"""Closed-loop micro requests; timing and CUPTI always use separate services."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

from benchmarks.prefill_e2e.ca_micro_forward import native_rows, shapes, suffix, summarize
from benchmarks.prefill_e2e.ca_service_recovery import ServiceNeedsRestart, recover_requests


def batch(old, svc, prefixes, shape, trial, phase, tag):
    barrier = threading.Barrier(len(shape['ranks']))
    def one(rank):
        rid = f'micro/{tag}/{shape["name"]}/{trial}/{rank}'
        tokens = prefixes[str(shape['context'])] + suffix(shape, trial, rank, phase=phase)
        body = json.dumps(dict(input_ids=tokens, routed_dp_rank=rank, rid=rid,
            sampling_params=dict(max_new_tokens=1, temperature=0))).encode()
        barrier.wait(timeout=60)
        svc.check_audit()
        sent = time.monotonic()
        value = old.service.post(svc.url+'/generate', body, 1800)
        end = time.monotonic()
        meta = value['meta_info']
        if meta['prompt_tokens'] != len(tokens) or meta['completion_tokens'] != 1:
            raise ValueError('micro request accounting mismatch')
        return dict(rid=rid, rank=rank, shape=shape['name'], trial=trial,
            prompt_tokens=meta['prompt_tokens'], cached_tokens=meta.get('cached_tokens', 0),
            sent_s=sent, finished_s=end, prefix_tokens=shape['context'], new_tokens=shape['new'])
    with ThreadPoolExecutor(max_workers=len(shape['ranks'])) as pool:
        result = list(pool.map(one, shape['ranks']))
    if any(r['cached_tokens'] != shape['context'] for r in result):
        raise ValueError('requested prefix was not fully cached: '+repr(result))
    return result


def warm_prefix(old, svc, prefixes, context, ranks, tag):
    # Warm one extra page so the final causal-input page of the prefix is cached.
    def one(rank):
        body = dict(input_ids=prefixes[str(context)] + [29999] * 256,
            routed_dp_rank=rank, rid=f'micro-prefix/{tag}/{context}/{rank}',
            sampling_params=dict(max_new_tokens=1, temperature=0))
        svc.check_audit()
        return old.service.post(svc.url+'/generate', json.dumps(body).encode(), 1800)
    with ThreadPoolExecutor(max_workers=len(ranks)) as pool:
        list(pool.map(one, ranks))


def collect_native(old, svc, requests):
    svc.drain()  # AFTER the measured closed loop; timer-drain IDs are excluded.
    deadline = time.monotonic()+120
    while True:
        try:
            return native_rows(svc.run_dir, requests)
        except ValueError as error:
            pending = any(text in str(error) for text in ('conservation incomplete', 'timer ranks incomplete'))
            if not pending or time.monotonic() > deadline:
                raise
            time.sleep(.2)


def timing_cell(old, svc, recorder, prefixes, shape, update, stop):
    label = shape['name']
    for attempt in range(2):
        directory = svc.run_dir/'cells'/label/f'attempt-{attempt}'
        directory.mkdir(parents=True)
        recorder.quiet30(svc, directory/'pre30.jsonl', stop)
        update('MICRO_TIMING', sample=label, attempt=attempt, service=str(svc.run_dir))
        metric, error = None, None
        try:
            svc.flush()
            for context in (32768, 98304):
                warm_prefix(old, svc, prefixes, context, shape['ranks'], directory.name)
            before = old.inventory(svc.run_dir/'cache')
            requests = []
            for trial in range(30):
                requests.extend(batch(old, svc, prefixes, shape, trial, 'timing', label+'/'+directory.name))
            old.service.save(directory/'requests.json', requests)
            forwards = collect_native(old, svc, requests)
            old.service.save(directory/'forwards.json', forwards)
            after = old.inventory(svc.run_dir/'cache')
            old.service.save(directory/'jit.json', dict(unchanged=before == after, before=before, after=after))
            metric = dict(shape=shape, service=str(svc.run_dir), cell=str(directory),
                JIT_unchanged=before == after, profiler=False, summary=summarize(requests, forwards)[label])
            old.service.save(directory/'metrics.json', metric)
        except BaseException as exc:
            error = exc
        end = (directory/'metrics.json').stat().st_mtime if (directory/'metrics.json').exists() else time.time()
        receipt = recorder.receipt(end)
        old.service.save(directory/'cell-audit.json', receipt)
        recorder.idle_scope()
        if stop():
            raise RuntimeError('owner stop')
        if not receipt['valid']:
            recovery = recover_requests(lambda: old.service.post(svc.url+'/abort_request',
                json.dumps(dict(abort_all=True)).encode(), 60), svc.drain)
            old.service.save(directory/'service-recovery.json', recovery)
            # Retry on a fresh service after a dirty micro attempt. Earlier clean shapes stay selected.
            raise ServiceNeedsRestart('micro audit contaminated; recovery='+repr(recovery))
        if error:
            raise error
        if metric['JIT_unchanged']:
            metric['cell_audit'] = receipt
            return metric, directory
        update('MICRO_JIT_RETRY', sample=label, attempt=attempt)
    raise ValueError('micro JIT did not stabilize after clean retries')


def profile_control(old, svc, action):
    old.service.save(svc.run_dir/'control.json', dict(action=action,
        capture_id=svc.run_dir.name, case='micro-forward', max_forwards=1024))


def finish_profile(old, svc):
    profile_control(old, svc, 'finish')
    deadline = time.monotonic()+180
    while True:
        svc.check_audit()
        states = old.service.get(svc.url+'/server_info', timeout=60)['internal_states']
        if len(states) == 8 and all(s.get('real_row_activity', {}).get('finished') for s in states):
            old.service.save(svc.run_dir/'final-profiler-states.json', states)
            return
        if time.monotonic() > deadline:
            raise TimeoutError('all-eight CUPTI completion')
        time.sleep(.5)


def capture_cell(old, svc, recorder, prefixes, update, stop):
    directory = svc.run_dir/'cells'/'CUPTI'/ 'attempt-0'
    directory.mkdir(parents=True)
    recorder.quiet30(svc, directory/'pre30.jsonl', stop)
    error, metric = None, None
    try:
        # Compile the exact input set before arming CUPTI; then discard all its cached tails.
        svc.flush()
        for context in (32768, 98304):
            warm_prefix(old, svc, prefixes, context, list(range(8)), 'capture-prime')
        for shape in shapes():
            for trial in range(15):
                batch(old, svc, prefixes, shape, trial, 'capture', 'prime')
        svc.flush()
        for context in (32768, 98304):
            warm_prefix(old, svc, prefixes, context, list(range(8)), 'capture-final')
        before = old.inventory(svc.run_dir/'cache')
        profile_control(old, svc, 'capture')
        update('MICRO_CUPTI', service=str(svc.run_dir), target_trials_per_shape=15)
        requests = []
        for shape in shapes():
            for trial in range(15):
                requests.extend(batch(old, svc, prefixes, shape, trial, 'capture', 'captured'))
        # No drain inference is inserted while the capture gate is open.
        finish_profile(old, svc)
        old.service.save(directory/'requests.json', requests)
        forwards = collect_native(old, svc, requests)
        old.service.save(directory/'forwards.json', forwards)
        after = old.inventory(svc.run_dir/'cache')
        metric = dict(service=str(svc.run_dir), cell=str(directory), profiler=True,
            JIT_unchanged=before == after, summary=summarize(requests, forwards))
        old.service.save(directory/'jit.json', dict(unchanged=before == after, before=before, after=after))
        old.service.save(directory/'metrics.json', metric)
    except BaseException as exc:
        error = exc
    end = (directory/'metrics.json').stat().st_mtime if (directory/'metrics.json').exists() else time.time()
    receipt = recorder.receipt(end)
    old.service.save(directory/'cell-audit.json', receipt)
    recorder.idle_scope()
    if not receipt['valid']:
        raise ServiceNeedsRestart('CUPTI cell audit contaminated')
    if error:
        raise error
    if not metric['JIT_unchanged']:
        raise ValueError('CUPTI compiled new JIT files despite exact-shape prime')
    metric['cell_audit'] = receipt
    return metric, directory

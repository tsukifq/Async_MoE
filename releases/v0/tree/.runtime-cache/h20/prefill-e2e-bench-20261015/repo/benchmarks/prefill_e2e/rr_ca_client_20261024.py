"""Frozen fixed/Poisson replay through gateway RR or explicit backend DP.

Request k is due at ``k / rps`` seconds. Requests are never dropped or
throttled by the client. The one exception to the timetable is the dependency
gate: a session's next turn cannot physically reach the prefill service before
its parent prefill has finished, so a request whose dependency is still in
flight at its due time is held until that dependency completes. Holds are
recorded per request; the analysis treats a point with too many holds as being
outside the valid RPS range instead of silently turning it into closed loop.
"""
import json
from pathlib import Path
import threading
import time
import urllib.request
from benchmarks.prefill_e2e.arrivals import times

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, payload, timeout, headers=None):
    request = urllib.request.Request(url, data=payload, method='POST',
                                     headers={'Content-Type': 'application/json', **(headers or {})})
    with OPENER.open(request, timeout=timeout) as response:
        raw = response.read()
        if url.endswith('/abort_request'):
            if response.status != 200:
                raise RuntimeError('owned abort was not accepted')
            return dict(status=response.status,body=raw.decode())
        return json.loads(raw)


def get(url, timeout=5):
    with OPENER.open(url, timeout=timeout) as response:
        return json.loads(response.read())


def replay(workload, rps, directory, *, gateway_url, server_url, timeout=1800, drain=1800,
           gate=True, poll_s=1.0, stop_after_window=True, dispatch_window_only=False, saturation_inflight=384,
           arrival='fixed', arrival_seed=None, frozen_arrivals=None, abort=lambda: False,
           post_fn=post, get_fn=get, clock=time.monotonic, sleep=time.sleep, route_map=None):
    """Replay one cell. Two early stops keep cells bounded without biasing the window:

    * after the window end, dispatch continues only until every window request
      has finished, so the last measured requests still see steady load;
    * if more than ``saturation_inflight`` requests are outstanding, the point
      is past capacity: dispatch stops, the server aborts everything, and the
      cell is reported as saturated (throughput only, no latency claim).

    ``dispatch_window_only`` opts into a strict prefix: issue nothing after
    the window end and drain only requests already dispatched. Planned times
    still cover the entire frozen sequence for prefix/seed verification.
    """
    if dispatch_window_only and not stop_after_window:
        raise ValueError('dispatch_window_only requires stop_after_window')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    requests = workload.requests
    if route_map is not None:
        required = {r['id'] for r in requests if r['sequence'] < workload.window[1]}
        if not required <= route_map.keys() or any(type(route_map[k]) is not int or not 0 <= route_map[k] < 8 for k in required):
            raise ValueError('fixed DP map does not cover the dispatched prefix')
    planned, process = times(requests, rps, arrival=arrival, arrival_seed=arrival_seed, frozen=frozen_arrivals)
    window = list(getattr(workload, 'window', [0, len(requests)]))
    window_end = window[1]
    rows = [dict(sequence=r['sequence'], id=r['id'], root=r['root'], chain=r['chain'], deps=r['deps'],
                 prompt_tokens=r['prompt_tokens'], planned_s=due, status='SCHEDULED')
            for r, due in zip(requests, planned)]
    done = {row['id']: threading.Event() for row in rows}
    lock = threading.Lock()
    state = dict(inflight=0, window_left=sum(r['sequence'] < window_end for r in requests), aborted=False)
    window_done = threading.Event()
    if not state['window_left']:
        window_done.set()
    origin = clock()
    (directory/'arrival-process.json').write_text(json.dumps(dict(arrival=arrival, rps=rps, seed=arrival_seed,
        process_SHA256=process['SHA256'] if process else None, planned_s=planned,
        origin_monotonic_s=origin, window=window,
        original_window=getattr(workload, 'original_window', window),
        dispatch_window_only=dispatch_window_only), indent=1)+'\n')
    stop_poll = threading.Event()
    loads = []

    def poll():
        # Per-DP queue snapshots from the server itself (not the gateway view).
        while not stop_poll.wait(poll_s):
            try:
                value = get_fn(server_url+'/v1/loads?include=core')
                loads.append(dict(t=clock()-origin, loads=value))
            except Exception as e:  # recorded, never fatal: the point is judged on completeness
                loads.append(dict(t=clock()-origin, error=str(e)))

    def worker(r, row):
        try:
            if gate:
                pending = [d for d in r['deps'] if not done[d].is_set()]
                if pending:
                    row['held'] = True
                    row['gate_enter_s'] = clock()-origin
                    for d in pending:
                        while not done[d].wait(.1):
                            if abort():
                                raise RuntimeError('replay stopped by owner/audit')
                    row['held_seconds'] = clock()-origin-row['gate_enter_s']
            if state['aborted']:
                row['status'] = 'NOT_SENT_SATURATED'
                return
            body = dict(input_ids=workload.input_ids(r), rid=r['id'], stream=False,
                        sampling_params=dict(max_new_tokens=1, temperature=0, ignore_eos=True))
            if route_map is not None:
                body['routed_dp_rank'] = route_map[r['id']]
                row['intended_dp_rank'] = body['routed_dp_rank']
            payload = json.dumps(body, separators=(',', ':')).encode()
            row['sent_s'] = clock()-origin
            # x-session-id is the affinity key of rank_consistent_hash; other policies ignore it.
            result = post_fn(gateway_url+'/generate', payload, timeout,
                             {'x-request-id': r['id'], 'x-session-id': r['chain']})
            row['finished_s'] = clock()-origin
            meta = result.get('meta_info', {})
            row.update(status='COMPLETED', prompt_tokens_served=meta.get('prompt_tokens'),
                       cached_tokens=meta.get('cached_tokens'), completion_tokens=meta.get('completion_tokens'),
                       dp_rank=meta.get('dp_rank'), server_e2e_s=meta.get('e2e_latency'))
            if meta.get('prompt_tokens') != r['prompt_tokens'] or meta.get('completion_tokens') != 1:
                row['status'] = 'ACCOUNTING_MISMATCH'
        except Exception as e:
            row.update(status='ABORTED' if state['aborted'] else 'ERROR', error=str(e)[:500], finished_s=clock()-origin)
        finally:
            done[r['id']].set()
            with lock:
                # Write after finished_s: a crash/progress journal, never timing data selection.
                with (directory/'completion-progress.jsonl').open('a') as progress:
                    progress.write(json.dumps({k:row.get(k) for k in
                        ('sequence','status','dp_rank','cached_tokens','sent_s','finished_s')})+'\n')
                state['inflight'] -= 1
                if r['sequence'] < window_end:
                    state['window_left'] -= 1
                    if not state['window_left']:
                        window_done.set()

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    threads = []
    abort_sent = False
    for r, row in zip(requests, rows):
        if dispatch_window_only and r['sequence'] >= window_end:
            row['status'] = 'NOT_SENT_AFTER_WINDOW'
            continue
        if abort():
            state['aborted'] = True
            if not abort_sent:
                try:
                    post_fn(server_url+'/abort_request', json.dumps(dict(abort_all=True)).encode(), 60, {})
                except Exception as e:
                    loads.append(dict(t=clock()-origin, abort_error=str(e)))
                abort_sent = True
        if not state['aborted']:
            delay = origin+row['planned_s']-clock()
            if delay > 0 and r['sequence'] >= window_end and stop_after_window:
                window_done.wait(delay)
            elif delay > 0:
                sleep(delay)
        if state['aborted']:
            row['status'] = 'NOT_SENT_SATURATED'
            continue
        if r['sequence'] >= window_end and stop_after_window and window_done.is_set():
            row['status'] = 'NOT_SENT_AFTER_WINDOW'
            continue
        with lock:
            over = state['inflight'] >= saturation_inflight
            if not over:
                state['inflight'] += 1
        if over:
            state['aborted'] = True
            row['status'] = 'NOT_SENT_SATURATED'
            try:
                post_fn(server_url+'/abort_request', json.dumps(dict(abort_all=True)).encode(), 60, {})
            except Exception as e:
                loads.append(dict(t=clock()-origin, abort_error=str(e)))
            continue
        row['dispatched_s'] = clock()-origin
        row['status'] = 'IN_FLIGHT'
        t = threading.Thread(target=worker, args=(r, row), daemon=True)
        t.start()
        threads.append(t)
    deadline = clock()+drain
    for t in threads:
        while t.is_alive() and clock() < deadline:
            if abort() and not abort_sent:
                state['aborted'] = True
                try:
                    post_fn(server_url+'/abort_request', json.dumps(dict(abort_all=True)).encode(), 60, {})
                except Exception as e:
                    loads.append(dict(t=clock()-origin, abort_error=str(e)))
                abort_sent = True
            t.join(min(.1,max(0,deadline-clock())))
    stop_poll.set()
    poller.join(5)
    for row in rows:
        if row['status'] == 'IN_FLIGHT':
            row['status'] = 'DRAIN_TIMEOUT'
    with (directory/'requests.jsonl').open('w') as f:
        for row in rows:
            f.write(json.dumps(row)+'\n')
    with (directory/'loads.jsonl').open('w') as f:
        for item in loads:
            f.write(json.dumps(item)+'\n')
    summary = dict(rps=rps, requests=len(rows), gate=gate, window_end=window_end, window=window,
                   original_window=getattr(workload, 'original_window', window),
                   dispatch_window_only=dispatch_window_only,
                   dispatched_requests=sum('dispatched_s' in r for r in rows),
                   expected_window_requests=sum(window[0] <= r['sequence'] < window_end for r in rows),
                   arrival=arrival, arrival_seed=arrival_seed, process_SHA256=process['SHA256'] if process else None,
                   saturated_abort=state['aborted'], saturation_inflight=saturation_inflight,
                   statuses={s: sum(r['status'] == s for r in rows) for s in sorted({r['status'] for r in rows})},
                   held=sum(bool(r.get('held')) for r in rows),
                   last_planned_s=rows[-1]['planned_s'], elapsed_s=clock()-origin)
    (directory/'client-summary.json').write_text(json.dumps(summary, indent=1)+'\n')
    return summary

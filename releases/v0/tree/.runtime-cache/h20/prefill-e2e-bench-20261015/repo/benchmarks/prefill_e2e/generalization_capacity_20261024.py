"""T1: page-unique prompts, deterministic LPT, simultaneous HTTP release.

No serving code changes. Payload construction is outside the release interval.
The finite burst is engine capacity, not a Poisson latency measurement.
"""
import hashlib
import json
from pathlib import Path
import threading
import time

from benchmarks.prefill_e2e import rr_ca_client_20261024 as http


class ColdWorkload:
    def __init__(self, source, count):
        if not 1 <= count <= min(384, len(source.requests)):
            raise ValueError('T1 count must fit the approved finite submission cap')
        self.source = source
        self.source_rows = {r['sequence']:r for r in source.requests[:count]}
        self.requests = [dict(r, deps=[], prompt_tokens=r['prompt_tokens']+256,
                             expected_new_tokens=r['prompt_tokens']+256)
                         for r in source.requests[:count]]
        self.window = self.original_window = [0, count]
        self.path, self.manifest = source.path, source.manifest

    def input_ids(self, row):
        # First full page differs for every request, so no other request can
        # supply a page256 prefix, including earlier turns of the same root.
        return [500+row['sequence']]*256 + self.source.input_ids(self.source_rows[row['sequence']])

    def window_receipt(self):
        return dict(actual=self.window, original=self.window, unique_prefix_tokens=256,
                    theoretical_hit_ratio=0., dependency_gate=False,
                    workload='AgentX prompt suffixes with independent unique prefix pages')


def lpt_routes(requests):
    loads = [0]*8
    ranks = {}
    for row in sorted(requests, key=lambda r:(-r['prompt_tokens'], r['sequence'])):
        rank = min(range(8), key=lambda d:(loads[d], d))
        ranks[row['id']] = rank
        loads[rank] += row['prompt_tokens']
    return ranks, loads


def immediate_process(work, block):
    payload = dict(schema='T1-all-at-once-v1', seed=202610241910+block,
                   IDs=[r['id'] for r in work.requests], planned_s=[0.]*len(work.requests))
    payload['SHA256'] = hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return payload


def replay(workload, rps, directory, *, gateway_url, server_url, route_map,
           frozen_arrivals=None, timeout=1800, drain=1800, poll_s=1., abort=lambda:False,
           post_fn=http.post, get_fn=http.get, clock=time.monotonic, **unused):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    requests = workload.requests
    if (len(requests)>384 or any(r['deps'] for r in requests) or
        any(type(route_map.get(r['id'])) is not int or not 0<=route_map[r['id']]<8 for r in requests)):
        raise ValueError('invalid immediate independent burst/rank map')
    rows = [dict(sequence=r['sequence'],id=r['id'],root=r['root'],chain=r['chain'],deps=[],
                 prompt_tokens=r['prompt_tokens'],planned_s=0.,status='SCHEDULED',
                 intended_dp_rank=route_map[r['id']]) for r in requests]
    payloads = [json.dumps(dict(input_ids=workload.input_ids(r),rid=r['id'],stream=False,
                 routed_dp_rank=route_map[r['id']],
                 sampling_params=dict(max_new_tokens=1,temperature=0,ignore_eos=True)),
                 separators=(',',':')).encode() for r in requests]
    release = threading.Barrier(len(rows)+1)
    stop_poll = threading.Event()
    lock = threading.Lock()
    origin = [None]
    loads = []

    def worker(row,payload):
        release.wait()
        try:
            if abort(): raise RuntimeError('owner/audit abort')
            row.update(dispatched_s=clock()-origin[0],sent_s=clock()-origin[0],status='IN_FLIGHT')
            value = post_fn(gateway_url+'/generate',payload,timeout,{'x-request-id':row['id']})
            meta = value['meta_info']
            row.update(finished_s=clock()-origin[0],status='COMPLETED',
                prompt_tokens_served=meta.get('prompt_tokens'),cached_tokens=meta.get('cached_tokens'),
                completion_tokens=meta.get('completion_tokens'),dp_rank=meta.get('dp_rank'))
            if (meta.get('prompt_tokens')!=row['prompt_tokens'] or meta.get('completion_tokens')!=1 or
                meta.get('cached_tokens')!=0 or meta.get('dp_rank')!=row['intended_dp_rank']):
                row['status']='ACCOUNTING_MISMATCH'
        except Exception as error:
            row.update(status='ERROR',error=str(error),finished_s=clock()-origin[0])
        finally:
            with lock:
                with (directory/'completion-progress.jsonl').open('a') as out:
                    out.write(json.dumps(row)+'\n')

    def poll():
        while not stop_poll.wait(poll_s):
            try: loads.append(dict(t=clock()-origin[0],loads=get_fn(server_url+'/v1/loads?include=core')))
            except Exception as error: loads.append(dict(t=clock()-origin[0],error=str(error)))

    threads = [threading.Thread(target=worker,args=(r,p),daemon=True) for r,p in zip(rows,payloads)]
    for thread in threads: thread.start()
    origin[0] = clock()
    poller=threading.Thread(target=poll,daemon=True);poller.start()
    release.wait()
    aborted = False
    deadline=clock()+drain
    while any(t.is_alive() for t in threads) and clock()<deadline:
        if abort() and not aborted:
            aborted=True
            try: http.post(server_url+'/abort_request',b'{"abort_all":true}',60)
            except OSError: pass
        for thread in threads: thread.join(.002)
    stop_poll.set();poller.join(3)
    for row in rows:
        if row['status'] in ('IN_FLIGHT','SCHEDULED'): row['status']='DRAIN_TIMEOUT'
    (directory/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (directory/'loads.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in loads))
    process=frozen_arrivals or {}
    (directory/'arrival-process.json').write_text(json.dumps(dict(arrival='all_at_once',
        process_SHA256=process.get('SHA256'),planned_s=[0.]*len(rows),origin_monotonic_s=origin[0],
        window=workload.window),indent=1)+'\n')
    summary=dict(rps=1,arrival='all_at_once',gate=False,window=workload.window,window_end=len(rows),
        dispatched_requests=sum('sent_s' in r for r in rows),saturated_abort=False,saturation_inflight=384,
        expected_window_requests=len(rows),statuses={s:sum(r['status']==s for r in rows) for s in {r['status'] for r in rows}},
        elapsed_s=clock()-origin[0],held=0,release_span_s=max((r.get('sent_s',0) for r in rows),default=0),
        process_SHA256=process.get('SHA256'),audit_abort=aborted)
    (directory/'client-summary.json').write_text(json.dumps(summary,indent=1)+'\n')
    return summary


def capacity_metric(rows):
    if not rows or any(r['status']!='COMPLETED' or r.get('cached_tokens')!=0 for r in rows):
        raise ValueError('T1 incomplete or nonzero cache hit')
    done=sorted(rows,key=lambda r:(r['finished_s'],r['sequence']))
    lo,hi=len(done)//10,len(done)-len(done)//10
    begin,end=done[lo-1]['finished_s'] if lo else min(r['sent_s'] for r in done),done[hi-1]['finished_s']
    selected=done[lo:hi]
    duration=end-begin
    return dict(stable_seconds=duration,stable_at_least_5min=duration>=300,
        stable_new_tokens_per_s=sum(r['prompt_tokens'] for r in selected)/duration,
        stable_bounds_s=[begin,end],stable_completed=len(selected),
        stable_rule='completion-order middle80%; (completion of preceding item, last retained completion]',
        makespan_s=max(r['finished_s'] for r in done)-min(r['sent_s'] for r in done),
        all_new_tokens=sum(r['prompt_tokens'] for r in done),hit_rate=0.,
        submission_span_s=max(r['sent_s'] for r in done)-min(r['sent_s'] for r in done))

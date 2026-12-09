"""New protocol cell: strict JIT qualification, all-request and all-GPU accounting."""
import json
import hashlib
from pathlib import Path
import time
import urllib.request

from benchmarks.prefill_e2e import extra_decode_analysis as analysis
from benchmarks.prefill_e2e.ca_replay_warmjit_20261021 import jit_delta


class RetryBlock(RuntimeError):
    """External contamination or measured JIT change; never select by performance."""


def abort_http(opener,url,rid):
    request=urllib.request.Request(url+'/abort_request',data=json.dumps(dict(rid=rid)).encode(),
        headers={'Content-Type':'application/json'},method='POST')
    with opener.open(request,timeout=60) as response:
        if response.status!=200:raise RuntimeError('abort was not accepted')
        return dict(status=response.status,body=response.read().decode())


def checkpoint_record(records,lock,path,record,save):
    # service.save uses a fixed .tmp filename: serialize concurrent writers.
    with lock:
        records.append(record)
        save(path,records)


def run(old,svc,recorder,work,campaign,resolved,rate,block,directory,update,stop,*,warmup=False):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    recorder.quiet30(svc,directory/'pre30.jsonl',stop)
    begin=recorder.scope_start
    metric=None
    failure=None
    try:
        svc.flush()
        floor=old.last_forward(svc.run_dir)
        process=old.campaign.frozen_arrivals(campaign,work,block)
        old.service.save(directory/'cell-contract.json',dict(window=work.window,
            rate=rate,block=block,arrival_SHA256=process['SHA256'],forward_floor=floor,
            audit_begin=begin,timed=not warmup,source_version='submitted-output-budget-v1'))
        before=old.inventory(svc.run_dir/'cache')
        clocks=old.cache_diagnostics.clock_anchor()
        svc.kv.phase=('WARM/' if warmup else 'TIMED/')+f'b{block}@{rate:g}'
        svc.start_gateway('rank_total_tokens',resolved['policies']['rank_total_tokens']['args'],directory)
        try:
            update('WARM_REPLAY' if warmup else 'TIMED_REPLAY',arm=svc.arm['name'],block=block,
                rate=rate,cell=str(directory))
            old.client.replay(work,rate,directory/'client',gateway_url=svc.gateway_url,
                server_url=svc.url,arrival='poisson',arrival_seed=process['seed'],frozen_arrivals=process,
                abort=svc.abort,dispatch_window_only=True,**resolved['common']['client'])
        finally:
            svc.stop_gateway()
        if recorder.view.bad:raise RetryBlock('external process during cell')
        svc.drain()
        ceiling=old.last_forward(svc.run_dir)
        after=old.inventory(svc.run_dir/'cache')
        delta=jit_delta(before,after)
        old.service.save(directory/'jit.json',dict(before=before,after=after,delta=delta,unchanged=before==after))
        metric=old.native_metrics(svc.run_dir,directory/'client',work,old.analysis.DEFAULT_RULES,forward_floor=floor)
        metric.update(policy='rank_total_tokens',rps=rate,arrival_block=block,process_SHA256=process['SHA256'],
            service=str(svc.run_dir),JIT_unchanged=before==after,JIT_delta=delta,
            KV_events=svc.tap.receipt(),window_receipt=work.window_receipt(),performance_run=not warmup,
            protocol='submitted-output-budget-v1',forward_floor=floor,forward_ceiling=ceiling)
        interval=old.cache_diagnostics.request_interval(directory/'client',metric)
        if interval['end'] is not None:
            old.cache_diagnostics.wait_for_counter_tail(svc.run_dir,interval['end']+clocks['wall_minus_monotonic_upper_s'])
        end_clocks=old.cache_diagnostics.clock_anchor()
        old.service.save(directory/'cache-clocks.json',dict(begin=clocks,end=end_clocks))
        old.cache_diagnostics.attach(metric,'rank_total_tokens',svc.run_dir,directory/'client',
            [clocks,end_clocks],metric['KV_events'])
        rows=analysis.read_rows(directory/'client/requests.jsonl')
        ids=[r['id'] for r in rows if 'sent_s' in r]
        measured=[r['id'] for r in rows if work.window[0]<=r['sequence']<work.window[1]]
        accounting=analysis.accounting(svc.run_dir,ids,measured,floor=floor,ceiling=ceiling,require_metadata=True)
        old.service.save(directory/'forward-accounting.json',accounting)
        metric['GPU_accounting']={k:v for k,v in accounting.items()if k not in ('per_request','source_SHA256','forward_detail')}
        metric['extra_decode_requests']=sum(v['decode_submissions']>0 for v in accounting['per_request'].values())
        if metric['extra_decode_requests']:
            raise ValueError('protocol version failed: extra decode in replay')
        for row in rows:
            if row['status']!='COMPLETED':continue
            value=accounting['per_request'].get(row['id'],{})
            if value.get('prefill_tokens')!=row['prompt_tokens']-(row.get('cached_tokens')or 0) or value.get('final_outputs')!=1:
                raise ValueError('protocol token/final-prefill conservation failed: '+row['id'])
        metric['request_summary']=analysis.request_summary(directory/'client',work.window)
        metric['measurement_ID_SHA256']=hashlib.sha256(json.dumps(measured,separators=(',',':')).encode()).hexdigest()
        metric['SWA_observation']=analysis.swa_observation(svc.run_dir,directory/'client',work.window,svc.kv.phase)
        metric['request_summary']['valid_arrival'] &= not metric['saturated']
        metric['request_summary']['latency_drift']=metric['latency_drift']
        broken=[p for p in metric['problems']if not(p.startswith('held ')or p.startswith('saturated:'))]
        if broken or not metric['KV_events']['valid']:
            raise ValueError('cell integrity failed: '+repr(broken))
        if warmup:
            svc.flush()
            metric['post_warmup_flush_verified']=True
        old.service.save(directory/'metrics.json',metric)
    except BaseException as error:
        failure=error
    end=(directory/'metrics.json').stat().st_mtime if (directory/'metrics.json').exists()else time.time()
    audit=recorder.receipt(end)
    old.service.save(directory/'cell-audit.json',audit)
    recorder.idle_scope()
    if not audit['valid']:
        old.service.save(directory/'invalid-attempt.json',dict(reason='external GPU/audit',error=repr(failure),audit=audit))
        raise RetryBlock('cell audit contaminated; bounded whole paired-block retry')
    if failure:raise failure
    metric['cell_audit']=audit
    old.service.save(directory/'qualified-metric.json',metric)
    if not warmup and not metric['JIT_unchanged']:
        raise RetryBlock('timed JIT drift; never select a drifting sample')
    return metric

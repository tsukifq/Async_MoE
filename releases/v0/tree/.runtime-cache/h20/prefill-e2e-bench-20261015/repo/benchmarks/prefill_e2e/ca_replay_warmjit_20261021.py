"""Highest-rate warm replay, then at most three clean timed JIT attempts."""
import json
import time

from benchmarks.prefill_e2e.ca_service_recovery import ServiceNeedsRestart, recover_requests


def jit_delta(before, after):
    added=sorted(set(after)-set(before))
    modified=sorted(k for k in set(before)&set(after) if before[k]!=after[k])
    removed=sorted(set(before)-set(after))
    return dict(new_files=len(added),added=added,modified=modified,removed=removed,
        changed=before!=after)


def require_integrity(metric, *, allow_jit_drift=False):
    problems=[p for p in metric['problems'] if not(p.startswith('held ') or p.startswith('saturated:'))]
    if problems or not metric['KV_events']['valid']:
        raise ValueError('cell integrity failed: '+repr(problems))
    if not metric['JIT_unchanged'] and not metric['capacity_abort'] and not allow_jit_drift:
        raise ValueError('unaccepted JIT drift')


def select(candidates):
    if not candidates:raise ValueError('no clean timed candidates')
    for metric,directory in candidates:
        if metric['JIT_unchanged'] or metric['capacity_abort']:return metric,directory
    if len(candidates)<3:return None
    # User-approved rule, fixed before timing: never select by latency.
    return min(candidates,key=lambda item:(item[0]['JIT_delta']['new_files'],item[0]['clean_attempt']))


def attempt_summary(metric,directory):
    return dict(attempt=metric['attempt'],clean_attempt=metric['clean_attempt'],
        directory=str(directory),GM_s=metric['request_latency']['geomean_s'],
        JIT_unchanged=metric['JIT_unchanged'],JIT_delta=metric['JIT_delta'],
        cell_audit=metric['cell_audit'],capacity_abort=metric['capacity_abort'])


def run_cell(old,svc,recorder,workload,campaign,resolved,*,rate,block,label,update,stop,warmup=False):
    attempt=0;candidates=[]
    while True:
        directory=svc.run_dir/('jit-warmup' if warmup else 'cells')/label/f'attempt-{attempt}'
        directory.mkdir(parents=True,exist_ok=False)
        recorder.quiet30(svc,directory/'pre30.jsonl',stop)
        begin=recorder.scope_start;metric=error=None
        update('JIT_WARMUP_STARTING' if warmup else 'CELL_STARTING',sample=label,
            attempt=attempt,clean_attempt=len(candidates),audit_begin=begin,timed=not warmup)
        try:
            svc.flush()
            floor=old.last_forward(svc.run_dir)
            process=old.campaign.frozen_arrivals(campaign,workload,block)
            old.service.save(directory/'cell-contract.json',dict(policy='cache_aware_rank',
                rps=rate,arrival_block=block,forward_floor=floor,process_SHA256=process['SHA256'],
                window=workload.window,audit_begin=begin,timed=not warmup,warmup=warmup))
            clocks=old.cache_diagnostics.clock_anchor()
            svc.kv.phase=('JIT_WARMUP/' if warmup else '')+label+f'/attempt-{attempt}'
            before=old.inventory(svc.run_dir/'cache')
            svc.start_gateway('cache_aware_rank',resolved['policies']['cache_aware_rank']['args'],directory)
            try:
                update('JIT_WARMUP_REPLAYING' if warmup else 'REPLAYING',sample=label,
                    attempt=attempt,service=str(svc.run_dir),rps=rate,timed=not warmup)
                old.client.replay(workload,rate,directory/'client',gateway_url=svc.gateway_url,
                    server_url=svc.url,arrival='poisson',arrival_seed=process['seed'],
                    frozen_arrivals=process,abort=svc.abort,dispatch_window_only=True,
                    **resolved['common']['client'])
            finally:svc.stop_gateway()
            if recorder.view.bad:raise RuntimeError('cell audit contaminated')
            svc.drain()
            after=old.inventory(svc.run_dir/'cache');delta=jit_delta(before,after)
            old.service.save(directory/'jit.json',dict(unchanged=before==after,before=before,after=after,delta=delta))
            metric=old.native_metrics(svc.run_dir,directory/'client',workload,
                {**old.analysis.DEFAULT_RULES,**campaign.get('rules',{})},forward_floor=floor)
            metric.update(policy='cache_aware_rank',rps=rate,arrival_block=block,
                process_SHA256=process['SHA256'],service=str(svc.run_dir),JIT_unchanged=before==after,
                JIT_delta=delta,window_receipt=workload.window_receipt(),KV_events=svc.tap.receipt(),
                attempt=attempt,clean_attempt=len(candidates),performance_run=not warmup,JIT_warmup=warmup)
            interval=old.cache_diagnostics.request_interval(directory/'client',metric)
            if interval['end'] is not None:
                old.cache_diagnostics.wait_for_counter_tail(svc.run_dir,
                    interval['end']+clocks['wall_minus_monotonic_upper_s'])
            end_clocks=old.cache_diagnostics.clock_anchor()
            old.service.save(directory/'cache-clocks.json',dict(begin=clocks,end=end_clocks))
            old.cache_diagnostics.attach(metric,'cache_aware_rank',svc.run_dir,
                directory/'client',[clocks,end_clocks],metric['KV_events'])
            metric=old.direct.enrich(metric)
            if warmup:
                # Complete the untimed replay, then prove the next cell starts cold.
                svc.flush()
                old.service.save(directory/'post-warmup-flush.json',dict(passed=True,checked_by='Service.flush'))
            old.service.save(directory/'metrics.json',metric)
        except BaseException as exc:error=exc
        end=(directory/'metrics.json').stat().st_mtime if (directory/'metrics.json').exists() else time.time()
        receipt=recorder.receipt(end)
        old.service.save(directory/'cell-audit.json',receipt);recorder.idle_scope()
        if stop():raise RuntimeError('owner stop')
        if not receipt['valid']:
            old.service.save(directory/'invalid-attempt.json',dict(reason='cell-only audit failure',error=repr(error),audit=receipt))
            update('INVALID_CELL_ONLY_RETRY',sample=label,attempt=attempt,warmup=warmup)
            recovery=recover_requests(lambda:old.service.post(svc.url+'/abort_request',
                json.dumps(dict(abort_all=True)).encode(),60),svc.drain)
            old.service.save(directory/'service-recovery.json',recovery)
            if recovery['restart_required']:raise ServiceNeedsRestart(recovery['reason'])
            attempt+=1;continue
        if error:raise error
        require_integrity(metric,allow_jit_drift=True)
        metric.update(cell_audit=receipt,sample_label=label)
        if warmup:
            # Only compilation counts and integrity appear in performance reports.
            result=dict(directory=str(directory),rps=rate,arrival_block=block,
                process_SHA256=process['SHA256'],JIT_delta=metric['JIT_delta'],cell_audit=receipt,
                performance_run=False,post_flush=True,capacity_abort=metric['capacity_abort'])
            old.service.save(directory/'warmup-receipt.json',result)
            update('JIT_WARMUP_COMPLETE',rps=rate,new_files=delta['new_files'],capacity_abort=metric['capacity_abort'])
            return result,directory
        candidates.append((metric,directory));chosen=select(candidates)
        if chosen is None:
            update('JIT_CHANGED_RETRY_CELL',sample=label,attempt=attempt,
                clean_attempts=len(candidates),new_files=delta['new_files'])
            attempt+=1;continue
        selected,selected_dir=chosen
        selected=dict(selected,JIT_drift=not selected['JIT_unchanged'],
            JIT_status='JIT 漂移' if not selected['JIT_unchanged'] else 'stable',
            JIT_attempts=[attempt_summary(m,p)for m,p in candidates],
            JIT_selection_rule='first stable; otherwise minimum new files among three clean attempts, earliest on tie; latency never used',
            JIT_clean_attempt_limit=3)
        require_integrity(selected,allow_jit_drift=selected['JIT_drift'])
        old.service.save(svc.run_dir/'cells'/label/'selection.json',dict(selected_directory=str(selected_dir),
            JIT_drift=selected['JIT_drift'],attempts=selected['JIT_attempts'],rule=selected['JIT_selection_rule']))
        return selected,selected_dir

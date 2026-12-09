"""Cell-audited CA replay, parameterized by frozen arrival block and rate."""
import json
import time

from benchmarks.prefill_e2e.ca_cell_audit import require_integrity
from benchmarks.prefill_e2e.ca_service_recovery import ServiceNeedsRestart, recover_requests


def run_cell(old, svc, recorder, workload, campaign, resolved, *, rate, block,
             label, update, stop):
    attempt, jit_changes = 0, 0
    while True:
        directory = svc.run_dir / 'cells' / label / f'attempt-{attempt}'
        directory.mkdir(parents=True)
        recorder.quiet30(svc, directory/'pre30.jsonl', stop)
        begin = recorder.scope_start
        metric, error = None, None
        update('CELL_STARTING', sample=label, attempt=attempt, audit_begin=begin)
        try:
            svc.flush()
            floor = old.last_forward(svc.run_dir)
            process = old.campaign.frozen_arrivals(campaign, workload, block)
            old.service.save(directory/'cell-contract.json', dict(policy='cache_aware_rank',
                rps=rate, arrival_block=block, forward_floor=floor,
                process_SHA256=process['SHA256'], window=workload.window, audit_begin=begin))
            clocks = old.cache_diagnostics.clock_anchor()
            svc.kv.phase = label + f'/attempt-{attempt}'
            before = old.inventory(svc.run_dir/'cache')
            svc.start_gateway('cache_aware_rank', resolved['policies']['cache_aware_rank']['args'], directory)
            try:
                update('REPLAYING', sample=label, attempt=attempt, service=str(svc.run_dir), rps=rate)
                old.client.replay(workload, rate, directory/'client', gateway_url=svc.gateway_url,
                    server_url=svc.url, arrival='poisson', arrival_seed=process['seed'],
                    frozen_arrivals=process, abort=svc.abort,
                    dispatch_window_only=True, **resolved['common']['client'])
            finally:
                svc.stop_gateway()
            if recorder.view.bad:
                raise RuntimeError('cell audit contaminated')
            svc.drain()
            after = old.inventory(svc.run_dir/'cache')
            old.service.save(directory/'jit.json', dict(unchanged=before == after, before=before, after=after))
            metric = old.native_metrics(svc.run_dir, directory/'client', workload,
                {**old.analysis.DEFAULT_RULES, **campaign.get('rules', {})}, forward_floor=floor)
            metric.update(policy='cache_aware_rank', rps=rate, arrival_block=block,
                process_SHA256=process['SHA256'], service=str(svc.run_dir), JIT_unchanged=before == after,
                window_receipt=workload.window_receipt(), KV_events=svc.tap.receipt())
            interval = old.cache_diagnostics.request_interval(directory/'client', metric)
            if interval['end'] is not None:
                old.cache_diagnostics.wait_for_counter_tail(svc.run_dir,
                    interval['end'] + clocks['wall_minus_monotonic_upper_s'])
            end_clocks = old.cache_diagnostics.clock_anchor()
            old.service.save(directory/'cache-clocks.json', dict(begin=clocks, end=end_clocks))
            old.cache_diagnostics.attach(metric, 'cache_aware_rank', svc.run_dir,
                directory/'client', [clocks, end_clocks], metric['KV_events'])
            metric = old.direct.enrich(metric)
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
            old.service.save(directory/'invalid-attempt.json', dict(reason='cell-only audit failure',
                error=repr(error), audit=receipt))
            update('INVALID_CELL_ONLY_RETRY', sample=label, attempt=attempt)
            recovery = recover_requests(lambda: old.service.post(svc.url+'/abort_request',
                json.dumps(dict(abort_all=True)).encode(), 60), svc.drain)
            old.service.save(directory/'service-recovery.json', recovery)
            if recovery['restart_required']:
                raise ServiceNeedsRestart(recovery['reason'])
            attempt += 1
            continue
        if error:
            raise error
        if not metric['JIT_unchanged'] and not metric['capacity_abort']:
            jit_changes += 1
            if jit_changes >= 2:
                raise ValueError('both clean attempts compiled new JIT files')
            update('JIT_CHANGED_RETRY_CELL', sample=label, attempt=attempt)
            attempt += 1
            continue
        require_integrity(metric)
        metric.update(cell_audit=receipt, sample_label=label)
        return metric, directory

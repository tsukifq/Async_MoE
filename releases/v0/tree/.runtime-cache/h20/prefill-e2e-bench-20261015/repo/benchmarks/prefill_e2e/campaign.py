"""Campaign plan (blocks x arms x cells) and execution of one arm-block.

A block restarts each arm once. Arm order alternates AB/BA across blocks, and
both arms in a block run the same seeded (policy, RPS) cell order, so a pair
compares the same requests at the same position in a server lifetime. Every
cell starts from a flushed radix cache and a freshly started gateway.
"""
import json
from pathlib import Path
import random
import sys
import time

from benchmarks.prefill_e2e import analysis, client, service
from benchmarks.prefill_e2e.workload import Workload, sha256_file
from benchmarks.prefill_e2e import arrivals

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO/'benchmarks/configs/prefill_e2e'


def load(path):
    path = Path(path)
    return json.loads((path if path.is_absolute() else REPO/path).read_text())


def load_workload(campaign):
    return Workload(campaign['workload'], window_end=campaign.get('window_end'))


def resolve(campaign):
    """Expand file references; refuse templates and unequal parity knobs."""
    common = load(campaign.get('common', CONFIG/'common.json'))
    policies = load(campaign.get('policy_config', CONFIG/'policies.json'))
    arms = {name: load(path) for name, path in campaign['arms'].items()}
    for name, arm in arms.items():
        if arm.get('template'):
            raise ValueError(f'Arm {name} is a template; import a frozen candidate with import-arm first')
    unknown = [p for p in campaign['policies'] if p not in policies]
    if unknown:
        raise ValueError(f'Unknown policies: {unknown}')
    base, candidate = campaign['base'], campaign.get('candidate')
    parity = campaign.get('parity', {})
    for key in parity.get('env', []):
        values = {name: arm['env'].get(key) for name, arm in arms.items()}
        if len(set(values.values())) != 1:
            raise ValueError(f'Parity env {key} differs across arms: {values}')
    return dict(common=common, policies=policies, arms=arms, base=base, candidate=candidate)


def plan(campaign):
    rng = random.Random(campaign['seed'])
    cells = [(p, r) for p in campaign['policies'] for r in campaign['rps']]
    blocks = []
    for b in range(campaign['blocks']):
        order = cells[:]
        rng.shuffle(order)
        # AB/BA alternation; a pilot campaign has no candidate.
        arms = list(campaign.get('arm_order') or [a for a in (campaign['base'], campaign.get('candidate')) if a])
        if b % 2:
            arms.reverse()
        blocks.append(dict(block=b, arms=arms, cells=[dict(policy=p, rps=r) for p, r in order]))
    return blocks


def estimate(campaign, dispatched_requests):
    """Wall-clock budget: replay time per cell plus fixed per-cell and per-restart overheads.

    ``dispatched_requests`` is the window end, unless overridden in the campaign.
    Saturated cells abort early, so this is an upper bound for them.
    """
    n = campaign.get('window_end', dispatched_requests)
    unit_n = float(n)
    if campaign.get('arrival') == 'poisson':
        workload = Workload(campaign['workload'])
        unit_n = max(frozen_arrivals(campaign, workload, b)['cumulative_unit'][n-1]
                     for b in range(campaign['blocks']))
    per_cell = {f'{p}@{r:g}': unit_n/r for p in campaign['policies'] for r in campaign['rps']}
    replay = sum(per_cell.values())
    overhead = campaign.get('overhead', dict(cell_s=120, restart_s=900))
    arm_block = replay+len(per_cell)*overhead['cell_s']+overhead['restart_s']
    arms = len(campaign.get('arm_order') or [a for a in (campaign['base'], campaign.get('candidate')) if a])
    return dict(arm_block_hours=arm_block/3600, block_hours=arms*arm_block/3600,
                total_hours=arms*campaign['blocks']*arm_block/3600,
                dispatched_prefix_requests=n, cells_per_arm_block=len(per_cell),
                per_cell_replay_seconds=per_cell, overhead=overhead)


def formal_budget(campaign, estimate, elapsed_s):
    """Apply the reviewed 16-hour rule after P0 has actually selected RPS."""
    if elapsed_s < 0:
        raise ValueError('negative elapsed time')
    projected = elapsed_s/3600 + estimate['total_hours']
    limit = campaign.get('budget_hours_limit', 16)
    blocks = campaign['blocks'] if projected <= limit else 1
    return dict(formal_blocks=blocks, elapsed_before_formal_hours=elapsed_s/3600,
                both_formal_blocks_hours=estimate['total_hours'], projected_total_hours=projected,
                scheduled_formal_hours=estimate['block_hours']*blocks,
                limit_hours=limit, rule='elapsed smoke/pilot + both formal blocks <= limit: run both; otherwise block0 only')


def campaign_dir(campaign):
    return Path(campaign['output'])


def arm_block_dir(campaign, block, arm):
    base = campaign_dir(campaign)/f'block-{block}'/arm
    k = 0
    while (base/f'attempt-{k}').exists():
        k += 1
    return base/f'attempt-{k}'


def frozen_arrivals(campaign, workload, block):
    if campaign.get('arrival', 'fixed') != 'poisson':
        return None
    seed = campaign['arrival_seed']+block
    path = Path(campaign.get('arrival_files', {}).get(str(block),
        campaign_dir(campaign)/f'arrival-block-{block}.json'))
    return arrivals.freeze(path, workload.requests, seed)


def run_arm_block(campaign, block, arm_name, *, dry_run=False, block_audit=None, abort=lambda: False):
    resolved = resolve(campaign)
    blocks = plan(campaign)
    spec = blocks[block]
    if arm_name not in spec['arms']:
        raise ValueError(f'{arm_name} is not an arm of this campaign')
    arm, common = resolved['arms'][arm_name], resolved['common']
    workload = load_workload(campaign)
    process = frozen_arrivals(campaign, workload, block)
    out = arm_block_dir(campaign, block, arm_name)
    if dry_run:
        cmd = service.server_command(arm, common, name='DRY-RUN', run_dir=out, port=campaign['ports']['server'],
                                     gateway_port=campaign['ports']['gateway'])
        print(json.dumps(dict(run_dir=str(out), command=cmd, cells=spec['cells'],
                              estimate=estimate(campaign, workload.window[1])), indent=1))
        return
    sys.path.insert(0, str(REPO/'tools'))
    from gpu_process_audit import ProcessAudit, wait_idle
    out.parent.mkdir(parents=True, exist_ok=True)
    wait_idle(out.parent/f'{out.name}-waiting-gpus.jsonl', common['idle_seconds'],
              abort=lambda: abort() or (block_audit is not None and block_audit.bad))
    svc = service.Service(arm, common, out, port=campaign['ports']['server'], gateway_port=campaign['ports']['gateway'])
    status = dict(block=block, arm=arm_name, phase='starting', cells=[], started_at=time.strftime('%F %T %z'),
                  workload=campaign['workload'], workload_manifest_sha256=sha256_file(Path(campaign['workload'])/'workload.json'))
    from contextlib import nullcontext
    with (nullcontext(block_audit) if block_audit is not None else
          ProcessAudit(out.parent/f'{out.name}-gpu-processes.jsonl', containers=[svc.name])) as audit:
        svc.audit = audit
        svc.abort = abort
        try:
            svc.start()
            svc.warmup(common['warmup'], seed=campaign['seed']+block)
            for cell in spec['cells']:
                policy, rps = cell['policy'], cell['rps']
                cell_dir = out/'cells'/policy/f'rps-{rps:g}'
                status.update(phase=f'{policy}@{rps:g}')
                service.save(out/'status.json', status)
                svc.check_audit()
                svc.flush()
                cell_dir.mkdir(parents=True)
                svc.start_gateway(policy, resolved['policies'][policy]['args'], cell_dir)
                try:
                    summary = client.replay(workload, rps, cell_dir/'client', gateway_url=svc.gateway_url,
                                            server_url=svc.url, arrival=campaign.get('arrival', 'fixed'),
                                            arrival_seed=campaign.get('arrival_seed', 0)+block if process else None,
                                            frozen_arrivals=process,
                                            dispatch_window_only=campaign.get('dispatch_window_only', False),
                                            abort=lambda: abort() or audit.bad, **common['client'])
                finally:
                    svc.stop_gateway()
                idle = svc.loads()
                service.save(cell_dir/'loads-after.json', idle)
                status['cells'].append(dict(policy=policy, rps=rps, statuses=summary['statuses'], held=summary['held']))
                analysis.cell_metrics(cell_dir/'client', workload.requests, workload.window,
                    {**analysis.DEFAULT_RULES, **campaign.get('rules', {})}, expect=resolved['policies'][policy].get('expect'))
            status.update(phase='PASS')
        except BaseException as e:
            status.update(phase='FAILED', error=repr(e)[:2000])
            raise
        finally:
            try:
                svc.stop()
            finally:
                status.update(finished_at=time.strftime('%F %T %z'), audit_valid=not audit.bad)
                service.save(out/'status.json', status)


def latest_complete(campaign, block, arm):
    base = campaign_dir(campaign)/f'block-{block}'/arm
    done = [d for d in sorted(base.glob('attempt-*'), key=lambda p: int(p.name.split('-')[1]))
            if (d/'status.json').exists() and json.loads((d/'status.json').read_text()).get('phase') == 'PASS'
            and json.loads((d/'status.json').read_text()).get('audit_valid')]
    return done[-1] if done else None


def report(campaign, rules=None):
    rules = {**analysis.DEFAULT_RULES, **(rules or campaign.get('rules', {}))}
    workload = load_workload(campaign)
    policies = resolve(campaign)['policies']
    base, candidate = campaign['base'], campaign.get('candidate')
    arms = [a for a in (base, candidate) if a]
    rows = []
    for policy in campaign['policies']:
        for rps in campaign['rps']:
            cells, pairs = {a: [] for a in arms}, []
            for b in range(campaign['blocks']):
                metrics = {}
                for arm in arms:
                    d = latest_complete(campaign, b, arm)
                    cell = d/'cells'/policy/f'rps-{rps:g}'/'client' if d else None
                    if cell and cell.exists():
                        metrics[arm] = analysis.cell_metrics(cell, workload.requests, workload.window, rules,
                                                             expect=policies[policy].get('expect'))
                        cells[arm].append({k: v for k, v in metrics[arm].items() if k != 'latency_by_id'})
                if len(metrics) == 2:
                    pairs.append(dict(block=b, **(analysis.pair(metrics[base], metrics[candidate]) or {})))
            rows.append(dict(policy=policy, rps=rps, cells=cells, pairs=pairs,
                             aggregate=analysis.aggregate([p if 'log_ratio' in p else None for p in pairs])))
    result = dict(campaign=campaign['name'], base=base, candidate=candidate, rules=rules, window=workload.window,
                  rows=rows)
    out = campaign_dir(campaign)
    service.save(out/'report.json', result)
    (out/'report.md').write_text(analysis.markdown(result))
    return result

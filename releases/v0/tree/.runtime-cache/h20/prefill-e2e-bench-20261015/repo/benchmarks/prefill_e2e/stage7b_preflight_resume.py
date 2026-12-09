"""Reuse completed, committed smoke blocks only after an owner-requested boundary stop."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time

from benchmarks.prefill_e2e.workload import sha256_file


ARMS = ('P0', 'FG', 'L2-4s')


def is_pilot_boundary(status):
    return status.get('unit') == 'P0-pilot' and status.get('phase') == 'WAITING_IDLE30'


def committed_json(repo, commit, path):
    path = Path(path)
    raw = subprocess.check_output(['git', '-C', str(repo), 'show', commit+':'+str(path.relative_to(repo))])
    if hashlib.sha256(raw).hexdigest() != sha256_file(path):
        raise ValueError('preflight committed/local data differ: '+str(path))
    return json.loads(raw)


def load_preflights(control, repo):
    control, repo = Path(control), Path(repo)
    state = json.loads((control/'status.json').read_text())
    handoff = json.loads((control/'PILOT_FLOOR_HANDOFF.json').read_text())
    if state.get('phase') != 'STOPPED_COMMITTED' or not is_pilot_boundary(handoff['observed_status']):
        raise ValueError('preflight controller did not stop at requested pilot boundary')
    if list((control/'run').glob('P0-pilot-attempt*/P0/command.json')):
        raise ValueError('pilot service already started; do not silently discard/replay completed cells')
    archive = repo/'validation/agentx/2026-10-20'/control.name
    commit = state['commit']
    raw_blocks, checked = [], {}
    for b in range(2):
        directory = archive/('startup-smoke-b'+str(b))
        report = committed_json(repo, commit, directory/'report.json')
        manifest = committed_json(repo, commit, directory/'manifest.json')
        for artifact in manifest:
            path = Path(artifact['source'])
            if not path.is_relative_to(control/'run') or sha256_file(path) != artifact['SHA256']:
                raise ValueError('preflight raw data changed or outside source run')
            checked[str(path)] = artifact['SHA256']
        raw = report['raw']
        if set(raw) != set(ARMS):
            raise ValueError('preflight must contain all three arms')
        units = set()
        for arm, result in raw.items():
            path = Path(result['service_path'])
            if not path.is_relative_to(control/'run') or path.name != arm:
                raise ValueError('preflight service path mismatch')
            units.add(path.parent)
            cleanup = json.loads((path/'cleanup.json').read_text())
            events = json.loads((path/'KV-event-preflight.json').read_text())
            if not cleanup['passed'] or not events['valid'] or not events['all8_stored']:
                raise ValueError('preflight cleanup/all8 KV events did not pass')
        if len(units) != 1:
            raise ValueError('mixed smoke blocks cannot be paired')
        unit = units.pop()
        status = json.loads((unit/'unit.json').read_text())
        audit = json.loads((unit/'gpu-processes.summary.json').read_text())
        if not status['valid'] or not audit['valid']:
            raise ValueError('preflight block invalid or external GPU audit failed')
        if b == 0:
            cells = raw['P0']['cells']
            if set(cells) != {'round_robin', 'cache_aware_rank'} or any(
                    not m['valid'] or m['saturated'] or not m['JIT_unchanged'] for m in cells.values()):
                raise ValueError('P0 smoke cells incomplete or invalid')
            if cells['cache_aware_rank']['cache_hit_ratio']-cells['round_robin']['cache_hit_ratio'] < .1:
                raise ValueError('P0 cache-aware smoke hit improvement missing')
        raw_blocks.append(raw)
    qualification = archive/'numerical/report.json'
    gates = committed_json(repo, commit, qualification)['gates']
    if set(gates) != set(ARMS) or not all(g['passed'] for g in gates.values()):
        raise ValueError('preflight joint schemeA did not pass')
    launch = json.loads((control/'launch.json').read_text())
    started = datetime.datetime.strptime(launch['time'], '%Y-%m-%d %H:%M:%S %z').timestamp()
    return raw_blocks, dict(source_control=str(control), source_stop_commit=commit,
        completed_smoke_cells_reused=True, no_GPU_preflight_repeated=True,
        source_artifact_SHA256=checked, prior_elapsed_s=max(0, time.time()-started),
        committed_numerical_gates=gates)

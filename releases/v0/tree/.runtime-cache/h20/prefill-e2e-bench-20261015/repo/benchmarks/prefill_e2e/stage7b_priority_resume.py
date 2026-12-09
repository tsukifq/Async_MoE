"""Verify a finished RR@.5 point retained across an explicit user priority yield."""
import json
from pathlib import Path
import shutil

from benchmarks.prefill_e2e.workload import sha256_file
from benchmarks.prefill_e2e.stage7b_service import StageService
from benchmarks.prefill_e2e.service import save


def read(path):
    return json.loads(Path(path).read_text())


def load_completed(source):
    source = Path(source)
    receipt = read(source/'PRIORITY_HANDOFF.json')
    review = read(source/'OWNER_PRIORITY_YIELD.json')
    if review['classification'] != '按用户要求让位' or review['count_as_failure']:
        raise ValueError('priority continuation requires explicit non-failure owner yield')
    service = Path(receipt['source_service'])
    if not service.is_relative_to(source/'run'):
        raise ValueError('source service outside recorded control')
    audit = read(service.parent/'gpu-processes.summary.json')
    if not audit['valid']:
        return {}, dict(receipt=receipt,review=review,prior_source_audit_valid=False,
                        source_metrics_reused=False,reason='foreign GPU invalidated the source pilot; rerun priority pair')
    if not read(service/'source-verification.json')['unchanged']:
        raise ValueError('source runtime changed')
    for name in ('kv-summary.json','kv-events-summary.json'):
        if not read(service/name)['valid']:
            raise ValueError('source observer incomplete: '+name)
    clock = read(service/'priority-handoff-clock-verification.json')
    if not clock['passed'] or len(clock['workers']) != 8:
        raise ValueError('source handoff clock did not qualify all8')
    cleanup = read(service/'cleanup.json')
    allowed = "clock end: RuntimeError('clock calibration aborted')"
    if any(error != allowed for error in cleanup['errors']):
        raise ValueError('unexplained cleanup error beyond cooperative owner stop')
    completed = {}
    for point in receipt['completed']:
        path = Path(point['path'])
        if not path.is_relative_to(service) or sha256_file(path) != point['SHA256']:
            raise ValueError('finished point data changed')
        metric = read(path)
        if not metric['JIT_unchanged'] or metric['window'] != [128,700] or metric['rps'] != .5:
            raise ValueError('finished priority point contract mismatch')
        broken = [p for p in metric['problems'] if not (p.startswith('held ') or p.startswith('saturated:'))]
        if broken:
            raise ValueError('source point failed integrity beyond pilot validity')
        completed[metric['policy']+'@0.5'] = metric
    if 'round_robin@0.5' not in completed:
        raise ValueError('completed RR .5 point missing')
    return completed if audit['valid'] else {}, dict(receipt=receipt, review=review,
        prior_source_audit_valid=audit['valid'], source_metrics_reused=bool(audit['valid']))


def seed_finished_point_cache(arm, destination, metric):
    """Carry the JIT-stable same-arm snapshot, including only frozen files."""
    root = Path(metric['service'])
    destination = Path(destination)
    if destination.exists():
        raise ValueError('refuse cache overwrite')
    try:
        if arm != read(root/'arm.json') or not metric['JIT_unchanged']:
            return None
        jit = read(Path(metric['cell']).parent/'jit.json')
        if not jit['unchanged'] or jit['before'] != jit['after']:
            return None
        proof = read(root/'cache-seed.json')
        if not proof['seeded']:
            return None
        for name,digest in jit['after'].items():
            p=Path(name)
            if p.is_absolute() or '..' in p.parts or sha256_file(root/'cache'/p) != digest:
                return None
        destination.mkdir(parents=True)
        for name,digest in jit['after'].items():
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(root/'cache'/name,target)
            if sha256_file(target)!=digest:
                raise ValueError('retained cache copy SHA mismatch')
        return dict(proof,donor=str(root),files=jit['after'],priority_finished_point_cache=True,
                    JIT_receipt=str(Path(metric['cell']).parent/'jit.json'))
    except (OSError,ValueError,KeyError):
        if destination.exists():shutil.rmtree(destination)
        return None


class PriorityStageService(StageService):
    def prepare_cache(self):
        metric=getattr(self,'predecessor_metric',None)
        receipt=seed_finished_point_cache(self.arm,self.run_dir/'cache',metric) if metric else None
        if receipt:
            self.cache_seed_receipt=receipt
            save(self.run_dir/'cache-seed.json',receipt)
        else:
            super().prepare_cache()

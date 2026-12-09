"""Copy a SHA-verified same-arm 7a cache; never change the donor or runtime."""
import json
from pathlib import Path
import shutil

from benchmarks.prefill_e2e.workload import sha256_file


def inventory(root):
    root = Path(root)
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.suffix not in ('.lock', '.tmp')}


def seed(arm, destination, spec):
    destination = Path(destination)
    if destination.exists():
        raise ValueError('refuse cache overwrite')
    result = dict(seeded=False, fallback='cold', arm=arm['name'], spec=spec)
    try:
        plan_path, jit_path = Path(arm['imported_from']), Path(spec['JIT_receipt'])
        if sha256_file(plan_path) != spec['plan_SHA256'] or sha256_file(jit_path) != spec['JIT_receipt_SHA256']:
            raise ValueError('donor receipts changed')
        plan, jit = json.loads(plan_path.read_text()), json.loads(jit_path.read_text())
        if (plan['candidate'] != arm['name'] or plan['SG_commit'] != arm['env']['ASYNCEP_EFFECTIVE_SGLANG_REVISION']
                or arm['image'] not in plan['command'] or not jit['unchanged']):
            raise ValueError('same-arm/image/revision/stable-cache proof failed')
        for path, digest in plan['source_sha256'].items():
            if sha256_file(path) != digest:
                raise ValueError('donor runtime/native file changed: '+path)
        native = plan['native_package']
        if sha256_file(native['binary']) != native['SHA256']:
            raise ValueError('DeepEP binary changed')
        donor = plan_path.parent
        backends = [json.loads(p.read_text()) for p in (donor/'backend').glob('startup-*.json')]
        extensions = {(r['extension'], r['extension_sha256']) for r in backends}
        if len(backends) != 8 or len(extensions) != 1:
            raise ValueError('donor all8 DeepGEMM binary receipts missing/different')
        expected = jit['files_end']
        if inventory(donor/'cache') != expected:
            raise ValueError('donor cache changed after measured SHA snapshot')
        destination.mkdir(parents=True)
        for name in expected:
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('invalid cache-relative path')
            target = destination/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(donor/'cache'/relative, target)
        if inventory(destination) != expected:
            raise ValueError('copied cache SHA mismatch')
        binary, digest = next(iter(extensions))
        result.update(seeded=True, fallback=None, donor=str(donor), files=expected,
                      native_SHA256=native['SHA256'], DeepGEMM_binary=binary, DeepGEMM_SHA256=digest)
    except (OSError, ValueError, KeyError) as error:
        if destination.exists():
            shutil.rmtree(destination)
        result['reason'] = str(error)
    return result

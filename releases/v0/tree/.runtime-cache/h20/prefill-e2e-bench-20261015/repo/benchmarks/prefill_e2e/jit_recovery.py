"""Content-verified compilation reuse, independent of performance acceptance.

Only cache indexes are relocated. Kernel code and binaries remain byte-identical.
This module deliberately has no GPU or service-launch dependencies.
"""
import hashlib
import json
from pathlib import Path
import shutil


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(root):
    root = Path(root)
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('cache symlink is not a frozen artifact: ' + str(path))
        if path.is_file() and path.suffix not in ('.lock', '.tmp'):
            result[str(path.relative_to(root))] = sha(path)
    return result


def identity(arm):
    """The qualification-only CPU journal does not affect compiled kernels."""
    value = json.loads(json.dumps(arm))
    value['env'].pop('ASYNCEP_PROTOCOL_JOURNAL_DIR', None)
    return value


def snapshot(service, arm):
    """A clean, stopped service can donate even if its timing had JIT misses."""
    service = Path(service).resolve()
    if identity(read(service/'arm.json')) != identity(arm):
        raise ValueError('cache donor arm/compiler configuration mismatch')
    required = {
        'cleanup.json': 'passed',
        'source-verification.json': 'unchanged',
        'protocol-load-verification.json': 'passed',
        'numerical-gate.json': 'passed',
    }
    proofs = {}
    for filename, key in required.items():
        path = service/filename
        if read(path).get(key) is not True:
            raise ValueError('unqualified cache donor: ' + filename)
        proofs[str(path)] = sha(path)
    audit = service.parent/'gpu-processes.summary.json'
    if read(audit).get('valid') is not True:
        raise ValueError('cache donor audit failed')
    proofs[str(audit)] = sha(audit)
    seed = read(service/'cache-seed.json')
    if not seed.get('seeded'):
        raise ValueError('cache donor lacks native compiler identity')
    files = inventory(service/'cache')
    if not files:
        raise ValueError('empty cache donor')
    return dict(version=1, arm=identity(arm), source=str(service/'cache'),
                files=files, proofs=proofs, seed=seed,
                performance_accepted=False,
                purpose='compiled artifacts only; never adopts timing results')


def copy_cache(manifest, destination, container_destination, arm):
    """Fail closed on incompatible/tampered caches; never silently cold-start."""
    if identity(arm) != manifest['arm']:
        raise ValueError('cache recipient arm/compiler configuration mismatch')
    source = Path(manifest['source'])
    expected = manifest['files']
    if inventory(source) != expected:
        raise ValueError('cache donor changed after snapshot')
    for path, digest in manifest['proofs'].items():
        if sha(path) != digest:
            raise ValueError('cache donor proof changed: ' + path)
    for name in expected:
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('invalid cache-relative path')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    rewrites = {}
    try:
        for name, digest in expected.items():
            target = destination/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source/name, target)
            if sha(target) != digest:
                raise ValueError('copied artifact hash mismatch: ' + name)
        for path in sorted((destination/'triton').glob('*/__grp__*.json')):
            group = read(path)
            if set(group) != {'child_paths'} or not group['child_paths']:
                raise ValueError('unsupported Triton group index: ' + str(path))
            children = {}
            for name, old_path in group['child_paths'].items():
                if Path(name).name != name or Path(old_path).name != name:
                    raise ValueError('invalid Triton group member')
                relative = str((path.parent/name).relative_to(destination))
                if relative not in expected:
                    raise ValueError('missing Triton group member: ' + relative)
                children[name] = str(Path(container_destination)/relative)
            before = sha(path)
            path.write_text(json.dumps(dict(child_paths=children)))
            rewrites[str(path.relative_to(destination))] = dict(before=before, after=sha(path))
        actual = inventory(destination)
        for name, digest in expected.items():
            if name not in rewrites and actual[name] != digest:
                raise ValueError('non-index artifact changed: ' + name)
        return dict(manifest['seed'], seeded=True, donor=str(source.parent),
                    files=actual, index_relocations=rewrites,
                    compiled_artifact_recovery=True, performance_accepted=False)
    except BaseException:
        # This directory was exclusively created by this function.
        shutil.rmtree(destination)
        raise

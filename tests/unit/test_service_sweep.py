"""Rate sweeps reuse a service only after a complete, cache-cleared cohort."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
import run_prefill_rate_compare as runner
from benchmarks.common import records
from benchmarks.common.compare import differences


@pytest.mark.parametrize('failure', [None, 'flush', 'load', 'warmup', 'startup'])
def test_sweep_lifecycle_and_failure_cleanup(tmp_path, monkeypatch, failure):
    calls, resets, measured, warmups = [], [], [], []
    monkeypatch.setattr(runner.runtime, 'gpu_idle', lambda: True)
    monkeypatch.setattr(runner.runtime, 'call', lambda *a, **k: calls.append('start'))
    monkeypatch.setattr(runner.runtime, 'owned_stop', lambda name: calls.append('stop'))
    def ready(name):
        if failure == 'startup':
            raise RuntimeError('startup')
    monkeypatch.setattr(runner.runtime, 'wait_ready', ready)
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: SimpleNamespace(wait=lambda **k: None))
    monkeypatch.setattr(records, 'source_snapshot', lambda *a: {})
    monkeypatch.setattr(records, 'environment_snapshot', lambda: {'gpu_inventory': 'fake'})
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    monkeypatch.setattr(runner.runtime, 'MODEL', model)
    def request(*a):
        warmups.append(1)
        if failure == 'warmup':
            raise RuntimeError('warmup')
        return {'ok': True}
    monkeypatch.setattr(runner.load, 'request', request)
    def fetch(url, path):
        return io.BytesIO(json.dumps({'disable_radix_cache': True, 'chunked_prefill_size': 4096,
                                      'dp_size': 8}).encode() if path == '/get_server_info' else b'')
    monkeypatch.setattr(runner.load, 'fetch', fetch)
    def flush():
        resets.append(len(measured))
        if failure == 'flush' and len(resets) == 2:
            raise RuntimeError('flush')
    monkeypatch.setattr(runner.probes, 'flush_cache', flush)
    class Monitor:
        def __init__(self, *a, **k): pass
        def start(self): return self
        def stop(self): return {'qualified': True, 'problems': []}
    monkeypatch.setattr(runner, 'GpuMonitor', Monitor)
    def run_load(url, items, rate, directory):
        measured.append(rate)
        failed = failure == 'load' and len(measured) == 2
        (directory / 'requests.jsonl').write_text('{}\n' * len(items))
        return {'statuses': {'DRAIN_TIMEOUT' if failed else 'COMPLETED': len(items)}, 'sender_lag_max_s': .01}
    monkeypatch.setattr(runner.load, 'run_load', run_load)
    args = SimpleNamespace(output=tmp_path, arm_label='fixed', pair_id='pair', repeat_id='0', monitor_interval=1)
    plan = {'arm': 'asyncep', 'rates': [.25, .375, .5], 'owner': 'owner', 'name': 'server',
            'command': ['docker', runner.runtime.IMAGE], 'revision': 'revision', 'engine_arguments': [],
            'server_overrides': {}, 'deepep_overlay_build': None}
    items = [{'input_tokens': 100 + i, 'body': {}} for i in range(24)]
    if failure:
        with pytest.raises(RuntimeError):
            runner.run_session(args, plan, {'payload_sha256': 'subset'}, items)
        assert json.loads((tmp_path / 'session-asyncep/status.json').read_text())['status'] == 'FAILED'
        assert .5 not in measured
    else:
        results = runner.run_session(args, plan, {'payload_sha256': 'subset'}, items)
        assert [r['rate'] for r in results] == [.25, .375, .5]
        assert resets == [0, 1, 2]  # Successful drain precedes every next flush.
        assert len(warmups) == 8  # One warmup, not one per rate.
        assert json.loads((tmp_path / 'session-asyncep/status.json').read_text())['status'] == 'COMPLETE'
        for point in range(3):
            directory = tmp_path / f'r{point}-asyncep'
            assert json.loads((directory / 'status.json').read_text())['status'] == 'COMPLETE'
            manifest = json.loads((directory / 'manifest.json').read_text())
            assert manifest['contract']['process_reuse']['rate_sequence'] == [.25, .375, .5]
            assert manifest['repeat_id'] == '0'
            assert manifest['pair_id'] == f'pair-r{point}'
            assert all(records.digest(directory / a['path']) == a['sha256'] for a in manifest['artifacts'])
        contract = manifest['contract']
        standalone = runner.point_contract(args, {**plan, 'rates': [.5]}, {'payload_sha256': 'subset'}, items, 0, .5)
        assert any(k.startswith('process_reuse.') for k in differences(contract, standalone))
    assert calls == ['start', 'stop']

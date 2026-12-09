"""Adopt only immutable, cell-qualified results after a host-analysis stop."""
import json
from pathlib import Path

from benchmarks.prefill_e2e.ca_cell_audit import read_rows, window
from benchmarks.prefill_e2e.ca_micro_forward import native_rows, shapes, summarize
from benchmarks.prefill_e2e.ca_p0_capture import request_contract, sha


def read(path):
    return json.loads(Path(path).read_text())


def verify_cell_audit(metric):
    before = metric['cell_audit']
    again = window(read_rows(before['source']), before['begin'], before['end'], source=before['source'])
    if (not again['valid'] or again['external_process_observations'] or
            again['observations_SHA256'] != before['observations_SHA256']):
        raise ValueError('adopted cell audit changed or contaminated')
    return again


def validate_saved(metric, arm):
    root = Path(metric['service'])
    if read(root/'arm.json')['name'] != arm or not metric['JIT_unchanged']:
        raise ValueError('adopted arm/JIT mismatch')
    for filename, key in (('clock-verification.json','passed'),('numerical-gate.json','passed'),
            ('cleanup.json','passed'),('source-verification.json','unchanged'),
            ('kv-summary.json','valid'),('kv-events-summary.json','valid')):
        if not read(root/filename)[key]:
            raise ValueError('adopted service integrity failed: '+filename)
    info = read(root/'server-info.json')
    if (info['max_total_num_tokens'],info['mem_fraction_static'],info['swa_full_tokens_ratio']) != (3125504,.7,.1):
        raise ValueError('adopted cache configuration differs')
    verify_cell_audit(metric)
    rows = read(Path(metric['cell'])/'requests.json')
    summary = summarize(rows,native_rows(root,rows))
    if metric['profiler']:
        request_contract(rows)
        if summary != metric['summary']:
            raise ValueError('adopted capture/native summary changed')
        qualification = metric['CUPTI_qualification']
        if (not qualification['passed'] or qualification['kernel_time_attributed_fraction'] < .99 or
                not qualification['all8_all43'] or read(Path(metric['directories']['stages'])/'summary.json') != qualification):
            raise ValueError('adopted capture is not qualified')
    else:
        name = metric['shape']['name']
        if summary[name] != metric['summary'] or summary[name]['trials'] != 30:
            raise ValueError('adopted timing/native summary changed')
    return metric


def load_adopted(receipt):
    result = dict(timing={},capture={})
    for arm in ('P0','L2-4s'):
        selected = receipt['timing'][arm]
        if sha(selected['path']) != selected['SHA256']:
            raise ValueError('adopted timing selection changed')
        metrics = read(selected['path'])
        if set(metrics) != {s['name'] for s in shapes()}:
            raise ValueError('adopted timing shapes incomplete')
        result['timing'][arm] = {name:validate_saved(m,arm) for name,m in metrics.items()}
    selected = receipt['P0_capture']
    if sha(selected['path']) != selected['SHA256']:
        raise ValueError('adopted public qualification changed')
    result['capture']['P0'] = validate_saved(read(selected['path']),'P0')
    return result

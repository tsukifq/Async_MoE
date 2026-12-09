"""CPU replay of selected cell integrity, honoring this campaign's JIT rule."""
import json
from pathlib import Path

from benchmarks.prefill_e2e import extra_decode_analysis as analysis
from benchmarks.prefill_e2e import ca_cell_audit
from benchmarks.prefill_e2e import rr_ca_report_20261024 as reporting
from tools.recheck_prefill_extra_decode import prefix_binding


def read(path):
    return json.loads(Path(path).read_text())


def qualify_block(report):
    checked=[]
    for arm,cells in report['raw'].items():
        for rate,metric in cells.items():
            audit=metric['cell_audit']
            repeated=ca_cell_audit.window(ca_cell_audit.read_rows(audit['source']),
                audit['begin'],audit['end'],source=audit['source'])
            if not repeated['valid'] or repeated['observations_SHA256']!=audit['observations_SHA256']:
                raise ValueError('selected cell audit cannot be reproduced')
            directory=Path(metric['cell']).parent;service=Path(metric['service'])
            stored=read(directory/'forward-accounting.json')
            bindings=[prefix_binding(p,digest) for p,digest in stored['source_SHA256'].items()]
            rows=analysis.read_rows(directory/'client/requests.jsonl')
            all_ids=[r['id']for r in rows if 'sent_s'in r]
            window_ids=[r['id']for r in rows if 128<=r['sequence']<384]
            repeated_native=analysis.accounting(service,all_ids,window_ids,
                floor=metric['forward_floor'],ceiling=metric['forward_ceiling'],require_metadata=True)
            for key in ('all_work','wholly_window','all_GPU_ms','wholly_window_GPU_ms',
                        'per_request','excluded_boundary_or_foreign','forward_detail'):
                if repeated_native[key]!=stored[key]:
                    raise ValueError('native accounting changed: '+key)
            if any(v['decode_submissions']for v in repeated_native['per_request'].values()):
                raise ValueError('extra decode in selected cell')
            for name,key in (('cleanup.json','passed'),('clock-verification.json','passed'),
                ('source-verification.json','unchanged'),('protocol-load-verification.json','passed'),
                ('numerical-gate.json','passed'),('kv-summary.json','valid'),('kv-events-summary.json','valid')):
                if not read(service/name)[key]:
                    raise ValueError('service closing gate failed: '+name)
            candidates=[read(Path(a['cell']).parent/'enriched-metric.json')for a in metric['attempts']]
            for c in candidates:
                if not c['cell_audit']['valid']:
                    raise ValueError('contaminated JIT candidate')
                jit=read(Path(c['cell']).parent/'jit.json')
                if jit['unchanged']!=c['JIT_unchanged'] or jit['delta']!=c['JIT_delta']:
                    raise ValueError('JIT inventory mismatch')
            selected=reporting.select_attempt(candidates)
            if selected is None or selected['cell']!=metric['cell']:
                raise ValueError('selection violates frozen JIT rule')
            if report['part']=='B':
                if any(r['dp_rank']!=r['intended_dp_rank']for r in rows
                       if r['sequence']<384 and r['status']=='COMPLETED'):
                    raise ValueError('actual route differs from explicit DP')
            checked.append(dict(arm=arm,rate=rate,cell=metric['cell'],audit_valid=True,
                extra_decode=0,native_replay_identical=True,JIT_drift=not metric['JIT_unchanged'],
                JIT_selection_reproduced=True,prefix_bindings=bindings))
    return dict(passed=True,cells=checked,
        interpretation='Integrity qualification; held, saturation, cache mismatch and annotated JIT drift remain explicitly reported.')

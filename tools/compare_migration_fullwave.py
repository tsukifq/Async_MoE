#!/usr/bin/env python3
"""Independent scheduling-difference test using unchanged fixed2 model inputs."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.migration_calibration import difference_gate
from profiler.migration_sim import Simulator,GemmCurve
from profiler.migration_sim_inputs import (read_json,raw_capture,cohort_frames,parameters_from_measurements,file_digest)
from tools.run_migration_sim import save


def signatures(chain):
    ranks=defaultdict(dict)
    for r in chain['ranks']:
        if r['layer']==0:ranks[r['case'],r['forward']][r['dp']]=r
    # Query, prefix, mode and source assignment must agree. Forward IDs are
    # service-local counters, so pairing counters across restarts is invalid.
    return {key:tuple((rs[s]['query_tokens'],tuple(rs[s].get('query_lens') or []),
                      tuple(rs[s].get('prefix_lens') or []),rs[s]['mode']) for s in sorted(rs)) for key,rs in ranks.items()}


def require_complete_prefill(chain):
    # Filtering health/decode forwards is expected, not missing trace evidence.
    issues=chain['qualification']['issues']
    if any(v for k,v in issues.items() if k!='excluded_non_prefill_forward'):
        raise ValueError('Unqualified full-wave chain')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root',type=Path,required=True);ap.add_argument('--fullwave-chain',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();base=a.project_root/'validation/agentx/2026-10-05'
    fixed=read_json(base/'async-hardening-a/fixed2/chain.json.gz');full=read_json(a.fullwave_chain)
    require_complete_prefill(full)
    if any(len(r['groups'])!=1 or r['groups'][0]['sources']!=list(range(8)) for r in full['ranks']):
        raise ValueError('Trace is not eight-source full-wave')
    model=read_json(base/'async-hardening-a/attention-cost.json')
    curve=GemmCurve.from_measurements(read_json(base/'migration-model/inputs/gemm.json'))
    frames=cohort_frames(fixed,raw_capture(base/'migration-inputs/raw/expert-on-v7'),curve,model,
                         read_json(base/'migration-model/inputs/fixed2-attention-service.json.gz'))
    fs,ws=signatures(fixed),signatures(full);available=defaultdict(list)
    for key,sig in sorted(ws.items()):available[key[0],sig].append(key)
    by_full=defaultdict(list)
    for r in full['ranks']:by_full[r['case'],r['forward']].append(r)
    p=parameters_from_measurements(read_json(base/'migration-inputs/weight-fetch.json.gz'));sim=Simulator(curve)
    pairs=[];unmatched=[]
    for f in frames:
        key=f.case,f.forward;matches=available[key[0],fs[key]]
        if not matches:unmatched.append({'case':f.case,'forward':f.forward});continue
        target=matches.pop(0);rs=by_full[target]
        starts=[r['points_ns']['attention_start'] for r in rs if r['layer']==0 and r['points_ns']['attention_start'] is not None]
        duration=(max(r['points_ns']['source_output_end'] for r in rs if r['layer']==42)-min(starts))/1e6
        r0=sim.run(f);r8=sim.run(f,grouping='fullwave')
        pairs.append({'case':f.case,'fixed_forward':f.forward,'fullwave_forward':target[1],
                      'measured_fixed_ms':f.measured_duration,'measured_full_ms':duration,
                      'simulated_fixed_ms':r0['duration_ms'],'simulated_full_ms':r8['duration_ms']})
    reports={}
    for case in sorted({f.case for f in frames})+['pooled']:
        selected=[r for r in pairs if case=='pooled' or r['case']==case]
        if not selected:reports[case]={'passed':False,'status':'no_comparable_batches'};continue
        reports[case]=difference_gate(*(float(np.mean([r[k] for r in selected])) for k in
            ('measured_fixed_ms','measured_full_ms','simulated_fixed_ms','simulated_full_ms')))
        reports[case]['matched_forwards']=len(selected)
    result={'schema':'async-moe-fullwave-difference-v1','passed':bool(reports) and all(x['passed'] for x in reports.values()),
            'reports':reports,'matched_forwards':len(pairs),'unmatched_fixed_forwards':unmatched,'pairs':pairs,
            'parameters':asdict(p),'inputs':[file_digest(a.fullwave_chain),file_digest(base/'async-hardening-a/fixed2/chain.json.gz')],
            'aggregation':'Ratio of mean forward durations on exact query/prefix/mode/source matched batches, separately both cohorts and pooled. No fullwave cost/launch/output fitting.',
            'qualification':'Matched-batch comparison only; archived fixed2 and formal fullwave runtime revisions differ, so the measured delta also includes revision effects.'}
    save(a.output,result);print(result['reports']);return 0 if result['passed'] else 2

if __name__=='__main__':sys.exit(main())

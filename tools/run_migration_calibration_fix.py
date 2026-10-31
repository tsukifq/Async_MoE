#!/usr/bin/env python3
"""Bounded mechanism diagnosis; a missing independent full-wave trace is a failed gate."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.migration_sim import Simulator, GemmCurve
from profiler.migration_sim_inputs import read_json,raw_capture,cohort_frames,parameters_from_measurements,file_digest
from profiler.migration_capacity import kernel_indices
from profiler.migration_calibration import compare
from tools.run_migration_sim import save


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--reuse-runs',type=Path,help='Reuse unchanged saved runs for analyzer-only diagnostics')
    ap.add_argument('--attention-rule',choices=('whole','kernels'),default='whole',help='kernels is the frozen pre-repair diagnosis only')
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    root=a.project_root;base=root/'validation/agentx/2026-10-05'
    curve=GemmCurve.from_measurements(read_json(base/'migration-model/inputs/gemm.json'))
    model=read_json(base/'async-hardening-a/attention-cost.json')
    captured=raw_capture(base/'migration-inputs/raw/expert-on-v7')
    p=replace(parameters_from_measurements(read_json(base/'migration-inputs/weight-fetch.json.gz')),attention_rule=a.attention_rule)
    reused_manifest=None
    if a.reuse_runs:
        reused_manifest=read_json(a.reuse_runs/'manifest.json')
        prior=dict(reused_manifest['parameters']);prior.setdefault('attention_rule','kernels')
        if prior!=asdict(p):raise ValueError('Cached runs use a different rule or parameters')
    reports={}
    inputs=[base/'migration-model/inputs/gemm.json',base/'async-hardening-a/attention-cost.json',base/'migration-inputs/weight-fetch.json.gz']
    inputs.extend(sorted((base/'migration-inputs/raw/expert-on-v7/rows').glob('*.json*')))
    inputs.extend([base/'migration-inputs/raw/expert-on-v7/case-boundaries.json',base/'migration-inputs/raw/expert-on-v7/model-config.json'])
    for arm,mode in (('fixed2','sync'),('lane','lane')):
        chain=read_json(base/f'async-hardening-a/{arm}/chain.json.gz')
        frames=cohort_frames(chain,captured,curve,model,read_json(base/f'migration-model/inputs/{arm}-attention-service.json.gz'))
        cached=a.reuse_runs/f'{arm}-runs.json.gz' if a.reuse_runs else None
        if cached and cached.exists():runs=read_json(cached)
        else:runs=[Simulator(curve).run(f,mode=mode,parameters=p) for f in frames]
        if cached and cached.exists():shutil.copy2(cached,a.output/f'{arm}-runs.json.gz')
        else:save(a.output/f'{arm}-runs.json.gz',runs)
        ix,_=kernel_indices(root/f'.runtime-cache/h20/async-hardening-20261005/a-{arm}/trace.sqlite',chain['qualification']['gpu_to_dp'])
        reports[arm]=compare(frames,runs,chain,ix,p.group_overhead_ms)
        save(a.output/f'{arm}-segments.json.gz',reports[arm])
        save(a.output/f'{arm}-summary.json',{k:v for k,v in reports[arm].items() if k not in ('layers','demand','forward_parts','helper_rows')})
        print(arm,reports[arm]['checks'],reports[arm]['errors'],flush=True)
        inputs.extend([base/f'async-hardening-a/{arm}/chain.json.gz',base/f'migration-model/inputs/{arm}-attention-service.json.gz',root/f'.runtime-cache/h20/async-hardening-20261005/a-{arm}/trace.sqlite'])
    save(a.output/'manifest.json',{'parameters':asdict(p),'input_files':[file_digest(x) for x in inputs],
         'reused_runs':[file_digest(x) for x in sorted(a.reuse_runs.glob('*-runs.json.gz'))] if a.reuse_runs else [],
         'reused_manifest':reused_manifest,
         'source_files':[file_digest(Path(__file__).resolve().parents[1]/x) for x in ('profiler/migration_sim.py','profiler/migration_calibration.py','profiler/migration_sim_inputs.py','tools/run_migration_calibration_fix.py')]})

if __name__=='__main__':main()

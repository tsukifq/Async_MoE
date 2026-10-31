"""Freeze fresh paired evidence after the measurement suite finishes."""
import gzip, hashlib, json, shutil, subprocess
from pathlib import Path
ROOT=Path('/home/o_qinjin/Async_MoE')
WORK=ROOT/'.runtime-cache/h20/public-source-waves-20261004'
OUT=ROOT/'validation/agentx/2026-10-04/public-source-waves'
def copy(a,b):
    b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a,b)
for kind,n in [('cohort',5),('cold',2)]:
    base=ROOT/'.runtime-cache/paired'/f'h20-public-source-waves-{kind}-20261004'
    ledger=json.loads((base/'ledger.json').read_text())
    assert len(ledger['steps'])==2*n and ledger['repeats']==n
    assert all(s['returncode']==0 for s in ledger['steps'])
    assert (base/'comparison.json').is_file()
assert all((WORK/('trace-public-r1' if arm=='public' else 'trace-asyncep')/'analysis.json').is_file() for arm in ('public','asyncep'))
assert not OUT.exists()
for kind in ('cohort','cold'):
    base=ROOT/'.runtime-cache/paired'/f'h20-public-source-waves-{kind}-20261004'
    ledger=json.loads((base/'ledger.json').read_text())
    for name in ('ledger.json','comparison.json'):copy(base/name,OUT/kind/name)
    for s in ledger['steps']:
        target=OUT/kind/f"{s['side']}-{s['repeat']}"
        shutil.copytree(s['run_directory'],target)
        copy(base/(s['run_id']+'.log'),target/'runner.log')
        for p in target.glob('metrics-*'):
            p.with_suffix(p.suffix+'.gz').write_bytes(gzip.compress(p.read_bytes(),compresslevel=9,mtime=0));p.unlink()
for name in ('cohort-plan.json','cold-plan.json','run_suite.py','profile_service.py','analyze_results.py','analyze_trace.py','archive.py','write_report.py','summarize_requests.py','plot_results.py','source-audit.json','compare_traces.py','parser-check.json','profile-retry.json','resume_profiles.py','profile_service.failed.py','finish_profile.py','trace-asyncep-runner.log','capture-audit.json'):
    copy(WORK/name,OUT/name)
for name in ('plan.json','server.log'):copy(WORK/'trace-public'/name,OUT/'failed-public-profile'/name)
copy(WORK/'profile-public.log',OUT/'failed-public-profile/runner.log')
copy(ROOT/'.runtime-cache/h20/source-waves-20261004/runtime/build-manifest.json',OUT/'build-manifest.json')
index={}
for arm in ('public','asyncep'):
    source=WORK/('trace-public-r1' if arm=='public' else 'trace-asyncep');target=OUT/'traces'/arm
    for name in ('plan.json','warmup.json','captured.json','server.log'):copy(source/name,target/name)
    (target/'analysis.json.gz').write_bytes(gzip.compress((source/'analysis.json').read_bytes(),compresslevel=9,mtime=0))
    index[arm]={name:dict(path=str((source/name).relative_to(ROOT)),size=(source/name).stat().st_size,sha256=hashlib.file_digest((source/name).open('rb'),'sha256').hexdigest()) for name in ('trace.sqlite','nsys.1.nsys-rep')}
(OUT/'trace-index.json').write_text(json.dumps(index,indent=2)+'\n')
files=['benchmarks/__init__.py','benchmarks/async_deepep/fp8_streaming_layer_smoke.py','benchmarks/configs/deepep-normal-h20.json']+[str(p.relative_to(ROOT)) for p in (ROOT/'benchmarks/common').glob('*.py')]
files+=['tools/'+n for n in ('run_agentx_compare.py','run_chunk_prefill_compare.py','run_prefill_rate_compare.py','run_paired_restarts.py','prefill_load.py','h20_copy_submit_config.py','profile_agentx_cases.py','service_overrides.py','logprob_probe.py','build_h20_deepep.py')]
for name in files:copy(ROOT/name,OUT/'measurement-source'/name)
provenance=dict(root_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),submodules=subprocess.check_output(['git','submodule','status'],cwd=ROOT,text=True).strip().splitlines(),public_commit=subprocess.check_output(['git','-C',str(ROOT/'.runtime-cache/agentx/public-sglang'),'rev-parse','HEAD'],text=True).strip(),preplanned_pairs=dict(cohort=5,cold=2),scope='Fresh tuned-public vs source-wave2; no implementation changes during measurement. Request latencies include service dependencies; native payload cost excludes all waits and protocol residency.')
(OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
subprocess.run(['/home/o_qinjin/.venvs/llm-base/bin/python',str(OUT/'analyze_results.py'),str(OUT/'report.json')],check=True)
print('ARCHIVED',OUT)

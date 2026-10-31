import json,subprocess,sys,math
from pathlib import Path
root=Path('/home/o_qinjin/Async_MoE');w=root/'.runtime-cache/h20/host-slot-sync-20261005'
sys.path.insert(0,str(root/'tools'));import logprob_probe
commands=json.loads((w/'model-smoke-commands.json').read_text());results={}
for label,cmd in commands.items():
 print('START',label,flush=True)
 with (w/('model-'+label+'.log')).open('x') as log:
  p=subprocess.run(['timeout','--kill-after=30s','1200s',*cmd],cwd=root,stdout=log,stderr=subprocess.STDOUT)
 if p.returncode:raise RuntimeError(f'{label}: exit {p.returncode}; see log')
 run=root/'.runtime-cache'/('agentx-chunk-32768-host-slot-sync-'+label+'-20261005')/'asyncep'
 results[label]=json.loads((run/'logprobs.json').read_text())
 print('DONE',label,flush=True)
 (w/'model-progress.json').write_text(json.dumps({'complete':list(results)},indent=2)+'\n')
reference={p['id']:p for p in results['host-a']['prompts']}
for run in results.values():
 assert set(reference)=={p['id'] for p in run['prompts']}
 for item in run['prompts']:
  for field in ['token_logprobs','top1_logprobs']:
   assert all(x is None or math.isfinite(x) for x in item[field])
   assert [x is None for x in item[field]]==[x is None for x in reference[item['id']][field]]
reports={label:logprob_probe.compare(results[a],results[b]) for label,a,b in [
 ('host_aa','host-a','host-b'),('lane_aa','lane-a','lane-b'),('cross_a','host-a','lane-a'),('cross_b','host-b','lane-b')]}
aa=max(reports['host_aa']['mean_abs_logprob_delta'],reports['lane_aa']['mean_abs_logprob_delta'])
agree=min(reports['host_aa']['top1_agreement'],reports['lane_aa']['top1_agreement'])
passed=all(reports[x]['positions']==reports['host_aa']['positions'] and
 reports[x]['top1_agreement']>=agree-.02 and reports[x]['mean_abs_logprob_delta']<=max(aa*1.5,.01)
 for x in ['cross_a','cross_b'])
(w/'model-smoke-summary.json').write_text(json.dumps({'pass':passed,'criterion':'cross logprob mean delta <= max(1.5 * matched A/A, .01), top1 agreement >= A/A-.02; smoke only','reports':reports},indent=2)+'\n')
print('MODEL_PASS',passed,flush=True)
if not passed:raise SystemExit(1)

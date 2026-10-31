#!/usr/bin/env python3
"""Audit row-capture version differences without claiming a causal attribution."""
import argparse,gzip,hashlib,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();reports=[]
 for arm in ['expert-off','expert-on','expert-on-v3','expert-on-v4','expert-off-v4','expert-on-v5','expert-on-v6','expert-on-v7']:
  path=a.raw/arm;bounds=json.load(open(path/'case-boundaries.json'));entry={'arm':arm,'cases':{},'environment':json.load(open(path/'gpu-monitor.json')),'source_plan':json.load(open(path/'plan.json'))}
  for b in bounds:
   if b['case'].startswith('warmup'):continue
   summary=json.load(open(path/b['case']/'summary.json'));entry['cases'][b['case']]={'gm_s':summary['latency_geomean_s'],'statuses':summary['statuses'],'window_s':(b['end_host_monotonic_ns']-b['start_host_monotonic_ns'])/1e9}
  selected=next((b for b in bounds if b['case']=='agentx64-0p375'),None);per_dp={};sources=[];global_forwards={}
  if selected:
   for file in sorted((path/'rows').glob('*.jsonl.gz')):
    sources.append({'file':str(file),'sha256':hashlib.file_digest(file.open('rb'),'sha256').hexdigest()})
    for line in gzip.open(file,'rt'):
     r=json.loads(line)
     if not selected['start_host_monotonic_ns']<=r['host_monotonic_ns']<=selected['end_host_monotonic_ns']:continue
     f=global_forwards.setdefault(r['forward'],set())
     if r['mode'] in ['EXTEND','MIXED'] and sum(r.get('extend_lens') or []):f.add(r['dp'])
     if r['mode']=='IDLE':continue
     d=per_dp.setdefault(r['dp'],{'active_forwards':0,'tokens':0,'input_lens':set(),'first_ns':r['host_monotonic_ns'],'last_ns':0})
     d['active_forwards']+=1;d['tokens']+=sum(r.get('extend_lens') or []);d['input_lens'].update(r['input_lens']);d['last_ns']=r['host_monotonic_ns']
   for d in per_dp.values():d['input_lens']=sorted(d['input_lens'])
  entry['agentx375_prefill_active_dp_distribution']={str(n):sum(len(v)==n for v in global_forwards.values()) for n in range(9)}
  entry['agentx375_per_dp']=per_dp;entry['row_source_files']=sources;reports.append(entry)
 result={'runs':reports,'interpretation':'V2 cohort overhead >1%, first3 router layers missing and startup epoch skew: excluded from formal row statistics. V3 and subsequent candidates validate the row recorder separately; v4/v5/v6 are diagnostic when above the frozen off-v4 1% screen. RR input sets and GPU clocks audited; one on/off pair cannot identify a v2-specific host blocking cause or separate observer overhead from run/batch/queue fluctuations. V4 off 0.375 is the addendum control, not a rerun of v2.'}
 a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()

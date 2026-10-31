#!/usr/bin/env python3
"""Merge fixed microbenchmark cells, preserving source and environment provenance."""
import argparse,gzip,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.migration import stats

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 reports={name:json.load(open(a.raw/(name+'.json'))) for name in ['weight-fetch','weight-fetch-compute-long','weight-fetch-dispatch-long']}
 result=reports['weight-fetch'];cells={(r['condition'],r['topology'],r['experts']):r for r in result['results']}
 for name,report in reports.items():
  if not report['complete']:raise ValueError('Incomplete microbenchmark')
  for r in report['results']:
   r['source_sha256']=report['source_sha256'];r['source_run']=name;r['work_loops']=report['work_loops']
   if r['condition']!='idle':
    baseline=r['baseline_work_ms']['p50'];r['work_slowdown_percent_summary']=stats(100*(s['interfered_work_ms']/baseline-1) for s in r['samples'])
   cells[r['condition'],r['topology'],r['experts']]=r
 result['results']=list(cells.values());assert len(result['results'])==36
 result['raw_reports']=[{'name':name,'sha256':hashlib.file_digest((a.raw/(name+'.json')).open('rb'),'sha256').hexdigest()} for name in reports]
 result['audited_environment_qualified']=json.load(open(a.audit))['audited_qualified']
 result['qualification']='20 samples/cell. Exact GPU0 IPC join duration; largest replicate compute and dispatch cells replaced by matched long-workloop controls. Raw reports and original monitor retained. Proxy finite-loop slowdown, not E2E model speedup.'
 a.output.write_bytes(gzip.compress(json.dumps(result,separators=(',',':')).encode(),compresslevel=9,mtime=0))
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Reproduce M1 public persistence, observed memory headroom and quiet windows."""
import argparse,gzip,hashlib,json,sqlite3,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.async_chain import IntervalIndex
from profiler.migration import stats
from profiler.migration_capacity import persistence


def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def save(p,x):
 data=(json.dumps(x,indent=2)+'\n').encode()
 if p.suffix=='.gz':p.write_bytes(gzip.compress(data,compresslevel=9,mtime=0))
 else:p.write_bytes(data)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--hardware',type=Path,required=True);p.add_argument('--sqlite',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 for case in ['cohorts','staggered']:
  file=a.root/f'validation/agentx/2026-10-05/attention-tail/public-{case}/analysis.json.gz';x=json.load(gzip.open(file))
  rows=[dict(r,layer_type='C'+str(r['ratio']),latest_attention_dp=r['last_dp']) for r in x['groups']]
  save(a.output/f'public-{case}-persistence.json',{'source_sha256':sha(file),'result':persistence(rows)})
 totals={int(r.split(',')[0]):float(r.split(',')[2]) for r in a.hardware.read_text().splitlines()}
 arms={}
 for arm in ['fixed2','public']:
  sources=[];peaks={g:0 for g in range(8)}
  for phase in (['soak','burst'] if arm=='fixed2' else ['burst']):
   file=a.root/f'validation/agentx/2026-10-05/async-gate/run/{arm}/{phase}/gpu-monitor.jsonl.gz'
   sources.append({'path':str(file.relative_to(a.root)),'sha256':sha(file)})
   for line in gzip.open(file,'rt'):
    for r in json.loads(line).get('gpus',[]):peaks[r['index']]=max(peaks[r['index']],r['memory_used_mib'])
  arms[arm]={'sources':sources,'gpus':[{'dp':g,'peak_mib':peaks[g],'total_mib':totals[g],'headroom_mib':totals[g]-peaks[g],
      'b2_4p5GB_fits':(totals[g]-peaks[g])*2**20>=4.5e9,
      'max_experts_at_24MiB_plus_scales':int((totals[g]-peaks[g])*2**20//25171968)} for g in range(8)]}
 save(a.output/'memory-headroom.json',{'schema':'async-moe-memory-headroom-v1','hardware_sha256':sha(a.hardware),'scope':'Observed maxima across soak/burst, excludes warmup. Storage fit only, no staging, allocator or GEMM workspace reserved. Public has burst only.','arms':arms})
 file=a.root/'validation/agentx/2026-10-05/async-hardening-a/fixed2/chain.json.gz';chain=json.load(gzip.open(file))
 if sha(a.sqlite)!=chain['trace_sha256']:raise ValueError('Trace mismatch')
 db=sqlite3.connect('file:'+str(a.sqlite)+'?mode=ro',uri=True)
 names=('dispatch_impl','dispatch_streaming_publish_impl','dispatch_streaming_copy_impl','dispatch_streaming_lane_ack_impl','dispatch_streaming_reuse_wait_impl','combine_streaming_return_impl','combine_streaming_reduce_impl')
 query='select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where s.value in ('+','.join('?' for _ in names)+')'
 index=IntervalIndex(db.execute(query,names));db.close();records=[]
 fs={}
 for r in chain['ranks']:fs.setdefault((r['case'],r['forward']),[]).append(r)
 for key,rows in sorted(fs.items()):
  starts=[r['points_ns']['attention_start'] for r in rows if r['layer']==0 and r['points_ns']['attention_start'] is not None]
  ends=[r['points_ns']['source_output_end'] for r in rows if r['layer']==42 and r['points_ns']['source_output_end'] is not None]
  if not starts or len(ends)!=8:continue
  start,end=min(starts),max(ends);cursor=start;quiet=[]
  for lo,hi in index.clipped(start,end):
   if lo>cursor:quiet.append((cursor,lo))
   cursor=hi
  if end>cursor:quiet.append((cursor,end))
  records.append({'case':key[0],'forward':key[1],'duration_ms':(end-start)/1e6,'quiet_sum_ms':sum(hi-lo for lo,hi in quiet)/1e6,'longest_quiet_ms':max((hi-lo for lo,hi in quiet),default=0)/1e6,'partition_32expert_2p33ms_slots':sum(int((hi-lo)//2_330_000) for lo,hi in quiet),'quiet_intervals_ns':quiet})
 save(a.output/'no-dispatch-windows.json.gz',{'chain_sha256':sha(file),'trace_sha256':chain['trace_sha256'],'kernel_names':names,
  'qualification':'Union across all eight GPUs, including previous/next generations. Complement of communication kernel RESIDENCY. Resident polling need not imply payload traffic; excludes CUDA memcpy activity. Conservative kernel-free intervals, not NVLink utilization. Split/copy scheduling and fragmentation costs not modeled.',
  'summary':{k:stats(r[k] for r in records) for k in ['quiet_sum_ms','longest_quiet_ms','partition_32expert_2p33ms_slots']},'forwards':records})
if __name__=='__main__':main()

import argparse,bisect,json,sqlite3,statistics
from collections import defaultdict
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('sqlite',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
assert not a.output.exists()
c=sqlite3.connect('file:'+str(a.sqlite)+'?mode=ro',uri=True)
ranges=defaultdict(list)
for t,b,e,tid in c.execute("select text,start,end,globalTid from NVTX_EVENTS where text like 'slotprobe:%' and end is not null"):
 ranges[tid].append((b,e,t))
for items in ranges.values():items.sort()
starts={tid:[x[0] for x in v] for tid,v in ranges.items()}
rows=c.execute('''select k.deviceId,k.start,k.end,k.globalPid,k.correlationId,s.value,r.start,r.globalTid
 from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName
 left join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId=k.correlationId and (r.globalTid >> 24)=(k.globalPid >> 24)
 where s.value like '%sm90_fp8_gemm_1d2d_impl%' or s.value like '%combine_streaming_return_impl%' ''').fetchall()
work=defaultdict(list);unmatched=[]
for gpu,b,e,pid,corr,name,api,tid in rows:
 if api is None or tid not in ranges:unmatched.append([gpu,corr,'missing-api']);continue
 idx=bisect.bisect_right(starts[tid],api)-1
 if idx<0 or api>=ranges[tid][idx][1]:unmatched.append([gpu,corr,'missing-range']);continue
 label=ranges[tid][idx][2];parts=label.split(':')
 if 'sm90_fp8' in name:
  assert parts[1]=='wave',label
  kind='w13' if '(unsigned int)4096, (unsigned int)4096,' in name else 'w2'
  key=(gpu,int(parts[2]),kind,int(parts[3]))
 else:
  assert parts[1]=='return',label
  key=(gpu,int(parts[2]),'return',int(parts[3]))
 work[key].append((b,e))
assert not unmatched,unmatched[:10]
assert all(len(v)==1 for v in work.values())
comparisons=[]
for (gpu,g,kind,lane),v in sorted(work.items()):
 if kind!='w13' or lane!=0 or g<4:continue
 prev=work[(gpu,g-1,'return',7)][0]
 slow=work[(gpu,g-1,'w13',6)][0]
 comparisons.append(dict(gpu=gpu,generation=g,w13_start_ns=v[0][0],previous_slow_return_end_ns=prev[1],
  previous_slow_w13_start_ns=slow[0],lead_before_previous_slow_return_ms=(prev[1]-v[0][0])/1e6,
  starts_before_previous_slow_w13=v[0][0]<slow[0]))
lead=[x['lead_before_previous_slow_return_ms'] for x in comparisons]
report=dict(scope='NVTX/runtime-correlated actual W13 vs previous generation lane7 return on same GPU; synthetic skew',
 matched_kernels=len(rows),unmatched_kernels=len(unmatched),comparisons=len(comparisons),
 early_next_w13=sum(x>0 for x in lead),before_previous_slow_w13=sum(x['starts_before_previous_slow_w13'] for x in comparisons),
 median_lead_ms=statistics.median(lead),rows=comparisons)
a.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))

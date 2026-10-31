#!/usr/bin/env python3
"""Add stationarity/queue checks without changing the original soak verdict."""
import argparse,datetime,gzip,hashlib,json,re,statistics,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def read_rows(p):
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(p,'rt') as f:return [json.loads(s) for s in f]


def delta(first,last):return 100*(last/first-1)


def queue_prediction(tokens_per_cycle,cycle_s,service):
    offered=tokens_per_cycle/cycle_s
    return {'offered_tokens_s':offered,'service_tokens_s':service,'overload_tokens_s':offered-service,
            'extra_queue_tokens_per_cycle':tokens_per_cycle-service*cycle_s,
            'predicted_delay_increment_s':max(0,tokens_per_cycle/service-cycle_s)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw=a.root/'.runtime-cache/h20/async-gate-20261005/gate-v1';archive=a.root/'validation/agentx/2026-10-05/async-gate'
    source=raw/'fixed2/server.log';origin=datetime.datetime(2026,10,5,4,58,16)
    pattern=re.compile(r'\[([\d\- :]+) DP(\d+).*Prefill batch,.*#new-token: (\d+).*#queue-req: (\d+), #pending-token: (\d+).*throughput \(token/s\): ([\d.]+)')
    per_dp=defaultdict(list)
    for line in source.read_text().splitlines():
        m=pattern.match(line)
        if m:
            r={'time_s':(datetime.datetime.fromisoformat(m[1])-origin).total_seconds(),'dp':int(m[2]),'tokens':int(m[3]),
               'queue':int(m[4]),'pending':int(m[5]),'throughput':float(m[6])};per_dp[r['dp']].append(r)
    # Reporter logs input_tokens / (perf_counter - last_prefill_stats_tic), rounded to .01.
    # Recover subsecond intervals, anchor to the median one-second log bin midpoint.
    residuals={}
    for dp,rs in per_dp.items():
        t=0;times=[]
        for i,r in enumerate(rs):
            if i:t+=r['tokens']/r['throughput']
            times.append(t)
        anchor=statistics.median(r['time_s']+.5-t for r,t in zip(rs,times))
        errors=[]
        for r,t in zip(rs,times):
            r['refined_time_s']=t+anchor;errors.append(r['refined_time_s']-(r['time_s']+.5))
        residuals[dp]={'min_bin_midpoint_error_s':min(errors),'max_bin_midpoint_error_s':max(errors)}
    windows=[];coarse=[]
    for w in range(6):
        def window(field):
            ds=[]
            for dp,rows in sorted(per_dp.items()):
                rs=[r for r in rows if 300*w<=r[field]<300*(w+1)]
                ds.append({'dp':dp,'prefill_forwards':len(rs),'tokens':sum(r['tokens'] for r in rs),
                           'prefill_forwards_s':len(rs)/300,'tokens_per_prefill_forward':sum(r['tokens'] for r in rs)/len(rs),
                           'tokens_s':sum(r['tokens'] for r in rs)/300,'queue_min':min(r['queue'] for r in rs),'queue_max':max(r['queue'] for r in rs),
                           'no_backlog_prefill_rows':sum(r['queue']==r['pending']==0 for r in rs)})
            return {'window':w,'start_s':300*w,'end_s':300*(w+1),'per_dp':ds,'all_dp_tokens_s':sum(r['tokens'] for r in ds)/300}
        windows.append(window('refined_time_s'));coarse.append(window('time_s'))
    first,last=windows[1],windows[-1]
    # DP3 always has waiting requests in every logged prefill batch after warm start.
    # run_batch has no forward IDs in this original log; keep this inference explicit.
    saturation=[dp for dp in range(8) if all(w['per_dp'][dp]['queue_min']>0 for w in windows[1:])]
    checks={};differences={}
    for dp in saturation:
        f,l=first['per_dp'][dp],last['per_dp'][dp]
        differences[str(dp)]={k:delta(f[k],l[k]) for k in ['prefill_forwards_s','tokens_per_prefill_forward']}
        checks['dp'+str(dp)+'_forward_rate_within_3pct']=abs(differences[str(dp)]['prefill_forwards_s'])<=3
        checks['dp'+str(dp)+'_tokens_per_forward_within_3pct']=abs(differences[str(dp)]['tokens_per_prefill_forward'])<=3
    total_delta=delta(first['all_dp_tokens_s'],last['all_dp_tokens_s']);checks['all_dp_throughput_within_3pct']=abs(total_delta)<=3
    requests=read_rows(archive/'run/fixed2/soak/requests.jsonl.gz');tokens=sum(r['input_tokens'] for r in requests[:64] if r['sequence']%8==2)
    service=sum(w['per_dp'][3]['tokens'] for w in windows[1:])/1500
    queue=queue_prediction(tokens,128,service)
    cycles=[]
    for cycle in range(13):
        rows=[r for r in requests if r['sequence']//64==cycle];peak=max(rows,key=lambda r:r['latency_s'])
        cycles.append({'cycle':cycle,'max_latency_s':peak['latency_s'],'peak_sequence':peak['sequence'],'peak_arrival_slot':peak['sequence']%8})
    observed=(cycles[12]['max_latency_s']-cycles[0]['max_latency_s'])/12
    error=abs(queue['predicted_delay_increment_s']-observed)/observed
    queue.update(observed_delay_increment_s=observed,relative_error=error,cycles=cycles,
        comparison='Endpoint slope cycles 0..12, exactly as predeclared plan; cycle 13 excluded, not fitted.',
        dp3_arrival_slot=2,tokens_per_cycle=tokens,
        assignment_evidence={'rr_offset':1,'first_soak_requests':[(r['sequence'],r['input_tokens']) for r in requests[:8]],
          'log_evidence':['04:58:17 DP1 new-token3072 matches sequence0 input2950 padded256',
                          '04:58:20 DP2 new-token4096 pending39049 =43145 matches sequence1',
                          '04:58:22 DP3 new-token3072 matches sequence2 input2951 padded256'],
          'router':'data_parallel_controller.py round_robin_scheduler increments active worker index modulo8; full frozen subset assigned this offset on every64-request cycle'})
    checks['queue_model_within_20pct']=error<=.2
    original=json.load(open(archive/'run/fixed2/soak/verdict.json'))
    checks.update({k:v for k,v in original['checks'].items() if k!='latency_drift_within_3_percent'})
    checks['nonempty_saturated_dp_evidence']=bool(saturation)
    result={'schema':'async-moe-soak-stationarity-v1','passed':all(checks.values()),'checks':checks,
            'original_verdict_preserved':{'passed':original['passed'],'sha256':hashlib.file_digest((archive/'run/fixed2/soak/verdict.json').open('rb'),'sha256').hexdigest()},
            'forward_source':'Every Prefill batch reporter line; perf_counter gaps reconstructed from token/throughput column rounded .01 token/s. Median log bin midpoint anchors absolute wall time.',
            'clock_residuals':residuals,'time_origin':'SOAK_START 2026-10-05 12:58:16+0800, service UTC04:58:16; common origin uncertain less than one second.',
            'saturation_evidence':{'dp':saturation,'basis':'Positive waiting queue on EVERY prefill line in all complete steady windows; scheduler prioritizes ready prefills. Original log has no global forward IDs, so full-forward saturation is inferred, not directly traced.'},
            'windows':windows,'coarse_log_windows':coarse,'steady_endpoint_changes_percent':differences,
            'all_dp_throughput_change_percent':total_delta,'queue_model':queue,
            'source_sha256':hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),
            'future_e2e_soak':'Shuffle each64-request cycle independently or choose a length coprime withDP8; no rerun in this stage.'}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print('stationarity',checks,'changes',differences,total_delta,'queue',queue['predicted_delay_increment_s'],observed,error,flush=True)

if __name__=='__main__':main()

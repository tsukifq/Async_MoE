"""Descriptive request strata; service-restart pairs remain the sampling unit."""
import json, math, statistics, sys
from pathlib import Path

def geometric(xs):return math.exp(statistics.mean(math.log(x) for x in xs))
def analyze(base):
    ledger=json.loads((base/'cohort/ledger.json').read_text());n=ledger['repeats']
    runs={s:[json.loads((base/f'cohort/{s}-{i}/cohort.json').read_text())['requests'] for i in range(n)] for s in ('baseline','candidate')}
    ref=runs['baseline'][0];rows=[]
    for j,request in enumerate(ref):
        assert all(rs[j]['request_id']==request['request_id'] for seq in runs.values() for rs in seq)
        a=[rs[j]['latency_s'] for rs in runs['baseline']];b=[rs[j]['latency_s'] for rs in runs['candidate']]
        rows.append(dict(sequence=j,request_id=request['request_id'],input_tokens=request['input_tokens'],tier=request['tier'],public_median_s=statistics.median(a),source_wave2_median_s=statistics.median(b),pair_changes_percent=[100*(y/x-1) for x,y in zip(a,b)],median_pair_change_percent=statistics.median(100*(y/x-1) for x,y in zip(a,b))))
    strata={}
    for tier in sorted({r['tier'] for r in ref}):
        ids=[j for j,r in enumerate(ref) if r['tier']==tier]
        a=[geometric(rs[j]['latency_s'] for j in ids) for rs in runs['baseline']]
        b=[geometric(rs[j]['latency_s'] for j in ids) for rs in runs['candidate']]
        strata[tier]=dict(requests_per_run=len(ids),pair_geomean_changes_percent=[100*(y/x-1) for x,y in zip(a,b)],median_pair_geomean_change_percent=statistics.median(100*(y/x-1) for x,y in zip(a,b)))
    return dict(scope='Descriptive request-level view, not independent request replicates or pre-registered subgroup significance tests.',faster_request_medians=sum(r['median_pair_change_percent']<0 for r in rows),total_requests=len(rows),strata=strata,requests=rows)
if __name__=='__main__':
    b=Path(__file__).resolve().parent
    Path(sys.argv[1]).write_text(json.dumps(analyze(b),indent=2)+'\n')

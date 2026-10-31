#!/usr/bin/env python3
"""Replay frozen-source pair comparisons and verify all registered artifacts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys


def read(path):
    return json.loads(path.read_text())


def analyze(base):
    sys.path.insert(0,str(base/'measurement-source'))
    sys.path.insert(0,str(base/'measurement-source/tools'))
    from benchmarks.common.compare import compare_runs, read_run, differences
    from logprob_probe import compare as compare_logprobs
    groups={}
    for kind in ('cohort','cold'):
        directory=base/kind
        ledger=read(directory/'ledger.json')
        paths={side:[directory/f'{side}-{i}' for i in range(ledger['repeats'])]
               for side in ('baseline','candidate')}
        for path in paths['baseline']+paths['candidate']:
            manifest=read(path/'manifest.json')
            assert manifest['contract']['profile']=='off'
            for artifact in manifest['artifacts']:
                file=path/artifact['path']
                raw=file.read_bytes() if file.exists() else gzip.decompress(file.with_suffix(file.suffix+'.gz').read_bytes())
                assert hashlib.sha256(raw).hexdigest()==artifact['sha256'],file
            _,cases=read_run(path)
            assert all(v['correctness']=='PASS' and v['environment_qualified'] for v in cases.values())
        a,b=(read(paths[side][0]/'manifest.json') for side in ('baseline','candidate'))
        delta=differences({k:a[k] for k in ('contract','treatment')}, {k:b[k] for k in ('contract','treatment')})
        assert all(k.startswith('treatment.') for k in delta),delta
        comparison=compare_runs(paths['baseline'],paths['candidate'],allow=sorted(delta),threshold=.01,min_pairs=5)
        comparison['actual_treatment_changes']=delta
        arms={};identities=[];dp=[]
        for side,run_paths in paths.items():
            values=[]
            for path in run_paths:
                if kind=='cohort':
                    raw=read(path/'cohort.json');s=raw['summary']
                    assert s['statuses']=={'COMPLETED':24} and s['sender_qualified']
                    assert sum(x['input_tokens'] for x in raw['requests'])==1507017
                    identities.append([[x[k] for k in ('sequence','request_id','body_sha256','planned_send_s','input_tokens')] for x in raw['requests']])
                    dp.append(dict(side=side,repeat=int(path.name.rsplit('-',1)[1]),observations=s['dp_observations']))
                    values.append({k:s[k] for k in ('latency_geomean_s','latency_p50_s','latency_p95_s','cohort_input_tokens_s','cohort_makespan_s')})
                else:
                    raw=read(path/'cold-prefill.json')
                    assert raw['warmups']==len(raw['warmup_samples'])==2 and raw['repetitions']==len(raw['unprofiled'])==3
                    assert all(x['usage']['prompt_tokens']==89016 and x['usage']['completion_tokens']==1 for x in raw['unprofiled'])
                    values.append({'median_s':statistics.median(x['elapsed_s'] for x in raw['unprofiled'])})
            arms[side]=dict(runs=values,median={k:statistics.median(x[k] for x in values) for k in values[0]})
        if identities:
            assert all(x==identities[0] for x in identities)
            reference=dp[0]['observations'];changes=[]
            for entry in dp:
                assert set(entry['observations'])==set(reference)=={str(i) for i in range(8)}
                for rank,obs in entry['observations'].items():
                    assert obs['request_process_observations']==3
                    for key in ('prefill_compute_tokens','prefill_forward_observations','chunked_prefill_observations'):
                        if obs[key]!=reference[rank][key]:
                            changes.append(dict(side=entry['side'],repeat=entry['repeat'],rank=rank,field=key,
                                                baseline=reference[rank][key],observed=obs[key]))
            comparison['workload']=dict(requests_identical=True,input_tokens=1507017,requests=24,rate=.5,
                dp_observations=dp,dp_differences_from_first_baseline=changes,ep_workload_verified=False)
        comparison['arms']=arms
        comparison['sequential_extension']=ledger.get('extension_reason')
        if kind=='cold':
            case=next(iter(comparison['cases'].values()))
            snapshots={side:{str(rank):statistics.median(next(g['used_mib'] for g in pair[f'{side}_memory'] if g['gpu']==rank) for pair in case['pairs']) for rank in range(8)} for side in ('baseline','candidate')}
            comparison['memory_after_warmup']=dict(median_used_mib_by_rank=snapshots,candidate_minus_baseline_mib_by_rank={rank:snapshots['candidate'][rank]-v for rank,v in snapshots['baseline'].items()},scope='NVML device snapshots after warmup, not peaks')
            nums={side:[read(path/'logprobs.json') for path in ps] for side,ps in paths.items()}
            for seq in nums.values():
                for probe in seq:
                    assert len(probe['prompts'])==8
                    for prompt in probe['prompts']:
                        for key in ('token_logprobs','top1_logprobs'):
                            import math
                            assert all(v is None or math.isfinite(v) for v in prompt[key])
            comparison['logprob_cross']=[compare_logprobs(a,b) for a,b in zip(nums['baseline'],nums['candidate'])]
            comparison['logprob_self']={side:[compare_logprobs(seq[i],seq[j]) for i in range(len(seq)) for j in range(i+1,len(seq))] for side,seq in nums.items()}
        groups[kind]=comparison
    return groups


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--base',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    args.output.write_text(json.dumps(analyze(args.base),indent=2)+'\n')

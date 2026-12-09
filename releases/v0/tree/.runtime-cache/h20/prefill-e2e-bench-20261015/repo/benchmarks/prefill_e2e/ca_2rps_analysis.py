"""Two-by-two descriptive latency comparisons without treating pairs as repeats."""
import math
from pathlib import Path
import statistics

from benchmarks.prefill_e2e.ca_direct import latencies, window_rows

FIELDS=('geomean_s','mean_s','p50','p90','p99')
BINS=('<2K','2–8K','8–32K','>32K')


def bucket(tokens):
    if tokens<0:raise ValueError('negative uncached tokens')
    if tokens<2048:return BINS[0]
    if tokens<8192:return BINS[1]
    if tokens<=32768:return BINS[2]
    return BINS[3]


def uncached(row):
    value=row['prompt_tokens_served']-row['cached_tokens']
    if value<0:raise ValueError('cached exceeds prompt')
    return value


def duration(row):return row['finished_s']-row['sent_s']


def summarize(left,right):
    a,b=latencies(left),latencies(right)
    if a['requests']!=b['requests']:raise ValueError('unmatched paired observations')
    return dict(requests=a['requests'],baseline=a,candidate=b,
        ratios={k:b[k]/a[k] if a[k] is not None else None for k in FIELDS})


def pair(a,b,*,unheld=False,token_bin=None):
    if any(a[k]!=b[k] for k in ('window','rps','process_SHA256')):
        raise ValueError('different frozen replay contracts')
    left,right=window_rows(a),window_rows(b)
    if set(left)!=set(right):raise ValueError('incomplete or different request sets')
    ids=sorted(i for i in left if (not unheld or not(left[i].get('held') or right[i].get('held')))
        and (token_bin is None or bucket(uncached(left[i]))==token_bin))
    result=summarize([duration(left[i]) for i in ids],[duration(right[i]) for i in ids])
    result.update(request_ids=ids,bin_reference='actual baseline/P0 uncached tokens; same IDs on both sides',
        cache_divergent_requests=sum(uncached(left[i])!=uncached(right[i]) for i in ids),
        baseline_uncached_tokens=sum(uncached(left[i]) for i in ids),
        candidate_uncached_tokens=sum(uncached(right[i]) for i in ids))
    return result


def combine_pairs(pairs):
    return dict(pair_count=len(pairs),request_counts={k:v['requests'] for k,v in pairs.items()},
        ratios={field:math.exp(statistics.mean(math.log(v['ratios'][field]) for v in pairs.values()))
            if pairs and all(v['ratios'][field] is not None for v in pairs.values()) else None for field in FIELDS},
        definition='equal-weight geometric mean of four pair ratios; quantiles here summarize ratios, not pooled quantiles',
        independent_runs_per_arm=2, pairs_are_not_independent_runs=True)


def pooled_common_ids(base,on,*,unheld):
    left={k:window_rows(v) for k,v in base.items()};right={k:window_rows(v) for k,v in on.items()}
    all_rows=[*left.values(),*right.values()]
    ids=set.intersection(*(set(r) for r in all_rows))
    if unheld:ids={i for i in ids if all(not r[i].get('held') for r in all_rows)}
    ids=sorted(ids)
    result=summarize([duration(r[i]) for r in left.values() for i in ids],
        [duration(r[i]) for r in right.values() for i in ids])
    result.update(unique_request_ids=len(ids),request_ids=ids,
        definition='pool each arm/run/request once on the common four-run ID set; unheld means never held in any of four runs')
    return result


def analyze(base,on):
    if len(base)!=2 or len(on)!=2:raise ValueError('need exactly two selected repeats per arm')
    result={}
    for scope in ('all_requests','both_unheld'):
        unheld=scope=='both_unheld'
        pairs={b+'/'+a:pair(x,y,unheld=unheld) for a,x in base.items() for b,y in on.items()}
        bins={label:{b+'/'+a:pair(x,y,unheld=unheld,token_bin=label)
            for a,x in base.items() for b,y in on.items()} for label in BINS}
        result[scope]=dict(four_pairs=pairs,combined_equal_pair_weight=combine_pairs(pairs),
            pooled_common_IDs=pooled_common_ids(base,on,unheld=unheld),
            token_bins={label:dict(four_pairs=p,combined_equal_pair_weight=combine_pairs(p)) for label,p in bins.items()})
    noise={}
    for arm,entries in (('P0',base),('L2-4s',on)):
        names=list(entries);a,b=(entries[k] for k in names)
        noise[arm]=dict(repeat_names=names,repeat_B_over_A=pair(a,b),
            both_unheld_repeat_B_over_A=pair(a,b,unheld=True),
            same_service=Path(a['service'])==Path(b['service']),
            step_ratio=b['native_GPU']['average_step_ms']/a['native_GPU']['average_step_ms'])
    return dict(comparisons=result,noise=noise,
        per_step_ratios={b+'/'+a:y['native_GPU']['average_step_ms']/x['native_GPU']['average_step_ms']
            for a,x in base.items() for b,y in on.items()},
        all_requests_reference_only=any(m['held_fraction']>.01 or m['saturated'] or m['capacity_abort']
            for m in [*base.values(),*on.values()]),
        token_bin_boundaries='K=1024; [0,2048), [2048,8192), [8192,32768], (32768,infinity)',
        statistical_scope='two repeats per arm; four pairs share observations; descriptive ratios only, no CI')

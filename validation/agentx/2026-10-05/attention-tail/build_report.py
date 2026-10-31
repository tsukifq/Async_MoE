#!/usr/bin/env python3
"""Produce compact artifacts and plots; raw Nsight reports stay in runtime-cache."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
CACHE = ROOT / '.runtime-cache/h20/attention-tail-20261005'


def main():
    runs = [CACHE/'public-cohorts', CACHE/'public-staggered']
    samples, groups, summaries, artifact_index, plans = [], [], {}, {}, {}
    for run in runs:
        data = json.loads(gzip.decompress((run/'analysis.json.gz').read_bytes()))
        samples += data['samples']
        groups += data['groups']
        summaries.update(data['summaries'])
        plans[run.name] = json.loads((run/'plan.json').read_text())
        dest = OUT / run.name
        dest.mkdir(exist_ok=True)
        for name in ('plan.json','analysis.json.gz','start-profile.json','stop-profile.json'):
            shutil.copy2(run/name,dest/name)
        if (run/'outlier-audit.json').exists():
            shutil.copy2(run/'outlier-audit.json',dest/'outlier-audit.json')
        for phase in ('warmup','capture'):
            shutil.copytree(run/phase,dest/phase,dirs_exist_ok=True)
        shutil.copytree(run/'batches',dest/'batches',dirs_exist_ok=True)
        artifact_index[run.name] = dict(trace=data['trace_sha256'], kernel_device_to_dp=data['kernel_device_to_dp'],
            artifacts={name:dict(path=str((run/name).relative_to(ROOT)), size=(run/name).stat().st_size,
                                sha256=hashlib.file_digest((run/name).open('rb'),'sha256').hexdigest())
                       for name in ('nsys.1.nsys-rep','trace.sqlite','server.log')})
    active = [r for r in samples if r['active_prefill']]
    context = []
    for lo,hi in ((0,16384),(16384,32768),(32768,65536),(65536,131072)):
        rows = [r for r in active if r['ratio']==4 and r['query_tokens']==4096
                and len(r['prefix_lens'])==1 and lo<=r['prefix_lens'][0]<hi]
        context.append(dict(prefix_min=lo,prefix_max=hi,n=len(rows),
            gpu_busy_ms=stats(r['gpu_busy_ms'] for r in rows),
            core_ms=stats(r['core_ms'] for r in rows),indexer_ms=stats(r['indexer_ms'] for r in rows)))
    conditional = {}
    sample_groups = {}
    for r in active:
        sample_groups.setdefault((r['case'],r['forward'],r['layer']),[]).append(r)
    for case in summaries:
        gs = [g for g in groups if g['case']==case and g['active_dp']>=2 and g['same_query'] and g['query_min']==4096]
        by_ratio = {}
        for ratio in (0,4,128):
            subset=[g for g in gs if g['ratio']==ratio]
            aligned = [sample_groups[g['case'],g['forward'],g['layer']] for g in subset]
            one_request = [rs for rs in aligned if all(len(r['prefix_lens'])==1 for r in rs)]
            prefix_last = sum(next(r for r in rs if r['dp']==max(rs,key=lambda r:r['gpu_end_ns'])['dp'])['prefix_lens'][0]
                              == max(r['prefix_lens'][0] for r in rs) for rs in one_request)
            input_last = sum(max(rs,key=lambda r:r['gpu_end_ns'])['input_lens'][0]
                             == max(r['input_lens'][0] for r in rs) for rs in one_request)
            windows=[]
            for rs in aligned:
                halves=[[r for r in rs if r['dp']//4==h] for h in (0,1)]
                if all(halves):
                    windows.append(abs(max(r['gpu_end_ns'] for r in halves[0])-max(r['gpu_end_ns'] for r in halves[1]))/1e6)
            by_forward = {}
            for g in subset:
                by_forward.setdefault(g['forward'],[]).append(g['last_dp'])
            agreement=[max(Counter(v).values())/len(v) for v in by_forward.values()]
            by_ratio[str(ratio)]=dict(n=len(subset),
                metrics={k:stats(g[k] for g in subset) for k in ('start_spread_ms','finish_spread_ms','busy_spread_ms','core_spread_ms','busy_max_over_median')},
                last_dp_counts=dict(Counter(g['last_dp'] for g in subset)),
                longest_busy_is_last=sum(g['last_dp']==g['longest_busy_dp'] for g in subset),
                single_request_groups=len(one_request),longest_prefix_is_last=prefix_last,
                longest_total_input_is_last=input_last,
                contiguous_half_attention_completion_window_ms=stats(windows),
                within_forward_last_dp_layer_agreement=stats(agreement))
        conditional[case]=dict(n=len(gs),by_ratio=by_ratio)
    coverage={rid:r for run in runs for rid,r in json.loads(gzip.decompress((run/'analysis.json.gz').read_bytes()))['request_coverage'].items()}
    requests={r['id'] for plan in plans.values() for cohort in plan['cohorts'].values() for r in cohort}
    context_by_ratio = {}
    for ratio in (0,4,128):
        bins = []
        for lo,hi in ((0,16384),(16384,32768),(32768,65536),(65536,131072)):
            rows=[r for r in active if r['ratio']==ratio and r['query_tokens']==4096
                  and len(r['prefix_lens'])==1 and lo<=r['prefix_lens'][0]<hi]
            bins.append(dict(prefix_min=lo,prefix_max=hi,n=len(rows),
                metrics={k:stats(r[k] for r in rows) for k in ('gpu_busy_ms','core_ms','indexer_ms')}))
        context_by_ratio[str(ratio)]=bins
    host_examples=sorted([r for r in active if r['longest_host_api']],
                         key=lambda r:r['longest_host_api']['duration_ms'],reverse=True)[:10]
    result=dict(scope='Public DP8+EP8 prefill diagnostic, not throughput benchmark or AsyncEP speedup.',
                verified_requests=len(coverage), unique_dataset_turns=len(requests),
                verified_prompt_tokens=sum(r['input_tokens'] for r in coverage.values()),
                host_api_examples=host_examples,
                context_bins_by_ratio_q4096=context_by_ratio,
                summaries=summaries,context_bins_c4_q4096=context,
                same_query4096_multi_dp=conditional,plans=plans)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    artifact_index['analysis_code']={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest()
        for name in ('run_profile.py','analyze.py','build_report.py','hooks/sitecustomize.py')}
    (OUT/'artifact-index.json').write_text(json.dumps(artifact_index,indent=2)+'\n')
    shutil.copy2(ROOT/'.runtime-cache/prefill-agentx64-20261003/subset/manifest.json',OUT/'subset-manifest.json')
    colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    shown=['matched-long','wide-long','mixed','wide-staggered','wide-staggered-reversed']
    for i,case in enumerate(shown):
        gs=[g for g in groups if g['case']==case and g['ratio']==4 and g['active_dp']>=2
            and g['same_query'] and g['query_min']==4096]
        if gs:
            xs=np.sort([g['finish_spread_ms'] for g in gs])
            axes[0,0].plot(xs,np.arange(1,len(xs)+1)/len(xs),label=case,color=colors[i])
        rs=[r for r in active if r['case']==case and r['ratio']==4 and r['query_tokens']==4096 and len(r['prefix_lens'])==1]
        axes[0,1].scatter([r['prefix_lens'][0]/1024 for r in rs],[r['indexer_ms'] for r in rs],s=3,alpha=.2,color=colors[i],label=case)
    axes[0,0].set(xlabel='Attention completion spread across active DP ranks (ms)',ylabel='Empirical CDF',title='C4 layers; equal 4096-token query, >=2 active DP')
    axes[0,0].legend(fontsize=8)
    axes[0,1].set(xlabel='Previously processed prefix (Ki tokens)',ylabel='Indexer logits + top-k GPU busy (ms)',title='C4 indexer cost, fixed query 4096')
    for i,key in enumerate(('indexer_ms','core_ms','gpu_busy_ms')):
        axes[1,0].plot([f'{x["prefix_min"]//1024}-{x["prefix_max"]//1024}' for x in context],
                       [x[key]['p50'] for x in context],marker='o',label=key,color=colors[i])
    axes[1,0].set(xlabel='Prefix length bin (Ki tokens)',ylabel='Median GPU time (ms)',title='C4 layers, query=4096; pooled diagnostic observations')
    axes[1,0].legend(fontsize=8)
    gs=sorted([g for g in groups if g['case']=='wide-staggered' and g['ratio']==4 and g['active_dp']>=4
               and g['same_query'] and g['query_min']==4096],key=lambda g:g['finish_spread_ms'])
    chosen=gs[int(.95*(len(gs)-1))]
    rs=sorted([r for r in active if r['case']==chosen['case'] and r['forward']==chosen['forward'] and r['layer']==chosen['layer']],key=lambda r:r['dp'])
    origin=min(r['gpu_start_ns'] for r in rs)
    axes[1,1].barh(range(len(rs)),[r['gpu_span_ms'] for r in rs],left=[(r['gpu_start_ns']-origin)/1e6 for r in rs],color=colors[0],alpha=.8)
    axes[1,1].set_yticks(range(len(rs)),[f'DP{r["dp"]}: prefix {r["prefix_lens"][0]//1024}k' for r in rs])
    axes[1,1].set(xlabel='Nsight GPU time relative to first attention start (ms)',title=f'Staggered example at p95 spread: forward {chosen["forward"]}, layer {chosen["layer"]}\nBars show GPU span, including gaps')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle('AgentX attention tail on 8 x H20; public DP8 + EP8, global chunk 32768',fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT/'attention-tail.svg')
    fig.savefig(OUT/'attention-tail.png',dpi=150)
    plt.close(fig)
    print(json.dumps(dict(context=context,conditional=conditional),indent=2))


if __name__=='__main__':
    main()

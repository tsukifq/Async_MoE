#!/usr/bin/env python3
"""Verify captured workload accounting and summarize arrival tails without wait-as-work attribution."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics

from analyze_traces import stats

BASE = Path(__file__).resolve().parent


def load(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def summarize():
    runs = load(BASE / 'run/results.json')
    assert len(runs) == 8 and load(BASE / 'run/status.json')['status'] == 'COMPLETE'
    manifest = load(BASE / 'run/manifest.json')
    for artifact in manifest['artifacts']:
        path = BASE / 'run' / artifact['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact['sha256'], path
    assert manifest['contract']['profile'] == 'trace'
    cases, captures, all_samples = defaultdict(list), [], []
    plot_rows = []
    for run in runs:
        number = run['capture']
        data = load(BASE / f'analysis/trace-{number:02d}.json.gz')
        samples = data['samples']
        assert data['all']['layer_rank_pairs'] == data['forwards'] * 43 * 8
        assert len(run['requests']) in (1,8)
        for request in run['requests']:
            assert request['usage']['prompt_tokens'] == request['input_tokens']
            assert request['usage']['completion_tokens'] == 1 and request['done_marker']
        counts, decode, raw = Counter(), Counter(), Counter()
        for s in samples:
            if s['layer'] != 'model.model.layers.0.mlp.experts':
                continue
            for r in s['ranks']:
                rank = str(r['source_rank'])
                if r['tokens'] > 32:
                    counts[rank] += ((r['tokens'] + 255) // 256) * 256
                    raw[rank] += r['tokens']
                else:
                    decode[rank] += r['tokens']
        for dp, values in run['dp_observations'].items():
            assert counts[dp] == values['prefill_compute_tokens'], (number, dp, counts, values)
            assert decode[dp] >= values['decode_tokens'], (number, dp, decode, values)
        assert sorted(v for v in raw.values() if v) == sorted(r['input_tokens'] for r in run['requests'])
        assert not any(not key.endswith(':return=0') for key in data['capture_memory_apis'])
        cases[run['case']].append((run, data))
        all_samples.extend(samples)
        captures.append(dict(capture=number, case=run['case'], repetition=run['repetition'],
            complete_forwards=data['forwards'], prefill_forwards=data['prefill']['layers']//43,
            output_only_forwards=(data['output_forwards']['layers']//43 if data['output_forwards'] else 0),
            trace_sha256=data['trace_sha256'], send_spread_ms=run['send_spread_s']*1000,
            request_latency_s_diagnostic=[r['latency_s'] for r in run['requests']],
            captured_batch_elapsed_s_diagnostic=run['elapsed_s'],
            small_token_shape_counts=dict(decode),
            small_token_shapes_above_reported_decode={dp:decode[dp]-v['decode_tokens'] for dp,v in run['dp_observations'].items()},
            workload_accounting_verified=True, steady=data['steady'], full_chunk_all_dp=data['full_chunk_all_dp'],
            capture_memory_apis=data['capture_memory_apis']))
        if run['case']=='mixed-b8':
            for f in range(data['forwards']):
                ss=[s for s in samples if s['frame']==f]
                ranks=[r for s in ss for r in s['ranks']]
                plot_rows.append(dict(repetition=run['repetition'], frame=f,
                    prefill_sources=sum(r['tokens']>32 for r in ss[0]['ranks']),
                    total_tokens=ss[0]['total_tokens'],
                    half_ready=stats(r['elapsed_ms']['earlier_populated_half_to_all'] for r in ranks),
                    w13_skew=stats(s['elapsed_ms']['w13_start_rank_spread'] for s in ss),
                    output_tail=statistics.mean(s['elapsed_ms']['last_w2_end_to_last_active_output'] for s in ss)))
    case_results={}
    for name, pairs in cases.items():
        assert len(pairs)==2
        # Concurrent tokenization can change DP assignment. Only identities/bodies are required to match.
        identities=[[ (r['request_id'],r['body_sha256'],r['input_tokens']) for r in run['requests']] for run,_ in pairs]
        assert identities[0]==identities[1]
        ss=[s for _,d in pairs for s in d['samples'] if s['frame']>0 and s['total_tokens']>32]
        for s in ss:
            actual=[r for r in s['ranks'] if r['tokens']>32]
            times=[r['times'] for r in s['ranks']]
            out=max(r['times']['output_end'] for r in actual)
            q=[r['times']['input_ready'] for r in actual]
            s['elapsed_ms'].update(prefill_input_ready_spread=(max(q)-min(q))/1e6,
                last_w2_to_last_prefill_source_output=(out-max(t['w2_end'] for t in times))/1e6,
                last_return_to_last_prefill_source_output=(out-max(t['last_return_end'] for t in times))/1e6)
        rr=[r for s in ss for r in s['ranks']]
        def group(values):
            return stats(values)
        result=dict(captures=2, requests_per_capture=len(identities[0]),
            input_tokens=[r[2] for r in identities[0]],
            steady_prefill_layer_rank_pairs=len(rr),
            elapsed_ms={k:group(s['elapsed_ms'][k] for s in ss) for k in ss[0]['elapsed_ms']},
            rank_elapsed_ms={k:group(r['elapsed_ms'][k] for r in rr) for k in rr[0]['elapsed_ms']},
            known_kernel_ms={k:group(r['known_kernel_ms'][k] for r in rr) for k in rr[0]['known_kernel_ms']},
            steady_memory_apis=dict(sum((Counter(r['memory_apis']) for r in rr),Counter())))
        half=[r['elapsed_ms']['earlier_populated_half_to_all'] for r in rr
              if r['elapsed_ms']['earlier_populated_half_to_all'] is not None]
        result['populated_half_tail_observations']=dict(n=len(half), above_1ms=sum(v>1 for v in half),
            above_5ms=sum(v>5 for v in half), above_10ms=sum(v>10 for v in half))
        examples=[]
        for run,d in pairs:
            candidates=[(r['elapsed_ms']['earlier_populated_half_to_all'],s,r)
                        for s in d['samples'] for r in s['ranks']
                        if r['elapsed_ms']['earlier_populated_half_to_all'] is not None]
            if not candidates:continue
            value,s,r=max(candidates,key=lambda t:t[0])
            sources=[x for x in s['ranks'] if x['tokens']>32]
            anchor=min(x['times']['input_ready'] for x in sources)
            examples.append(dict(capture=run['capture'],frame=s['frame'],layer=s['layer'],
                receiver_rank=r['source_rank'],populated_half_ready_gap_ms=value,
                sources=[dict(rank=x['source_rank'],tokens=x['tokens'],
                    input_ready_ms=(x['times']['input_ready']-anchor)/1e6,
                    copy_end_ms=(r['times']['copy_ends_by_source'][x['source_rank']]-anchor)/1e6)
                    for x in sources]))
        result['maximum_populated_half_examples']=examples
        full=[s for _,d in pairs for s in d['samples'] if all(r['tokens']==4096 for r in s['ranks'])]
        fullr=[r for s in full for r in s['ranks']]
        result['all_dp_full_chunks']=dict(layers=len(full),layer_rank_pairs=len(fullr),
            contiguous_half_ready_ms=stats(r['elapsed_ms']['earlier_populated_half_to_all'] for r in fullr),
            earliest_four_ready_ms=stats(r['elapsed_ms']['earliest_four_to_all_copies'] for r in fullr),
            w13_ms=stats(r['known_kernel_ms']['w13'] for r in fullr),
            w2_ms=stats(r['known_kernel_ms']['w2'] for r in fullr)) if full else None
        case_results[name]=result
    return dict(scope='One qualified service startup; four cases, two full-request captures each. '
                    'All timing is diagnostic under Nsight/NVTX; no new profiler-off performance comparison.',
        complete_forwards=sum(c['complete_forwards'] for c in captures),
        layer_rank_pairs=len(all_samples)*8, request_workload_and_dp_accounting_verified=True,
        waiting_excluded_from_known_kernel_work=True, allocation_failures=0,
        limitations=['Arrival gaps are not pure communication work or guaranteed split-wave savings.',
            'Half-wave readiness includes layout/transport scheduling and can change after splitting GEMMs.',
            'Two captures share one service startup; layer samples are correlated, not independent trials.',
            'Mixed request DP assignments differ across captures; all request identities and input lengths match.',
            'Partial frames can include 1-token output work; prefill-source metrics require >32 tokens.',
            'NVTX small-token shapes are not exact decode counts: the two medium-b8 captures each have one extra 1-token shape beyond service decode metrics; retained and excluded from prefill-source arrival metrics.',
            'Complete captures include allocator activity around cold-cache reset and shape changes.'],
        captures=captures, cases=case_results, mixed_frame_rows=plot_rows)


def plot(result, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(3,2,figsize=(12,9),sharex='col',constrained_layout=True)
    for rep in (0,1):
        rows=[r for r in result['mixed_frame_rows'] if r['repetition']==rep]
        x=[r['frame'] for r in rows]
        axes[0,rep].step(x,[r['prefill_sources'] for r in rows],where='mid',label='Sources with >32 tokens')
        axes[0,rep].plot(x,[r['total_tokens']/4096 for r in rows],label='Total tokens / 4096')
        axes[0,rep].set_title(f'Mixed 8 requests: capture {rep+1}')
        axes[0,rep].set_ylabel('Sources / full-chunk equivalents')
        for key,label in [('p50','Median'),('p95','P95'),('max','Maximum')]:
            axes[1,rep].plot(x,[r['half_ready'][key] if r['half_ready'] else float('nan') for r in rows],label=label)
        axes[1,rep].set_ylabel('Populated half-wave readiness gap (ms)')
        axes[2,rep].plot(x,[r['w13_skew']['p95'] for r in rows],label='W13 rank skew: layer P95')
        axes[2,rep].plot(x,[r['output_tail'] for r in rows],label='Last W2 to last active output: mean')
        axes[2,rep].set_ylabel('Elapsed interval (ms)')
        axes[2,rep].set_xlabel('Forward index, including final output step')
        for ax in axes[:,rep]:
            ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Full-request H20 traces: observed dependency intervals, not kernel work or predicted speedups')
    for ext in ('png','svg'):
        path=directory/('mixed-prefill-tails.'+ext)
        if path.exists():raise FileExistsError(path)
        fig.savefig(path,dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--plot-directory',type=Path)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a fresh output path')
    result=summarize()
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    if args.plot_directory:plot(result,args.plot_directory)

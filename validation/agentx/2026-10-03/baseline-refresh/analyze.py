#!/usr/bin/env python3
"""Recompute baseline and AsyncEP restart comparisons and numerical repeatability."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

BASE = Path(__file__).resolve().parent
if BASE.name == 'baseline-refresh-work':
    BASE = BASE.parents[1]/'validation/agentx/2026-10-03/baseline-refresh'
sys.path.insert(0, str(BASE/'measurement-source'))
sys.path.insert(0, str(BASE/'measurement-source/tools'))
from benchmarks.common.compare import compare_runs, differences, read_run
from logprob_probe import compare as compare_logprobs


def read(path):
    return json.loads(path.read_text())


def verify(directory):
    manifest = read(directory/'manifest.json')
    assert manifest['contract']['profile'] == 'off'
    for artifact in manifest['artifacts']:
        path = directory/artifact['path']
        raw = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(path.suffix+'.gz').read_bytes())
        assert hashlib.sha256(raw).hexdigest() == artifact['sha256'], path
    _, cases = read_run(directory)
    assert all(c['correctness'] == 'PASS' and c['environment_qualified'] for c in cases.values())
    return manifest


def numerical(path):
    value = read(path)
    assert len(value['prompts']) == 8 and len({p['id'] for p in value['prompts']}) == 8
    for prompt in value['prompts']:
        length = len(prompt['token_ids'])
        assert all(len(prompt[k]) == length for k in ('token_logprobs', 'top1_ids', 'top1_logprobs'))
        for field in ('token_logprobs', 'top1_logprobs'):
            assert all(v is None or math.isfinite(v) for v in prompt[field])
        assert prompt['output_token'] is not None
    return value


def compare_numeric(a, b):
    assert {p['id'] for p in a['prompts']} == {p['id'] for p in b['prompts']}
    for left, right in zip(sorted(a['prompts'], key=lambda p:p['id']), sorted(b['prompts'], key=lambda p:p['id'])):
        assert left['prompt_tokens'] == right['prompt_tokens']
        for field in ('token_logprobs', 'top1_ids', 'top1_logprobs'):
            assert [x is None for x in left[field]] == [x is None for x in right[field]], field
    return compare_logprobs(a, b)


def numeric_summary(rows):
    fields = ('top1_agreement', 'mean_abs_logprob_delta', 'p99_abs_logprob_delta',
              'max_abs_logprob_delta')
    assert all(row['positions'] == 4088 for row in rows)
    return dict(comparisons=len(rows), positions_per_comparison=4088,
                metrics={key:dict(median=statistics.median(row[key] for row in rows),
                                  minimum=min(row[key] for row in rows),
                                  maximum=max(row[key] for row in rows)) for key in fields},
                output_tokens_equal=[sum(p['output_token_equal'] for p in row['prompts']) for row in rows],
                all_bitwise_identical=all(row['bitwise_identical'] for row in rows))


def analyze():
    groups = {}
    for directory in sorted((BASE/'groups').iterdir()):
        ledger = read(directory/'ledger.json')
        runs = {side:[directory/f'{side}-{i}' for i in range(5)] for side in ('baseline', 'candidate')}
        for paths in runs.values():
            for path in paths:
                verify(path)
        # Enumerate the actual configuration changes instead of accepting a
        # broad treatment wildcard in the final archived analysis.
        a, b = (read(runs[s][0]/'manifest.json') for s in ('baseline', 'candidate'))
        delta = differences({k:a[k] for k in ('contract','treatment')},
                            {k:b[k] for k in ('contract','treatment')})
        assert all(k.startswith('treatment.') for k in delta), delta
        result = compare_runs(runs['baseline'], runs['candidate'], allow=sorted(delta), threshold=.01, min_pairs=5)
        result['recorded_threshold'] = read(directory/'comparison-recorded.json')['threshold_fraction']
        sides = {}
        identities, observations, observation_ids = [], [], []
        for side, paths in runs.items():
            values = []
            for path in paths:
                if ledger['plan']['runner'] == 'cold':
                    raw = read(path/'cold-prefill.json')
                    assert raw['warmups'] == len(raw['warmup_samples']) == 2
                    assert raw['repetitions'] == len(raw['unprofiled']) == 3
                    assert raw['median_one_token_request_latency_s'] == statistics.median(
                        r['elapsed_s'] for r in raw['unprofiled'])
                    values.append(dict(median_s=raw['median_one_token_request_latency_s'],
                                       samples_s=[r['elapsed_s'] for r in raw['unprofiled']]))
                else:
                    raw = read(path/'cohort.json')
                    summary = raw['summary']
                    assert summary['statuses'] == {'COMPLETED':24} and summary['sender_qualified']
                    rows = raw['requests']
                    assert sum(r['input_tokens'] for r in rows) == 1507017
                    identities.append([[r[k] for k in ('sequence','request_id','body_sha256','planned_send_s','input_tokens')] for r in rows])
                    observations.append(summary['dp_observations'])
                    observation_ids.append(dict(side=side, repeat=int(path.name.rsplit('-', 1)[1]),
                                                ep_workload_verified=summary['ep_workload_verified']))
                    values.append({k:summary[k] for k in ('latency_geomean_s','latency_p50_s','latency_p95_s',
                                                          'cohort_input_tokens_s','cohort_makespan_s')})
            sides[side] = dict(runs=values, median={k:statistics.median(v[k] for v in values)
                for k in values[0] if k != 'samples_s'})
        if identities:
            assert all(x == identities[0] for x in identities)
            workload_differences = []
            for identity, obs in zip(observation_ids, observations):
                assert set(obs) == set(observations[0]) == {str(i) for i in range(8)}
                for rank in obs:
                    assert obs[rank]['request_process_observations'] == 3
                    for key in ('prefill_compute_tokens','chunked_prefill_observations','prefill_forward_observations'):
                        if obs[rank][key] != observations[0][rank][key]:
                            workload_differences.append(dict(**identity, rank=rank, field=key,
                                reference=observations[0][rank][key], observed=obs[rank][key]))
            result['workload'] = dict(requests_identical=True, input_tokens=1507017,
                requests_per_dp=3, dp_reference=observations[0],
                dp_differences_from_baseline_repeat0=workload_differences,
                ep_workload_verified=all(x['ep_workload_verified'] for x in observation_ids),
                scope='Identical requests and send schedule. Runtime DP batching/chunk observations '
                      'are reported separately; no claim of identical per-expert GPU work.')
        result['arms'] = sides
        if ledger['plan']['runner'] == 'cold':
            case = next(iter(result['cases'].values()))
            snapshots = {}
            for side in ('baseline', 'candidate'):
                snapshots[side] = {str(rank):statistics.median(
                    next(g['used_mib'] for g in pair[f'{side}_memory'] if g['gpu'] == rank)
                    for pair in case['pairs']) for rank in range(8)}
            result['memory_after_warmup'] = dict(median_used_mib_by_rank=snapshots,
                candidate_minus_baseline_mib_by_rank={rank:snapshots['candidate'][rank]-value
                    for rank,value in snapshots['baseline'].items()},
                scope='NVML device-memory snapshots after warmup; not peak or allocator-only memory.')
        if (runs['baseline'][0]/'logprobs.json').exists():
            data = {side:[numerical(path/'logprobs.json') for path in paths] for side,paths in runs.items()}
            result['numerical'] = {
                'cross_implementation':[compare_numeric(a,b) for a,b in zip(data['baseline'], data['candidate'])],
                'same_implementation':{side:[dict(repeats=[i,j], **compare_numeric(values[i], values[j]))
                    for i in range(5) for j in range(i+1,5)] for side, values in data.items()},
                'scope':'Eight concurrent teacher-forced prompts; finite identical token positions only. '
                        'Observed differences and within-implementation repeatability, not a model quality acceptance test.'}
            checks = result['numerical']
            checks['summary'] = {'cross_implementation':numeric_summary(checks['cross_implementation']),
                **{side:numeric_summary(rows) for side, rows in checks['same_implementation'].items()}}
        groups[directory.name] = result
    return dict(scope='Four comparisons, each five independent AB/BA restart pairs. Historical default-to-tuned '
                'public blocks and fresh tuned-public-to-AsyncEP blocks remain separate; their percentage gains '
                'must not be multiplied into a new paired result. Cold latency uses all send-to-stream-end samples. '
                'Cohort primary metric is per-run request latency geometric mean, with 1% practical tolerance. '
                'No new GPU profile; no claim about pure kernel work, saturated capacity or full dataset.', groups=groups)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    assert not args.output.exists()
    args.output.write_text(json.dumps(analyze(), indent=2)+'\n')

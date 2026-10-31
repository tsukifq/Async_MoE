"""Recompute this bounded comparison from registered raw artifacts."""
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from analyze_prefill_rate import analyze_run
from benchmarks.common.compare import read_run
from prefill_load import parse_metrics


def read(path):
    return json.loads(path.read_text())


def analyze():
    original = HERE.parent / 'copy-submit'
    rate = original / 'rate-pair'
    source_runs = {'public': HERE / 'public-off-run',
                   'asyncep': original / 'service/final/run'}
    single = {}
    for arm, directory in source_runs.items():
        _, summary = read_run(directory)
        raw = read(directory / 'cold-prefill.json')
        assert raw['profile_mode'] == 'off' and raw['global_chunk'] == 32768
        single[arm] = {'median_s': summary['cold-prefill']['value'],
                       'samples_s': [row['elapsed_s'] for row in raw['unprofiled']],
                       'prompt_sha256': raw['prompt_sha256']}
    assert single['public']['prompt_sha256'] == single['asyncep']['prompt_sha256']
    single['delta_s'] = single['asyncep']['median_s'] - single['public']['median_s']
    single['slower_percent'] = 100 * single['delta_s'] / single['public']['median_s']
    single['scope'] = 'One independent restart per arm, three requests each; no qualified paired confidence interval.'
    attrs, rows, summaries, per_dp = {}, {}, {}, {}
    for arm in ('public', 'asyncep'):
        directory = rate / ('r0-' + arm)
        attrs[arm], rows[arm] = analyze_run(directory)
        summaries[arm] = read(directory / 'summary.json')
        before = parse_metrics((directory / 'metrics-before.txt').read_text())
        after = parse_metrics((directory / 'metrics-after.txt').read_text())

        def delta(name, **labels):
            return sum(value - before.get(key, 0) for key, value in after.items()
                       if key[0] == name and all(dict(key[1]).get(k) == v for k, v in labels.items()))

        per_dp[arm] = {}
        for rank in map(str, range(8)):
            count = delta('sglang:per_stage_req_latency_seconds_count', dp_rank=rank, stage='prefill_forward')
            assert count == 3
            per_dp[arm][rank] = {
                'requests': count,
                'compute_tokens': summaries[arm]['dp_observations'][rank]['prefill_compute_tokens'],
                'mean_queue_s': delta('sglang:queue_time_seconds_sum', dp_rank=rank) / count,
                'mean_prefill_s': delta('sglang:per_stage_req_latency_seconds_sum', dp_rank=rank, stage='prefill_forward') / count}
    paired = []
    for public, candidate in zip(rows['public'], rows['asyncep']):
        identity = ('sequence', 'request_id', 'body_sha256', 'planned_send_s', 'input_tokens', 'tier')
        assert all(public[key] == candidate[key] for key in identity)
        paired.append({key: public[key] for key in ('sequence', 'tier', 'input_tokens', 'planned_send_s')} |
                      {'public_latency_s': public['latency_s'], 'asyncep_latency_s': candidate['latency_s'],
                       'delta_s': candidate['latency_s'] - public['latency_s']})
    assert len(paired) == 24
    for rank in per_dp['public']:
        assert per_dp['public'][rank]['compute_tokens'] == per_dp['asyncep'][rank]['compute_tokens']
    tiers = {}
    for tier in sorted({row['tier'] for row in paired}):
        selected = [row for row in paired if row['tier'] == tier]
        tiers[tier] = {'requests': len(selected),
                       'public_mean_s': statistics.mean(row['public_latency_s'] for row in selected),
                       'asyncep_mean_s': statistics.mean(row['asyncep_latency_s'] for row in selected)}
    traces = {arm: read(HERE / (arm + '-aligned.json')) for arm in ('public', 'asyncep')}
    for trace in traces.values():
        assert trace['matched_layer_rank_pairs'] == 2064
        assert len(trace['source_aligned_layer_samples']) == 258
        assert all(row['tokens'] == 4096 and row['active_dp_ranks'] == 1 for row in trace['frames'])
    stages = {}
    for key, public in traces['public']['source_aligned_ms_per_active_dp_forward'].items():
        candidate = traces['asyncep']['source_aligned_ms_per_active_dp_forward'][key]
        stages[key] = {'public_ms': public, 'asyncep_ms': candidate, 'delta_ms': candidate - public}
    return {
        'scope': 'Exploratory pure-prefill comparison. GPU captures have one active DP; cohort has concurrent requests and no kernel trace.',
        'single_request': single, 'cohort_summaries': summaries, 'by_tier': tiers, 'per_dp': per_dp,
        'mean_request_attribution_s': {arm: attrs[arm]['request_mean_s'] for arm in attrs},
        'slower_requests': sum(row['delta_s'] > 0 for row in paired),
        'source_aligned_stages_ms_per_forward': stages,
        'source_aligned_total_delta_ms_per_forward': sum(row['delta_ms'] for row in stages.values()),
        'source_aligned_details_mean_ms_per_layer': {arm: trace['source_aligned_details_mean_ms_per_layer'] for arm, trace in traces.items()},
        'trace_sha256': {arm: trace['trace_sha256'] for arm, trace in traces.items()},
        'analyzer_sha256': hashlib.sha256((ROOT / 'tools/analyze_ffn_gaps.py').read_bytes()).hexdigest(),
        'short_output_checks': {'public': read(HERE / 'public-short-output.json')[0],
                                'asyncep': read(original / 'service/final/asyncep-short-output.json')[0]},
        'source_endpoint_excludes_public_gather': False,
        'paired_requests': paired}


if __name__ == '__main__':
    output = Path(sys.argv[1])
    if output.exists():
        raise FileExistsError('Use a fresh output path')
    report = analyze()
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('single_request', 'by_tier', 'slower_requests', 'source_aligned_total_delta_ms_per_forward')}, indent=2))

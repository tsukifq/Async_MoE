import hashlib
import gzip
import json
from pathlib import Path
import sys

base = Path(__file__).resolve().parent
frozen = base / 'measurement-source'
sys.path.insert(0, str(frozen))
sys.path.insert(0, str(frozen / 'tools'))
from analyze_prefill_rate import analyze_run
from benchmarks.common.compare import read_run

single = json.loads((base / 'single-results.json').read_text())
features = {row['reduce_blocks']: row for row in single if row['arm'] == 'asyncep'}
public = next(row for row in single if row['arm'] == 'public')
for row in single:
    read_run(base / 'single' / ('r' + str(row['reduce_blocks']) if row['arm'] == 'asyncep' else 'public') / 'run')
    if row['arm'] == 'asyncep':
        row['latency_reduction_from_r4_percent'] = 100 * (1 - row['median_latency_s'] / features[4]['median_latency_s'])
        row['slower_than_public_percent'] = 100 * (row['median_latency_s'] / public['median_latency_s'] - 1)
pairs = {}
canonical = None
for plan in json.loads((base / 'cohort-plan.json').read_text()):
    block = str(plan['reduce_blocks'])
    directory = base / 'cohorts' / ('r' + str(plan['reduce_blocks']))
    pairs[block] = {}
    for arm in ('public', 'asyncep'):
        run = directory / ('r0-' + arm)
        manifest = json.loads((run / 'manifest.json').read_text())
        assert json.loads((run / 'status.json').read_text())['status'] == 'COMPLETE'
        for artifact in manifest['artifacts']:
            path = run / artifact['path']
            data = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(path.suffix + '.gz').read_bytes())
            assert hashlib.sha256(data).hexdigest() == artifact['sha256']
        attribution, rows = analyze_run(run)
        identity = [[row[key] for key in ('sequence', 'request_id', 'body_sha256', 'planned_send_s', 'input_tokens')] for row in rows]
        if canonical is None:
            canonical = identity
        assert identity == canonical
        summary = json.loads((run / 'summary.json').read_text())
        assert summary['statuses'] == {'COMPLETED': 24} and summary['sender_qualified']
        assert all(value['request_process_observations'] == 3 for value in summary['dp_observations'].values())
        if arm == 'asyncep':
            assert 'EP_STREAMING_COMBINE_REDUCE_BLOCKS=' + block in manifest['treatment']['command']
        else:
            assert not any(arg.startswith('EP_STREAMING_COMBINE_REDUCE_BLOCKS=') for arg in manifest['treatment']['command'])
        pairs[block][arm] = {'summary': summary, 'mean_request_s': attribution['request_mean_s'], 'rows': rows}
    assert pairs[block]['public']['summary']['dp_observations'].keys() == pairs[block]['asyncep']['summary']['dp_observations'].keys()
    for dp, obs in pairs[block]['public']['summary']['dp_observations'].items():
        other = pairs[block]['asyncep']['summary']['dp_observations'][dp]
        for key in ('prefill_compute_tokens', 'chunked_prefill_observations', 'prefill_forward_observations'):
            assert obs[key] == other[key]
    p = pairs[block]['public']['summary']
    a = pairs[block]['asyncep']['summary']
    pairs[block]['throughput_gap_to_public_percent'] = 100 * (a['cohort_input_tokens_s'] / p['cohort_input_tokens_s'] - 1)
    pairs[block]['paired_requests_slower_than_public'] = sum(a['latency_s'] > p['latency_s'] for p, a in zip(pairs[block]['public']['rows'], pairs[block]['asyncep']['rows']))
report = {'scope': 'Profiler-off H20 pure-prefill end-to-end measurements. Bounded 24-request cohorts, not full AgentX dataset or a qualified saturated-capacity benchmark.',
          'single_request': single, 'cohort_pairs': pairs,
          'numerical_checks': json.loads((base / 'numerical-summary.json').read_text()),
          'formal_independent_pairs_per_treatment': 1,
          'confidence_interval_qualified': False}
if len(pairs) == 2:
    candidate = next(block for block in pairs if block != '4')
    old = pairs['4']['asyncep']['summary']
    new = pairs[candidate]['asyncep']['summary']
    report['candidate_reduce_blocks'] = int(candidate)
    report['cohort_delta_from_r4'] = {
        'throughput_increase_percent': 100 * (new['cohort_input_tokens_s'] / old['cohort_input_tokens_s'] - 1),
        'elapsed_reduction_s': old['elapsed_including_drain_s'] - new['elapsed_including_drain_s'],
        'p50_reduction_percent': 100 * (1 - new['latency_p50_s'] / old['latency_p50_s']),
        'p95_reduction_percent': 100 * (1 - new['latency_p95_s'] / old['latency_p95_s']),
        'paired_requests_faster': sum(a['latency_s'] < p['latency_s'] for p, a in zip(pairs['4']['asyncep']['rows'], pairs[candidate]['asyncep']['rows']))}
output = Path(sys.argv[1])
if output.exists():
    raise FileExistsError('Use a fresh report output path')
output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({key: value for key, value in report.items() if key in ('candidate_reduce_blocks', 'cohort_delta_from_r4')}, indent=2))
for block, pair in pairs.items():
    print('COHORT', block, 'gap', pair['throughput_gap_to_public_percent'], 'mean', pair['asyncep']['mean_request_s'])

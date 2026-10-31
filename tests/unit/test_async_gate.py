import json

from benchmarks.common.async_gate import burst_verdict, soak_verdict
from profiler.migration import summarize_migration


def soak_inputs():
    rows = [{'request_id': str(i % 64), 'status': 'COMPLETED', 'latency_s': 5.,
             'planned_send_s': i * 2, 'actual_send_s': i * 2 + .001} for i in range(918)]
    gpus = [{'time_s': t, 'gpus': [{'index': i, 'memory_used_mib': 80000} for i in range(8)]}
            for t in range(0, 1837, 30)]
    resources = [{'time_s': t, 'rss_kib_total': 123,
                  'allocators': [{'dp_rank': i, 'num_alloc_retries': 0, 'num_ooms': 0} for i in range(8)]}
                 for t in range(0, 1837, 30)]
    return rows, gpus, resources


def test_soak_unknown_counters_or_request_failure_cannot_pass():
    rows, gpus, resources = soak_inputs()
    result = soak_verdict(rows, 1836, gpus, resources, {'qualified': True})
    assert result['passed'] and result['matched_first_last_request_order']
    rows[150]['status'] = 'DRAIN_TIMEOUT'
    assert not soak_verdict(rows, 1836, gpus, resources, {'qualified': True})['passed']
    rows[150]['status'] = 'COMPLETED'
    resources[-1]['allocators'][0]['num_alloc_retries'] = 1
    assert not soak_verdict(rows, 1836, gpus, resources, {'qualified': True})['passed']
    assert not soak_verdict(rows, 1836, gpus, [], {'qualified': True})['passed']


def test_soak_latency_drift_and_sustained_memory_growth_fail():
    rows, gpus, resources = soak_inputs()
    for row in rows[768:]:
        row['latency_s'] *= 1.04
    assert not soak_verdict(rows, 1836, gpus, resources, {'qualified': True})['checks']['latency_drift_within_3_percent']
    for sample in gpus:
        sample['gpus'][0]['memory_used_mib'] += sample['time_s'] / 2
    assert not soak_verdict(rows, 1836, gpus, resources, {'qualified': True})['checks']['gpu_memory_no_sustained_growth']


def test_burst_uses_same_inputs_and_frozen_three_percent_limit():
    public = [{'request_id': str(i), 'input_tokens': 10, 'body_sha256': 'abc',
               'status': 'COMPLETED', 'latency_s': 10, 'actual_send_s': .01} for i in range(8)]
    fixed = [dict(r, latency_s=10.2) for r in public]
    assert burst_verdict(public, fixed)['passed']
    for r in fixed:
        r['latency_s'] = 10.4
    assert not burst_verdict(public, fixed)['passed']
    fixed[0]['body_sha256'] = 'changed'
    assert not burst_verdict(public, fixed)['checks']['same_verified_inputs']
    for r in fixed:
        r['status'] = 'ERROR'
    assert not burst_verdict(public, fixed)['passed']


def test_migration_reports_whole_queued_groups_and_clipped_busy_time_separately():
    group = lambda sources, start, intervals: {'sources': sources, 'w13_start_ns': start,
              'has_prefill_work': True, 'gemm_intervals_ns': intervals,
              'gemm_busy_ms': sum(b-a for a,b in intervals) / 1e6}
    chain = {'trace_sha256': 'test', 'layers': [{'case': 'case', 'forward': 1, 'layer': 1,
             'active_dp': 2, 'layer_type': 'C4', 'latest_attention_dp': 7}],
             'ranks': [{'case': 'case', 'forward': 1, 'layer': 1, 'dp': 7,
                       'points_ns': {'attention_end': 100},
                       'groups': [group([0, 1], 80, [(80, 120)]),
                                  group([2, 3], 140, [(140, 160), (170, 210)]),
                                  group([6, 7], 180, [(180, 200)])]}]}
    result = summarize_migration(chain)
    row = result['rows'][0]
    assert row['all_early_gemm_kernel_sum_ms'] == 100 / 1e6
    assert row['early_gemm_queued_after_attention_kernel_sum_ms'] == 60 / 1e6
    assert row['early_gemm_after_attention_before_own_w13_union_ms'] == 50 / 1e6
    assert not result['missing_group_evidence']

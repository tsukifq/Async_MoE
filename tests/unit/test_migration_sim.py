"""Causal model checks: CPU-only, independent of trace calibration targets."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from profiler.migration_sim import (Cache, EXPERT_BYTES, Frame, GemmCurve, Parameters,
                                    RESULT_BYTES, Simulator, TOKEN_BYTES, cache_plan)
from profiler.migration_sim_inputs import feature
from tools.run_migration_sim import calibration, require_calibration, run_policy, sweep


def fixture(n=4, layers=5):
    rows=np.zeros((layers,n,n*32))
    for s in range(n):
        for owner in range(n):rows[:,s,owner*32]=8
    attention=np.full((layers,n),.4)
    return Frame('synthetic',1,['C4']*layers,rows,attention,np.zeros(n),np.zeros((layers,n)),
                 np.full((layers,n),.02),np.full((layers,n,n),.01),np.full((layers,n,n),.01),
                 np.full((layers,n),.01),np.ones((layers,n)),np.arange(n,dtype=float),n-1)


@pytest.fixture
def sim():
    return Simulator(GemmCurve([(1,.004),(64,.03)],[(1,.002),(64,.02)]))


def test_compute_is_serial_and_each_gemm_is_nonpreemptible(sim):
    f=fixture()
    r=sim.run(f)
    for g in range(f.n):
        intervals=sorted((t['start'],t['end']) for t in r['timeline'] if t['gpu']==g)
        assert all(a[1]<=b[0]+1e-9 for a,b in zip(intervals,intervals[1:]))
    assert r['duration_ms']>0
    assert all(np.isfinite(r['outputs']).ravel())


def test_three_generation_limit_and_sync_drain(sim):
    f=fixture(layers=9)
    f.initial[2:]=30
    lane=sim.run(f,mode='lane')
    sync=sim.run(f,mode='sync')
    assert lane['max_source_layer_lead']==3
    assert sync['max_source_layer_lead']<=1
    with pytest.raises(ValueError,match='K'):
        Parameters(credit=4)


def test_lane_copy_waits_for_its_own_previous_return(sim):
    f=fixture(layers=7);f.initial[2:]=15
    r=sim.run(f,mode='lane')
    starts=np.asarray(r['copy_starts']);returns=np.asarray(r['owner_returns'])
    assert np.all(starts[1:]>=returns[:-1]-1e-9)


def test_cache_miss_falls_back_and_no_free_post_forward_fetch(sim):
    f=fixture();f.attention[:,3]=3;cache=Cache()
    cache.plan(3,cache_plan(f,3,32))
    r=sim.run(f,mode='lane',cache=cache,parameters=Parameters(fetch_bandwidth=1))
    assert r['fallback_fraction']==1
    assert r['redirected_expert_rows']==0
    assert r['bytes']['return_to_owner']==0
    assert cache.partial is not None
    assert cache.outstanding()
    assert r['bytes']['fetch']<len(f.layer_types)*32*EXPERT_BYTES


def test_fetch_resumes_across_forward_and_warm_cache_sends_results(sim):
    f=fixture();f.attention[:,3]=4
    cache=Cache();cache.plan(3,cache_plan(f,3,32))
    r=sim.run(f,mode='lane',cache=cache,parameters=Parameters(fetch_bandwidth=1e12))
    assert not cache.outstanding()
    assert r['redirected_expert_rows']>0
    assert r['bytes']['return_to_owner']==r['redirected_expert_rows']*RESULT_BYTES
    second=sim.run(f,mode='lane',cache=cache)
    assert second['bytes']['fetch']==0
    assert cache.completion_ages==[1]


def test_s_switch_invalidates_previous_weights():
    cache=Cache()
    cache.plan(0,{0:{0:1}});cache.blocks={0:{0:1}};cache.finish_forward()
    assert cache.completion_ages==[1]
    cache.partial=(1,{1:1},100.)
    cache.plan(1,{0:{32:0}})
    assert cache.blocks=={} and cache.partial is None
    assert cache.source==1 and cache.switches==2
    assert cache.outstanding()==[(0,{32:0})]


def test_hotset_uses_previous_histogram_and_helper_order():
    f=fixture(n=8);f.prediction=np.arange(8.)
    f.rows[:,0]=0
    previous=np.zeros_like(f.rows);previous[:,:,7*32+19]=100
    cold=cache_plan(f,7,8)
    hot=cache_plan(f,7,8,previous)
    assert 7*32+19 not in cold[0] and 7*32+19 in hot[0]
    assert set(hot[0].values())==set(range(7))
    # Source 0 is idle and wins the helper ordering, without a placement search.
    assert list(hot[0].values())[0]==0


def test_partial_block_is_not_a_cache_hit(sim):
    f=fixture();f.attention[:,3]=5
    cache=Cache();cache.plan(3,{l:{96:0,97:1} for l in range(f.layers)})
    cache.blocks={l:{96:0} for l in range(f.layers)}
    r=sim.run(f,mode='lane',cache=cache,parameters=Parameters(fetch_bandwidth=1))
    assert r['fallback_fraction']==1
    assert r['redirected_expert_rows']==0


def test_duplicate_and_direct_return_bytes_are_distinct(sim):
    f=fixture();f.attention[:,3]=5
    def warm():
        cache=Cache();cache.plan(3,cache_plan(f,3,32));cache.blocks=deepcopy(cache.target)
        return cache
    baseline=sim.run(f,mode='lane',cache=warm())
    pessimistic=sim.run(f,mode='lane',cache=warm(),parameters=Parameters(pessimistic_duplicates=True))
    direct=sim.run(f,mode='lane',cache=warm(),parameters=Parameters(direct_return=True))
    assert baseline['bytes']['duplicates']==0
    assert pessimistic['bytes']['duplicates']==pessimistic['redirected_expert_rows']*TOKEN_BYTES
    assert direct['bytes']['return_to_owner']==0 and direct['bytes']['direct_return']>0
    assert baseline['bytes']['direct_return']==0


def test_foreign_gemm_already_running_blocks_late_s_group(sim):
    f=fixture(layers=1);f.attention[:,3]=.5
    f.launch=np.zeros((1,4,2));f.launch[0,0,0]=2
    cache=Cache();cache.plan(3,{0:{96:0}});cache.blocks=deepcopy(cache.target)
    r=sim.run(f,mode='lane',cache=cache)
    assert r['helper_s_blocked_ms']['max']>0
    early=next(t for t in r['timeline'] if t['gpu']==0 and t['kind']=='foreign')
    own=next(t for t in r['timeline'] if t['gpu']==0 and t['kind']=='group' and 3 in t['sources'])
    assert own['ready']<early['end']<=own['start']


def test_owner_output_waits_for_individual_bf16_rows(sim):
    f=fixture(layers=1);f.attention[:,3]=3
    cache=Cache();cache.plan(3,{0:{96:0}});cache.blocks=deepcopy(cache.target)
    r=sim.run(f,mode='lane',cache=cache,parameters=Parameters(inbound_bandwidth=1,overlap_bandwidth=1))
    # All three early sources send eight BF16 rows through the same finite link.
    assert r['bytes']['return_to_owner']==3*8*RESULT_BYTES
    assert max(r['outputs'][0][:3])>=3*8*RESULT_BYTES


@pytest.mark.parametrize('policy',['P0','P1','P2','P3','P4','P5','P6'])
@pytest.mark.parametrize('mode',['sync','lane'])
def test_all_policy_paths_finish_with_finite_outputs(sim,policy,mode):
    f=fixture();f.attention[:,3]=2
    hot=np.array([[np.arange(o*32,o*32+8) for o in range(f.n)] for _ in range(f.layers)])
    runs,changes=run_policy(sim,[f,replace(f,forward=2)],policy,mode,8,Parameters(fetch_bandwidth=1e12),hot)
    assert all(np.isfinite(r['duration_ms']) for r in runs)
    assert len(runs)==2
    if policy in ('P4','P5','P6'):assert len(changes)==1


def test_failed_calibration_cannot_enter_sweep(sim):
    reports={name:{'passed':True} for name in ('P0','P0L','agentx64-0p375','agentx64-0p5','fullwave_difference')}
    require_calibration(reports)
    reports['P0']['passed']=False
    with pytest.raises(ValueError,match='Calibration gate'):
        sweep(sim,{}, {},reports,Parameters(),None)


def test_synthetic_calibrated_sweep_covers_modes_and_sensitivities(sim):
    cases=('cohort','agentx64-0p375','agentx64-0p5')
    loads={case:[replace(fixture(),case=case)] for case in cases}
    for fs in loads.values():fs[0].attention[:,3]=3
    baseline={case:[sim.run(fs[0])] for case,fs in loads.items()}
    reports={name:{'passed':True} for name in ('P0','P0L','agentx64-0p375','agentx64-0p5','fullwave_difference')}
    hot=np.array([[np.arange(o*32,o*32+8) for o in range(4)] for _ in range(5)])
    tables,switches,sens,g1=sweep(sim,loads,baseline,reports,Parameters(fetch_bandwidth=1e12),hot)
    for case in cases:
        assert len(tables[case])==18
        assert set(sens[case])=={'duplicates_pessimistic','fetch_half','helper_plus20','overhead_0p45',
                                'communication_overlap','oracle_source','direct_return','joint_pessimistic'}
    assert g1['status']=='draft_review_required'


def test_calibration_uses_all_forwards_and_checks_layer_source(sim):
    f=fixture();r=sim.run(f)
    f.measured_duration=r['duration_ms']/1.04
    f.measured_critical=np.asarray(r['critical_ms'])
    f.metadata={'actual_source_by_layer':[f.actual_source]*f.layers}
    report=calibration([f],[r])
    assert not report['passed']
    assert report['forward_errors_percent']['p50']==pytest.approx(4)
    assert report['layer_metric_p50_error_percent']==0


def test_decode_does_not_reuse_stale_prefill_lengths():
    r={'mode':'DECODE','rids':['request'],'extend_lens':[4096],'prefix_lens':[99999],'input_lens':[100000]}
    v=feature(r,'C4')
    assert v['query_tokens']==1 and v['query_lens']==[1]


def test_curve_measurements_are_batches_not_expert_timings():
    curve=GemmCurve.from_measurements([{'timing':'gpu_only','gemm':name,'rows_per_expert':m,'single_us':m*32,
                                      'split2_us':m*32,'split4_us':m*32,'split8_us':m*32}
                                     for name in ('w13','w2') for m in (192,384,768)])
    assert curve.cost(np.full(32,192))==pytest.approx(192*32*2/1000)
    assert curve.cost(np.zeros(32))==0
    assert curve.cost(np.ones(32))>0

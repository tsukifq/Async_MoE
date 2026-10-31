"""Mechanism and independent-difference checks, entirely CPU-only."""
from dataclasses import replace
import numpy as np
import pytest
from profiler.async_chain import IntervalIndex
from profiler.migration_calibration import difference_gate, mechanism
from profiler.migration_sim import Parameters
from tests.unit.test_migration_sim import fixture,sim
from tools.run_migration_sim import calibration,require_calibration
from tools.compare_migration_fullwave import require_complete_prefill


def test_whole_attention_does_not_admit_groups_becoming_ready_during_it(sim):
    f=fixture(layers=1);f.attention[0,3]=2
    f.attention_service=[[[[0,.4]] for s in range(4)]]
    f.attention_service[0][3]=[[i*.2,.2] for i in range(10)]
    whole=sim.run(f);old=sim.run(f,parameters=Parameters(attention_rule='kernels'))
    tasks=[t for t in whole['timeline'] if t['gpu']==3]
    a=next(t for t in tasks if t['kind']=='attention')
    assert a['end']-a['start']==pytest.approx(2)
    assert all(t['start']>=a['end'] for t in tasks if t['kind']=='group')
    assert any(t['gpu']==3 and t['kind']=='group' and t['start']<old['attention_ends'][0][3] for t in old['timeline'])


def test_ready_group_can_execute_before_attention_starts(sim):
    f=fixture(layers=1);f.attention[:]=.02;f.initial[3]=.8
    r=sim.run(f)
    assert any(t['gpu']==3 and t['kind']=='group' and t['sources']==[0,1]
               and t['start']<r['attention_starts'][0][3] for t in r['timeline'])


def test_fullwave_requires_all_sources_to_arrive(sim):
    f=fixture(layers=2);f.initial[3]=3
    r=sim.run(f,grouping='fullwave');arrivals=np.asarray(r['arrivals'])
    groups=[t for t in r['timeline'] if t['kind']=='group' and t['stage']=='w13']
    assert len(groups)==f.layers*f.n
    assert all(t['sources']==list(range(f.n)) and t['start']>=arrivals[t['layer'],t['gpu']].max() for t in groups)


def test_inactive_helpers_use_publish_window_and_all_kernel_residency():
    f=fixture(layers=1);f.metadata={'eligible_layers':[True],'actual_source_by_layer':[3]}
    view={}
    for h in range(4):
        view[0,h]={'attention_end':10 if h==3 else 2 if h<2 else None,'publish':1,
                   'output':14,'groups':[{'sources':[0,1],'prefill':True,'w13':10,'w2':11,'ready':1,'gemm':[(10,11)]},
                                         {'sources':[2,3],'prefill':True,'w13':12,'w2':13,'ready':4,'gemm':[(12,13)]}]}
    indices={h:IntervalIndex([(1,2),(3,4)]) for h in range(4)}
    d,helpers,total,before=mechanism(f,view,indices)
    inactive=next(h for h in helpers if h['helper']==2)
    assert inactive['inactive'] and inactive['idle']==pytest.approx(1)
    assert d[0]['d_ms']==1 and d[0]['idle_sum_ms']==3


def test_difference_gate_uses_fullwave_denominator_and_signed_delta():
    r=difference_gate(95,100,104.5,110)
    assert r['passed'] and r['error_pp']==pytest.approx(0)
    assert not difference_gate(95,100,100,100)['passed']


def test_missing_independent_difference_gate_blocks_sweep():
    reports={name:{'passed':True} for name in ('P0','P0L','agentx64-0p375','agentx64-0p5')}
    with pytest.raises(ValueError,match='Calibration gate'):require_calibration(reports)


def test_difference_accepts_filtered_decode_but_rejects_partial_trace():
    require_complete_prefill({'qualification':{'issues':{'excluded_non_prefill_forward':2}}})
    with pytest.raises(ValueError,match='Unqualified'):
        require_complete_prefill({'qualification':{'issues':{'partial_forward':1}}})


def test_agentx_excludes_whole_paused_forward_but_reports_it(sim):
    frames=[replace(fixture(layers=3),case='agentx64',forward=k) for k in (1,2,3)]
    runs=[sim.run(f) for f in frames]
    for f,r in zip(frames,runs):
        ends=np.asarray(r['attention_ends']);f.measured_attention_ends=ends.copy()
        f.measured_duration=r['duration_ms'];f.metadata={'observed_attention_span_ms':float(ends[-1].max()-ends[0].min()),'estimated_boundary_ms':.1}
    frames[1].measured_attention_ends[1:]+=101
    frames[1].measured_duration+=101
    frames[1].metadata['observed_attention_span_ms']+=101
    report=calibration(frames,runs,reconstructed=True)
    assert report['passed']
    assert [r['forward'] for r in report['excluded_forwards']]==[1,2]
    assert report['interval_signed_errors_percent']['n']==8
    assert all(r['excluded_from_gate'] for r in report['layers'] if r['forward']==2)
    assert report['forward_signed_errors_percent']['n']==3
    assert report['outliers_over_30percent'][0]['forward']==2
    assert report['outliers_over_30percent'][0]['span_error_ms']==pytest.approx(-101)

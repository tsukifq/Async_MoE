import json
import sqlite3

import pytest

from profiler.async_chain import (IntervalIndex, analyze, compare_controls,
    estimate_attention, expert_role, fit_attention_cost, optimistic_capture, union_ns)


CONFIG=dict(ep_size=2,dp_size=2,num_hidden_layers=1,compress_ratios=[4],
            hidden_size=4096,moe_intermediate_size=2048,n_routed_experts=64)


def test_union_and_clipped_index_include_overlapping_streams_once():
    intervals=[(1,5),(3,9),(9,10),(12,15)]
    assert union_ns(intervals)==12
    index=IntervalIndex(intervals)
    assert index.clipped(4,13)==[(4,10),(12,13)]
    assert index.covered_ns(4,13)==7
    assert index.covered_ns(10,12)==0
    with pytest.raises(ValueError):union_ns([(2,1)])


def test_optimistic_bound_counts_rank_time_once_and_skips_empty_groups():
    groups=[dict(transport_ready_ns=0,gemm_intervals_ns=[(1,4),(5,8)],w2_end_ns=8),
            dict(transport_ready_ns=0,gemm_intervals_ns=[(2,6)],w2_end_ns=6),
            dict(transport_ready_ns=0,gemm_intervals_ns=[(0,100)],w2_end_ns=100,has_prefill_work=False)]
    value=optimistic_capture(groups,10)
    assert value['optimistic_same_group_gemm_upper_ms']==10/1e6
    assert value['observed_gemm_before_latest_publish_ms']==7/1e6
    assert value['capture_fraction']==.7
    assert value['groups_w2_complete_before_latest_publish']==2
    assert optimistic_capture([dict(transport_ready_ns=None)],10) is None


def test_specialization_requires_model_dimensions():
    sig='sm90_fp8_gemm_1d2d_impl<(unsigned int)0, (unsigned int)4096, (unsigned int)4096, (unsigned int)32>'
    assert expert_role(sig,'gemm',CONFIG)=='w13'
    assert expert_role(sig.replace('(unsigned int)4096, (unsigned int)32','(unsigned int)2048, (unsigned int)32'),'gemm',CONFIG)=='w2'
    assert expert_role(sig.replace('(unsigned int)32','(unsigned int)64'),'gemm',CONFIG)=='unknown_expert_gemm'


def fixture(path,streaming=True,mode_name=True):
    db=sqlite3.connect(path)
    db.executescript('''
        create table StringIds(id integer,value text);
        create table NVTX_EVENTS(start integer,end integer,globalTid integer,text text,textId integer);
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start integer,end integer,globalTid integer,correlationId integer,nameId integer);
        create table CUPTI_ACTIVITY_KIND_KERNEL(start integer,end integer,globalPid integer,deviceId integer,streamId integer,correlationId integer,shortName integer,demangledName integer);
    ''')
    strings={};corr=0
    def sid(value):
        if value not in strings:
            strings[value]=len(strings)+1
            db.execute('insert into StringIds values(?,?)',(strings[value],value))
        return strings[value]
    def nv(a,b,tid,text):db.execute('insert into NVTX_EVENTS values(?,?,?,?,null)',(a,b,tid,text))
    def module(a,b,tid,suffix):nv(a,b,tid,str({'Module':'model.model.layers.0.'+suffix}))
    def kernel(dp,launch,a,b,name,stream=27,full=None):
        nonlocal corr
        corr+=1;pid=(1000+dp)<<24;tid=pid+9
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?)',(launch,launch+1,tid,corr,sid('cudaLaunchKernel')))
        db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,?,?,?,?)',(a,b,pid,dp,stream,corr,sid(name),sid(full or name)))
    def gemm(dp,launch,a,b,w2,stream):
        full='sm90_fp8_gemm_1d2d_impl<(unsigned int)0, (unsigned int)4096, (unsigned int)'+('2048' if w2 else '4096')+', (unsigned int)32>'
        kernel(dp,launch,a,b,'sm90_fp8_gemm_1d2d_impl',stream,full)
    for dp in range(2):
        pid=(1000+dp)<<24;tid=pid+9
        meta=dict(kind='asyncep_request_batch',pid=20+dp,dp=dp,forward=7,mode='1',
                  global_tokens=[4096,4096],rids=[f'capture/cohort/{dp}'],extend_lens=[4096],
                  prefix_lens=[dp*4096],input_lens=[8192])
        if mode_name:meta['mode_name']='EXTEND'
        nv(100,9000,tid,json.dumps(meta,separators=(',',':')))
        module(1000,2000,tid,'self_attn');module(2100,8900,tid,'mlp')
        module(2100,2500,tid,'mlp.gate');module(3000,8500,tid,'mlp.experts')
        kernel(dp,1500,4000+dp*1000,6000+dp*1000,'attention')
        kernel(dp,2200,6100+dp*1000,6400+dp*1000,'routing')
        if streaming:
            kernel(dp,3100,6500+dp*1000,6900+dp*1000,'dispatch_impl',26)
            kernel(dp,3200,7000+dp*1000,7500+dp*1000,'dispatch_streaming_publish_impl',26)
            kernel(dp,3300,7100,8000,'dispatch_streaming_copy_impl',60)
            kernel(dp,3400,7200,11500,'dispatch_streaming_copy_impl',64)
            for g,(lo,hi) in enumerate(((4000,4900),(5400,5900))):
                nv(lo,hi,tid,json.dumps(dict(kind='asyncep_chain_group',group_id=g,sources=[g],generation=12),separators=(',',':')))
            gemm(dp,4200,8100,9000,False,31);gemm(dp,4600,9100,9500,True,31)
            gemm(dp,5500,11600,12700,False,32);gemm(dp,5800,12800,13400,True,32)
            for g,launch in enumerate((5100,6200)):
                nv(launch-10,launch+10,tid,json.dumps(dict(kind='asyncep_chain_return',source=g,generation=12),separators=(',',':')))
                kernel(dp,launch,9600 if g==0 else 13500,9700 if g==0 else 13600,'combine_streaming_return_impl',31+g)
            kernel(dp,7000,14000,14500,'combine_streaming_reduce_impl')
        else:
            kernel(dp,3100,6500,8500,'dispatch',26)
            gemm(dp,4200,9000,10000,False,27);gemm(dp,4600,10100,10800,True,27)
            kernel(dp,7000,11000,11500,'combine',26)
        # Outer mlp residual-add is not producer readiness, although it has
        # the same parent NVTX scope as routing glue.
        kernel(dp,8700,15000,15500,'residual_add')
        db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?)',(1600,1900,tid,10000+dp,sid('cudaMalloc')))
    db.commit();db.close()


def test_public_chain_does_not_invent_groups_or_producer_after_reduce(tmp_path):
    path=tmp_path/'trace.sqlite';fixture(path,streaming=False)
    result=analyze(path,CONFIG)
    assert result['qualification']['complete_forwards']==1
    assert result['qualification']['gpu_to_dp']=={0:0,1:1}
    for row in result['ranks']:
        assert row['groups'] is None and row['capture'] is None
        assert row['points_ns']['producer_input_ready']<row['points_ns']['source_output_end']
        assert row['points_ns']['next_attention_start'] is None
        assert row['host_apis'][0]['name']=='cudaMalloc'
        assert row['host_apis'][0]['region']=='attention'


def test_tagged_groups_and_returns_need_audited_copy_source_mapping(tmp_path):
    path=tmp_path/'trace.sqlite';fixture(path)
    result=analyze(path,CONFIG)
    assert all(r['capture'] is None for r in result['ranks'])
    context=dict(copy_sources_in_launch_order=[0,1],copy_order_evidence={'revision':'fixture'})
    result=analyze(path,CONFIG,context=context)
    for row in result['ranks']:
        assert [g['sources'] for g in row['groups']]==[[0],[1]]
        assert row['groups'][0]['transport_ready_ns']==8000
        assert row['return_end_by_source_ns']=={0:9700,1:13600}
        assert row['groups'][0]['generation']==12
        assert row['capture'] is not None
        assert row['gemm_source_attribution']['own_rows_ms'] is None
    with pytest.raises(ValueError,match='evidence'):
        analyze(path,CONFIG,context={'copy_sources_in_launch_order':[0,1]})


def test_no_ordinal_or_token_count_fallback_for_legacy_stage(tmp_path):
    path=tmp_path/'trace.sqlite';fixture(path,streaming=False,mode_name=False)
    with pytest.raises(ValueError,match='legacy_forward_modes'):analyze(path,CONFIG)
    result=analyze(path,CONFIG,context={'legacy_forward_modes':{'1':'EXTEND'}})
    assert result['ranks'][0]['active_prefill']


def test_control_comparison_pairs_frontiers_not_forward_ordinals(tmp_path):
    import copy
    path=tmp_path/'trace.sqlite';fixture(path,streaming=False)
    control=analyze(path,CONFIG);candidate=copy.deepcopy(control)
    for row in candidate['ranks']:row['forward']=100
    assert compare_controls(control,candidate)['comparable_layer_states']==1
    candidate['ranks'][0]['prefix_lens']=[4096]
    result=compare_controls(control,candidate)
    assert result['comparable_layer_states']==0
    assert result['gap_delta_ms']['gpu_activity_gap_ms'] is None
    assert result['control_unmatched_states']==1


def test_cost_predictor_uses_query_length_and_reports_extrapolation():
    samples=[dict(active_prefill=True,query_tokens=q,query_lens=[q],prefix_lens=[prefix],ratio=4,gpu_busy_ms=cost)
             for q,prefix,cost in ((4096,0,8),(4096,16384,10),(512,32768,3))]
    model=fit_attention_cost(samples,{'trace':'independent-calibration'})
    full=estimate_attention(dict(layer_type='C4',query_tokens=4096,query_lens=[4096],prefix_lens=[8192]),model)
    partial=estimate_attention(dict(layer_type='C4',query_tokens=128,query_lens=[128],prefix_lens=[32768]),model)
    assert full['cost_ms']==9
    assert partial['cost_ms']==.75
    assert full['calibrated_prefix_range']
    assert partial['cost_ms']<full['cost_ms']
    assert estimate_attention(dict(layer_type='C0',query_tokens=4096,query_lens=[4096],prefix_lens=[0]),model) is None


def test_poll_compaction_preserves_counts_and_memory_is_in_gpu_activity(tmp_path):
    path=tmp_path/'trace.sqlite';fixture(path)
    baseline=analyze(path,CONFIG)
    db=sqlite3.connect(path)
    db.executemany('insert into StringIds values(?,?)',[(900,'cudaEventQuery'),(901,'cudaMemcpyAsync')])
    tid=(1000<<24)+9
    db.executemany('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?)',
        [(3500+i,3501+i,tid,8000+i,900) for i in range(20)])
    db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,?)',(1750,1760,tid,8100,901))
    db.execute('create table CUPTI_ACTIVITY_KIND_MEMCPY(start integer,end integer,globalPid integer,deviceId integer,correlationId integer,copyKind integer,bytes integer)')
    db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,?,?,?,?,?)',
               (11520,11580,1000<<24,0,8100,2,4096))
    db.commit();db.close()
    row=analyze(path,CONFIG)['ranks'][0]
    poll=next(s for s in row['host_api_summary'] if s['name']=='cudaEventQuery')
    assert poll['calls']==20
    assert poll['total_ms']==pytest.approx(20/1e6)
    assert not any(s['name']=='cudaEventQuery' for s in row['host_apis'])
    assert row['memory_activities'][0]['copy_kind']==2
    assert row['memory_activities'][0]['region']=='attention'
    assert baseline['ranks'][0]['gaps']['gpu_activity_gap_ms']-row['gaps']['gpu_activity_gap_ms']==pytest.approx(60/1e6)
    assert row['gaps']['no_attributed_compute_ms']==baseline['ranks'][0]['gaps']['no_attributed_compute_ms']


def test_tail_capture_summary_requires_multiple_active_sources(tmp_path):
    from tools.summarize_async_chain import summarize
    path=tmp_path/'trace.sqlite';fixture(path)
    result=analyze(path,CONFIG,context=dict(copy_sources_in_launch_order=[0,1],copy_order_evidence={'revision':'fixture'}))
    assert summarize(result)['aggregate_capture_before_latest_publish']['observed_gpu_ms']>0
    # A single active source can overlap its own publishing and computation;
    # that overlap does not demonstrate using another source's tail window.
    result['layers'][0]['active_dp']=1
    compact=summarize(result)
    assert compact['aggregate_capture_before_latest_publish'] is None
    assert compact['cases']['cohort']['window_rank_layers']==0
    assert compact['cases']['cohort']['host_apis']['attention/cudaMalloc']['calls']==2

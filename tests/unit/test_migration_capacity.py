from profiler.async_chain import IntervalIndex
from profiler.migration_capacity import clipped_union, idle_ns, persistence, helper_window
from tools.analyze_soak_stationarity import queue_prediction


def test_all_kernel_union_clips_other_streams_without_double_counting():
    index=IntervalIndex([(0,7),(3,10),(12,14),(20,25)])
    assert idle_ns(index,4,22)==8
    assert idle_ns(index,15,10)==0
    assert clipped_union([(0,8),(4,15),(18,23)],5,20)==12


def test_persistence_does_not_bridge_capture_gaps_or_cohorts():
    rows=[{'case':case,'forward':f,'layer_type':'C4','active_dp':2,'latest_attention_dp':source}
          for case,f,source in [('a',1,2),('a',2,2),('a',4,2),('b',5,2),('b',6,3)]]
    result=persistence(rows)
    assert result[0]['run_lengths']==[2,1]
    assert result[0]['adjacent_long_tail_pairs']==1
    assert result[1]['same_source_pairs']==0


def test_overload_delay_uses_service_rate_not_arrival_rate():
    result=queue_prediction(640000,128,4800)
    assert abs(result['predicted_delay_increment_s']-5.333333333333343)<1e-10
    assert queue_prediction(600000,128,4800)['predicted_delay_increment_s']==0


def test_inactive_owner_release_and_previous_generation_kernels():
    index=IntervalIndex([(0,9_000_000),(12_000_000,14_000_000)])
    assert helper_window(index,None,8_000_000,16_000_000)==(5.,8_000_000)
    assert helper_window(index,11_000_000,8_000_000,16_000_000)==(3.,11_000_000)
    assert helper_window(index,None,18_000_000,16_000_000)==(0.,18_000_000)
    assert helper_window(index,None,None,16_000_000)==(0,None)

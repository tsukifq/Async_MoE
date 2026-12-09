"""Explicitly owned conditional row loop; preparation only allocates graphs."""
import os
import hashlib
from pathlib import Path
from sglang.jit_kernel.utils import cache_once, load_jit


@cache_once
def row_graph_module():
    if os.getenv('SGLANG_DEEPEP_STREAMING_ROW_EVENT_DRIVEN', '0') == '1':
        import deep_ep
        include = Path(deep_ep.__file__).resolve().parent / 'include'
        layout_sha = hashlib.sha256((include / 'deep_ep/common/streaming.cuh').read_bytes()).hexdigest()[:16]
        source_parallel = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_SOURCE_PARALLEL_RETURN', '0') == '1'
        return load_jit(
            'asyncep_row_event_graph', layout_sha, *(['source_parallel_v1'] if source_parallel else []),
            cuda_files=['deepseek_v4/row_source_parallel.cuh' if source_parallel
                        else 'deepseek_v4/row_event_scheduler.cuh'],
            extra_include_paths=[str(include)],
            extra_cuda_cflags=['-Xcompiler=-pthread', '-DASYNCEP_RETURN_LAYOUT_SHA=0x'+layout_sha],
            extra_ldflags=['-lcuda', '-pthread'],
            cuda_wrappers=[('create', 'async_row_graph::Loop::create'),
                           ('create_overlap', 'async_row_graph::Loop::create_overlap'),
                           ('create_event_overlap', 'async_row_graph::EventLoop::create'),
                           ('launch', 'async_row_graph::Loop::launch'),
                           ('destroy', 'async_row_graph::Loop::destroy'),
                           ('scheduler_create', 'async_row_graph::EventScheduler::create'),
                           ('scheduler_create_coalesced', 'async_row_graph::EventScheduler::create_coalesced'),
                           ('scheduler_notice_address', 'async_row_graph::EventScheduler::notice_address'),
                           ('scheduler_begin', 'async_row_graph::EventScheduler::begin'),
                           ('scheduler_begin_hoisted', 'async_row_graph::EventScheduler::begin_hoisted'),
                           ('scheduler_wait_done', 'async_row_graph::EventScheduler::wait_done'),
                           ('scheduler_wait_queue', 'async_row_graph::EventScheduler::wait_queue'),
                           ('scheduler_wait_idle', 'async_row_graph::EventScheduler::wait_idle'),
                           ('scheduler_stats', 'async_row_graph::EventScheduler::stats'),
                           ('scheduler_destroy', 'async_row_graph::EventScheduler::destroy')]
                         + ([('create_event_compute', 'async_row_graph::SourceComputeLoop::create'),
                             ('publish_return_certificate', 'async_row_graph::SourceComputeLoop::publish_certificate')]
                            if source_parallel else []),
        )
    return load_jit(
        'asyncep_row_conditional_graph',
        cuda_files=['deepseek_v4/row_conditional_graph.cuh'],
        cuda_wrappers=[('create', 'async_row_graph::Loop::create'),
                       ('create_overlap', 'async_row_graph::Loop::create_overlap'),
                       ('launch', 'async_row_graph::Loop::launch'),
                       ('destroy', 'async_row_graph::Loop::destroy')],
    )

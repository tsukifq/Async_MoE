#!/usr/bin/env python3
"""Summarize frozen launch analyses, keeping kernel work and blocking separate."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def summarize():
    index = read(HERE / 'artifact-index.json')
    for name, sha in index.items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == sha, name
    reports = {}
    for tag, aligned_file in [
        ('baseline', '../kernel-work/async16.json.gz'),
        ('async', '../async-gemm/profile/async78-aligned.json.gz'),
    ]:
        d = read(HERE / (tag + '-launches.json.gz'))
        aligned = read(HERE / aligned_file)
        assert d['sha256'] == aligned['trace_sha256']
        assert d['matched_layer_rank_pairs'] == aligned['matched_layer_rank_pairs'] == 2064
        apis = {}
        for phase in d['phase_summary'].values():
            for name, v in phase['apis'].items():
                if not any(s in name for s in ('Malloc', 'Free', 'EventSynchronize')):
                    continue
                row = apis.setdefault(name, dict(count=0, returns=Counter(),
                                                 mean_host_api_ms_per_rank_layer=0))
                row['count'] += v['count']
                row['returns'].update(v['returns'])
                row['mean_host_api_ms_per_rank_layer'] += v['ms_per_rank_layer']
        timing = aligned['source_aligned_details_mean_ms_per_layer']
        reports[tag] = dict(
            trace=d['trace'], trace_sha256=d['sha256'],
            expert_scoped_memory_apis=apis,
            host_event_queries=d['queries'],
            w13_rank_skew_ms=d['summary']['w13_rank_skew_ms'],
            copy_start_after_last_publish_ms=d['rank_summary']['all'][
                'last_publish_to_copy_longest_start'],
            mean_longest_copy_residency_ms=d['rank_summary']['all']['copy_longest_ms']['mean'],
            known_kernel_work_ms=aligned['known_kernel_work_mean_ms_per_layer'],
            last_w2_end_to_source_output_ms=timing['last_w2_end_to_source_output_ms'],
            last_return_end_to_source_output_ms=-timing['last_return_end_relative_to_source_output_ms'],
            tail_correlation=d['tail_correlation_by_skew_threshold_ms'],
            worst_layer_example=d['worst_layer_example'],
        )
    # Capacity from the captured manifest; model dimensions agree with both
    # captured GEMM signatures and the local model config inspected for this run.
    manifest = read(HERE / '../async-gemm/profile/diagnostic-run/asyncep/manifest.json')
    assert 'SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=4096' in manifest['command']
    align = lambda n: (n + 127) // 128 * 128
    ranks, tokens, topk, experts, hidden = 8, 4096, 6, 32, 4096
    bulk = align(ranks * tokens * topk + 127 * experts)
    lane = align(tokens * topk + (experts - 1) * 127)
    packed = ranks * lane
    requests = dict(recv_x=bulk * hidden, recv_sf=bulk * 32 * 4,
                    streaming_packed_x=packed * hidden,
                    streaming_packed_sf=packed * 32 * 4)
    public = read(HERE / '../kernel-work/public.json.gz')
    return dict(
        scope='Existing independent Nsight captures, first forward excluded, '
              '6 steady forwards x 43 layers x 8 ranks. Host API blocking and '
              'protocol residence are excluded from kernel work. API sums across '
              'ranks are not request critical-path attribution. No new GPU run.',
        arms=reports,
        public_known_kernel_work_ms=public['known_kernel_work_mean_ms_per_layer'],
        dispatch_allocation_request_estimate=dict(
            scope='Logical torch allocation requests per rank per generation from '
                  'pinned native code, not measured peak live memory or cudaMalloc '
                  'traffic. Does not include scratch, weights, metadata or KV cache.',
            tokens_per_rank=tokens, ranks=ranks, topk=topk, local_experts=experts,
            hidden=hidden, bulk_rows=bulk, lane_rows=lane,
            requested_bytes=requests, total_requested_bytes=sum(requests.values())),
        interpretation=dict(
            measured='249 cudaMalloc return-code-2 failures inside steady expert '
                     'modules, with event synchronization, freeing, and successful '
                     'retry. All 85 layers with W13 rank skew >5 ms have such a '
                     'failure on their latest rank before copy submission.',
            inferred='Removing the host ingress gate lets submission run ahead '
                     'while dispatch allocations remain live on multiple streams. '
                     'Allocation recovery blocks later copy/GEMM submissions and '
                     'creates rank skew. GEMM scratch pooling does not pool native '
                     'dispatch allocations. The exact memory pressure/fragmentation '
                     'split is not measured; no allocator call stacks or memory '
                     'snapshot were captured.',
            untested='Eliminating unused bulk allocations, bounding live dispatch '
                     'generations and pooling transport buffers require ablation '
                     'and protocol validation; their E2E benefit is not yet known.'),
        references=[
            'https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDACachingAllocator.cpp',
            'https://docs.pytorch.org/docs/main/notes/cuda.html#memory-management',
            'https://docs.nvidia.com/cuda/archive/10.0/cuda-runtime-api/group__CUDART__TYPES.html',
        ],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    args.output.write_text(json.dumps(summarize(), indent=2) + '\n')

#!/usr/bin/env python3
"""Separate expert pipeline elapsed intervals from observed GPU kernel coverage.

Specific to eight-rank H20 DeepSeek-V4 FP8 traces with one active DP and layer NVTX markers.
Kernel coverage includes waiting inside persistent kernels, not useful work.
The union of all kernels on the device is also reported, so other streams
cannot be mistakenly counted as device idle time. These are rank-local
observations, not an additive attribution of request latency.
"""
from __future__ import annotations

import argparse
import ast
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sqlite3


def covered_ns(intervals, start, end):
    """Union length after clipping intervals to [start, end)."""
    total, cursor = 0, start
    for a, b in sorted(intervals):
        a, b = max(a, start, cursor), min(b, end)
        if b > a:
            total += b - a
            cursor = b
    return total


def analyze(path: Path):
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    embeds, modules = defaultdict(list), defaultdict(list)
    for start, end, tid, text in db.execute(
            'select n.start,n.end,n.globalTid,coalesce(n.text,s.value) '
            'from NVTX_EVENTS n left join StringIds s on n.textId=s.id '
            'where n.end is not null'):
        if not text or not text.startswith("{'Module':"):
            continue
        value = ast.literal_eval(text)
        pid = tid // 2**24 * 2**24
        if value['Module'] == 'model.model.embed_tokens':
            embeds[pid].append((start, value['Inputs'][0][0]))
        if value['Module'].endswith('.mlp.experts'):
            modules[pid].append((start, end, value['Module']))
    for rows in (*embeds.values(), *modules.values()):
        rows.sort()
    if len(embeds) != 8:
        raise ValueError(f'Expected eight rank embedding markers, got {len(embeds)}')
    forwards = min(map(len, embeds.values())) - 1
    if forwards < 2:
        raise ValueError('Need two or more common closed forwards')
    if any(sum(rows[i][1] > 0 for rows in embeds.values()) != 1 for i in range(forwards)):
        raise ValueError('Input readiness attribution requires exactly one active DP')
    embed_starts = {p: [r[0] for r in rows] for p, rows in embeds.items()}
    module_starts = {p: [r[0] for r in rows] for p, rows in modules.items()}
    api = {(tid // 2**24 * 2**24, corr): (a, b)
           for a, b, tid, corr in db.execute(
               'select start,end,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME')}
    device_kernels, layers = defaultdict(list), defaultdict(list)
    for start, end, pid, device, corr, short, full in db.execute(
            'select start,end,globalPid,deviceId,correlationId,shortName,demangledName '
            'from CUPTI_ACTIVITY_KIND_KERNEL'):
        device_kernels[device].append((start, end))
        launch = api.get((pid, corr))
        if launch is None or pid not in module_starts:
            continue
        frame = bisect_right(embed_starts[pid], launch[0]) - 1
        module = bisect_right(module_starts[pid], launch[0]) - 1
        if not 0 <= frame < forwards or module < 0 or launch[0] >= modules[pid][module][1]:
            continue
        name, signature, role = strings[short], strings[full], 'other'
        if 'sm90_fp8_gemm_1d2d_impl' in signature:
            nums = [int(n) for n in re.findall(r'\(unsigned int\)\s*(\d+)', signature)]
            if len(nums) >= 4 and nums[1] == 4096 and nums[3] == 32:
                role = {4096: 'w13', 2048: 'w2'}.get(nums[2], 'other')
        if name in ('combine', 'combine_streaming_reduce_impl'):
            role = 'output'
        layers[pid, module, frame].append(
            {'start': start, 'end': end, 'device': device, 'role': role,
             'name': name, 'launch': launch})
    indexes = {}
    for device, intervals in device_kernels.items():
        intervals.sort()
        prefix, maximum = [], 0
        for a, b in intervals:
            maximum = max(maximum, b)
            prefix.append(maximum)
        indexes[device] = ([a for a, b in intervals], prefix, intervals)
    sums, frames, skipped = defaultdict(Counter), defaultdict(Counter), Counter()
    named_duration, named_calls = defaultdict(Counter), defaultdict(Counter)
    pid_device = {}
    publishers = {}
    input_quants = {}
    for (pid, module, frame), kernels in layers.items():
        devices = {k['device'] for k in kernels}
        assert len(devices) == 1
        pid_device[pid] = next(iter(devices))
        publish = [k for k in kernels if k['name'] == 'dispatch_streaming_publish_impl']
        if len(publish) == 1:
            publishers[modules[pid][module][2], frame, pid] = publish[0]
        if embeds[pid][frame][1] > 0:
            w13 = [k for k in kernels if k['role'] == 'w13']
            quant = [k for k in kernels if k['name'] == 'per_token_group_quant_8bit_v2_kernel'
                     and len(w13) == 1 and k['end'] <= w13[0]['start']]
            if len(quant) == 1:
                input_quants[modules[pid][module][2],frame] = quant[0]
    copy_ready = Counter()
    by_dp_input, dp_frames = defaultdict(Counter), defaultdict(set)
    readiness = defaultdict(Counter)
    source_ready = Counter()
    readiness_samples = []
    aligned_layers = defaultdict(list)
    upstream_kernel_sums = Counter()
    kernel_names = {(device, start, end): strings[short]
                    for start,end,device,short in db.execute(
                        'select start,end,deviceId,shortName from CUPTI_ACTIVITY_KIND_KERNEL')}
    matches = 0
    for (pid, module, frame), kernels in layers.items():
        if frame == 0:
            continue
        if sum(r[frame][1] for r in embeds.values()) <= 32:
            raise ValueError('Expected only prefill steady forwards')
        roles = {role: [k for k in kernels if k['role'] == role]
                 for role in ('w13', 'w2', 'output')}
        if any(len(v) != 1 for v in roles.values()):
            skipped[str({k: len(v) for k, v in roles.items()})] += 1
            continue
        a, b, z = (roles[k][0] for k in ('w13', 'w2', 'output'))
        first = min(k['start'] for k in kernels)
        intervals = {'before_w13': (first, a['start']),
                     'w13': (a['start'], a['end']),
                     'between_w13_w2': (a['end'], b['start']),
                     'w2': (b['start'], b['end']),
                     'after_w2': (b['end'], z['end'])}
        if any(end < start for start, end in intervals.values()):
            raise ValueError('Negative expert pipeline interval')
        assert sum(end-start for start,end in intervals.values()) == z['end']-first
        workload = 'nonempty_dp' if embeds[pid][frame][1] else 'empty_dp'
        dp_frames[workload].add((pid, frame))
        for stage, (start,end) in intervals.items():
            by_dp_input[workload][stage] += end-start
        by_dp_input[workload]['host_expert_module_inclusive'] += modules[pid][module][1]-modules[pid][module][0]
        global_ready = input_quants[modules[pid][module][2],frame]['end']
        assert a['start'] >= global_ready
        gathers = [kernel for kernel in kernels if kernel['name'] == '_fwd_kernel_ep_gather']
        if len(gathers) > 1:
            raise ValueError('Expected at most one public output gather per layer')
        # Public ep_gather reduces local expert rows before DeepEP combine;
        # it is already inside W2-end to combine-end, not a later output tail.
        if gathers:
            assert gathers[0]['end'] <= z['start']
        aligned_layers[frame, modules[pid][module][2]].append({
            'pid': pid, 'gpu': a['device'], 'active_dp': workload == 'nonempty_dp',
            'input_ready': global_ready, 'w13': a, 'w2': b, 'output': z,
            'kernels': kernels})
        source_ready['input_ready_to_local_w13_ns'] += a['start']-global_ready
        source_ready['first_kernel_to_input_ready_ns'] += global_ready-first
        quant = [k for k in kernels if k['name'] == 'per_token_group_quant_8bit_v2_kernel'
                 and k['end'] <= a['start']]
        if workload == 'nonempty_dp':
            if len(quant) != 1:
                raise ValueError('Expected one input quantization kernel on the active DP')
            q = quant[0]
            values = {'first_kernel_to_input_quant_start': q['start']-first,
                      'input_quant_exec': q['end']-q['start'],
                      'input_quant_end_to_w13': a['start']-q['end'],
                      'input_quant_launch_to_gpu_start': q['start']-q['launch'][0]}
            assert all(v >= 0 for v in values.values())
            starts, prefix, device_intervals = indexes[a['device']]
            lo, hi = bisect_right(prefix,first), bisect_left(starts,q['start'])
            current = {(k['start'],k['end']) for k in kernels}
            upstream = [v for v in device_intervals[lo:hi] if v not in current]
            values['other_module_kernel_union_before_input_quant'] = covered_ns(upstream,first,q['start'])
            for st,en in upstream:
                duration = min(en,q['start'])-max(st,first)
                if duration > 0:
                    upstream_kernel_sums[kernel_names[a['device'],st,en]] += duration
            readiness[workload].update(values)
            readiness_samples.append({'frame':frame, 'layer':modules[pid][module][2],
                                      'gpu':a['device'],
                                      'first_kernel':min(kernels,key=lambda k:k['start'])['name'],
                                      'before_w13_ms':(a['start']-first)/1e6,
                                      'ms':{name:value/1e6 for name,value in values.items()}})
        copies = sorted((k for k in kernels if k['name'] == 'dispatch_streaming_copy_impl'),
                        key=lambda k:k['launch'][0])
        if copies:
            if len(copies) != 8:
                raise ValueError('Expected one copy CTA launch per source lane')
            # Use all eight publications for the same layer and forward;
            # no mapping of EP source ranks to Nsight GPU IDs is required.
            pubs = [publishers[modules[pid][module][2],frame,source_pid]
                    for source_pid in modules]
            latest_publish = max(k['end'] for k in pubs)
            input_ready = input_quants[modules[pid][module][2],frame]['end']
            copy_ready['input_ready_to_last_publish_ns'] += latest_publish-input_ready
            copy_ready['input_ready_to_local_w13_ns'] += a['start']-input_ready
            assert latest_publish >= input_ready and a['start'] >= input_ready
            latest_source_pid = max(modules, key=lambda p:publishers[modules[pid][module][2],frame,p]['end'])
            copy_ready['last_publish_from_nonempty_dp'] += int(embeds[latest_source_pid][frame][1] > 0)
            longest = max(copies, key=lambda k:k['end']-k['start'])
            copy_ready['layer_rank_pairs'] += 1
            copy_ready['longest_copy_ns'] += longest['end']-longest['start']
            copy_ready['longest_copy_after_all_publish_ns'] += max(
                0,longest['end']-max(longest['start'],latest_publish))
            # A payload-gated kernel may start after publication. Include that
            # scheduling delay when partitioning the complete readiness tail.
            copy_ready['last_publish_to_last_copy_end_ns'] += max(k['end'] for k in copies)-latest_publish
            copy_ready['last_copy_to_w13_ns'] += a['start']-max(k['end'] for k in copies)
            assert max(k['end'] for k in copies) >= latest_publish
            assert a['start'] >= max(k['end'] for k in copies)
        matches += 1
        starts, prefix, all_intervals = indexes[a['device']]
        for stage, (start, end) in intervals.items():
            lo, hi = bisect_right(prefix, start), bisect_left(starts, end)
            device_coverage = covered_ns(all_intervals[lo:hi], start, end)
            expert_coverage = covered_ns([(k['start'], k['end']) for k in kernels], start, end)
            values = {'elapsed_ns': end-start, 'device_kernel_union_ns': device_coverage,
                      'device_no_kernel_ns': end-start-device_coverage,
                      'expert_kernel_union_ns': expert_coverage}
            assert 0 <= expert_coverage <= device_coverage <= end-start
            sums[stage].update(values)
            frames[frame][stage] += end-start
            for kernel in kernels:
                clipped = min(end, kernel['end'])-max(start, kernel['start'])
                if clipped > 0:
                    named_duration[stage][kernel['name']] += clipped
                    named_calls[stage][kernel['name']] += 1
    expected = (forwards-1)*8*43
    if matches != expected or skipped:
        raise ValueError(f'Incomplete expert matching: got {matches}, expected {expected}, skips={skipped}')
    norm = 8*(forwards-1)
    result = {'trace': str(path), 'scope': __doc__, 'common_closed_forwards': forwards,
              'steady_forwards': forwards-1, 'matched_layer_rank_pairs': matches,
              'first_forward_excluded': True,
              'frames': [{'index': i, 'tokens': sum(r[i][1] for r in embeds.values()),
                          'active_dp_ranks': sum(r[i][1] > 0 for r in embeds.values()),
                          'pipeline_ms_per_rank': {k:v/8e6 for k,v in row.items()}}
                         for i,row in sorted(frames.items())],
              'ms_per_rank_forward': {stage: {key[:-3]: value/norm/1e6
                                             for key,value in row.items()}
                                      for stage,row in sums.items()},
              'expert_kernel_clipped_duration_sum_ms_per_rank_forward': {
                  stage: {name: {'ms': value/norm/1e6,
                                 'calls': named_calls[stage][name]/norm}
                          for name,value in row.most_common()}
                  for stage,row in named_duration.items()}}
    if copy_ready:
        count = copy_ready['layer_rank_pairs']
        result['copy_ready_timing'] = {
            'layer_rank_pairs': count,
            'last_publish_from_nonempty_dp': copy_ready['last_publish_from_nonempty_dp'],
            'mean_longest_copy_ms': copy_ready['longest_copy_ns']/count/1e6,
            'mean_longest_copy_after_all_publish_ms': copy_ready['longest_copy_after_all_publish_ns']/count/1e6,
            'mean_last_publish_to_last_copy_end_ms': copy_ready['last_publish_to_last_copy_end_ns']/count/1e6,
            'mean_last_copy_to_w13_ms': copy_ready['last_copy_to_w13_ns']/count/1e6}
        result['copy_ready_timing']['mean_input_ready_to_last_publish_ms'] = copy_ready['input_ready_to_last_publish_ns']/count/1e6
        result['copy_ready_timing']['mean_input_ready_to_local_w13_ms'] = copy_ready['input_ready_to_local_w13_ns']/count/1e6
    result['ms_per_rank_forward_by_dp_input'] = {
        kind: {name:value/len(dp_frames[kind])/1e6 for name,value in row.items()}
        for kind,row in by_dp_input.items()}
    result['input_ready_ms_per_active_dp_forward'] = {
        kind: {name:value/len(dp_frames[kind])/1e6 for name,value in row.items()}
        for kind,row in readiness.items()}
    result['input_ready_layer_samples'] = readiness_samples
    result['input_ready_anchor_scope'] = (
        'Source FP8 input quantization GPU end is the common anchor for this '
        'single-active-DP capture. Subsequent routing/metadata preparation, '
        'dispatch, packing, event joins and submission remain inside the '
        'anchor-to-W13 interval. It is not a claim that all metadata is ready.')
    result['source_input_ready_ms_per_rank_forward'] = {
        name[:-3]:value/norm/1e6 for name,value in source_ready.items()}
    aligned_samples = []
    work_samples = []
    for (frame, layer), rows in sorted(aligned_layers.items()):
        active = [row for row in rows if row['active_dp']]
        if len(rows) != 8 or len(active) != 1:
            raise ValueError('Source-aligned comparison needs eight ranks and one active source')
        source = active[0]
        anchor = source['input_ready']
        assert all(row['input_ready'] == anchor for row in rows)
        # Kernel residency can include protocol polling. Only explicitly known
        # compute/transform kernels enter this work table; transport and wait
        # kernels remain unresolved rather than treating residency as work.
        rank_work = []
        for row in rows:
            work = Counter()
            calls = Counter()
            unresolved = Counter()
            unresolved_calls = Counter()
            for kernel in row['kernels']:
                name = kernel['name']
                category = None
                if kernel['role'] in ('w13', 'w2'):
                    category = kernel['role']
                elif (kernel['start'] >= row['w13']['end']
                      and kernel['end'] <= row['w2']['start']
                      and name in ('elementwise_kernel', 'CatArrayBatchedCopy_vectorized',
                                   'act_and_mul_kernel', 'per_token_group_quant_8bit_v2_kernel',
                                   '_tma_align_input_scale_kernel', 'silu_mul_quant_psum_kernel')):
                    category = 'activation_quant_transform'
                elif (name.startswith('_build_rank_merged_expert_layo')
                      or name == '_remap_rank_merged_rows_kernel'):
                    category = ('layout_pack' if kernel['end'] <= row['w13']['start']
                                else 'output_scatter')
                elif name in ('_fwd_kernel_ep_scatter_1', '_fwd_kernel_ep_scatter_2'):
                    category = 'layout_pack'
                elif name == '_fwd_kernel_ep_gather':
                    category = 'output_scatter'
                duration = (kernel['end'] - kernel['start']) / 1e6
                if category is not None:
                    work[category] += duration
                    calls[category] += 1
                else:
                    unresolved[name] += duration
                    unresolved_calls[name] += 1
            assert calls['w13'] == calls['w2'] == 1
            assert calls['activation_quant_transform'] >= 1
            rank_work.append({'gpu': row['gpu'], 'active_dp': row['active_dp'],
                              'known_kernel_ms': dict(work), 'known_kernel_calls': dict(calls),
                              'excluded_or_unresolved_residency_ms': dict(unresolved),
                              'excluded_or_unresolved_calls': dict(unresolved_calls)})
        work_samples.append({'frame': frame, 'layer': layer, 'ranks': rank_work})
        # Only the active source consumes an output in this single-request
        # capture. Its GPU timeline is a different boundary from averaging
        # empty ranks, and from the last protocol completion on any rank.
        stages = {
            'input_ready_to_source_w13': source['w13']['start'] - anchor,
            'source_w13': source['w13']['end'] - source['w13']['start'],
            'source_between_w13_w2': source['w2']['start'] - source['w13']['end'],
            'source_w2': source['w2']['end'] - source['w2']['start'],
            'source_after_w2_to_output': source['output']['end'] - source['w2']['end'],
        }
        assert all(value >= 0 for value in stages.values())
        assert sum(stages.values()) == source['output']['end'] - anchor
        ready_end = max(row['output']['end'] for row in rows)
        details = {
            'source_output_kernel': source['output']['name'],
            'source_output_kernel_duration_ms': (source['output']['end']-source['output']['start'])/1e6,
            'source_w2_end_to_output_kernel_start_ms': (source['output']['start']-source['w2']['end'])/1e6,
            'w13_start_rank_spread_ms': (max(row['w13']['start'] for row in rows)-min(row['w13']['start'] for row in rows))/1e6,
            'w2_end_rank_spread_ms': (max(row['w2']['end'] for row in rows)-min(row['w2']['end'] for row in rows))/1e6,
            'last_w2_end_to_source_output_ms': (source['output']['end']-max(row['w2']['end'] for row in rows))/1e6,
            'input_ready_to_last_rank_output_ms': (ready_end-anchor)/1e6,
        }
        returns = [kernel for row in rows for kernel in row['kernels']
                   if kernel['name'] == 'combine_streaming_return_impl']
        if returns:
            details['all_return_kernel_calls'] = len(returns)
            details['last_return_end_relative_to_source_output_ms'] = (
                max(kernel['end'] for kernel in returns)-source['output']['end'])/1e6
        copies = [kernel for kernel in source['kernels']
                  if kernel['name'] == 'dispatch_streaming_copy_impl']
        layout = [kernel for kernel in source['kernels']
                  if kernel['end'] <= source['w13']['start']
                  and (kernel['name'].startswith('_build_rank_merged_expert_layo')
                       or kernel['name'] == '_remap_rank_merged_rows_kernel')]
        if copies and layout:
            copy_end = max(kernel['end'] for kernel in copies)
            layout_first = min(layout, key=lambda kernel:kernel['start'])
            layout_end = max(kernel['end'] for kernel in layout)
            assert copy_end <= layout_first['start'] <= layout_end <= source['w13']['start']
            details.update({
                'source_input_ready_to_last_copy_end_ms': (copy_end-anchor)/1e6,
                'source_copy_end_to_first_layout_start_ms': (layout_first['start']-copy_end)/1e6,
                'source_copy_end_to_first_layout_cpu_launch_ms': (layout_first['launch'][0]-copy_end)/1e6,
                'source_first_layout_start_to_last_layout_end_ms': (layout_end-layout_first['start'])/1e6,
                'source_layout_gpu_union_ms': covered_ns([(kernel['start'],kernel['end']) for kernel in layout], layout_first['start'], layout_end)/1e6,
                'source_last_layout_end_to_w13_start_ms': (source['w13']['start']-layout_end)/1e6,
            })
        notify = [kernel for kernel in source['kernels'] if kernel['name'] == 'notify_dispatch']
        dispatch = [kernel for kernel in source['kernels'] if kernel['name'] == 'dispatch']
        if len(notify) == len(dispatch) == 1:
            notify_end, dispatch_end = notify[0]['end'], dispatch[0]['end']
            assert anchor <= notify_end <= dispatch_end <= source['w13']['start']
            details.update({
                'source_input_ready_to_notify_end_ms': (notify_end-anchor)/1e6,
                'source_notify_end_to_dispatch_end_ms': (dispatch_end-notify_end)/1e6,
                'source_dispatch_end_to_w13_start_ms': (source['w13']['start']-dispatch_end)/1e6,
            })
        aligned_samples.append({'frame': frame, 'layer': layer, 'source_gpu': source['gpu'],
                                'stages_ms': {key:value/1e6 for key,value in stages.items()},
                                'details': details})
    if len(aligned_samples) != (forwards-1)*43:
        raise ValueError('Incomplete source-aligned layer matching')
    result['source_aligned_scope'] = (
        'Single active source, FP8 input quantization end to its expert output GPU end. '
        'Stages partition each active source timeline exactly; rank-local kernel execution '
        'and other ranks can overlap. Public ep_gather precedes combine and is inside the output interval. '
        'Reduce kernel duration includes remote waits and is not isolated reduce bandwidth. '
        'Node completion and rank skew are observations, not a dependency-DAG critical path.')
    result['source_aligned_layer_samples'] = aligned_samples
    result['kernel_work_scope'] = (
        'Known GEMM, activation/quant/transform and layout/scatter kernel GPU durations only. '
        'Excludes host gaps, queueing and protocol polling/transport kernel residency. '
        'Normal instruction and memory stalls within compute kernels remain included. '
        'Excluded/unresolved kernels can contain useful work; no complete wait-free '
        'communication or FFN total is measurable from this Systems trace. '
        'Do not subtract a last-return timestamp to estimate pure reduce time.')
    result['kernel_work_layer_samples'] = work_samples
    work_categories = ('w13', 'activation_quant_transform', 'w2', 'layout_pack', 'output_scatter')
    source_work = [rank for sample in work_samples for rank in sample['ranks'] if rank['active_dp']]
    all_work = [rank for sample in work_samples for rank in sample['ranks']]
    result['known_kernel_work_mean_ms_per_layer'] = {
        label: {key: sum(row['known_kernel_ms'].get(key, 0) for row in entries) / len(entries)
                for key in work_categories}
        for label, entries in [('active_source', source_work), ('average_expert_rank', all_work)]}
    result['source_aligned_ms_per_active_dp_forward'] = {
        key:sum(row['stages_ms'][key] for row in aligned_samples)/(forwards-1)
        for key in aligned_samples[0]['stages_ms']}
    result['source_aligned_details_mean_ms_per_layer'] = {
        key:sum(row['details'][key] for row in aligned_samples)/len(aligned_samples)
        for key in aligned_samples[0]['details'] if key.endswith('_ms')}
    if readiness:
        result['other_module_clipped_kernel_sum_ms_per_active_dp_forward_before_input_quant'] = {
            name:value/len(dp_frames['nonempty_dp'])/1e6
            for name,value in upstream_kernel_sums.most_common()}
    result['copy_timing_scope'] = (
        'All eight source publish ends are matched by layer name and forward '
        'index; no EP rank/GPU ID assumption. After-all-publish kernel time '
        'includes packing and possible scheduling stalls, excludes waiting '
        'for source publication. Time before the last publication can also '
        'include work after an earlier source publication; it is not an exact '
        'wait measurement. No useful-work or bandwidth inference.')
    db.close()
    trace_digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            trace_digest.update(block)
    result['trace_sha256'] = trace_digest.hexdigest()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    result = analyze(args.trace)
    args.output.write_text(json.dumps(result, indent=2)+'\n')

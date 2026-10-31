"""Small open-loop prefill client; all scheduled requests remain in the ledger."""
from __future__ import annotations

import collections
import json
import math
import re
import threading
import time
import urllib.request


def fetch(url, path, data=None, timeout=10):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url + path, data=data,
                                 headers={'Content-Type': 'application/json'})
    return opener.open(req, timeout=timeout)


def request(url, payload, expected_tokens, timeout):
    start = time.monotonic()
    result = {'usage': None, 'visible_ttft_s': None, 'done_marker': False}
    with fetch(url, '/v1/chat/completions', payload, timeout) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            if line.strip() == b'data: [DONE]':
                result['done_marker'] = True
                break
            event = json.loads(line[6:])
            if event.get('error'):
                raise ValueError(str(event['error']))
            if event.get('usage'):
                result['usage'] = event['usage']
            for choice in event.get('choices', []):
                delta = choice.get('delta', {})
                if (delta.get('content') or delta.get('reasoning_content')) and result['visible_ttft_s'] is None:
                    result['visible_ttft_s'] = time.monotonic() - start
    result['latency_s'] = time.monotonic() - start
    usage = result['usage'] or {}
    if not result['done_marker'] or usage.get('prompt_tokens') != expected_tokens or usage.get('completion_tokens') != 1:
        raise ValueError(f'Stream/usage mismatch: expected {expected_tokens}+1, got {result}')
    return result


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * p
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def geometric_mean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def summarize(rows, window_s, runner_exit_s):
    completed = [r for r in rows if r['status'] == 'COMPLETED']
    within = [r for r in completed if r['stream_end_s'] <= window_s]
    latencies = [r['latency_s'] for r in completed]
    lag = [r['actual_send_s'] - r['planned_send_s'] for r in rows if r.get('actual_send_s') is not None]
    # The drain loop polls, so its exit time is quantized; the makespan is the
    # last recorded stream end. A timed-out request has no stream end and
    # extends the makespan to the runner exit.
    ends = [r['stream_end_s'] for r in rows if r.get('stream_end_s') is not None]
    unfinished = any(r['status'] == 'DRAIN_TIMEOUT' for r in rows)
    makespan = runner_exit_s if unfinished or not ends else max(ends)
    last = max(completed, key=lambda r: r['stream_end_s'], default=None)
    return {'scheduled': len(rows), 'statuses': dict(collections.Counter(r['status'] for r in rows)),
            'completed_fraction': len(completed) / len(rows), 'window_s': window_s,
            'cohort_makespan_s': makespan, 'runner_exit_s': runner_exit_s,
            'completed_within_window': len(within),
            'window_completed_rps': len(within) / window_s,
            'cohort_completed_rps': len(completed) / makespan,
            'cohort_input_tokens_s': sum(r['input_tokens'] for r in completed) / makespan,
            # Makespan and throughput reflect the last finishing request only.
            'makespan_request': None if last is None else {
                k: last.get(k) for k in ('sequence', 'request_id', 'input_tokens', 'actual_send_s', 'latency_s')},
            'latency_geomean_s': geometric_mean(latencies),
            'latency_p50_s': percentile(latencies, .5), 'latency_p95_s': percentile(latencies, .95),
            'schedule_to_end_p95_s': percentile([r['stream_end_s'] - r['planned_send_s'] for r in completed], .95),
            'sender_lag_p95_s': percentile(lag, .95), 'sender_lag_max_s': max(lag, default=None),
            'visible_ttft_samples': sum(r.get('visible_ttft_s') is not None for r in completed),
            'visible_ttft_p50_s': percentile([r['visible_ttft_s'] for r in completed if r.get('visible_ttft_s') is not None], .5),
            'p99_qualified': False, 'capacity_qualified': False,
            'qualification': 'Exploratory fixed cohort, no SLO, fewer than five independent pairs'}


def run_load(url, items, rate, directory, *, limit=32, timeout=180, drain=240):
    # Fixed interval schedule and frozen order, identical between arms.
    rows = [{'sequence': i, 'request_id': item['id'], 'input_tokens': item['input_tokens'],
             'tier': item['tier'], 'body_sha256': item['body_sha256'],
             'planned_send_s': i / rate, 'actual_send_s': None, 'status': 'SCHEDULED'}
            for i, item in enumerate(items)]
    payloads = [json.dumps(item['body'], ensure_ascii=False).encode() for item in items]
    window_s = len(rows) / rate
    semaphore, lock = threading.Semaphore(limit), threading.Lock()
    origin = time.monotonic()
    timeline = []

    def worker(i):
        row = rows[i]
        try:
            result = request(url, payloads[i], row['input_tokens'], timeout)
            result.update(status='COMPLETED', stream_end_s=time.monotonic() - origin)
        except Exception as exc:
            result = {'status': 'ERROR', 'error': str(exc), 'stream_end_s': time.monotonic() - origin}
        with lock:
            if row['status'] == 'IN_FLIGHT':
                row.update(result)
        semaphore.release()

    def snapshot():
        with lock:
            timeline.append({'time_s': time.monotonic() - origin,
                             'statuses': dict(collections.Counter(r['status'] for r in rows))})

    for i, row in enumerate(rows):
        delay = origin + row['planned_send_s'] - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        with lock:
            if semaphore.acquire(blocking=False):
                row.update(status='IN_FLIGHT', actual_send_s=time.monotonic() - origin)
                threading.Thread(target=worker, args=(i,), daemon=True).start()
            else:
                row['status'] = 'NOT_SENT_LIMIT'
        snapshot()
    while time.monotonic() < origin + window_s + drain:
        with lock:
            pending = any(r['status'] == 'IN_FLIGHT' for r in rows)
        if not pending and time.monotonic() >= origin + window_s:
            break
        time.sleep(.2)
        snapshot()
    with lock:
        for row in rows:
            if row['status'] == 'IN_FLIGHT':
                row['status'] = 'DRAIN_TIMEOUT'
        frozen = [dict(r) for r in rows]
    elapsed = time.monotonic() - origin
    (directory / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in frozen))
    (directory / 'backlog.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in timeline))
    return summarize(frozen, window_s, elapsed)


def parse_metrics(text):
    result = {}
    for line in text.splitlines():
        match = re.match(r'^(sglang:[\w]+)(?:\{(.*?)\})?\s+([\d.eE+\-]+)$', line)
        if not match:
            continue
        name, labels, value = match.groups()
        result[(name, tuple(sorted(re.findall(r'(\w+)="([^"]*)"', labels or ''))))] = float(value)
    return result


def dp_observations(before, after, samples):
    baseline, final = parse_metrics(before), parse_metrics(after)
    result = collections.defaultdict(dict)
    for key, value in final.items():
        name, label_tuple = key
        labels = dict(label_tuple)
        if 'dp_rank' not in labels:
            continue
        rank = labels['dp_rank']
        if name == 'sglang:realtime_tokens_total':
            result[rank][labels['mode'] + '_tokens'] = value - baseline.get(key, 0)
        if name == 'sglang:per_stage_req_latency_seconds_count':
            result[rank][labels.get('stage', 'unknown') + '_observations'] = value - baseline.get(key, 0)
    for sample in samples:
        for (name, labels), value in parse_metrics(sample).items():
            labels = dict(labels)
            if 'dp_rank' in labels and name in ('sglang:num_running_reqs', 'sglang:num_queue_reqs'):
                rank, metric = labels['dp_rank'], name.split(':')[1] + '_peak'
                result[rank][metric] = max(value, result[rank].get(metric, 0))
    return dict(result)

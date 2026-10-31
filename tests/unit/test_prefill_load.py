import importlib.util
import json
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / (name + '.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_ground_truth_reset_and_empty_delta():
    prepare = module('prepare_prefill_subset')
    history = [{'role': 'user', 'content': 'old'}]
    assert prepare.extend_history(history, {'raw_messages': []}) == history
    assert prepare.extend_history(history, {'raw_messages': [], 'reset_context': True}) == []
    assert history == [{'role': 'user', 'content': 'old'}]


def test_open_loop_limit_is_recorded_without_waiting(monkeypatch, tmp_path):
    load = module('prefill_load')
    release = threading.Event()
    def slow_request(*args):
        release.wait(1)
        return {'latency_s': .3, 'visible_ttft_s': None}
    monkeypatch.setattr(load, 'request', slow_request)
    items = [{'id': str(i), 'input_tokens': 10, 'tier': 'short',
              'body_sha256': 'hash', 'body': {}} for i in range(3)]
    threading.Timer(.3, release.set).start()
    result = load.run_load('', items, 20, tmp_path, limit=1, drain=1)
    rows = [json.loads(line) for line in (tmp_path / 'requests.jsonl').read_text().splitlines()]
    assert result['statuses'] == {'COMPLETED': 1, 'NOT_SENT_LIMIT': 2}
    assert [row['planned_send_s'] for row in rows] == [0, .05, .1]
    assert result['completed_fraction'] == 1 / 3
    assert result['completed_within_window'] == 0


def test_dp_token_counters_are_deltas_not_lifetime():
    load = module('prefill_load')
    prefix = 'sglang:realtime_tokens_total{dp_rank="2",mode="prefill_compute"} '
    assert load.dp_observations(prefix + '100', prefix + '160', []) == {'2': {'prefill_compute_tokens': 60}}


def test_visible_ttft_is_not_fabricated():
    load = module('prefill_load')
    rows = [{'status': 'COMPLETED', 'input_tokens': 10, 'latency_s': 2,
             'actual_send_s': .1, 'planned_send_s': 0, 'stream_end_s': 2.1,
             'visible_ttft_s': None}, {'status': 'DRAIN_TIMEOUT', 'planned_send_s': 1}]
    summary = load.summarize(rows, 2, 3)
    assert summary['visible_ttft_p50_s'] is None
    assert summary['completed_fraction'] == .5
    assert summary['completed_within_window'] == 0

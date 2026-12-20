"""Exercise synthetic session export with a local, in-memory request handler."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")

from benchmarks import agent_sessions as client
from experiments.compare_service import read_run, summarize
from experiments.record_service import record


def config(tmp_path, variant):
    return SimpleNamespace(
        output=tmp_path / f"{variant}.jsonl",
        run=variant + "-1",
        variant=variant,
        protocol="model-a",
        port=1,
        case="mixed",
        seed=17,
        warmup=2,
        passes=2,
        flush_cache=True,
        freeze_gc=True,
    )


@pytest.fixture
def service(monkeypatch):
    seen = {}
    events = []
    settings = {"context_length": 65536, "attn_dp_size": 8, "tp_size": 8, "ep_size": 8}

    def request(port, path, body=None):
        events.append(path)
        if path == "/server_info":
            return settings
        if path.startswith("/flush_cache"):
            seen.clear()
            return None
        if path == "/freeze_gc":
            return None
        assert path == "/generate"
        ids, rank = body["input_ids"], body["routed_dp_rank"]
        assert body["sampling_params"] == {
            "temperature": 0,
            "max_new_tokens": 1,
            "ignore_eos": True,
        }
        prefix = seen.setdefault(ids[0], [])
        assert ids[: len(prefix)] == prefix
        seen[ids[0]] = ids
        return {
            "meta_info": {"prompt_tokens": len(ids), "dp_rank": rank, "cached_tokens": len(prefix)},
            "output_ids": [100 + rank],
        }

    monkeypatch.setattr(client, "request", request)
    return settings, events


def test_export_pairs_and_preserves_client(tmp_path, service):
    settings, events = service
    control = config(tmp_path, "baseline")
    first = record(control)
    assert len(first.requests) == 64 and len(first.outputs) == 64
    assert all(first.outputs[k] == 100 + v[1] for k, v in first.requests.items())
    assert first.cache["1", "s0-t1"] == first.requests["1", "s0-t0"][0]
    assert events.count("/flush_cache?timeout=30") == 4
    assert events.index("/freeze_gc") == 1 + 64 + 3
    rows = list(map(json.loads, control.output.read_text().splitlines()))
    assert len(rows) == 65 and "input_ids" not in control.output.read_text()
    assert len(rows[0]["warmup_fresh"]) == 2
    with pytest.raises(FileExistsError):
        record(control)
    settings["ep_num_redundant_experts"] = 16
    candidate = record(config(tmp_path, "adaptive"))
    result = summarize({"baseline": [first], "candidate": [candidate]})
    assert result["pairs"]["baseline_to_candidate"]["pooled"]["same_cache"] == 64
    assert client.sample(1, [99, 100], 0).tokens == 2


@pytest.mark.parametrize(
    "field,value", [("seed", 19), ("protocol", "model-b"), ("warmup", 0), ("freeze_gc", False)]
)
def test_header_distinguishes_protocols(tmp_path, service, field, value):
    a = config(tmp_path, "base")
    b = config(tmp_path, "test")
    setattr(b, field, value)
    with pytest.raises(ValueError, match="protocol"):
        summarize({"a": [record(a)], "b": [record(b)]})


def test_reject_invalid_before_measuring(tmp_path, service):
    settings, events = service
    args = config(tmp_path, "bad")
    settings["context_length"] = 2
    with pytest.raises(ValueError, match="context"):
        record(args)
    assert events == ["/server_info"] and not args.output.exists()
    args.passes = 0
    with pytest.raises(ValueError, match="scored pass"):
        record(args)


def test_failed_request_never_writes_output(tmp_path, service, monkeypatch):
    def failure(*_):
        raise RuntimeError("request failed")

    monkeypatch.setattr(client, "completion", failure)
    args = config(tmp_path, "failed")
    with pytest.raises(RuntimeError, match="request failed"):
        record(args)
    assert not args.output.exists()


def test_switch_workloads_without_resetting_the_server(tmp_path, service):
    _, events = service
    a = config(tmp_path, "base")
    a.then = ["uniform", "single", "mixed"]
    r = record(a)
    header = json.loads(a.output.read_text().splitlines()[0])
    assert len(r.requests) == 2 * (32 + 32 + 4 + 32)
    assert len(header["warmup_fresh"]) == 2
    assert header["settings"]["then"][-1]["input_digest"] == header["settings"]["input_digest"]
    assert events.count("/freeze_gc") == 1
    assert events.count("/flush_cache?timeout=30") == 2 + 2 * 4
    assert list(r.split()) == [
        "1-mixed",
        "2-uniform",
        "3-single",
        "4-mixed",
        "5-mixed",
        "6-uniform",
        "7-single",
        "8-mixed",
    ]
    b = config(tmp_path, "changed")
    b.then = ["single", "uniform", "mixed"]
    with pytest.raises(ValueError, match="protocol"):
        summarize({"baseline": [r], "candidate": [record(b)]}, by_pass=True)
    c = config(tmp_path, "same")
    c.then = a.then
    result = summarize({"baseline": [r], "candidate": [record(c)]}, by_pass=True)
    assert result["passes"]["3-single"]["arms"]["candidate"]["pooled"]["requests"] == 4


def test_memory_limit_relaxes_only_the_kv_size(tmp_path, service, monkeypatch):
    settings, _ = service
    settings["max_total_tokens"] = 131072
    sample = {f"private-{i}": ("H20", 97871, 52224 + i) for i in range(8)}
    monkeypatch.setattr("experiments.gpu_memory.sample", lambda: sample.copy())
    a = config(tmp_path, "a")
    a.memory_limit_mib = 54784
    first = record(a)
    header = json.loads(a.output.read_text().splitlines()[0])
    assert "private-" not in a.output.read_text()
    assert "max_total_tokens" not in header["settings"]["server"]
    assert header["memory"]["kv_tokens"] == 131072
    assert header["memory"]["peak_mib"] == 52231 and header["memory"]["samples"] >= 2
    settings["max_total_tokens"] = 98304
    b = config(tmp_path, "b")
    b.memory_limit_mib = 54784
    second = record(b)
    result = summarize({"a": [first], "b": [second]})
    assert result["pairs"]["a_to_b"]["pooled"]["hit_change_pp"] == 0
    assert result["arms"]["b"]["memory"][b.run]["kv_tokens"] == 98304
    lines = a.output.read_text().splitlines()
    for field, value in (("peak_mib", 54785), ("samples", 1), ("kv_tokens", 0)):
        altered = json.loads(lines[0])
        altered["memory"][field] = value
        a.output.write_text("\n".join([json.dumps(altered), *lines[1:]]))
        with pytest.raises(ValueError, match="memory"):
            read_run(a.output)
    altered["settings"]["memory_budget"]["limit_mib"] += 1
    a.output.write_text("\n".join([json.dumps(altered), *lines[1:]]))
    with pytest.raises(ValueError, match="protocol"):
        read_run(a.output)
    for arm, limit, context in (("c", 56000, 65536), ("d", None, 65536), ("e", 54784, 65535)):
        settings["context_length"] = context
        candidate = config(tmp_path, arm)
        candidate.memory_limit_mib = limit
        other = record(candidate)
        with pytest.raises(ValueError, match="protocol"):
            summarize({"a": [first], arm: [other]})


def test_optional_placement_summary_keeps_protocol_and_intervals(tmp_path, service, monkeypatch):
    from async_moe.ep8 import replica_layout

    settings, _ = service
    baseline = record(config(tmp_path, "baseline"))
    args = config(tmp_path, "adaptive")
    args.placement_log_dir = tmp_path
    with pytest.raises(ValueError, match="replica service"):
        record(args)
    assert not args.output.exists()
    settings["ep_num_redundant_experts"] = 8
    (tmp_path / "initial.json").write_text(json.dumps(replica_layout(replicas=1)))
    rows = [
        {"kind": "loaded", "clock": 1, "generation": 0, "step": 0, "policy": {"both": False}},
        {
            "kind": "decision",
            "clock": 5.5,
            "generation": 0,
            "step": 5,
            "changes": [[0, 0, 32, 32, 41]],
            "control_ms": 0.5,
        },
        {"kind": "published", "clock": 7.25, "generation": 1, "step": 6, "n": 1},
    ]
    (tmp_path / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ticks = iter((2, 3, 5, 6, 7, 8, 10, 11))
    monkeypatch.setattr(
        "experiments.record_service.time", SimpleNamespace(time=lambda: next(ticks))
    )
    saved = record(args)
    assert saved.protocol == baseline.protocol
    header = json.loads(args.output.read_text().splitlines()[0])
    report = header["placement"]
    assert list(report) == ["warmup-1", "warmup-2", "1", "2"]
    assert report["warmup-2"]["pending_after"] == report["1"]["copies"] == 1
    assert report["1"]["first_publication_s"] == 0.25
    assert report["2"]["changed_from_loaded"] == 1 and report["2"]["copies"] == 0
    assert "changes" not in report["warmup-2"] and str(tmp_path) not in args.output.read_text()


def test_default_protocol_keeps_capacity_in_key(tmp_path, service):
    settings, _ = service
    settings["max_total_tokens"] = 131072
    a = record(config(tmp_path, "a"))
    settings["max_total_tokens"] = 98304
    b = record(config(tmp_path, "b"))
    assert a.protocol != b.protocol


@pytest.mark.parametrize("failure", ["missing", "count", "peak", "changed", "end"])
def test_reject_incomplete_budget_runs(tmp_path, service, monkeypatch, failure):
    args = config(tmp_path, "limited")
    args.memory_limit_mib = 54784
    settings, _ = service
    if failure != "missing":
        settings["max_total_tokens"] = 131072
    devices = {str(i): ("H20", 97871, 53000) for i in range(8)}
    if failure == "count":
        del devices["7"]
    if failure == "peak":
        devices["7"] = ("H20", 97871, 54785)
    final = devices.copy()
    if failure == "changed":
        final["new"] = final.pop("0")
    if failure == "end":
        final["2"] = ("H20", 97871, 54785)
    sequence = [devices]

    def get():
        return sequence.pop() if sequence else final

    monkeypatch.setattr("experiments.gpu_memory.sample", get)
    with pytest.raises(ValueError):
        record(args)
    assert not args.output.exists()


def test_check_all_contexts_before_warmup(tmp_path, service):
    settings, events = service
    a = config(tmp_path, "short")
    settings["context_length"] = 8000
    a.case = "single"
    a.then = ["mixed"]
    with pytest.raises(ValueError, match="context"):
        record(a)
    assert events == ["/server_info"]

"""Exercise synthetic session export with a local, in-memory request handler."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")

from benchmarks import agent_sessions as client
from experiments.compare_service import summarize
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

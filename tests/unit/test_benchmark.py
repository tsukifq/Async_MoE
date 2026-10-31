"""Measurement invariants with hand-computable, deliberately skewed rank timings."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from benchmarks.common.compare import compare_runs, read_run
from benchmarks.common.records import RUN_SCHEMA, digest, write_json
from benchmarks.common.results import analyze_layer, distribution

ROOT = Path(__file__).resolve().parents[2]


def layer_document(scale=1.0):
    # Warmup is huge; only rank 3 is slow. Pooling would hide that rank.
    ranks = []
    for rank in range(4):
        ranks.append({"rank": rank, "iterations": [
            {"iteration": i, "generation": i + 1, "measured": i > 0,
             "layer_elapsed_ms": value * scale, "finite": True, "checksum": 7.0}
            for i, value in enumerate([1000, 10 if rank == 3 else 1, 20 if rank == 3 else 2])
        ]})
    pooled = distribution(sample["layer_elapsed_ms"] for rank in ranks
                          for sample in rank["iterations"] if sample["measured"])
    return {"schema": "async-deepep-fp8-streaming-layer-smoke-v1", "status": "PASS",
            "shape": {"world_size": 4, "tokens_per_rank": 1, "max_tokens_per_rank": 16,
                      "hidden": 128, "intermediate": 128, "topk": 1,
                      "iterations": 3, "warmup_iterations": 1, "routing_mode": "spread"},
            "configuration": {"weight_format": "fp8", "random_weights": True, "swiglu_limit": 7.0},
            "checks": {"all_finite": True, "dense_reference": True},
            "timing_ms": pooled, "ranks": ranks}


def run_fixture(path, *, arm, repeat="0", scale=1.0, profile="off", feature="0"):
    path.mkdir()
    document = layer_document(scale)
    case = {"id": "small", **document["shape"], **document["configuration"], "check_reference": True}
    case["tokens"] = case.pop("tokens_per_rank")
    case["max_tokens"] = case.pop("max_tokens_per_rank")
    write_json(path / "result.json", document)
    write_json(path / "manifest.json", {
        "schema": RUN_SCHEMA, "run_id": path.name, "arm": arm, "pair_id": "experiment",
        "repeat_id": repeat, "contract": {"adapter": "fp8_layer", "cases": [case],
            "profile": profile, "environment": {"gpu_inventory": "test-only GPU"}},
        "treatment": {"environment": {"feature": feature}},
        "artifacts": [{"case_id": "small", "path": "result.json", "sha256": digest(path / "result.json")}],
    })
    write_json(path / "status.json", {"status": "COMPLETE"})
    return path


def rewrite(path, name, change):
    value = json.loads((path / name).read_text())
    change(value)
    write_json(path / name, value)


def test_rank_tail_is_aggregated_per_generation_and_warmup_is_excluded():
    result = analyze_layer(layer_document())
    assert result["timing"]["rank_pooled_ms"]["p50"] == 2
    assert result["value"] == 10
    assert result["timing"]["max_rank_local_latency_ms"]["max"] == 20
    assert result["timing"]["max_rank_local_latency_ms"]["samples"] == 2
    assert result["timing"]["independent_runs"] == 1
    assert all(row["slowest_ranks"] == [3] for row in result["timing"]["generations"])


@pytest.mark.parametrize("corrupt", [
    lambda d: d["ranks"].pop(),
    lambda d: d["ranks"].append(deepcopy(d["ranks"][0])),
    lambda d: d["ranks"][0]["iterations"].pop(),
    lambda d: d["ranks"][0]["iterations"][1].update(generation=1),
    lambda d: d["ranks"][0]["iterations"][0].update(measured=True),
    lambda d: d["ranks"][0]["iterations"][1].update(layer_elapsed_ms=float("nan")),
    lambda d: d["timing_ms"].update(p50=42),
])
def test_incomplete_or_corrupt_measurements_are_rejected(corrupt):
    document = layer_document()
    corrupt(document)
    with pytest.raises(ValueError):
        analyze_layer(document)


def test_failure_in_warmup_is_not_hidden_by_measurement_selection():
    document = layer_document()
    document["ranks"][0]["iterations"][0]["finite"] = False
    assert analyze_layer(document)["correctness"] == "FAIL"


def test_single_paired_process_run_is_not_eight_independent_rank_samples(tmp_path):
    a = run_fixture(tmp_path / "a", arm="baseline")
    b = run_fixture(tmp_path / "b", arm="candidate", scale=0.5)
    report = compare_runs([a], [b])
    assert report["independent_pairs"] == 1
    assert report["cases"]["small"]["status"] == "INCONCLUSIVE"
    assert report["cases"]["small"]["ratio_ci95"] is None


@pytest.mark.parametrize(("scale", "status"), [(0.8, "IMPROVEMENT"), (1.1, "REGRESSION"),
                                                (1.0, "WITHIN_TOLERANCE")])
def test_independent_paired_blocks_determine_regression(tmp_path, scale, status):
    a = [run_fixture(tmp_path / f"a{i}", arm="baseline", repeat=str(i)) for i in range(5)]
    b = [run_fixture(tmp_path / f"b{i}", arm="candidate", repeat=str(i), scale=scale) for i in range(5)]
    result = compare_runs(a, list(reversed(b)))["cases"]["small"]
    assert result["status"] == status
    assert result["ratio_ci95"] == pytest.approx([scale, scale])


def test_pairing_and_configuration_cannot_be_silently_relaxed(tmp_path):
    a = run_fixture(tmp_path / "a", arm="baseline")
    b = run_fixture(tmp_path / "b", arm="candidate", feature="1")
    with pytest.raises(ValueError, match="Undeclared"):
        compare_runs([a], [b])
    assert compare_runs([a], [b], allow=["treatment.environment.feature"])["independent_pairs"] == 1
    with pytest.raises(ValueError, match="multiple"):
        compare_runs([a], [a])
    with pytest.raises(ValueError, match="contracts are immutable"):
        compare_runs([a], [b], allow=["contract.profile"])
    rewrite(b, "manifest.json", lambda d: d.update(repeat_id="unmatched"))
    with pytest.raises(ValueError, match="Unmatched"):
        compare_runs([a], [b])


def test_trace_and_incomplete_runs_cannot_become_performance_scores(tmp_path):
    a = run_fixture(tmp_path / "a", arm="baseline")
    b = run_fixture(tmp_path / "b", arm="candidate", profile="trace")
    with pytest.raises(ValueError, match="diagnostic"):
        compare_runs([a], [b])
    write_json(a / "status.json", {"status": "INCOMPLETE", "error": "OOM"})
    with pytest.raises(ValueError, match="did not complete"):
        read_run(a)


def test_modified_artifact_and_duplicate_cases_are_rejected(tmp_path):
    a = run_fixture(tmp_path / "a", arm="baseline")
    rewrite(a, "result.json", lambda d: d.update(status="FAIL"))
    with pytest.raises(ValueError, match="checksum"):
        read_run(a)
    rewrite(a, "manifest.json", lambda d: d["artifacts"].append(d["artifacts"][0]))
    with pytest.raises(ValueError, match="duplicate case"):
        read_run(a)


def test_correctness_failure_is_retained_without_a_speedup(tmp_path):
    a = run_fixture(tmp_path / "a", arm="baseline")
    b = run_fixture(tmp_path / "b", arm="candidate", scale=0.1)
    rewrite(b, "result.json", lambda d: d["checks"].update(dense_reference=False))
    rewrite(b, "manifest.json", lambda d: d["artifacts"][0].update(sha256=digest(b / "result.json")))
    result = compare_runs([a], [b])["cases"]["small"]
    assert result["status"] == "FAIL"
    assert "median_latency_ratio" not in result


def test_cli_analyzes_legacy_data_and_refuses_to_overwrite(tmp_path):
    raw, output = tmp_path / "raw.json", tmp_path / "analysis.json"
    write_json(raw, layer_document())
    command = [sys.executable, str(ROOT / "tools/bench.py"), "analyze", "--run", str(raw),
               "--output", str(output)]
    first = subprocess.run(command, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert json.loads(output.read_text())["value"] == 10
    second = subprocess.run(command, capture_output=True, text=True)
    assert second.returncode == 2
    assert json.loads(output.read_text())["value"] == 10


def test_copied_runs_and_changed_within_arm_config_are_not_independent_evidence(tmp_path):
    a = run_fixture(tmp_path / "a", arm="baseline")
    b = run_fixture(tmp_path / "b", arm="candidate")
    rewrite(b, "manifest.json", lambda d: d.update(run_id="a"))
    with pytest.raises(ValueError, match="Copied execution"):
        compare_runs([a], [b])
    rewrite(b, "manifest.json", lambda d: d.update(run_id="b"))
    a1 = run_fixture(tmp_path / "a1", arm="baseline", repeat="1", feature="changed")
    b1 = run_fixture(tmp_path / "b1", arm="candidate", repeat="1")
    with pytest.raises(ValueError, match="within one arm"):
        compare_runs([a, a1], [b, b1])


@pytest.mark.parametrize("timeout", [False, True])
def test_layer_run_records_provenance_and_retains_timeout(tmp_path, monkeypatch, timeout):
    from tools import bench
    from benchmarks.common import records

    document = layer_document()
    case = {"id": "small", **document["shape"], **document["configuration"], "check_reference": True}
    case["tokens"] = case.pop("tokens_per_rank")
    case["max_tokens"] = case.pop("max_tokens_per_rank")
    suite = tmp_path / "suite.json"
    write_json(suite, {"schema": "async-moe-layer-suite-v1", "target_gpu": "H20", "cases": [case]})
    monkeypatch.setattr(bench, "environment_snapshot", lambda: {"gpu_inventory": "H20 test-only GPU"})
    monkeypatch.setattr(records, "source_snapshot", lambda *args: {})

    def execute(command, *, environment, log, timeout):
        Path(log).write_text("partial output retained")
        if fail_timeout:
            raise subprocess.TimeoutExpired(command, timeout)
        for key, env_key in (("rank_merge", "SGLANG_DEEPEP_STREAMING_RANK_MERGE"),
                             ("wave_size", "SGLANG_DEEPEP_STREAMING_WAVE_SIZE"),
                             ("hopper_active_activation", "SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION"),
                             ("hopper_scratch_reuse", "SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE")):
            document["configuration"][key] = environment[env_key]
        write_json(Path(command[command.index("--output") + 1]), document)
        return 0

    fail_timeout = timeout
    monkeypatch.setattr(bench, "execute", execute)
    destination = tmp_path / "run"
    arguments = ["run", "--suite", str(suite), "--arm", "baseline", "--pair-id", "pair",
                 "--repeat-id", "0", "--output", str(destination)]
    assert bench.main(arguments) == (2 if timeout else 0)
    state = json.loads((destination / "status.json").read_text())
    assert state["status"] == ("INCOMPLETE" if timeout else "COMPLETE")
    if timeout:
        assert (destination / "small.log").read_text() == "partial output retained"
        with pytest.raises(ValueError, match="did not complete"):
            read_run(destination)
    else:
        assert len((destination / "samples.jsonl").read_text().splitlines()) == 12
        assert read_run(destination)[1]["small"]["value"] == 10
    assert bench.main(arguments) == 2  # Never replace a completed or failed run.


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process-group cleanup")
def test_timeout_kills_workers_even_after_leader_exits(tmp_path):
    from tools.bench import execute

    pid_file = tmp_path / "worker.pid"
    worker = ("import os,sys,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
              "open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(60)")
    leader = ("import subprocess,sys,time; "
              "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); time.sleep(60)")
    with pytest.raises(subprocess.TimeoutExpired):
        execute([sys.executable, "-c", leader, worker, str(pid_file)], environment=os.environ.copy(),
                log=tmp_path / "process.log", timeout=1)
    stat = Path("/proc") / pid_file.read_text() / "stat"
    deadline = time.monotonic() + 1
    while stat.exists() and time.monotonic() < deadline:
        if stat.read_text().split(")", 1)[1].split()[0] == "Z":
            break
        time.sleep(0.01)
    assert not stat.exists() or stat.read_text().split(")", 1)[1].split()[0] == "Z"

"""Exercise the service probe with a fake server; no Docker or CUDA required."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("prefill_benchmark_test", ROOT / "tools/run_chunk_prefill_compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("mode", "fail"), [("off", False), ("trace", False), ("off", True)])
def test_service_measurement_and_capture_are_separate(runner, monkeypatch, tmp_path, mode, fail):
    root = tmp_path / "repo"
    prompts = root / ".runtime-cache/agentx-prof/prompts.json"
    prompts.parent.mkdir(parents=True)
    prompts.write_text(json.dumps({"long": {"test": "prompt"}}))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    runtime = runner.runtime
    monkeypatch.setattr(runtime, "ROOT", root)
    monkeypatch.setattr(runtime, "CACHE", root / ".runtime-cache/h20")
    monkeypatch.setattr(runtime, "MODEL", model)
    monkeypatch.setattr(runtime, "gpu_idle", lambda: True)
    monkeypatch.setattr(runtime, "wait_ready", lambda name: None)
    launched, stopped, requests = [], [], []

    def call(command, **kwargs):
        if command[:3] == ["docker", "run", "-d"]:
            launched.append(command)
        output = "8e5a2d583" if command[0] == "git" else "0, 1, 100\n"
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(runtime, "call", call)
    monkeypatch.setattr(runtime, "owned_stop", stopped.append)
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(wait=lambda **kw: None))
    monkeypatch.setattr(runner.probes, "request", lambda *args: requests.append(args[0]))
    response = {"usage": {"prompt_tokens": 89016, "completion_tokens": 1}, "elapsed_s": 2.0, "ttft_s": 1.9}
    generated = []

    def generate(*args):
        generated.append(1)
        if fail and len(generated) == 3:
            raise TimeoutError("second measured request timed out")
        return [deepcopy(response)]

    monkeypatch.setattr(runner.probes, "generate", generate)
    monitors = []

    class FakeMonitor:
        def __init__(self, path, *, container, interval_s):
            monitors.append(container)

        def start(self):
            return self

        def stop(self):
            return {"qualified": True, "problems": []}

    monkeypatch.setattr(runner, "GpuMonitor", FakeMonitor)
    # Source/hardware collection is orthogonal; retain the real manifest writer.
    import benchmarks.common.records as records
    monkeypatch.setattr(records, "source_snapshot", lambda *args: {})
    monkeypatch.setattr(records, "environment_snapshot", lambda: {"gpu_inventory": "test-only GPU"})
    monkeypatch.setattr(sys, "argv", ["run_chunk_prefill_compare.py", "--arm", "asyncep",
                                     "--run-id", "probe", "--profile", mode, "--repetitions", "2"])
    if fail:
        with pytest.raises(TimeoutError):
            runner.main()
    else:
        runner.main()
    assert len(launched) == len(stopped) == 1
    assert ("nsys" in launched[0]) == (mode == "trace")
    assert ("--enable-layerwise-nvtx-marker" in launched[0]) == (mode == "trace")
    assert requests.count("/start_profile") == (1 if mode == "trace" else 0)
    run_dir = root / ".runtime-cache/agentx-chunk-32768-probe/asyncep"
    if fail:
        assert json.loads((run_dir / "status.json").read_text())["status"] == "INCOMPLETE"
        # Two unmeasured warmups precede the failed first measurement.
        phases = [json.loads(line)["phase"] for line in (run_dir / "samples.jsonl").read_text().splitlines()]
        assert phases == ["warmup", "warmup"]
        assert (run_dir / "gpu-monitor.json").is_file()
    else:
        summary = json.loads((run_dir / "summary.json").read_text())["cold-prefill"]
        assert summary["independent_runs"] == 1
        assert summary["within_process_measurements"] == 2
        assert summary["value"] == 2
        assert summary["environment_qualified"] is True
        assert len(json.loads((run_dir / "cold-prefill.json").read_text())["warmup_samples"]) == 2
    assert monitors == ["asyncep-agentx-chunk-32768-probe-asyncep"]
    with pytest.raises(FileExistsError):
        runner.main()
    assert len(launched) == 1


def test_wrong_output_budget_is_not_accepted(runner):
    with pytest.raises(ValueError, match="one output"):
        runner.check_usage({"usage": {"prompt_tokens": 89016, "completion_tokens": 0}})

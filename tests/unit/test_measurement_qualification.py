"""Baseline measurement qualification: makespan, GPU environment, cohort pairing."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.common import gpu_monitor, records
from benchmarks.common.compare import compare_runs


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def row(sequence, end, latency, status="COMPLETED"):
    return {"sequence": sequence, "request_id": f"r{sequence}", "input_tokens": 100, "status": status,
            "planned_send_s": sequence, "actual_send_s": sequence, "stream_end_s": end,
            "latency_s": latency, "visible_ttft_s": None}


def test_makespan_is_last_stream_end_not_quantized_runner_exit():
    load = module("prefill_load")
    summary = load.summarize([row(0, 3.0, 3.0), row(1, 9.25, 8.25)], 2, 9.4)
    assert summary["cohort_makespan_s"] == 9.25
    assert summary["runner_exit_s"] == 9.4
    assert summary["cohort_input_tokens_s"] == 200 / 9.25
    assert summary["makespan_request"]["request_id"] == "r1"
    assert summary["latency_geomean_s"] == pytest.approx((3.0 * 8.25) ** .5)


def test_unfinished_request_extends_makespan_to_runner_exit():
    load = module("prefill_load")
    rows = [row(0, 3.0, 3.0), {"sequence": 1, "status": "DRAIN_TIMEOUT", "planned_send_s": 1,
                                "actual_send_s": 1, "input_tokens": 100}]
    assert load.summarize(rows, 2, 250.0)["cohort_makespan_s"] == 250.0


GPU_ROW = "0, GPU-a, 1980, 2619, 300.5, 50, 99, 70000, 0x{mask}"


def test_throttle_reasons_and_parsing():
    assert gpu_monitor.reasons("0x0000000000000000") == []
    assert gpu_monitor.reasons("0x5") == ["gpu_idle", "sw_power_cap"]
    assert gpu_monitor.reasons("0x1000") == ["unknown_0x1000"]
    [gpu] = gpu_monitor.parse_gpus(GPU_ROW.format(mask="0") + "\n")
    assert gpu["sm_mhz"] == 1980 and gpu["reasons"] == []
    assert gpu_monitor.parse_gpus("0, GPU-a, 345, 2619, [N/A], 40, 0, 4, 0x1")[0]["power_w"] is None
    apps = gpu_monitor.parse_apps("12, GPU-a, 78032, sglang::scheduler_DP0_TP0_EP0\n")
    assert apps == [{"pid": 12, "gpu_uuid": "GPU-a", "used_mib": 78032,
                     "process_name": "sglang::scheduler_DP0_TP0_EP0"}]
    assert gpu_monitor.parse_docker_top("PID\n12\n13\n") == {12, 13}


def sample(time_s, mask="0", apps=(), owned=()):
    return {"time_s": time_s, "gpus": gpu_monitor.parse_gpus(GPU_ROW.format(mask=mask)),
            "apps": [{"pid": pid, "gpu_uuid": "GPU-a", "used_mib": 1.0, "process_name": "p"} for pid in apps],
            "owned_pids": list(owned)}


def test_environment_qualification_rules():
    clean = gpu_monitor.summarize([sample(0, apps=[1], owned=[1]), sample(1, mask="4")], 1.0)
    assert clean["qualified"] and clean["sw_power_cap_fraction"] == .5
    foreign = gpu_monitor.summarize([sample(0, apps=[1, 2], owned=[1]), sample(1, apps=[2], owned=[1])], 1.0)
    assert foreign["problems"] == ["foreign_gpu_process"]
    assert foreign["foreign_processes"][0]["pid"] == 2 and foreign["foreign_processes"][0]["last_seen_s"] == 1
    thermal = gpu_monitor.summarize([sample(0, mask="40")], 1.0)
    assert thermal["problems"] == ["thermal_or_hardware_slowdown"]
    broken = gpu_monitor.summarize([sample(0), {"time_s": 1, "error": "x"}, sample(9)], 1.0)
    assert broken["problems"] == ["sampling_errors", "sampling_gap"]
    assert gpu_monitor.summarize([], 1.0)["problems"] == ["no_valid_samples"]


def test_monitor_skips_docker_query_without_gpu_processes(tmp_path):
    calls = []

    def run(command, **kwargs):
        calls.append(command[0] + (command[1] if command[0] == "docker" else command[1][:13]))
        output = {"--query-gpu=i": GPU_ROW.format(mask="0"), "--query-compu": ""}.get(command[1][:13], "")
        return SimpleNamespace(returncode=0, stdout=output, stderr="")

    monitor = gpu_monitor.GpuMonitor(tmp_path / "m.jsonl", container="c", interval_s=.01, run=run)
    summary = monitor.start().stop()
    assert summary["qualified"] and summary["samples"] >= 1
    assert not any(call.startswith("docker") for call in calls)
    assert len((tmp_path / "m.jsonl").read_text().splitlines()) == summary["samples"]


def cohort_run(directory, arm, repeat, latencies, *, qualified=True, request_ids=None):
    ids = request_ids or [f"r{i}" for i in range(len(latencies))]
    rows = [{**row(i, i + v, v), "request_id": ids[i]} for i, v in enumerate(latencies)]
    load = module("prefill_load")
    summary = {**load.summarize(rows, len(rows), max(r["stream_end_s"] for r in rows) + .2),
               "sender_qualified": True}
    case = {"id": "cohort", "rate": .5, "requests": len(rows), "subset_sha256": "s"}
    manifest = records.create_manifest(
        directory, root=ROOT, arm=arm, pair_id="aa", repeat_id=str(repeat),
        contract={"adapter": "prefill_open_loop", "profile": "off", "cases": [case]},
        treatment={}, command=[], environment={"gpu_inventory": "test GPU"})
    records.write_json(directory / "cohort.json", {
        "schema": "async-moe-prefill-cohort-v1", "rate": .5, "subset_sha256": "s", "summary": summary,
        "requests": rows, "gpu_monitor": {"qualified": qualified, "problems": [] if qualified else ["x"]}})
    records.write_json(directory / "metrics-before.txt", {})
    records.register_artifact(directory, manifest, "raw", directory / "metrics-before.txt")
    records.register_artifact(directory, manifest, "cohort", directory / "cohort.json")
    records.write_json(directory / "status.json", {"status": "COMPLETE"})
    return directory


@pytest.fixture
def no_sources(monkeypatch):
    monkeypatch.setattr(records, "source_snapshot", lambda *args: {})


def test_cohort_aa_comparison_uses_paired_geomean(tmp_path, no_sources):
    base = [cohort_run(tmp_path / f"a{i}", "public-a", i, [10, 20, 40]) for i in range(5)]
    cand = [cohort_run(tmp_path / f"b{i}", "public-b", i, [10.1, 19.9, 40]) for i in range(5)]
    case = compare_runs(base, cand, threshold=.03)["cases"]["cohort"]
    assert case["status"] == "WITHIN_TOLERANCE"
    assert case["metric"] == "request_latency_geomean_s"
    assert case["environment_verified"] is True


def test_dirty_environment_invalidates_comparison(tmp_path, no_sources):
    base = [cohort_run(tmp_path / f"a{i}", "public-a", i, [10, 20]) for i in range(5)]
    cand = [cohort_run(tmp_path / f"b{i}", "public-b", i, [10, 20], qualified=i != 3) for i in range(5)]
    assert compare_runs(base, cand)["cases"]["cohort"]["status"] == "INVALID_ENVIRONMENT"


def test_cohorts_must_replay_identical_requests(tmp_path, no_sources):
    base = [cohort_run(tmp_path / "a", "public-a", 0, [10, 20])]
    cand = [cohort_run(tmp_path / "b", "public-b", 0, [10, 20], request_ids=["r0", "other"])]
    with pytest.raises(ValueError, match="different requests"):
        compare_runs(base, cand)


def plan_file(tmp_path, **changes):
    plan = {"runner": "cold", "pair_id": "aa-test", "common_args": ["--global-chunk", "32768"],
            "baseline": {"label": "public-a", "args": ["--arm", "public"]},
            "candidate": {"label": "public-b", "args": ["--arm", "public"]}, **changes}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def test_driver_alternates_order_and_owns_identity(tmp_path):
    driver = module("run_paired_restarts")
    plan = driver.load_plan(plan_file(tmp_path))
    steps = driver.schedule(plan, 4, tmp_path)
    assert [s["label"] for s in steps] == ["public-a", "public-b", "public-b", "public-a"] * 2
    assert steps[2]["command"][-8:] == ["--arm-label", "public-b", "--pair-id", "aa-test",
                                        "--repeat-id", "1", "--run-id", "aa-test-1-public-b"]
    assert driver.main(["--plan", str(plan_file(tmp_path)), "--repeats", "2"]) == 0


@pytest.mark.parametrize("changes, message", [
    ({"baseline": {"label": "x", "args": ["--run-id", "y"]}}, "set by the driver"),
    ({"candidate": {"label": "public-a", "args": []}}, "labels must differ"),
    ({"runner": "cohort", "common_args": ["--rates", ".5", ".5", "--arms", "public"]}, "unique"),
    ({"allow_differences": ["contract.rate"]}, "treatment"),
])
def test_driver_rejects_ambiguous_plans(tmp_path, changes, message):
    driver = module("run_paired_restarts")
    with pytest.raises(ValueError, match=message):
        driver.load_plan(plan_file(tmp_path, **changes))


IMAGE = "sha256:image"
BASE = ["docker", "run", "-e", "A=1", "-e", "NCCL_NVLS_ENABLE=0", IMAGE, "python", "-m",
        "sglang.launch_server", "--disable-shared-experts-fusion", "--port", "30000"]


def override_args(tmp_path, *extra):
    import argparse
    overrides = module("service_overrides")
    parser = argparse.ArgumentParser()
    overrides.add_arguments(parser)
    args = parser.parse_args(list(extra))
    overrides.validate(args, parser, tmp_path)
    return overrides, args


def test_server_overrides_are_explicit_treatments(tmp_path):
    config = tmp_path / "cfg" / "deepep.json"
    config.parent.mkdir()
    config.write_text('{"normal_dispatch": {}}')
    overrides, args = override_args(tmp_path, "--deepep-config", str(config), "--shared-experts-fusion",
                                    "--set-env", "A=2", "--set-env", "B=3", "--unset-env", "NCCL_NVLS_ENABLE",
                                    "--two-batch-overlap")
    command, record = overrides.apply(BASE, args, root=tmp_path, image=IMAGE)
    assert command[:7] == ["docker", "run", "-e", "A=2", "-e", "B=3", IMAGE]
    assert "--disable-shared-experts-fusion" not in command
    assert command[-3:] == ["--enable-two-batch-overlap", "--deepep-config", "/workspace/cfg/deepep.json"]
    assert record["two_batch_overlap"] is True
    assert record["deepep_config"]["path"] == "cfg/deepep.json" and record["shared_experts_fusion"]
    assert overrides.apply(BASE, override_args(tmp_path)[1], root=tmp_path, image=IMAGE) == (BASE, {})


@pytest.mark.parametrize("extra", [["--set-env", "A"], ["--set-env", "A=1", "--unset-env", "A"],
                                   ["--deepep-config", "/etc/hosts"]])
def test_server_overrides_reject_ambiguous_input(tmp_path, extra):
    with pytest.raises(SystemExit):
        override_args(tmp_path, *extra)


def test_unsetting_absent_variable_fails(tmp_path):
    overrides, args = override_args(tmp_path, "--unset-env", "MISSING")
    with pytest.raises(ValueError, match="absent"):
        overrides.apply(BASE, args, root=tmp_path, image=IMAGE)


def test_cohort_treatment_excludes_run_specific_container_names(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    runner = module("run_prefill_rate_compare")
    image = runner.runtime.IMAGE
    one = ["docker", "run", "--name", "x-1", "-e", "K=V", image, "python"]
    two = ["docker", "run", "--name", "x-2", "-e", "K=V", image, "python"]
    assert runner.container_environment(one) == runner.container_environment(two) == {"K": "V"}


def test_tuning_arguments_require_even_sm_counts():
    tune = module("tune_deepep_normal")
    assert tune.arguments(["--run-id", "t"]).sms == [16, 20, 24, 32, 40, 48, 64]
    with pytest.raises(SystemExit):
        tune.arguments(["--run-id", "t", "--sms", "21"])


def fake_subset(tmp_path):
    items = [{"id": f"q{i}", "body": {"messages": [{"role": "user", "content": "x" * (100 + i)},
                                                   {"role": "assistant", "content": [{"type": "text", "text": "y"}]}]}}
             for i in range(10)]
    (tmp_path / "requests.json").write_text(json.dumps(items))
    return tmp_path


def fake_server(shift=0.0):
    def request(path, body):
        length = len(body["text"]) // 10
        meta = {"prompt_tokens": length}
        if body.get("return_logprob"):
            start = body["logprob_start_len"]
            meta["input_token_logprobs"] = [[-1.0 - shift * (i % 2), i, None] for i in range(start, length)]
            meta["input_top_logprobs"] = [[[-0.5, i + 1, None]] for i in range(start, length)]
            meta["output_token_logprobs"] = [[-0.1, 7, None]]
        return {"meta_info": meta}
    return request


def test_logprob_probe_detects_identity_and_drift(tmp_path):
    probe = module("logprob_probe")
    prompts = probe.build_prompts(fake_subset(tmp_path), count=4, max_chars=200)
    assert [p["id"] for p in prompts] == ["q0", "q1", "q2", "q3"]
    base = probe.collect(fake_server(), prompts, tail=5)
    assert base["prompts"][0]["logprob_start"] == base["prompts"][0]["prompt_tokens"] - 5
    same = probe.compare(base, probe.collect(fake_server(), prompts, tail=5))
    assert same["bitwise_identical"] and same["top1_agreement"] == 1
    drift = probe.compare(base, probe.collect(fake_server(.01), prompts, tail=5))
    assert not drift["bitwise_identical"] and drift["max_abs_logprob_delta"] == pytest.approx(.01)
    with pytest.raises(ValueError, match="inputs differ"):
        probe.compare(base, probe.collect(fake_server(), prompts, tail=4))


def test_treatment_prefix_allowance_never_relaxes_contract(tmp_path, no_sources):
    def run(directory, arm, repeat, rate=.5, label="x"):
        directory = cohort_run(directory, arm, repeat, [10, 20])
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["treatment"] = {"environment": {"K": label}}
        manifest["contract"]["cases"][0]["rate"] = rate
        records.write_json(directory / "manifest.json", manifest)
        return directory
    base = [run(tmp_path / "a", "a", 0)]
    cand = [run(tmp_path / "b", "b", 0, label="y")]
    with pytest.raises(ValueError, match="Undeclared"):
        compare_runs(base, cand)
    assert compare_runs(base, cand, allow=["treatment.*"])["independent_pairs"] == 1
    with pytest.raises(ValueError, match="Only exact treatment"):
        compare_runs(base, cand, allow=["contract.*"])


def test_multi_arm_rate_sweep_shares_controls_without_inflating_pairs(tmp_path, no_sources):
    driver = module('run_paired_restarts')
    plan = {'runner': 'cohort', 'pair_id': 'multi',
            'common_args': ['--rates', '.25', '.375', '.5', '--arms', 'asyncep'],
            'baseline': {'label': 'public', 'args': []},
            'candidates': [{'label': 'fixed', 'args': []}, {'label': 'adaptive', 'args': []}]}
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    plan = driver.load_plan(path)
    steps = driver.schedule(plan, 3, tmp_path)
    assert [s['label'] for s in steps] == ['public', 'fixed', 'adaptive',
                                         'fixed', 'adaptive', 'public',
                                         'adaptive', 'public', 'fixed']
    assert len(steps) == 9  # Three rates do not cause 27 starts.
    for step in steps:
        directories = {}
        for point, rate in enumerate(driver.rate_points(plan)):
            directory = cohort_run(tmp_path / step['run_id'] / f'r{point}-asyncep',
                                   step['label'], step['repeat'], [10, 20])
            raw = json.loads((directory / 'cohort.json').read_text())
            raw['rate'] = rate
            records.write_json(directory / 'cohort.json', raw)
            manifest = json.loads((directory / 'manifest.json').read_text())
            manifest['contract']['rate'] = rate
            manifest['contract']['cases'][0]['rate'] = rate
            manifest['pair_id'] += f'-r{point}'
            artifact = next(a for a in manifest['artifacts'] if a['case_id'] == 'cohort')
            artifact['sha256'] = records.digest(directory / 'cohort.json')
            records.write_json(directory / 'manifest.json', manifest)
            directories[str(rate)] = str(directory)
        step['run_directories'] = directories
        assert driver.run_directories(plan, step, tmp_path) == directories
    report = driver.compare_block_runs(plan, steps, .01)
    assert report['shared_baseline']
    assert set(report['comparisons']) == {'fixed', 'adaptive'}
    for comparisons in report['comparisons'].values():
        assert set(comparisons) == {'0.25', '0.375', '0.5'}
        for comparison in comparisons.values():
            assert comparison['independent_pairs'] == 3
            assert comparison['cases']['cohort']['status'] == 'INCONCLUSIVE'
    with pytest.raises(ValueError, match='Unmatched'):
        driver.compare_block_runs(plan, steps[:-1], .01)
    plan['candidates'][1]['args'] = ['--rates', '.5']
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='exactly once'):
        driver.load_plan(path)

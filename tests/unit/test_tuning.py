"""Tuning selection, work accounting and launch isolation with no GPU dependencies."""

import argparse
import json
import os
import random
import signal
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from async_moe.geometry import first_live_gate, remaining_rows, second_gate, slot_budget
from async_moe.hardware import visible_devices
from async_moe.profiles import PROFILES, resolve_profile
from async_moe.schedule import SlotPlanner
from benchmarks import autotune, benchmark_e2e, serving

H20 = ("NVIDIA H20", 9, 0, 78)
H100 = ("NVIDIA H100 80GB HBM3", 9, 0, 132)


def options(*args):
    parser = argparse.ArgumentParser()
    serving.add_options(parser)
    return parser.parse_args(args)


def table(path, modes, **metadata):
    doc = {"schema": 1, "profile": "h100-ep8", "modes": modes, "metadata": metadata}
    path.write_text(json.dumps(doc))
    return path


def test_profile_precedence_and_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("ASYNC_MOE_CONFIG_DIR", str(tmp_path))
    devices = [H100] * 8
    table(tmp_path / "h100-ep8.json", {"async": {"gemm_sms": 90}})
    assert resolve_profile("auto", devices).gemm_sms == 90
    assert resolve_profile("auto", devices, mode="rawopt").gemm_sms == 132
    assert resolve_profile("auto", [H20] * 8).gemm_sms == 78
    conf = table(tmp_path / "user.json", {"async": {"gemm_sms": 112, "first_rows": 128}})
    p = resolve_profile("auto", devices, config=conf, gemm_sms=96)
    assert p.gemm_sms == 96 and p.first_rows == 128 and p.first_wait_us == 64
    with pytest.raises(ValueError, match="No public"):
        resolve_profile("auto", devices, config=conf, mode="public")
    with pytest.raises(ValueError, match="h20-ep8"):
        resolve_profile("auto", [H20] * 8, config=conf)
    table(conf, {"async": {"gemm_sms": 90}}, device=list(H100))
    with pytest.raises(ValueError, match="Tuned GPU"):
        resolve_profile("auto", [("NVIDIA H100 PCIe", 9, 0, 114)] * 8, config=conf)
    with pytest.raises(ValueError, match="homogeneous"):
        resolve_profile("auto", [H100] * 7 + [("NVIDIA H100 PCIe", 9, 0, 114)])


@pytest.mark.parametrize(
    "mode,values",
    [
        ("async", {"gemm_sms": 133}),
        ("async", {"first_rows": -1}),
        ("async", {"first_tokens": 0, "second_wait": 1}),
        ("public", {"gemm_sms": 48}),
        ("public", {"comm_sms": 5}),
        ("rawopt", {"first_rows": 28289}),
        ("async", {"pdl": True}),
        ("async", {"PYTHONPATH": "/tmp"}),
        ("public", {"comm_sms": 134}),
    ],
)
def test_reject_invalid_site_parameters(tmp_path, mode, values):
    config = table(tmp_path / "x.json", {mode: values})
    with pytest.raises(ValueError):
        resolve_profile("h100-ep8", mode=mode, config=config)


@pytest.mark.parametrize("name", PROFILES)
def test_candidate_space_and_clean_public_environment(monkeypatch, name):
    monkeypatch.setenv("EP_STREAMING_FIRST_TOKENS", "10")
    monkeypatch.setenv("SGLANG_DEEPEP_V2_ASYNC_FFN", "1")
    monkeypatch.setenv("ASYNC_MOE_SECOND_WAIT", "1")
    modes = ["public", "async"] + (["rawopt"] if name.endswith("8") else [])
    c = serving.Campaign(options("--profile", name, "--dry-run"), modes)
    for mode in modes:
        choices = list(autotune.candidates(c, mode, len(modes) == 3))
        assert len(choices) == len({tuple(sorted(p.params.items())) for p in choices})
        assert all(p.params.get("gemm_sms", 0) <= p.limit for p in choices)
        _, cmd, env = c.spec(choices[0])
        assert cmd[cmd.index("--deepep-v2-mode") + 1] == "direct"
        assert int(cmd[cmd.index("--chunked-prefill-size") + 1]) == 4096 * int(name[-1])
        assert env["SGLANG_DEEPEP_V2_ASYNC_FFN"] == str(int(mode != "public"))
        if mode == "public":
            assert "EP_STREAMING_FIRST_TOKENS" not in env
            assert "ASYNC_MOE_SECOND_WAIT" not in env
            assert all(set(p.params) == {"comm_sms", "prefill_expand", "pdl"} for p in choices)
        elif name.endswith("4"):
            assert all("second_wait" not in p.params for p in choices)
        else:
            assert {(p.params["second_wait"], p.params["skip_empty"]) for p in choices} == {
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
            }


@pytest.mark.parametrize(
    "experts,counts", [(32, (768,) * 7 + (3072,)), (34, (512, 768, 896, 896, 896, 896, 1024, 3072))]
)
def test_capacity_proof_and_last_fence(experts, counts):
    cap = experts * 832
    budget = slot_budget(
        counts,
        rank=0,
        local_tokens=counts[0],
        capacity=4096,
        topk=6,
        batch_capacity=cap,
        eager=1,
        num_experts=experts,
    )
    first = first_live_gate(counts, 3072)
    assert first == 4 and budget == (3, 1)
    assert remaining_rows(counts, first, 6, experts, cap) > cap
    assert remaining_rows(counts, first, 7, experts, cap) <= cap
    assert second_gate(counts, first, budget, experts, cap) == (3, 1, 7)
    assert second_gate(counts, 7, budget, experts, cap) == budget
    assert second_gate(counts, first, budget, experts, cap - 64) == budget
    assert second_gate(counts, first, (2, 1), experts, cap) == (2, 1)
    assert second_gate(counts, first, None, experts, cap) is None
    assert second_gate((768,) * 4, first, budget, 64, 28672) == budget


def test_retuning_does_not_keep_a_noisy_first_winner(monkeypatch):
    c = serving.Campaign(options("--profile", "h20-ep4", "--dry-run"), ["public"])
    choices = list(autotune.candidates(c, "public"))[:3]
    speeds = iter([120, 110, 90, 110, 70])
    calls = []

    def run(label, profile):
        calls.append(label)
        return {"requests_s": next(speeds), "p95_s": 1.0}

    monkeypatch.setattr(c, "run", run)
    result = autotune.tune(c, "public", choices, 2)
    assert result["params"] == choices[1].params
    assert calls[-2:] == ["public-01-repeat", "public-00-repeat"]


def test_mismatch_report_and_paired_deltas():
    a = {k: 1 for k in benchmark_e2e.METRICS}
    b = a | {"fresh_tokens_s": 1.5, "requests_s": 1.2, "p95_s": 0.8}
    summary = benchmark_e2e.summarize([{"public": a, "candidate": b}], [False])
    assert not summary["fresh_work_matched"]
    assert summary["metrics"]["requests_s"]["geometric_change_pct"] == pytest.approx(20)
    assert summary["metrics"]["p95_s"]["geometric_change_pct"] == pytest.approx(-20)


SERVER = """
import sys, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class Handler(BaseHTTPRequestHandler):
    def send(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        self.send(json.loads(sys.argv[2]))
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send({"output_ids":[1], "meta_info":{
            "prompt_tokens":len(payload["input_ids"]), "cached_tokens":0,
            "dp_rank":payload["routed_dp_rank"]}})
ThreadingHTTPServer.request_queue_size = 128
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])),Handler).serve_forever()
"""


@pytest.mark.skipif(os.name != "posix", reason="POSIX serving process groups")
def test_real_controller_client_roundtrip_without_gpus(tmp_path, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    (tmp_path / "config.json").write_text("{}")
    output = tmp_path / "measure"
    args = options(
        "--model",
        str(tmp_path),
        "--port",
        str(port),
        "--workload",
        "mixed",
        "--startup-timeout",
        "12",
        "--output",
        str(output),
    )
    args.pairs, args.candidate = 1, "async"
    monkeypatch.setattr(serving, "gpu_inventory", list)
    monkeypatch.setattr(serving, "visible_devices", lambda: [H20] * 4)
    monkeypatch.setattr(serving.Campaign, "preflight", lambda *args: None)
    info = {
        "tp_size": 4,
        "ep_size": 4,
        "attn_dp_size": 4,
        "ep_num_redundant_experts": 0,
        "context_length": 163840,
        "max_total_tokens": 163840,
        "max_running_requests": 4,
        "chunked_prefill_size": 4096,
        "moe_a2a_backend": "deepep_v2",
        "deepep_v2_mode": "direct",
    }

    def spec(self, profile):
        return (
            Path("."),
            [sys.executable, "-c", SERVER, str(port), json.dumps(info)],
            os.environ.copy(),
        )

    monkeypatch.setattr(serving.Campaign, "spec", spec)
    benchmark_e2e.execute(args)
    report = json.loads((output / "report.json").read_text())
    assert report["fresh_work_matched"]
    assert report["metadata"]["freeze_gc"] and "--freeze-gc" in report["client"]
    assert report["pairs"][0]["public"]["requests"] == 32
    assert report["pairs"][0]["candidate"]["fresh_tokens_s"] > 0
    with pytest.raises(ValueError, match="ep_size"):
        serving.validate_server(info | {"ep_size": 8}, PROFILES["h20-ep4"], args)
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.parametrize("width", [32, 34])
def test_nonuniform_arrivals_drain_real_rows(width):
    rng = random.Random(976)
    cap = 832 * width
    runs = 0
    for index in range(384):
        q = tuple(rng.randint(1, 4096) if rng.random() > 0.25 else 0 for _ in range(8))
        if not any(q):
            continue
        first = first_live_gate(q, 3072)
        initial = slot_budget(
            q,
            rank=0,
            local_tokens=q[0],
            capacity=4096,
            topk=6,
            batch_capacity=cap,
            eager=1,
            num_experts=width,
        )
        budget = second_gate(q, first, initial, width, cap)
        if not budget or len(budget) != 3:
            continue
        count, _, second = budget
        order = list(range(8))
        rng.shuffle(order)
        first_seen = rng.randint(first, 8)
        second_seen = rng.randint(max(first_seen, second), 8)
        # Concentrate six experts or spread a full top-6 budget over many
        # small remainders. Either graph may already see all eight notices.
        planner = SlotPlanner(8, width, cap)
        slots = []
        for i, src in enumerate(order, 1):
            rows = (
                [q[src]] * 6 + [0] * (width - 6)
                if index % 2
                else [(q[src] * 6 + j) // width for j in range(width)]
            )
            planner.arrive(src, rows)
            if i == first_seen:
                slots.append(planner.take())
            if i == second_seen:
                slots.append(planner.take())
        slots.extend(planner.take() for _ in range(count - 2))
        assert planner.done
        assert sum(s.rows for s in slots if s) == sum(q) * 6
        assert sum(s.occupied for s in slots[2:] if s) <= remaining_rows(
            q, first, second, width, cap
        )
        runs += 1
    assert runs > 100


def test_search_to_comparison_and_workload_guard(monkeypatch, tmp_path, capsys):
    output = tmp_path / "search"
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(serving, "gpu_inventory", list)
    monkeypatch.setattr(serving, "visible_devices", lambda: [H100] * 8)
    monkeypatch.setattr(serving.Campaign, "preflight", lambda *args: None)
    calls = []

    def run(self, label, profile):
        calls.append((label, profile.params))
        if profile.mode == "public":
            hit = profile.params["comm_sms"] == 32
            policy = profile.params["prefill_expand"] == 0
        else:
            hit = profile.gemm_sms == 112
            policy = profile.params["second_wait"] == 1
        return {"requests_s": 100 + 10 * hit + policy, "p95_s": 1.0}

    monkeypatch.setattr(serving.Campaign, "run", run)
    args = options("--model", str(tmp_path), "--output", str(output))
    args.modes, args.overlap, args.finalists = ["public", "async"], True, 2
    autotune.execute(args)
    doc = json.loads(capsys.readouterr().out)
    assert doc["modes"]["public"]["comm_sms"] == 32
    assert doc["modes"]["public"]["prefill_expand"] == 0
    assert doc["modes"]["async"]["gemm_sms"] == 112
    assert doc["modes"]["async"]["second_wait"] == 1
    assert len(calls) == json.loads((output / "plan.json").read_text())["starts"]
    tuned = output / "h100-ep8.json"
    assert doc == json.loads(tuned.read_text())
    check = options("--profile", "h100-ep8", "--config", str(tuned), "--dry-run")
    check.pairs, check.candidate = 3, "async"
    benchmark_e2e.execute(check)
    report = json.loads(capsys.readouterr().out)
    assert report["configs"] == doc["modes"]
    assert report["order"] == [["public", "async"], ["async", "public"], ["public", "async"]]
    assert (
        resolve_profile("auto", [H100] * 8, config=tuned).settings()["ASYNC_MOE_SECOND_WAIT"] == "1"
    )
    with pytest.raises(ValueError, match="workload"):
        serving.Campaign(
            options(
                "--dry-run", "--profile", "h100-ep8", "--config", str(tuned), "--workload", "mixed"
            ),
            ["public", "async"],
        )


def test_peer_access_required_in_both_directions(monkeypatch):
    props = SimpleNamespace(name=H100[0], major=9, minor=0, multi_processor_count=132)
    cuda = SimpleNamespace(
        device_count=lambda: 4,
        get_device_properties=lambda rank: props,
        can_device_access_peer=lambda src, dst: (src, dst) != (3, 0),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with pytest.raises(ValueError, match="3 to 0"):
        visible_devices()
    cuda.can_device_access_peer = lambda src, dst: True
    assert visible_devices() == [H100] * 4


def test_sampling_uses_nvidia_smi_ids_only_for_assigned_gpus(monkeypatch, tmp_path):
    uid = "12345678-1234-5678-90ab-1234567890ab"
    assert serving._gpu_uuid(uid) == serving._gpu_uuid("GPU-" + uid) == "GPU-" + uid
    assert serving._gpu_uuid(None) == serving._gpu_uuid("0") == ""
    calls, signals = [], []

    def probe(cmd, **kwargs):
        assert kwargs["start_new_session"]
        calls.append(cmd)
        return SimpleNamespace(pid=123, poll=lambda: 1, wait=lambda timeout: 1)

    monkeypatch.setattr(serving.subprocess, "Popen", probe)
    monkeypatch.setattr(os, "killpg", lambda *args: signals.append(args))
    with serving.sample_clocks(tmp_path, [{"uuid": ""}]):
        assert not calls
    with serving.sample_clocks(tmp_path, [{"uuid": serving._gpu_uuid(uid)}]):
        assert len(calls) == 1 and calls[0][1] == "--id=GPU-" + uid
    assert signals == [(123, signal.SIGTERM)]


@pytest.mark.skipif(os.name != "posix", reason="POSIX sampling process groups")
def test_sampling_stops_wrapped_nvidia_smi(tmp_path, monkeypatch):
    wrapper = tmp_path / "nvidia-smi"
    wrapper.write_text(
        "#!/bin/sh\n"
        "(trap 'echo stopped; exit 0' TERM; echo started; sleep 3) &\n"
        "wait\n"
    )
    wrapper.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    log = tmp_path / "gpu.csv"

    def observed(text):
        for _ in range(100):
            if text in log.read_text():
                return True
            time.sleep(0.01)
        return False

    with serving.sample_clocks(tmp_path, [{"uuid": "GPU-example"}]):
        assert observed("started")
    assert observed("stopped")

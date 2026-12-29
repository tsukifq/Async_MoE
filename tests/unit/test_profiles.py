"""Exercise the actual launcher and scheduler without CUDA or a model."""

import json
import shlex
import sys

import pytest

from async_moe.geometry import first_live_gate, slot_budget
from async_moe.profiles import PROFILES, resolve_profile
from benchmarks import check_tokens
from integrations.sglang import launch


H20 = ("NVIDIA H20", 9, 0, 78)
H100 = ("NVIDIA H100 80GB HBM3", 9, 0, 132)


@pytest.mark.parametrize("ranks", [4, 8])
@pytest.mark.parametrize(
    "device, family, expected",
    [
        (H20, "h20", (78, 96, 3072)),
        (H100, "h100", (132, 64, 2048)),
    ],
)
def test_profile_auto_and_environment(tmp_path, ranks, device, family, expected):
    devices = [device] * ranks
    profile = resolve_profile("auto", devices)
    assert profile == resolve_profile(f"{family}-ep{ranks}", devices)
    assert (profile.gemm_sms, profile.first_wait_us, profile.first_rows) == expected
    stale = {
        "ROW_FIRST_WAIT_US": "99",
        "EP_STREAMING_ACT32_GRID": "4",
        "ASYNC_MOE_PROFILE": "other",
        "SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS": "1",
    }
    env = launch.environment("async", tmp_path, stale, profile=profile)
    assert env["ASYNC_MOE_PROFILE"] == profile.name
    assert env["EP_STREAMING_FIRST_TOKENS"] == "3072"
    assert env["SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS"] == str(expected[0])
    assert env["ROW_FIRST_WAIT_US"] == str(expected[1])
    assert env["ROW_FIRST_ROWS"] == str(expected[2])
    assert env["EP_STREAMING_BORROW_INGRESS"] == str(int(ranks == 8))
    assert env["EP_STREAMING_BATCH_EMPTY_RETURNS"] == str(int(ranks == 8))
    assert env["EP_STREAMING_ACT32_GRID"] == ("4" if ranks == 8 else "0")
    assert env["SGLANG_DEEPEP_V2_WEIGHT_AFTER_W2"] == "0"
    assert env["SGLANG_DEEPEP_V2_REPLICA_MODE"] == "off"
    if ranks == 4:
        with pytest.raises(ValueError, match="EP8"):
            launch.environment("rawopt", tmp_path, {}, profile=profile)
    else:
        replica = launch.environment("rawopt", tmp_path, env, profile=profile)
        assert replica["SGLANG_DEEPEP_V2_REPLICA_MODE"] == "rawopt"


@pytest.mark.parametrize(
    "devices",
    [
        [],
        [H20] * 2,
        [H100] * 5,
        [H100] * 3 + [H20],
        [("NVIDIA H200", 9, 0, 132)] * 4,
        [("NVIDIA H100 MIG 1g", 9, 0, 16)] * 4,
        [("NVIDIA H100", 8, 0, 132)] * 4,
    ],
)
def test_unknown_or_mixed_groups_fail_before_launch(devices):
    with pytest.raises(ValueError):
        resolve_profile("auto", devices)


def test_override_and_device_budget():
    devices = [("NVIDIA H100 PCIe", 9, 0, 114)] * 8
    assert resolve_profile("auto", devices).gemm_sms == 114
    for requested in ("h100-ep4", "h20-ep8", "unknown"):
        with pytest.raises(ValueError):
            resolve_profile(requested, devices)
    for kwargs in (
        dict(gemm_sms=115),
        dict(first_wait_us=-1),
        dict(first_tokens=1000),
        dict(first_rows=26625),
        dict(gemm_sms=0),
    ):
        with pytest.raises(ValueError):
            resolve_profile("auto", devices, **kwargs)
    tuned = resolve_profile(
        "auto", devices, gemm_sms=80, first_rows=0, first_wait_us=0, first_tokens=0
    )
    assert (tuned.gemm_sms, tuned.first_wait_us, tuned.first_rows, tuned.first_tokens) == (
        80,
        0,
        0,
        0,
    )


@pytest.mark.parametrize("name", PROFILES)
@pytest.mark.parametrize("check", [False, True])
def test_dry_run_offline(tmp_path, name, check, monkeypatch, capsys):
    moe = tmp_path / "sglang/srt/layers/moe"
    (moe / "token_dispatcher").mkdir(parents=True)
    (moe / "token_dispatcher/deepep_v2_async.py").touch()
    (moe / "deepep_row_submit.py").write_text("submit_bounded_v2")
    (tmp_path / "config.json").touch()
    monkeypatch.setattr(launch, "visible_devices", lambda: pytest.fail("Offline CUDA access"))
    argv = [
        "launch",
        "async",
        "--profile",
        name,
        "--dry-run",
        "--runtime",
        str(tmp_path),
        "--first-rows",
        "512",
        "--gemm-sms",
        "64",
    ]
    monkeypatch.setattr(sys, "argv", argv + (["--check"] if check else ["--model", str(tmp_path)]))
    launch.main()
    output = capsys.readouterr().out.splitlines()
    settings = json.loads(output[1])
    assert settings["ROW_FIRST_ROWS"] == "512"
    assert settings["SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS"] == "64"
    assert settings["ASYNC_MOE_PROFILE"] == name
    cmd = shlex.split(output[-1])
    ranks = PROFILES[name].ranks
    if check:
        assert f"--nproc-per-node={ranks}" in cmd
        return

    def value(key):
        return cmd[cmd.index("--" + key) + 1]

    assert value("tp-size") == value("ep-size") == value("attn-dp-size") == str(ranks)
    assert value("moe-a2a-backend") == "deepep_v2" and value("deepep-v2-mode") == "direct"
    assert value("ep-num-redundant-experts") == "0"
    assert int(value("chunked-prefill-size")) == 4096 * ranks
    assert value("mem-fraction-static") == ("0.995" if name == "h100-ep4" else "0.95")
    if ranks == 4:
        assert value("max-running-requests") == "4"
        assert value("context-length") == value("max-total-tokens") == "163840"
        assert float(value("swa-full-tokens-ratio")) == pytest.approx(12288 / 163840)
    else:
        assert value("context-length") == "16384" and value("max-total-tokens") == "131072"
        assert "--swa-full-tokens-ratio" not in cmd


def test_ep4_gate_and_mismatched_counts():
    assert first_live_gate([0, 0, 1024, 2048], 3072) == 3
    assert first_live_gate([0, 0, 1024, 2048], 1) == 3
    assert first_live_gate([0, 0, 0, 0], 3072) == 4
    assert first_live_gate([4096] * 4, 3072) == 1
    assert (
        slot_budget(
            [1] * 8,
            rank=0,
            local_tokens=1,
            capacity=4096,
            topk=6,
            batch_capacity=28672,
            eager=1,
            num_experts=64,
        )
        is None
    )


@pytest.mark.parametrize("ranks", [4, 8])
def test_token_probe_respects_attention_group(monkeypatch, capsys, ranks):
    def request(port, path, body=None):
        if path == "/server_info":
            return {"attn_dp_size": ranks}
        rank = body["routed_dp_rank"]
        assert 0 <= rank < ranks
        return {
            "meta_info": {
                "prompt_tokens": len(body["input_ids"]),
                "dp_rank": rank,
                "output_top_logprobs": [[(-0.3, 1), (-0.5, 2)]],
            },
            "output_ids": [1],
        }

    monkeypatch.setattr(check_tokens, "request", request)
    monkeypatch.setattr(sys, "argv", ["check_tokens"])
    check_tokens.main()
    rows = json.loads(capsys.readouterr().out)
    assert [r["rank"] for r in rows] == [i % ranks for i in range(9)]


def test_automatic_launch_validates_real_topology_and_executes(monkeypatch, tmp_path):
    moe = tmp_path / "sglang/srt/layers/moe"
    (moe / "token_dispatcher").mkdir(parents=True)
    (moe / "token_dispatcher/deepep_v2_async.py").touch()
    (moe / "deepep_row_submit.py").write_text("submit_bounded_v2")
    (moe / "librow_budget_ep4.so").touch()
    monkeypatch.setattr(launch, "visible_devices", lambda: [H100] * 4)
    started = []
    monkeypatch.setattr(launch.os, "execve", lambda *args: started.append(args))
    argv = ["launch", "async", "--runtime", str(tmp_path), "--check"]
    monkeypatch.setattr(sys, "argv", argv)
    launch.main()
    assert len(started) == 1
    _, cmd, env = started[0]
    assert "--nproc-per-node=4" in cmd
    assert env["ASYNC_MOE_PROFILE"] == "h100-ep4"
    assert env["SGLANG_DEEPEP_V2_ENABLE_PREFILL_EXPAND"] == "1"
    assert env["SGLANG_DEEPGEMM_PDL"] == "1"
    assert env["SGLANG_DEEPEP_V2_NUM_SMS"] == "0"
    assert env["SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS"] == "132"
    for mismatch in ("h100-ep8", "h20-ep4"):
        monkeypatch.setattr(sys, "argv", argv + ["--profile", mismatch])
        with pytest.raises(SystemExit):
            launch.main()
    assert len(started) == 1

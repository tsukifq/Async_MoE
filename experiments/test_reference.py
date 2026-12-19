"""Keep external baselines comparable without inheriting async settings."""

import hashlib
import json
import os
import sys
from argparse import Namespace
from importlib.machinery import EXTENSION_SUFFIXES

import pytest

from experiments import reference
from integrations.sglang.launch import command, environment


def test_reference_strips_streaming_options_and_prefers_its_own_native_root(tmp_path):
    runtime, native = tmp_path / "runtime", tmp_path / "upstream"
    parent = environment("rawopt", tmp_path / "other", {"PYTHONPATH": "previous"})
    parent["ASYNC_MOE_REBALANCE"] = "1"
    parent["ASYNC_MOE_PEER_STAGING"] = "1"
    env = reference.reference_environment(runtime, native, parent)
    assert env["PYTHONPATH"].split(os.pathsep)[:2] == [str(native), str(runtime)]
    assert env["PYTHONSAFEPATH"] == "1"
    assert env["SGLANG_DEEPEP_V2_ASYNC_FFN"] == "0"
    assert env["SGLANG_DEEPEP_V2_REFERENCE"] == "1"
    assert "SGLANG_DEEPEP_V2_REFERENCE" not in environment("async", runtime, env)
    assert env["SGLANG_DEEPEP_V2_REPLICA_MODE"] == "off"
    for key in (
        "EP_STREAMING_R2_POLICY",
        "EP_EXPERIMENTAL_STREAMING_LANES",
        "ASYNC_MOE_REBALANCE",
        "ASYNC_MOE_PEER_STAGING",
    ):
        assert key in parent and key not in env
    for key in (
        "SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK",
        "SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK",
        "SGLANG_DEEPEP_V2_WEIGHT_AFTER_W2",
        "NCCL_MAX_CTAS",
        "CUDA_DEVICE_MAX_CONNECTIONS",
    ):
        assert env[key] == parent[key]


def test_reference_flags_follow_the_same_model_command():
    args = Namespace(
        model="local",
        port=3456,
        max_requests=256,
        context=245760,
        kv_tokens=819200,
        check=False,
        layout=None,
        eplb_replicas=0,
    )
    base = command(args)
    assert reference.reference_command(args) == base
    for count in (1, 2):
        args.eplb_replicas = count
        control = base.copy()
        control[control.index("--ep-num-redundant-experts") + 1] = str(8 * count)
        control += ["--enable-eplb", "--eplb-rebalance-num-iterations", "128"]
        assert reference.reference_command(args) == control
    for bad in (True, 3, -1):
        args.eplb_replicas = bad
        with pytest.raises(ValueError):
            reference.reference_command(args)


def test_reference_requires_the_pinned_package_before_launch(tmp_path, monkeypatch, capsys):
    root = tmp_path / "tree"
    model = tmp_path / "model"
    runtime = tmp_path / "runtime"
    package = root / "deep_ep"
    entry = package / "buffers/ep.py"
    dispatcher = runtime / "sglang/srt/layers/moe/token_dispatcher/deepep_v2.py"
    manifest = tmp_path / "native/upstream.json"
    for path in (entry, dispatcher, manifest, model / "config.json"):
        path.parent.mkdir(parents=True)
        path.touch()
    (package / "__init__.py").touch()
    manifest.write_text(json.dumps({"deep_ep/buffers/ep.py": hashlib.sha256(b"").hexdigest()}))
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    command_line = [
        "reference",
        "--runtime",
        str(runtime),
        "--native",
        str(root),
        "--model",
        str(model),
        "--eplb-replicas",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", [*command_line, "--dry-run"])
    with pytest.raises(SystemExit):
        reference.main()
    assert "Rebuild" in capsys.readouterr().err
    dispatcher.write_text('flag = "SGLANG_DEEPEP_V2_REFERENCE"')
    reference.main()
    assert "--ep-num-redundant-experts 8" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", command_line)
    with pytest.raises(SystemExit):
        reference.main()
    assert "extension" in capsys.readouterr().err
    (package / ("_C" + EXTENSION_SUFFIXES[0])).touch()
    calls = []
    monkeypatch.setattr(os, "execve", lambda exe, cmd, env: calls.append((exe, cmd, env)))
    reference.main()
    assert len(calls) == 1
    assert calls[0][1][:3] == [sys.executable, "-m", "sglang.launch_server"]
    assert calls[0][2]["SGLANG_DEEPEP_V2_ASYNC_FFN"] == "0"
    entry.write_text("modified = True")
    with pytest.raises(SystemExit):
        reference.main()
    assert "SHA256" in capsys.readouterr().err
    assert len(calls) == 1

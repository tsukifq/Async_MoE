import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

from async_moe.ep8 import replica_layout
from benchmarks.agent_sessions import Sample, prompts, summarize
from integrations.sglang.launch import MODES, command, environment
from integrations.sglang.launch import main as launch
from tools import prepare


def test_sessions_reuse_their_own_prefix_and_warm_the_same_shapes():
    lengths = ((0, 64, 128), (13, 45, 23), 3, 17)
    for i in range(8):
        seq = prompts(i, *lengths)
        warm = prompts(i, *lengths, namespace=1)
        assert seq == prompts(i, *lengths)
        assert [len(x) for x in seq] == [len(x) for x in warm]
        assert warm[0][0] != seq[0][0]
        assert seq[0] == seq[1][: len(seq[0])] == seq[2][: len(seq[0])]
        assert seq[1] == seq[2][: len(seq[1])]


def test_throughput_and_latency_use_distinct_denominators():
    out = summarize([Sample(1024, 512, 0.5), Sample(600, 88, 0.35)], 0.8)
    assert out["fresh_tokens_s"] == 1280
    assert out["input_tokens"] == 1624 and out["cached_tokens"] == 600
    assert out["p50_s"] == 0.35 and out["p95_s"] == 0.5


def test_both_profiles_always_use_async_prefill(tmp_path):
    assert MODES == ("async", "rawopt")
    parent = {"SGLANG_DEEPEP_V2_ASYNC_FFN": "0", "EP_STREAMING_BORROW_INGRESS": "0"}
    replica = environment("rawopt", tmp_path, parent, primary_only=True)
    assert replica["SGLANG_DEEPEP_V2_REPLICA_MODE"] == "rawopt"
    assert replica["EP_STREAMING_R2_POLICY"] == "primary"
    plain = environment("async", tmp_path, replica)
    assert plain["SGLANG_DEEPEP_V2_REPLICA_MODE"] == "off"
    assert plain["EP_STREAMING_R2_POLICY"] == "volume"
    for profile in (plain, replica):
        assert profile["SGLANG_DEEPEP_V2_ASYNC_FFN"] == "1"
        assert profile["EP_EXPERIMENTAL_STREAMING_LANES"] == "1"
        assert profile["EP_STREAMING_BORROW_INGRESS"] == "1"
        assert profile["EP_STREAMING_FIRST_TOKENS"] == "3072"
    assert parent == {"SGLANG_DEEPEP_V2_ASYNC_FFN": "0", "EP_STREAMING_BORROW_INGRESS": "0"}
    with pytest.raises(ValueError, match="Unknown Async MoE mode"):
        environment("unknown", tmp_path, parent)


@pytest.mark.parametrize("replicas", (1, 2))
def test_launch_derives_weight_count_from_the_layout(tmp_path, replicas):
    path = tmp_path / "layout.json"
    path.write_text(json.dumps(replica_layout(replicas=replicas)))
    args = argparse.Namespace(
        check=False,
        layout=path,
        model=tmp_path,
        port=30000,
        context=4096,
        kv_tokens=16384,
        max_requests=64,
    )
    cmd = command(args)
    assert cmd[cmd.index("--ep-num-redundant-experts") + 1] == str(8 * replicas)
    args.layout = None
    cmd = command(args)
    assert cmd[cmd.index("--ep-num-redundant-experts") + 1] == "0"


def test_peer_staging_is_explicit_and_requires_a_movable_slot(tmp_path, monkeypatch, capsys):
    runtime = tmp_path / "runtime"
    moe = runtime / "sglang/srt/layers/moe"
    (moe / "token_dispatcher").mkdir(parents=True)
    for name in (
        "token_dispatcher/deepep_v2_async.py",
        "adaptive_runtime.py",
        "librow_budget_ep8.so",
    ):
        (moe / name).touch()
    (tmp_path / "config.json").write_text("{}")
    path = tmp_path / "layout.json"
    path.write_text(json.dumps(replica_layout(replicas=1)))
    args = [
        "launch",
        "rawopt",
        "--runtime",
        str(runtime),
        "--layout",
        str(path),
        "--model",
        str(tmp_path),
    ]
    envs = []
    monkeypatch.setattr("os.execve", lambda exe, cmd, env: envs.append(env))
    monkeypatch.setenv("ASYNC_MOE_PEER_STAGING", "1")
    for flags, reason in (
        (["--peer-staging"], "needs --adaptive-slots"),
        (["--adaptive-slots", "2"], "exceeds the physical slots"),
        (["--adaptive-slots", "1", "--peer-staging"], "with peer staging support"),
    ):
        monkeypatch.setattr(sys, "argv", args + flags)
        with pytest.raises(SystemExit) as exc:
            launch()
        assert exc.value.code == 2 and reason in capsys.readouterr().err
    assert not envs
    (moe / "adaptive_peer.py").touch()
    for flags in ([], ["--peer-staging"]):
        monkeypatch.setattr(sys, "argv", args + ["--adaptive-slots", "1"] + flags)
        launch()
    assert "ASYNC_MOE_PEER_STAGING" not in envs[0]
    assert envs[1]["ASYNC_MOE_PEER_STAGING"] == "1"
    assert all(env["ASYNC_MOE_BOTH"] == "0" for env in envs)


def _archive(path, name, content):
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(name)
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_offline_source_preparation(tmp_path, monkeypatch):
    a = _archive(tmp_path / "a.tar.gz", "A-a/setup.py", b"pass\n")
    b = _archive(tmp_path / "b.tar.gz", "B-b/LICENSE", b"license\n")
    monkeypatch.setattr(prepare, "ARCHIVES", (("A", "a", "a.tar.gz", a), ("B", "b", "b.tar.gz", b)))

    def add_extension(directory, dest):
        assert directory == prepare.ROOT / "native"
        assert (dest / "setup.py").read_text() == "pass\n"
        (dest / "extension.py").write_text("enabled = True\n")

    monkeypatch.setattr(prepare, "apply_hooks", add_extension)
    args = argparse.Namespace(component="native", archives=tmp_path, dest=tmp_path / "native")
    prepare.prepare(args)
    assert (args.dest / "extension.py").is_file()
    assert (args.dest / "third-party/deep_jit/LICENSE").read_text() == "license\n"
    with pytest.raises(FileExistsError):
        prepare.prepare(args)
    args.dest = tmp_path / "reference"
    args.upstream = True
    prepare.prepare(args)
    assert (args.dest / "setup.py").read_text() == "pass\n"
    assert (args.dest / "third-party/deep_jit/LICENSE").read_text() == "license\n"
    assert not (args.dest / "extension.py").exists()
    (tmp_path / "b.tar.gz").write_bytes(b"corrupt")
    args.dest = tmp_path / "corrupt"
    with pytest.raises(ValueError, match="SHA256"):
        prepare.prepare(args)
    assert not args.dest.exists()


def test_unknown_preparation_target_cannot_export_upstream(tmp_path):
    args = argparse.Namespace(component="unknown", dest=tmp_path / "out")
    with pytest.raises(ValueError, match="Unknown preparation target"):
        prepare.prepare(args)
    assert not args.dest.exists()


def test_upstream_mismatch_leaves_input_and_destination_alone(tmp_path):
    source = tmp_path / "sglang"
    anchor = source / "srt/layers/moe/token_dispatcher/deepep_v2.py"
    anchor.parent.mkdir(parents=True)
    anchor.write_text("raise RuntimeError()")
    args = argparse.Namespace(
        component="sglang", source=source, dest=tmp_path / "out", time_aware=True, sources_only=True
    )
    with pytest.raises(ValueError):
        prepare.prepare(args)
    assert not args.dest.exists()
    assert anchor.read_text() == "raise RuntimeError()"


def test_patch_targets_match_pinned_inputs():
    for folder in (
        prepare.ROOT / "native",
        prepare.SGLANG,
        prepare.SGLANG / "timing",
        prepare.SGLANG / "adaptive",
    ):
        patch = (folder / "hooks.patch").read_text().splitlines()
        old = [s.split(" a/", 1)[1] for s in patch if s.startswith("--- a/")]
        new = [s.split(" b/", 1)[1] for s in patch if s.startswith("+++ b/")]
        assert old == new
        assert sorted(old) == sorted(json.loads((folder / "upstream.json").read_text()))
        assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in new)


def test_skip_archive_path_traversal(tmp_path):
    path = tmp_path / "test.tar.gz"
    _archive(path, "A-a/../escape", b"bad")
    with pytest.raises(ValueError):
        prepare.extract(path, "A-a", tmp_path / "out")
    assert not (tmp_path / "escape").exists()


def test_suite_is_trace_free_and_uses_disjoint_cache_keys():
    from benchmarks.agent_sessions import SUITE, inputs

    first = set()
    for i, case in enumerate(SUITE):
        data = inputs(case, i, 14)
        sizes = [len(seq[-1]) for seq in data]
        assert sum(sizes) == (57344, 57344, 7168)[i]
        for step in (0, 1, 2, 100):
            other = inputs(case, i, 14, step)
            assert [len(seq[-1]) for seq in other] == sizes
            for seq in other:
                key = seq[0][0]
                assert key not in first and 0 <= key < 65536
                first.add(key)


def test_primary_only_keeps_the_same_physical_geometry(tmp_path):
    regular = environment("rawopt", tmp_path, {})
    primary = environment("rawopt", tmp_path, regular, primary_only=True)
    assert primary["EP_STREAMING_R2_POLICY"] == "primary"
    assert regular["EP_STREAMING_R2_POLICY"] == "volume"
    assert primary["SGLANG_DEEPEP_V2_REPLICA_MODE"] == "rawopt"
    with pytest.raises(ValueError):
        environment("async", tmp_path, {}, primary_only=True)


def test_compare_session_runs_requires_fair_measurements(tmp_path):
    from benchmarks.compare import compare_runs

    left, right = tmp_path / "a", tmp_path / "b"
    header = {
        "server": {"ep_size": 8},
        "workload": {"warmup": 0, "seed": 14},
        "cases": [{"name": "tiny", "sessions": 1, "turns": 1}],
    }

    def write(path, seconds, hit):
        row = {"case": "tiny", "warmup": False, **summarize([Sample(24, hit, seconds)], seconds)}
        path.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n")

    write(left, 1.25, 2)
    write(right, 1.0, 2)
    rows = list(compare_runs([left], [right]))
    assert rows[0]["median_change_pct"] == pytest.approx(25)
    assert rows[2]["median_change_pct"] == pytest.approx(-20)
    with pytest.raises(ValueError):
        list(compare_runs([left], [left]))
    write(right, 1.0, 4)
    with pytest.raises(ValueError, match="cache"):
        list(compare_runs([left], [right]))
    header["workload"]["seed"] = 99
    write(right, 1.0, 2)
    with pytest.raises(ValueError, match="Mismatched"):
        list(compare_runs([left], [right]))


def test_token_probe_keeps_each_difference_visible():
    from benchmarks.compare import compare_choices

    row = {"length": 17, "rank": 0, "token": 2, "gap": 0.3}
    other = dict(row, token=3, gap=0.4)
    assert compare_choices([row], [row])["changed"] == 0
    assert compare_choices([row], [other])["differences"][0]["candidate_gap"] == 0.4
    with pytest.raises(ValueError):
        compare_choices([row], [dict(row, rank=3)])


def test_hook_whitespace_is_a_unified_diff_context_marker():
    for directory in (
        prepare.ROOT / "native",
        prepare.SGLANG,
        prepare.SGLANG / "timing",
        prepare.SGLANG / "adaptive",
    ):
        patch = (directory / "hooks.patch").read_text()
        assert all(line == " " or line == line.rstrip() for line in patch.splitlines())


def test_probe_reports_score_changes_even_with_matching_winner():
    from benchmarks.compare import compare_choices

    a = {"length": 128, "rank": 2, "token": 5, "top": [[5, -0.5], [8, -1.0]]}
    b = dict(a, top=[[5, -0.75], [6, -1.0]])
    report = compare_choices([a], [b])
    assert report["changed"] == 0
    assert report["top_records_changed"] == 1 and report["shared_scores"] == 1
    assert report["max_abs_shared_logprob_delta"] == 0.25


def test_equal_cache_totals_cannot_hide_changed_per_request_counts(tmp_path):
    from benchmarks.compare import compare_runs

    paths = [tmp_path / "a", tmp_path / "b"]
    header = {
        "server": {"ep_size": 8},
        "workload": {"warmup": 0},
        "cases": [{"name": "two", "sessions": 2, "turns": 1}],
    }
    for path, hits in zip(paths, [(0, 7), (7, 0)]):
        row = {
            "case": "two",
            "warmup": False,
            **summarize([Sample(20, n, 0.5) for n in hits], 0.8),
            "samples": [[{"tokens": 20, "cached": n}] for n in hits],
        }
        path.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="per-request"):
        list(compare_runs(paths[:1], paths[1:]))


def test_replica_updates_require_an_explicit_selection(tmp_path):
    options = ("ASYNC_MOE_AUDIT", "ASYNC_MOE_REBALANCE", "ASYNC_MOE_PLAN_LOG", "ASYNC_MOE_BOTH")
    inherited = {k: "1" for k in options}
    for profile in MODES:
        assert not set(options).intersection(environment(profile, tmp_path, inherited))

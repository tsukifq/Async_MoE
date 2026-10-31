import argparse
import hashlib
import json

import pytest

from tools import h20_copy_submit_config as config


@pytest.fixture
def overlay(tmp_path):
    directory = tmp_path / "overlay"
    package = directory / "deps/deep_ep"
    package.mkdir(parents=True)
    (package / "_C.test.so").write_bytes(b"test fixture, not a loadable extension")
    manifest = dict(schema="h20-deepep-overlay-v1", capabilities=["get_streaming_return_ready_seq"],
                    package_sha256={"_C.test.so": hashlib.sha256((package / "_C.test.so").read_bytes()).hexdigest()})
    (directory / "build-manifest.json").write_text(json.dumps(manifest))
    return directory


def arguments(options):
    parser = argparse.ArgumentParser()
    config.add_arguments(parser)
    return parser, parser.parse_args(options)


def configured(options, cache):
    parser, args = arguments(options)
    config.validate_arguments(args, parser, "asyncep")
    command, _ = config.configure(
        ["docker", "run", "-e", "PYTHONPATH=/workspace:/runtime/deps", "-e",
         "SGLANG_DEEPEP_STREAMING_WAVE_SIZE=8", "image", "server"],
        args, arm="asyncep", cache=cache, image="image")
    return command


def test_full_wave_ab_changes_only_the_return_wait(overlay):
    options = ["--async-gemm", "--deepep-overlay", str(overlay)]
    before = configured(options, overlay.parent)
    after = configured(options + ["--inbound-return-wait"], overlay.parent)
    differences = [(a, b) for a, b in zip(before, after) if a != b]
    key = "SGLANG_DEEPEP_STREAMING_HOPPER_INBOUND_RETURN_WAIT="
    assert len(before) == len(after)
    assert differences == [(key + "0", key + "1")]
    assert "SGLANG_DEEPEP_STREAMING_WAVE_SIZE=8" in after
    assert "SGLANG_DEEPEP_STREAMING_HOPPER_SOURCE_WAVES=0" in after


@pytest.mark.parametrize("omitted", ["--async-gemm", "--deepep-overlay"])
def test_return_wait_requires_async_and_overlay(overlay, omitted):
    options = ["--inbound-return-wait"]
    if omitted != "--async-gemm":
        options.append("--async-gemm")
    if omitted != "--deepep-overlay":
        options.extend(["--deepep-overlay", str(overlay)])
    parser, args = arguments(options)
    with pytest.raises(SystemExit):
        config.validate_arguments(args, parser, "asyncep")


@pytest.mark.parametrize("flag", ["--direct-merged-x", "--merged-return"])
def test_return_wait_rejects_unqualified_layout_combinations(overlay, flag):
    parser, args = arguments(["--inbound-return-wait", "--async-gemm", "--deepep-overlay", str(overlay), flag])
    with pytest.raises(SystemExit):
        config.validate_arguments(args, parser, "asyncep")


def test_public_rejects_return_wait():
    parser, args = arguments(["--inbound-return-wait"])
    with pytest.raises(SystemExit):
        config.validate_arguments(args, parser, "public")


@pytest.mark.parametrize("options", [["--inbound-return-wait"], ["--source-wave-size", "2"]])
def test_inbound_protocol_capability_is_required(overlay, options):
    manifest_path = overlay / "build-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["capabilities"] = []
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="get_streaming_return_ready_seq"):
        configured(["--async-gemm", "--deepep-overlay", str(overlay)] + options, overlay.parent)

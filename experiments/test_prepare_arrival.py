"""Check that the EP8 controls alter only one wait and one event target."""

import ast
import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments.prepare_arrival import MODES, install_arrival


def function(path, name, namespace):
    """Run the installed function against fake CUDA handles."""
    parsed = ast.parse(path.read_text(), str(path))
    compile(parsed, str(path), "exec")
    definitions = [d for d in ast.walk(parsed) if isinstance(d, ast.FunctionDef) and d.name == name]
    assert len(definitions) == 1
    tree = ast.Module(body=definitions, type_ignores=[])
    exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102 - local integration source
    return namespace[name]


@pytest.mark.parametrize("mode", MODES)
def test_matched_controls(tmp_path, mode):
    if not shutil.which("patch"):
        pytest.skip("requires patch")
    source = Path(__file__).resolve().parents[1] / "integrations/sglang/overlay"
    shutil.copytree(source, tmp_path / "sglang")
    install_arrival(tmp_path, mode)
    moe = tmp_path / "sglang/srt/layers/moe"
    config = runpy.run_path(str(moe / "ep8_arrival.py"))
    assert config["MODE"] == mode
    native = Mock(return_value=0)
    bundle = SimpleNamespace(slots=1, arrivals=2, seq=3)
    submit = function(moe / "deepep_row_submit_ep8.py", "submit", {**config, "_submit": native})
    events = [SimpleNamespace(cuda_event=i) for i in (4, 5, 6)]
    gate = 8 if mode in ("wait-input", "wait-both") else 3
    for budget in (None, (3, 1), (7, 1)):
        submit(bundle, 3, *events, SimpleNamespace(cuda_stream=7), budget)
        native.assert_called_with(1, 2, 3, gate, 4, 5, 6, 7, *(budget or (8, 6)))
    order = function(moe / "deepep_row_token_loop.py", "_order_returns", config)
    streams = [Mock() for _ in range(8)]
    reset, completed = object(), object()
    expected = completed if mode in ("wait-return", "wait-both") else reset
    assert order(streams, reset, completed) is expected
    for stream in streams:
        stream.wait_event.assert_called_once_with(expected)
    with pytest.raises(FileExistsError):
        install_arrival(tmp_path, mode)


def test_fail_before_patching_an_unknown_mode(tmp_path):
    with pytest.raises(ValueError):
        install_arrival(tmp_path, "invalid")

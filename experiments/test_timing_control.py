"""Check the attention correction control without importing CUDA libraries."""

import ast
import runpy
import shutil
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from experiments.build import apply_patch
from experiments.replay import volume_pressure

OVERLAY = Path(__file__).resolve().parents[1] / "integrations/sglang/overlay"
ROUTER = Path("srt/layers/moe/ep8_replica_route.py")


def words(tmp_path):
    # Load the deployed code packer and regressor independently of Triton.
    tree = ast.parse((OVERLAY / ROUTER).read_text())
    tree.body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in ("_pack", "_estimate", "_words"))
        or (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_R4")
    ]
    module = tmp_path / "host_router.py"
    module.write_text(ast.unparse(tree))
    return runpy.run_path(str(module))["_words"]


def test_pressure_matches_packed_words(tmp_path):
    q = (0, 1, 255, 256, 257, 3585, 3840, 4096)
    data = volume_pressure([q], 43)
    assert data.shape == (1, 43, 8, 8)
    get_codes = words(tmp_path)
    squares = tuple(x * x for x in q)
    pairs = tuple(x * (x + 1) // 2 + x * 4096 for x in q)
    meta = (q, pairs, squares)
    for rank in range(8):
        base, no_estimate = get_codes(q, None, rank)
        adjusted, estimate = get_codes(q, meta, rank)
        assert no_estimate is None and estimate is not None
        assert base == (adjusted[0], adjusted[0])
        for receiver in range(8):
            score = 2 * ((base[0] >> (receiver * 5)) & 31)
            assert (data[0, :, rank, receiver] == score).all()
    adjusted, _ = get_codes(q, meta, 1)
    assert adjusted[0] != adjusted[1]


def test_validate_volume_inputs():
    for bad in ([], [[0] * 8], [[4097] * 8], [[1] * 7]):
        with pytest.raises(ValueError):
            volume_pressure(bad, 43)
    with pytest.raises(ValueError):
        volume_pressure([[1024] * 8], 0)


def test_estimate_patch_preserves_prediction(tmp_path):
    if not shutil.which("patch"):
        pytest.skip("requires patch")
    dest = tmp_path / "sglang" / ROUTER
    dest.parent.mkdir(parents=True)
    shutil.copyfile(OVERLAY / ROUTER, dest)
    before = dest.read_text()
    apply_patch(tmp_path, "volume-with-estimate.patch")
    after = dest.read_text()
    expected = before.replace("code = self.codes[_R4_LAYERS[layer]]", "code = self.codes[0]")
    assert after != before
    assert ast.dump(ast.parse(after)) == ast.dump(ast.parse(expected))

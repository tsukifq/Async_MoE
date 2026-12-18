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


def words(tmp_path, source=OVERLAY):
    # Load the deployed code packer and regressor independently of Triton.
    tree = ast.parse((source / ROUTER).read_text())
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


@pytest.fixture()
def pair_words(tmp_path):
    if not shutil.which("patch"):
        pytest.skip("requires patch")
    target = tmp_path / "sglang"
    (target / ROUTER).parent.mkdir(parents=True)
    shutil.copyfile(OVERLAY / ROUTER, target / ROUTER)
    # The timing patch has all the scheduler context needed here.
    # Recreate just those hunks so the CPU test needs no SGLang checkout.
    scheduler = Path("srt/managers/scheduler_components/dp_attn.py")
    patch = (OVERLAY.parent / "timing/hooks.patch").read_text()
    hunks = patch.split(f"+++ b/{scheduler}\n")[1].split("--- a/")[0]
    lines = [s[1:] for s in hunks.splitlines(keepends=True) if s.startswith((" ", "+"))]
    (target / scheduler).parent.mkdir(parents=True)
    (target / scheduler).write_text("".join(lines))
    apply_patch(tmp_path, "attention-pairs.patch")
    reduced = (target / scheduler).read_text()
    assert "moe_query_squares" not in reduced
    assert "self.global_attention_pairs = tp0_info_cpu[:, 10].tolist()" in reduced
    assert "tuple(mlp_sync_info.global_attention_pairs)" in reduced
    return words(tmp_path, target)


def test_pair_pressure_matches_exact_bounds(tmp_path, pair_words):
    q = (0, 1, 128, 256, 512, 3072, 4000, 4096)
    exact = words(tmp_path)
    for s, cross in (
        (tuple(n * n for n in q), tuple(n * 8192 for n in q)),
        (tuple((n // 2) ** 2 + (n - n // 2) ** 2 for n in q), (0,) * 8),
    ):
        pairs = tuple((a + b) // 2 + c for a, b, c in zip(q, s, cross))
        for rank in range(8):
            ref = exact(q, (q, pairs, s), rank)
            assert ref[1] is not None
            assert pair_words(q, (q, pairs), rank) == ref


def test_mixed_prefix_approximation_and_invalid_pairs(tmp_path, pair_words):
    q = (4096, 4096, 0, 0, 0, 0, 0, 0)
    # Rank zero has two chunks of 2048 queries, each with a 2048 prefix.
    # Rank one has a single 4096-query chunk and the same pair count.
    pairs = (2 * (2048 * 2048 + 2048 * 2049 // 2),) * 2 + (0,) * 6
    squares = (2 * 2048**2, 4096**2) + (0,) * 6
    ref = words(tmp_path)(q, (q, pairs, squares), 0)
    approx = pair_words(q, (q, pairs), 0)
    assert ref[1][0] < approx[1][0] == approx[1][1] == ref[1][1]
    assert ref[0][0] == approx[0][0] and ref[0][1] != approx[0][1]
    for invalid in (pairs[:-1], (1,) + pairs[1:], pairs[:-1] + (1,)):
        assert pair_words(q, (q, invalid), 0) == pair_words(q, None, 0)
    assert pair_words(q, (q, pairs, squares), 0) == pair_words(q, None, 0)

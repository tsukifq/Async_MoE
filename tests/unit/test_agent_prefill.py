"""Portable checks for the prefill library. CUDA integration uses torchrun."""

import itertools

import pytest

from async_moe import Batch, Config
from async_moe.contract import invalid_routes, validate_input


@pytest.mark.parametrize("requested", ["async", "auto"])
def test_requires_async_transport(requested):
    cfg = Config(97, 2048, 64, 4)
    caps = {"world": 4, "nvlink": 4, "arch": 9, "protocol": 1}
    assert cfg.backend_for(requested, **caps)[0] == "async"
    for key, value in (("nvlink", 2), ("arch", 10), ("protocol", 0), ("protocol", 2)):
        with pytest.raises(RuntimeError):
            cfg.backend_for(requested, **{**caps, key: value})
    with pytest.raises(RuntimeError, match="256-element"):
        Config(64, 1664, 64, 1).backend_for(requested, **caps)
    with pytest.raises(RuntimeError, match="256 local experts"):
        Config(64, 2048, 2048, 2).backend_for(requested, **caps)


def test_unknown_transport_is_rejected():
    with pytest.raises(ValueError, match="async backend"):
        Config(97, 2048, 64, 4).backend_for("other", world=4, nvlink=4, arch=9, protocol=1)


@pytest.mark.parametrize(
    "args", [(0, 2048, 64, 1), (1, 2120, 64, 1), (1, 128, 2, 3), (1, 128, 128, 33)]
)
def test_bad_config(args):
    with pytest.raises(ValueError):
        Config(*args)


def test_shared_source_token_counts():
    cfg = Config(100, 1024, 64, 2)
    assert cfg.source_rows([0, 5, 73, 100], 4, 1, 5) == (0, 10, 146, 200)
    assert cfg.source_rows(None, 4, 1, 5) is None
    for bad in (
        [0, 4, 71, 100],
        [0, 5],
        [-1, 5, 0, 1],
        [0, 5, 0, 101],
        [0, 5, 0, 1.5],
        [0, 5, 0, True],
    ):
        with pytest.raises(ValueError):
            cfg.source_rows(bad, 4, 1, 5)
    with pytest.raises(ValueError):
        cfg.local_experts(3)
    with pytest.raises(ValueError):
        Config(100, 1024, 64, 2, expert_alignment=3)


def test_bound_covers_every_small_skew_and_alignment_gap():
    # Each token visits a local expert at most once. Test all admissible
    # local histograms including single-expert hot spots and empty suffixes.
    for alignment, topk in itertools.product((1, 2, 16, 128), (1, 3, 6)):
        cfg = Config(4, 256, 8, topk, expert_alignment=alignment)
        for n in range(5):
            limit = cfg.lane_rows(2, n)
            assert limit <= cfg.lane_rows(2, 4)
            for counts in itertools.product(range(n + 1), repeat=4):
                if sum(counts) > n * topk:
                    continue
                end = 0
                for count in counts:
                    end = ((end + alignment - 1) // alignment) * alignment + count
                assert end <= limit


def test_batch_padding_and_gate_contract():
    torch = pytest.importorskip("torch")
    x = torch.full((13, 2), 2.0, dtype=torch.bfloat16)
    ends = torch.tensor([0, 2, 4, 7, 8, 9], dtype=torch.int32)
    batch = Batch(x, None, torch.arange(13) / 4, ends, 32, 0, expert_alignment=4)
    assert batch.expert_starts().tolist() == [0, 0, 4, 4, 8, 8]
    assert batch.row_experts().tolist() == [
        33,
        33,
        -1,
        -1,
        35,
        35,
        35,
        -1,
        37,
        -1,
        -1,
        -1,
        -1,
    ]
    assert batch.weight(x).dtype == torch.bfloat16
    assert torch.equal(batch.weight(x)[:, 0], torch.arange(13) / 2)
    with pytest.raises(ValueError):
        batch.weight(x[:1])


def test_route_masks_and_input_validation():
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[0, 1], [2, -1], [-1, -1]], dtype=torch.int64)
    weights = torch.ones_like(ids, dtype=torch.float32)
    assert not invalid_routes(ids, weights, 4)
    for bad in ([[0, 0]], [[-2, 2]], [[3, 4]]):
        assert invalid_routes(torch.tensor(bad), weights[:1], 4)
    assert invalid_routes(ids, weights * float("nan"), 4)
    cpu = torch.device("cpu")
    cfg = Config(3, 256, 4, 2, True)
    x = torch.empty((3, 256), dtype=torch.float8_e4m3fn)
    scales = torch.ones((3, 2))
    validate_input(cfg, (x, scales), ids, weights, cpu, ids.dtype)
    validate_input(cfg, (x[:0], scales[:0]), ids[:0], weights[:0], cpu, ids.dtype)
    for bad in (x, (x, scales[:, 0]), (x, scales.T), (x, scales.bfloat16())):
        with pytest.raises(ValueError):
            validate_input(cfg, bad, ids, weights, cpu, ids.dtype)
    with pytest.raises(ValueError):
        validate_input(cfg, (x, scales), ids.int(), weights, cpu, ids.dtype)
    with pytest.raises(ValueError):
        validate_input(Config(2, 256, 4, 2, True), (x, scales), ids, weights, cpu, ids.dtype)


def test_gate_multiplies_in_fp32_before_rounding():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(723)
    weights = torch.randn(47, generator=rng)
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.randn(65, 47, dtype=dtype, generator=rng).T
        batch = Batch(x, None, weights, torch.tensor([47]), 0, 0)
        out = batch.weight(x)
        reference = (x.float() * weights[:, None]).bfloat16().contiguous()
        assert out.is_contiguous()
        assert torch.equal(out.view(torch.int16), reference.view(torch.int16))

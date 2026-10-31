"""CPU-only policy boundaries for the opt-in grouped-layout worktree."""
import importlib.util
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[4] / ".runtime-cache/h20/group-layout-20261004/sglang/python/sglang/srt/layers/moe/deepep_streaming_config.py"
spec = importlib.util.spec_from_file_location("group_layout_config", PATH)
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)


def resolve(counts):
    return config.resolve_streaming_source_wave_size(counts, lanes=8, topk=6, local_experts=32)


def test_unknown_empty_single_and_tiny_work_preserve_full_wave():
    for counts in (None, [], [4096] * 4, [0] * 8, [4096] + [0] * 7, [16] * 8):
        assert resolve(counts) == 8


def test_large_partial_and_populated_prefills_use_different_groups():
    for active in range(2, 6):
        assert resolve([4096] * active + [0] * (8 - active)) == 2
    for active in range(6, 9):
        assert resolve([4096] * active + [0] * (8 - active)) == 4
    assert resolve([2048] * 3 + [0] * 5) == 2


def test_one_aligned_tile_boundary_and_no_local_rank_bias():
    assert resolve([2730, 2731] + [0] * 6) == 8
    assert resolve([2731, 2731] + [0] * 6) == 2
    assert resolve([0] * 6 + [2731, 2731]) == 2


@pytest.mark.parametrize("bad", [-1, 1.5, True, "4096"])
def test_reject_non_host_counts(bad):
    with pytest.raises(ValueError):
        resolve([bad] + [0] * 7)

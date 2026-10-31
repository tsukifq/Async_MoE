import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / 'third_party/sglang/python/sglang/srt/layers/moe/deepep_streaming_config.py'
spec = importlib.util.spec_from_file_location('streaming_gemm_config', PATH)
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)


def resolve(mode, counts, local=4096):
    return config.resolve_streaming_gemm_m_hint(
        mode, source_tokens=counts, local_tokens=local, lanes=8, topk=6, local_experts=32)


def test_idle_rank_uses_global_work_without_cuda_readback():
    assert resolve('auto', [4096] + [0] * 7, local=0) == 96
    assert resolve('auto', [4096] * 8) == 768
    assert resolve('auto', [4096, 2048, 0, 0, 0, 0, 0, 1]) == 145


def test_layer_fallback_and_empty_wave():
    assert resolve('auto', None, local=16) == 3
    assert resolve('auto', [16] * 4, local=16) == 3
    assert resolve('auto', [0] * 8, local=0) == 1


def test_explicit_override_and_opt_out():
    assert resolve('off', [4096] * 8) is None
    assert resolve('0', None) is None
    assert resolve('128', [4096] * 8) == 128
    for mode in ('bogus', '-3'):
        with pytest.raises(ValueError):
            resolve(mode, None)
    with pytest.raises(ValueError):
        resolve('auto', [-1] * 8)

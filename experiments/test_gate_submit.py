"""Exercise the optional Python-to-driver boundary without CUDA or SGLang."""

import ctypes as ct
import shutil
import subprocess
from importlib import util
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.prepare_gate import install_gate
from experiments.scheduling import with_second_gate

OVERLAY = Path(__file__).resolve().parents[1] / "integrations/sglang/overlay"


def test_gate_uses_only_the_proven_geometry_and_keeps_a_matched_control():
    counts = (0, 0, 0, 2048, 2048, 2048, 2048, 2048)
    assert with_second_gate(counts, 5, (4, 1), 0) == (4, 1)
    assert with_second_gate(counts, 5, (4, 1), 1) == (4, 1, 6)
    assert with_second_gate(counts, 5, (4, 1), 2) == (4, 1, 7)
    for budget in (None, (3, 1), (5, 1), (4, 2)):
        assert with_second_gate(counts, 5, budget, 1) == budget
    assert with_second_gate(counts, 6, (4, 1), 1) == (4, 1)
    with pytest.raises(ValueError):
        with_second_gate(counts, 5, (4, 1), 3)


DRIVER = r"""
#include <cstdint>
using CUresult = int;
using CUdeviceptr = uint64_t;
using CUstream = void*;
using CUgraphExec = void*;
using CUevent = void*;
constexpr int CUDA_SUCCESS=0, CUDA_ERROR_INVALID_VALUE=1;
constexpr int CU_STREAM_WAIT_VALUE_GEQ=0, CU_STREAM_WRITE_VALUE_DEFAULT=0;
extern "C" {
    unsigned log_size=0;
    int calls[128][4];
}
int record(int type, void* stream, uintptr_t obj, int value=0) {
    auto& row=calls[log_size++];
    row[0]=type; row[1]=uintptr_t(stream); row[2]=obj; row[3]=value;
    return 0;
}
int cuStreamWaitEvent(void* s, void* e, int) {return record(0,s,uintptr_t(e));}
int cuStreamWaitValue64(void* s, uintptr_t p, uint64_t v, int) {return record(1,s,p,v);}
int cuStreamWriteValue64(void* s, uintptr_t p, uint64_t v, int) {return record(2,s,p,v);}
int cuGraphLaunch(void* g, void* s) {return record(3,s,uintptr_t(g));}
int cuEventRecord(void* e, void* s) {return record(4,s,uintptr_t(e));}
"""


@pytest.fixture(scope="module")
def submitter(tmp_path_factory):
    if not all(shutil.which(cmd) for cmd in ("patch", "c++")):
        pytest.skip("requires patch and a C++17 compiler")
    tree = tmp_path_factory.mktemp("gate")
    moe = tree / "sglang/srt/layers/moe"
    moe.mkdir(parents=True)
    for name in ("deepep_row_service.py", "deepep_row_submit_ep8.py", "row_budget_ep8.cpp"):
        shutil.copyfile(OVERLAY / "srt/layers/moe" / name, moe / name)
    install_gate(tree, 1)
    for path in moe.glob("*.py"):
        compile(path.read_text(), str(path), "exec")
    (moe / "cuda.h").write_text(DRIVER)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-I.",
            "-shared",
            "-fPIC",
            "row_budget_ep8.cpp",
            "-o",
            "librow_budget_ep8.so",
        ],
        cwd=moe,
        check=True,
    )
    spec = util.spec_from_file_location("gate_submit", moe / "deepep_row_submit_ep8.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def submit(module, first, budget):
    slots = [
        SimpleNamespace(
            stream=SimpleNamespace(cuda_stream=10 + i % 2),
            raw_cuda_graph_exec=lambda i=i: 20 + i,
            cuda_event=30 + i,
        )
        for i in range(8)
    ]
    arrivals = SimpleNamespace(data_ptr=lambda: 40)
    sequence = SimpleNamespace(data_ptr=lambda: 41)
    bundle = module.LaunchBundle(slots, slots, slots, arrivals, sequence)
    count = ct.c_uint.in_dll(module._library, "log_size")
    count.value = 0
    events = [SimpleNamespace(cuda_event=i) for i in (50, 51, 52)]
    bundle.submit(first, *events, SimpleNamespace(cuda_stream=60), budget)
    calls = ((ct.c_int * 4) * 128).in_dll(module._library, "calls")
    return [tuple(row) for row in calls[: count.value]]


@pytest.mark.parametrize(
    "first,budget,waits,count",
    [
        (1, None, [1, 2, 3, 4, 5, 6, 8], 8),
        (5, (4, 1), [5, 8], 4),
        (5, (4, 1, 6), [5, 6, 8], 4),
        (5, (3, 1, 7), [5, 7, 8], 3),
        (1, (1, 0), [8], 1),
        (3, (7, 1, 4), [3, 4, 8], 7),
    ],
)
def test_waits_and_fences(submitter, first, budget, waits, count):
    actual = submit(submitter, first, budget)
    indices = [*range(count - 1), 7]
    streams = [10 + i % 2 for i in indices]
    expected = []
    tails = []
    for j, (i, stream) in enumerate(zip(indices, streams)):
        if stream not in streams[:j]:
            expected.extend((0, stream, event, 0) for event in (50, 51, 52))
        if j < len(waits):
            expected.append((1, stream, 40, waits[j]))
        if j:
            expected.append((1, stream, 41, j))
        if count < 8 and i == 7:
            expected.append((2, stream, 41, 7))
        expected.append((3, stream, 20 + i, 0))
        if stream not in streams[j + 1 :]:
            expected.append((4, stream, 30 + i, 0))
            tails.append((0, 60, 30 + i, 0))
    assert actual == expected + tails


@pytest.mark.parametrize("budget", [(2, 1, 6), (4, 0, 6), (4, 1, 5), (4, 1, 8), (8, 1, 6)])
def test_invalid_wait_cannot_submit_a_partial_schedule(submitter, budget):
    with pytest.raises(RuntimeError, match="CUresult 1"):
        submit(submitter, 5, budget)
    assert ct.c_uint.in_dll(submitter._library, "log_size").value == 0

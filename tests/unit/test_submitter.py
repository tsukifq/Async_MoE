"""Exercise both native graph submitters using a recording CUDA driver stub."""

import ctypes as ct
import importlib.util
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

MOE = Path(__file__).resolve().parents[2] / "integrations/sglang/overlay/srt/layers/moe"

DRIVER = r"""
#include <cstdint>
using CUdeviceptr = uint64_t;
using CUresult = int;
using CUstream = void*;
using CUgraphExec = void*;
using CUevent = void*;
constexpr int CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1;
constexpr int CU_STREAM_WAIT_VALUE_GEQ = 0, CU_STREAM_WRITE_VALUE_DEFAULT = 0;
extern "C" {
unsigned launched[8], threshold[8], seq[8], used, final_seq, completed, joined;
CUresult cuStreamWaitValue64(CUstream, CUdeviceptr ptr, uint64_t value, unsigned) {
    (ptr == 100 ? threshold : seq)[used] = value;
    return 0;
}
CUresult cuStreamWriteValue64(CUstream, CUdeviceptr, uint64_t value, unsigned) {
    final_seq = value;
    return 0;
}
CUresult cuStreamWaitEvent(CUstream stream, CUevent, unsigned) {
    if (uintptr_t(stream) == 99) ++joined;
    return 0;
}
CUresult cuGraphLaunch(CUgraphExec graph, CUstream) {
    launched[used++] = uintptr_t(graph);
    return 0;
}
CUresult cuEventRecord(CUevent, CUstream) { ++completed; return 0; }
}
"""


@pytest.mark.parametrize("ranks", [4, 8])
def test_full_and_short_graph_sequences(tmp_path, ranks):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 compiler required for native submitter tests")
    (tmp_path / "cuda.h").write_text(DRIVER)
    library = tmp_path / f"librow_budget_ep{ranks}.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{tmp_path}",
            f"-DASYNC_MOE_RANKS={ranks}",
            str(MOE / "row_budget.cpp"),
            "-o",
            str(library),
        ],
        check=True,
    )
    module = shutil.copy(MOE / "deepep_row_submit.py", tmp_path)
    spec = importlib.util.spec_from_file_location("submit", module)
    submit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(submit)
    native = ct.CDLL(str(library))
    contexts = [
        SimpleNamespace(stream=SimpleNamespace(cuda_stream=i % 2 + 1)) for i in range(ranks)
    ]
    graphs = [SimpleNamespace(raw_cuda_graph_exec=lambda i=i: 10 + i) for i in range(ranks)]
    events = [SimpleNamespace(cuda_event=20 + i) for i in range(ranks)]
    bundle = submit.LaunchBundle(
        contexts,
        graphs,
        events,
        SimpleNamespace(data_ptr=lambda: 100),
        SimpleNamespace(data_ptr=lambda: 200),
    )
    completion = SimpleNamespace(cuda_stream=99)

    def word(name):
        return ct.c_uint.in_dll(native, name)

    def array(name):
        return (ct.c_uint * 8).in_dll(native, name)

    def run(budget):
        for key in ("used", "final_seq", "completed", "joined"):
            word(key).value = 0
        for key in ("launched", "threshold", "seq"):
            array(key)[:] = [0] * 8
        bundle.submit(2, events[0], events[1], None, completion, budget)

    for budget in [None, *[(count, 1) for count in range(2, ranks)]]:
        run(budget)
        count, eager = budget or (ranks, ranks - 2)
        assert word("used").value == count
        assert array("launched")[:count] == [*range(10, 10 + count - 1), 9 + ranks]
        assert array("seq")[:count] == list(range(count))
        assert array("threshold")[:count] == [2, *range(2, eager + 1), ranks] + [0] * (
            count - eager - 1
        )
        assert word("final_seq").value == (ranks - 1 if budget else 0)
        assert word("completed").value == word("joined").value == 2

    for bad in [(ranks + 1, 1), (ranks, ranks - 1), (1, 1), (2, -1)]:
        with pytest.raises(ValueError):
            run(bad)
        assert word("used").value == 0

    if ranks == 8:
        run((3, 1, 7))
        assert array("launched")[:3] == [10, 11, 17]
        assert array("threshold")[:3] == [2, 7, 8]
        assert array("seq")[:3] == [0, 1, 2]
        assert word("final_seq").value == 7
    for bad in [(2, 1, 3), (3, 1, 2), (ranks, 1, 3), (3, 1, ranks), (3, 2, 3)]:
        with pytest.raises(ValueError):
            run(bad)
        assert word("used").value == 0

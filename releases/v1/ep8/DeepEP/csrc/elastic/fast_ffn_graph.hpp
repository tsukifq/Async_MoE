#pragma once
#include <cuda.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace deep_ep::elastic {
class FastFfnGraph {
    CUgraphExec exec_ = nullptr;
    static void check(CUresult status) {
        if (status != CUDA_SUCCESS) {
            const char* reason = nullptr;
            cuGetErrorString(status, &reason);
            throw std::runtime_error(std::string("FFN graph: ") + (reason ? reason : "unknown CUDA error"));
        }
    }
public:
    FastFfnGraph(uint64_t arrivals, const std::vector<uint64_t>& slots) {
        if (!arrivals || slots.size() != 4) throw std::invalid_argument("EP4 requires four slot graphs");
        CUcontext ctx;
        check(cuCtxGetCurrent(&ctx));
        CUgraph graph;
        check(cuGraphCreate(&graph, 0));
        try {
            CUgraphNode prev = nullptr;
            for (size_t i = 0; i < slots.size(); ++i) {
                CUstreamBatchMemOpParams op{};
                op.waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
                op.waitValue.address = arrivals;
                op.waitValue.value64 = i + 1;
                op.waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
                CUDA_BATCH_MEM_OP_NODE_PARAMS batch{};
                batch.ctx = ctx;
                batch.count = 1;
                batch.paramArray = &op;
                CUgraphNode wait;
                check(cuGraphAddBatchMemOpNode(&wait, graph, prev ? &prev : nullptr, prev ? 1 : 0, &batch));
                check(cuGraphAddChildGraphNode(&prev, graph, &wait, 1, reinterpret_cast<CUgraph>(slots[i])));
            }
            check(cuGraphInstantiateWithFlags(&exec_, graph, 0));
        } catch (...) {
            cuGraphDestroy(graph);
            throw;
        }
        cuGraphDestroy(graph);
    }
    FastFfnGraph(const FastFfnGraph&) = delete;
    ~FastFfnGraph() { if (exec_) cuGraphExecDestroy(exec_); }
    void launch(uint64_t stream) { check(cuGraphLaunch(exec_, reinterpret_cast<CUstream>(stream))); }
};
}

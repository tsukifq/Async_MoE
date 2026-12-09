#include <sgl_kernel/tensor.h>
#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <cstdint>
#include <stdexcept>

namespace async_row_graph {

inline void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void set_task(cudaGraphConditionalHandle handle, const int* psum_last, const int* error) {
  if (threadIdx.x == 0) cudaGraphSetConditional(handle, *psum_last > 0 && *error == 0);
}

__device__ __forceinline__ uint64_t acquire_tag(const uint64_t* ptr) {
  uint64_t value;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr));
  return value;
}

__global__ void set_repeat(cudaGraphConditionalHandle handle, const int* eos, const int* error,
                           const uint64_t* generation, const uint64_t* ready,
                           const int* counts, int* returned, int ready_stride, int count_stride) {
  if (threadIdx.x == 0) {
    bool repeat = *eos == 0;
    if (!repeat && returned != nullptr && *error == 0) {
      const auto gen = *generation;
      for (int s = 0; s < 8; ++s) {
        if (acquire_tag(ready + s * ready_stride) != gen) { repeat = true; break; }
        const int expected = counts[s * count_stride];
        const int done = atomicAdd(returned + s, 0);
        if (done != (expected == 0 ? -1 : expected)) { repeat = true; break; }
      }
    }
    cudaGraphSetConditional(handle, repeat && *error == 0);
  }
}

struct Owner {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
};

struct Loop {
  static int64_t create(int64_t plan_graph, int64_t ffn_graph, int64_t retire_graph,
                        tvm::ffi::TensorView psum, tvm::ffi::TensorView eos,
                        tvm::ffi::TensorView error) {
    return build(plan_graph, ffn_graph, retire_graph, 0, psum, eos, error,
                 nullptr, nullptr, nullptr, nullptr, 0, 0);
  }

  static int64_t create_overlap(int64_t plan_graph, int64_t ffn_graph, int64_t retire_graph,
                               int64_t return_graph, tvm::ffi::TensorView psum,
                               tvm::ffi::TensorView eos, tvm::ffi::TensorView error,
                               tvm::ffi::TensorView generation, tvm::ffi::TensorView ready,
                               tvm::ffi::TensorView counts, tvm::ffi::TensorView returned,
                               int64_t ready_stride, int64_t count_stride,
                               bool return_after_retire) {
    return build(plan_graph, ffn_graph, retire_graph, return_graph, psum, eos, error,
                 static_cast<uint64_t*>(generation.data_ptr()), static_cast<uint64_t*>(ready.data_ptr()),
                 static_cast<int*>(counts.data_ptr()), static_cast<int*>(returned.data_ptr()),
                 ready_stride, count_stride, return_after_retire);
  }

  static int64_t build(int64_t plan_graph, int64_t ffn_graph, int64_t retire_graph,
                       int64_t return_graph, tvm::ffi::TensorView psum,
                       tvm::ffi::TensorView eos, tvm::ffi::TensorView error,
                       const uint64_t* generation, const uint64_t* ready,
                       const int* counts, int* returned, int ready_stride, int count_stride,
                       bool return_after_retire = false) {
    if (psum.ndim() != 1 || eos.numel() != 1 || error.numel() != 1)
      throw std::runtime_error("invalid conditional graph control shape");
    auto owner = new Owner{};
    try {
      check(cudaGraphCreate(&owner->graph, 0));
      cudaGraphConditionalHandle repeat, task;
      check(cudaGraphConditionalHandleCreate(&repeat, owner->graph, 1, cudaGraphCondAssignDefault));
      check(cudaGraphConditionalHandleCreate(&task, owner->graph, 0, cudaGraphCondAssignDefault));
      cudaGraphNodeParams params{};
      params.type = cudaGraphNodeTypeConditional;
      params.conditional.handle = repeat;
      params.conditional.type = cudaGraphCondTypeWhile;
      params.conditional.size = 1;
      cudaGraphNode_t loop;
      check(cudaGraphAddNode(&loop, owner->graph, nullptr, nullptr, 0, &params));
      auto body = params.conditional.phGraph_out[0];
      cudaGraphNode_t plan;
      check(cudaGraphAddChildGraphNode(&plan, body, nullptr, 0, reinterpret_cast<cudaGraph_t>(plan_graph)));

      auto psum_last = static_cast<int*>(psum.data_ptr()) + psum.numel() - 1;
      auto error_ptr = static_cast<int*>(error.data_ptr());
      auto eos_ptr = static_cast<int*>(eos.data_ptr());
      void* args_task[] = {&task, &psum_last, &error_ptr};
      cudaKernelNodeParams kernel{};
      kernel.func = reinterpret_cast<void*>(set_task);
      kernel.gridDim = dim3(1); kernel.blockDim = dim3(1);
      kernel.kernelParams = args_task;
      cudaGraphNode_t choose;
      check(cudaGraphAddKernelNode(&choose, body, &plan, 1, &kernel));
      params = {};
      params.type = cudaGraphNodeTypeConditional;
      params.conditional.handle = task;
      params.conditional.type = cudaGraphCondTypeIf;
      params.conditional.size = 1;
      cudaGraphNode_t compute;
      check(cudaGraphAddNode(&compute, body, &choose, nullptr, 1, &params));
      cudaGraphNode_t ffn;
      check(cudaGraphAddChildGraphNode(&ffn, params.conditional.phGraph_out[0], nullptr, 0,
                                      reinterpret_cast<cudaGraph_t>(ffn_graph)));
      cudaGraphNode_t retire;
      check(cudaGraphAddChildGraphNode(&retire, body, &compute, 1,
                                      reinterpret_cast<cudaGraph_t>(retire_graph)));
      cudaGraphNode_t dependencies[2] = {retire, nullptr};
      size_t dependency_count = 1;
      if (return_graph != 0) {
        // Optional batch-local sequencing avoids FFN/return contention.
        // Current completed rows still return before the next FFN batch;
        // the independent source reducer may consume them immediately.
        check(cudaGraphAddChildGraphNode(&dependencies[1], body,
                                        return_after_retire ? &retire : nullptr,
                                        return_after_retire ? 1 : 0,
                                        reinterpret_cast<cudaGraph_t>(return_graph)));
        dependency_count = 2;
      }
      void* args_repeat[] = {&repeat, &eos_ptr, &error_ptr, &generation, &ready, &counts,
                            &returned, &ready_stride, &count_stride};
      kernel.func = reinterpret_cast<void*>(set_repeat);
      kernel.kernelParams = args_repeat;
      cudaGraphNode_t next;
      check(cudaGraphAddKernelNode(&next, body, dependencies, dependency_count, &kernel));
      check(cudaGraphInstantiateWithFlags(&owner->exec, owner->graph, 0));
      return reinterpret_cast<int64_t>(owner);
    } catch (...) {
      if (owner->graph) cudaGraphDestroy(owner->graph);
      delete owner;
      throw;
    }
  }

  static void launch(int64_t value, int64_t stream) {
    auto* owner = reinterpret_cast<Owner*>(value);
    if (!owner || !owner->exec) throw std::runtime_error("conditional graph destroyed");
    check(cudaGraphLaunch(owner->exec, reinterpret_cast<cudaStream_t>(stream)));
  }

  static void destroy(int64_t value) {
    auto* owner = reinterpret_cast<Owner*>(value);
    if (!owner) return;
    check(cudaGraphExecDestroy(owner->exec));
    check(cudaGraphDestroy(owner->graph));
    delete owner;
  }
};

} // namespace async_row_graph

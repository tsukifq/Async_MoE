#pragma once

#include "row_event_scheduler.cuh"

namespace async_row_graph {

// The planner/FFN/scatter/retire chain has no native return reader. A source's
// release-qualified done tag, published by retire after its last scatter,
// wakes that source's existing independent return stream instead.
__global__ void source_compute_repeat(cudaGraphConditionalHandle handle,
                                      const int* psum_last, const int* eos,
                                      const int* error, const uint64_t* generation,
                                      const uint64_t* source_done,
                                      const int* final_allowed, uint64_t* epoch_done) {
  if (threadIdx.x == 0) {
    if (*error != 0) asm volatile("trap;");
    const bool work = *psum_last > 0;
    if (*final_allowed && !work) {
      const auto gen = *generation;
      bool complete = *eos != 0;
      for (int s = 0; s < 8; ++s)
        complete = complete && acquire_tag(source_done + s) == gen;
      if (!complete) asm volatile("trap;");
      asm volatile("st.release.sys.global.u64 [%0], %1;" ::
                   "l"(epoch_done), "l"(gen) : "memory");
    }
    // There is no polling for return/ACK or for a future ingress inside a root.
    cudaGraphSetConditional(handle, work);
  }
}

struct SourceComputeLoop {
  static int64_t create(int64_t plan_graph, int64_t ffn_graph, int64_t retire_graph,
                        tvm::ffi::TensorView psum, tvm::ffi::TensorView eos,
                        tvm::ffi::TensorView error, tvm::ffi::TensorView generation,
                        tvm::ffi::TensorView source_done,
                        tvm::ffi::TensorView wake_return,
                        tvm::ffi::TensorView final_allowed,
                        tvm::ffi::TensorView epoch_done, int64_t notice_address) {
    if (psum.ndim() != 1 || psum.numel() != 32 || eos.numel() != 1 ||
        error.numel() != 1 || generation.numel() != 1 || source_done.numel() != 8 ||
        wake_return.numel() != 1 || final_allowed.numel() != 1 ||
        epoch_done.numel() != 1 || !notice_address)
      throw std::runtime_error("source-parallel return requires coalesced event controls");
    auto owner = new Owner{};
    try {
      check(cudaGraphCreate(&owner->graph, 0));
      cudaGraphConditionalHandle repeat, task;
      check(cudaGraphConditionalHandleCreate(&repeat, owner->graph, 0, cudaGraphCondAssignDefault));
      check(cudaGraphConditionalHandleCreate(&task, owner->graph, 0, cudaGraphCondAssignDefault));
      auto* notices = reinterpret_cast<uint64_t*>(notice_address);
      auto wake_ptr = static_cast<int*>(wake_return.data_ptr());
      auto final_ptr = static_cast<int*>(final_allowed.data_ptr());
      auto error_ptr = static_cast<int*>(error.data_ptr());
      void* entry_args[] = {&repeat, &wake_ptr, &final_ptr, &notices, &error_ptr};
      cudaKernelNodeParams kernel{};
      kernel.func = reinterpret_cast<void*>(event_claim_notices);
      kernel.gridDim = dim3(1); kernel.blockDim = dim3(1);
      kernel.kernelParams = entry_args;
      cudaGraphNode_t entry;
      check(cudaGraphAddKernelNode(&entry, owner->graph, nullptr, 0, &kernel));
      cudaGraphNodeParams params{};
      params.type = cudaGraphNodeTypeConditional;
      params.conditional.handle = repeat;
      params.conditional.type = cudaGraphCondTypeWhile;
      params.conditional.size = 1;
      cudaGraphNode_t loop;
      check(cudaGraphAddNode(&loop, owner->graph, &entry, nullptr, 1, &params));
      const auto body = params.conditional.phGraph_out[0];
      cudaGraphNode_t plan;
      check(cudaGraphAddChildGraphNode(&plan, body, nullptr, 0,
                                      reinterpret_cast<cudaGraph_t>(plan_graph)));
      auto psum_last = static_cast<int*>(psum.data_ptr()) + 31;
      void* choose_args[] = {&task, &psum_last, &error_ptr};
      kernel.func = reinterpret_cast<void*>(set_task);
      kernel.kernelParams = choose_args;
      cudaGraphNode_t choose;
      check(cudaGraphAddKernelNode(&choose, body, &plan, 1, &kernel));
      params = {};
      params.type = cudaGraphNodeTypeConditional;
      params.conditional.handle = task;
      params.conditional.type = cudaGraphCondTypeIf;
      params.conditional.size = 1;
      cudaGraphNode_t compute, ffn;
      check(cudaGraphAddNode(&compute, body, &choose, nullptr, 1, &params));
      check(cudaGraphAddChildGraphNode(&ffn, params.conditional.phGraph_out[0], nullptr, 0,
                                      reinterpret_cast<cudaGraph_t>(ffn_graph)));
      cudaGraphNode_t retire;
      check(cudaGraphAddChildGraphNode(&retire, body, &compute, 1,
                                      reinterpret_cast<cudaGraph_t>(retire_graph)));
      auto eos_ptr = static_cast<int*>(eos.data_ptr());
      auto gen_ptr = static_cast<uint64_t*>(generation.data_ptr());
      auto source_ptr = static_cast<uint64_t*>(source_done.data_ptr());
      auto done_ptr = static_cast<uint64_t*>(epoch_done.data_ptr());
      void* repeat_args[] = {&repeat, &psum_last, &eos_ptr, &error_ptr,
                            &gen_ptr, &source_ptr, &final_ptr, &done_ptr};
      kernel.func = reinterpret_cast<void*>(source_compute_repeat);
      kernel.kernelParams = repeat_args;
      cudaGraphNode_t next;
      check(cudaGraphAddKernelNode(&next, body, &retire, 1, &kernel));
      check(cudaGraphInstantiateWithFlags(&owner->exec, owner->graph, 0));
      return reinterpret_cast<int64_t>(owner);
    } catch (...) {
      if (owner->graph) cudaGraphDestroy(owner->graph);
      delete owner;
      throw;
    }
  }

  static void publish_certificate(tvm::ffi::TensorView certificate,
                                   int64_t generation, int64_t stream) {
    if (certificate.numel() != 1 || generation <= 0)
      throw std::runtime_error("one source return certificate is required");
    driver_check(cuStreamWriteValue64(reinterpret_cast<CUstream>(stream),
        reinterpret_cast<CUdeviceptr>(certificate.data_ptr()), generation, 0));
  }
};

}  // namespace async_row_graph

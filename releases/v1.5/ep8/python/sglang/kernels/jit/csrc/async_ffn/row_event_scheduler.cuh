#pragma once

#include "row_conditional_graph.cuh"
#include <deep_ep/async_moe/streaming.cuh>
#include <cuda.h>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <string>

namespace async_row_graph {

inline void driver_check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char* text = nullptr;
    cuGetErrorString(status, &text);
    throw std::runtime_error(text ? text : "CUDA stream notification failed");
  }
}

// GPU waits are stream memory operations. These helpers do bounded work and
// exit; no helper waits for another source, a future generation, or a CPU.
__device__ inline void publish_host_stamp(uint64_t* pointer, uint64_t generation) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::
               "l"(pointer), "l"(generation) : "memory");
}

__global__ void event_reset_notices(uint64_t* notices) {
  if (threadIdx.x == 0) *notices = 0;
}

__global__ void event_reset_coalesced_notices(uint64_t* notices) {
  if (threadIdx.x == 0) notices[0] = notices[1] = 0;
}

// Each finite root is still prequeued behind its hardware notice wait. Claim
// every notice already visible when the root runs; later duplicate wakeups
// skip the entire WHILE body, without polling or a future CPU producer.
__global__ void event_claim_notices(cudaGraphConditionalHandle repeat,
                                    int* wake_return, int* final_allowed,
                                    uint64_t* notices, const int* error) {
  if (threadIdx.x == 0) {
    const auto observed = atomicAdd_system(
        reinterpret_cast<unsigned long long*>(notices), 0ull);
    const auto claimed = notices[1];  // Only this FIFO work stream writes it.
    if (*error != 0 || observed == 0 || observed < claimed || observed > 16)
      asm volatile("trap;");
    const bool fresh = observed > claimed;
    if (fresh) notices[1] = observed;
    *wake_return = fresh;
    *final_allowed = observed == 16;
    cudaGraphSetConditional(repeat, fresh);
  }
}

__global__ void event_publish_notice(uint64_t* notices, uint64_t* stamp,
                                     uint64_t generation) {
  if (threadIdx.x == 0) {
    atomicAdd_system(reinterpret_cast<unsigned long long*>(notices), 1ull);
    publish_host_stamp(stamp, generation);
  }
}

__global__ void event_start_wave(int* wake_return, int* final_allowed, bool final,
                                 uint64_t* started, uint64_t generation) {
  if (threadIdx.x == 0) {
    *wake_return = 1;
    *final_allowed = final;
    publish_host_stamp(started, generation);
  }
}

__global__ void event_end_wave(uint64_t* finished, uint64_t generation) {
  if (threadIdx.x == 0) publish_host_stamp(finished, generation);
}

__global__ void event_choose_return(cudaGraphConditionalHandle handle,
                                    const int* psum_last, int* wake_return,
                                    const int* error) {
  if (threadIdx.x == 0) {
    cudaGraphSetConditional(handle, *error == 0 && (*psum_last > 0 || *wake_return != 0));
    *wake_return = 0;
  }
}

__global__ void event_repeat(cudaGraphConditionalHandle handle, const int* psum_last,
                             const int* eos, const int* error, const uint64_t* generation,
                             const uint64_t* ready, const int* counts, int* returned,
                             int ready_stride, int count_stride,
                             const int* final_allowed, uint64_t* epoch_done) {
  if (threadIdx.x == 0) {
    if (*error != 0) asm volatile("trap;");
    const bool work = *psum_last > 0;
    if (*final_allowed && !work) {
      bool complete = *eos != 0;
      const auto gen = *generation;
      for (int s = 0; s < 8; ++s) {
        const int expected = counts[s * count_stride];
        complete = complete && acquire_tag(ready + s * ready_stride) == gen &&
                   atomicAdd(returned + s, 0) == (expected == 0 ? -1 : expected);
      }
      // All ingress and previous-ACK callbacks have arrived. There is no
      // future same-epoch producer to wait for: an incomplete final wave is
      // a protocol error, never a reason to turn the graph into an idle poll.
      if (!complete) asm volatile("trap;");
      asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(epoch_done), "l"(gen) : "memory");
    }
    // Replan only after actual FFN work. A no-work iteration always exits;
    // another ingress/ACK notification is required for another root launch.
    cudaGraphSetConditional(handle, work);
  }
}

struct EventLoop {
  static int64_t create(int64_t plan_graph, int64_t ffn_graph, int64_t retire_graph,
                        int64_t return_graph, tvm::ffi::TensorView psum,
                        tvm::ffi::TensorView eos, tvm::ffi::TensorView error,
                        tvm::ffi::TensorView generation, tvm::ffi::TensorView ready,
                        tvm::ffi::TensorView counts, tvm::ffi::TensorView returned,
                        int64_t ready_stride, int64_t count_stride,
                        tvm::ffi::TensorView wake_return,
                        tvm::ffi::TensorView final_allowed,
                        tvm::ffi::TensorView epoch_done, int64_t notice_address) {
    if (psum.ndim() != 1 || psum.numel() != 32 || eos.numel() != 1 ||
        error.numel() != 1 || wake_return.numel() != 1 || final_allowed.numel() != 1 ||
        epoch_done.numel() != 1 || !return_graph)
      throw std::runtime_error("invalid event row graph controls");
    auto owner = new Owner{};
    try {
      check(cudaGraphCreate(&owner->graph, 0));
      cudaGraphConditionalHandle repeat, task, send;
      check(cudaGraphConditionalHandleCreate(&repeat, owner->graph, notice_address ? 0 : 1,
                                             cudaGraphCondAssignDefault));
      check(cudaGraphConditionalHandleCreate(&task, owner->graph, 0, cudaGraphCondAssignDefault));
      check(cudaGraphConditionalHandleCreate(&send, owner->graph, 0, cudaGraphCondAssignDefault));
      auto* notices = reinterpret_cast<uint64_t*>(notice_address);
      auto wake_ptr = static_cast<int*>(wake_return.data_ptr());
      auto final_ptr = static_cast<int*>(final_allowed.data_ptr());
      auto error_ptr = static_cast<int*>(error.data_ptr());
      cudaGraphNode_t entry = nullptr;
      if (notices) {
        void* entry_args[] = {&repeat, &wake_ptr, &final_ptr, &notices, &error_ptr};
        cudaKernelNodeParams entry_kernel{};
        entry_kernel.func = reinterpret_cast<void*>(event_claim_notices);
        entry_kernel.gridDim = dim3(1); entry_kernel.blockDim = dim3(1);
        entry_kernel.kernelParams = entry_args;
        check(cudaGraphAddKernelNode(&entry, owner->graph, nullptr, 0, &entry_kernel));
      }
      cudaGraphNodeParams params{};
      params.type = cudaGraphNodeTypeConditional;
      params.conditional.handle = repeat;
      params.conditional.type = cudaGraphCondTypeWhile;
      params.conditional.size = 1;
      cudaGraphNode_t loop;
      check(cudaGraphAddNode(&loop, owner->graph, entry ? &entry : nullptr, nullptr,
                            entry ? 1 : 0, &params));
      const auto body = params.conditional.phGraph_out[0];
      cudaGraphNode_t plan;
      check(cudaGraphAddChildGraphNode(&plan, body, nullptr, 0, reinterpret_cast<cudaGraph_t>(plan_graph)));
      auto psum_last = static_cast<int*>(psum.data_ptr()) + psum.numel() - 1;
      auto eos_ptr = static_cast<int*>(eos.data_ptr());
      auto done_ptr = static_cast<uint64_t*>(epoch_done.data_ptr());
      auto gen_ptr = static_cast<uint64_t*>(generation.data_ptr());
      auto ready_ptr = static_cast<uint64_t*>(ready.data_ptr());
      auto counts_ptr = static_cast<int*>(counts.data_ptr());
      auto returned_ptr = static_cast<int*>(returned.data_ptr());
      int rstride = ready_stride, cstride = count_stride;
      void* task_args[] = {&task, &psum_last, &error_ptr};
      cudaKernelNodeParams kernel{};
      kernel.func = reinterpret_cast<void*>(set_task);
      kernel.gridDim = dim3(1); kernel.blockDim = dim3(1);
      kernel.kernelParams = task_args;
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
      void* send_args[] = {&send, &psum_last, &wake_ptr, &error_ptr};
      kernel.func = reinterpret_cast<void*>(event_choose_return);
      kernel.kernelParams = send_args;
      cudaGraphNode_t choose_send;
      check(cudaGraphAddKernelNode(&choose_send, body, &retire, 1, &kernel));
      params = {};
      params.type = cudaGraphNodeTypeConditional;
      params.conditional.handle = send;
      params.conditional.type = cudaGraphCondTypeIf;
      params.conditional.size = 1;
      cudaGraphNode_t send_if, send_child;
      check(cudaGraphAddNode(&send_if, body, &choose_send, nullptr, 1, &params));
      check(cudaGraphAddChildGraphNode(&send_child, params.conditional.phGraph_out[0], nullptr, 0,
                                      reinterpret_cast<cudaGraph_t>(return_graph)));
      void* repeat_args[] = {&repeat, &psum_last, &eos_ptr, &error_ptr, &gen_ptr,
                            &ready_ptr, &counts_ptr, &returned_ptr, &rstride, &cstride,
                            &final_ptr, &done_ptr};
      kernel.func = reinterpret_cast<void*>(event_repeat);
      kernel.kernelParams = repeat_args;
      cudaGraphNode_t next;
      check(cudaGraphAddKernelNode(&next, body, &send_if, 1, &kernel));
      check(cudaGraphInstantiateWithFlags(&owner->exec, owner->graph, 0));
      return reinterpret_cast<int64_t>(owner);
    } catch (...) {
      if (owner->graph) cudaGraphDestroy(owner->graph);
      delete owner;
      throw;
    }
  }
};

// A bounded notification plan is submitted before the caller queues source
// reduction waits. There is no CPU thread which must launch a later producer:
// cold driver/module-loading operations may synchronize without starving it.
// Each of the sixteen ingress/previous-ACK notices advances a GPU doorbell.
// Every corresponding finite root is already queued behind a hardware wait.
class EventScheduler {
  struct alignas(64) Mirror {
    uint64_t data[8]{};
    uint64_t ack[8]{};
    uint64_t started[16]{};
    uint64_t finished[16]{};
  };
  cudaStream_t work_;
  int *wake_, *final_;
  uint64_t* notices_ = nullptr;
  cudaEvent_t reset_done_ = nullptr;
  cudaEvent_t roots_done_ = nullptr;
  bool coalesced_ = false;
  Mirror *host_ = nullptr, *device_ = nullptr;
  uint64_t epochs_ = 0, generation_ = 0;
  std::mutex mutex_;

  static uint64_t read(const uint64_t* pointer) {
    // Observation only: no host field is used to schedule GPU work or validate
    // payload readiness. Each aligned stamp has one GPU writer per epoch.
    return __atomic_load_n(pointer, __ATOMIC_ACQUIRE);
  }

  EventScheduler(int device, cudaStream_t work, int* wake, int* final, bool coalesced = false)
      : work_(work), wake_(wake), final_(final), coalesced_(coalesced) {
    check(cudaSetDevice(device));
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, event_reset_notices));
    check(cudaFuncGetAttributes(&attributes, event_publish_notice));
    check(cudaFuncGetAttributes(&attributes, event_start_wave));
    check(cudaFuncGetAttributes(&attributes, event_end_wave));
    if (coalesced_) {
      check(cudaFuncGetAttributes(&attributes, event_reset_coalesced_notices));
      check(cudaFuncGetAttributes(&attributes, event_claim_notices));
    }
    try {
      check(cudaMalloc(reinterpret_cast<void**>(&notices_), (coalesced_ ? 2 : 1) * sizeof(uint64_t)));
      check(cudaEventCreateWithFlags(&reset_done_, cudaEventDisableTiming));
      if (coalesced_) check(cudaEventCreateWithFlags(&roots_done_, cudaEventDisableTiming));
      check(cudaHostAlloc(reinterpret_cast<void**>(&host_), sizeof(Mirror),
                          cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(host_, 0, sizeof(Mirror));
      check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_), host_, 0));
    } catch (...) {
      if (host_) cudaFreeHost(host_);
      if (reset_done_) cudaEventDestroy(reset_done_);
      if (roots_done_) cudaEventDestroy(roots_done_);
      if (notices_) cudaFree(notices_);
      throw;
    }
  }

 public:
  static int64_t create(int64_t device, int64_t work, tvm::ffi::TensorView wake,
                        tvm::ffi::TensorView final) {
    return reinterpret_cast<int64_t>(new EventScheduler(device,
        reinterpret_cast<cudaStream_t>(work), static_cast<int*>(wake.data_ptr()),
        static_cast<int*>(final.data_ptr())));
  }

  static int64_t create_coalesced(int64_t device, int64_t work, tvm::ffi::TensorView wake,
                                  tvm::ffi::TensorView final) {
    return reinterpret_cast<int64_t>(new EventScheduler(device,
        reinterpret_cast<cudaStream_t>(work), static_cast<int*>(wake.data_ptr()),
        static_cast<int*>(final.data_ptr()), true));
  }

  static int64_t notice_address(int64_t value) {
    auto* self = reinterpret_cast<EventScheduler*>(value);
    if (!self || !self->coalesced_) throw std::runtime_error("coalesced scheduler required");
    return reinterpret_cast<int64_t>(self->notices_);
  }

  static void begin_impl(int64_t value, int64_t graph, int64_t generation,
                     tvm::ffi::TensorView packed_ready,
                     tvm::ffi::TensorView inbound_return_ready,
                     tvm::ffi::TensorView streams, int64_t local_gate) {
    auto* self = reinterpret_cast<EventScheduler*>(value);
    if (!self) throw std::runtime_error("null event scheduler");
    std::lock_guard<std::mutex> guard(self->mutex_);
    if (!graph || generation <= 0 ||
        static_cast<uint64_t>(generation) <= self->generation_ ||
        packed_ready.numel() != 8 || inbound_return_ready.numel() != 8 ||
        streams.numel() != 8 || streams.device().device_type != kDLCPU)
      throw std::runtime_error("invalid event scheduler subscription");
    using ReturnControl = deep_ep::elastic::streaming::ReturnControl;
    constexpr size_t ack_offset = offsetof(ReturnControl, ack_seq) - offsetof(ReturnControl, return_done_seq);
    static_assert(ack_offset % sizeof(uint64_t) == 0);
    if (inbound_return_ready.stride(0) != sizeof(ReturnControl) / sizeof(uint64_t))
      throw std::runtime_error("loaded native ReturnControl stride changed");
    auto* ready = static_cast<uint64_t*>(packed_ready.data_ptr());
    auto* ack = reinterpret_cast<uint64_t*>(
        static_cast<char*>(inbound_return_ready.data_ptr()) + ack_offset);
    auto* channels = static_cast<int64_t*>(streams.data_ptr());
    auto* owner = reinterpret_cast<Owner*>(graph);
    const auto gen = static_cast<uint64_t>(generation);
    // The Python workspace already queued its preceding consumer/epoch fence
    // on work_. Record the reset before subscribing the notification lanes;
    // event reuse binds each wait to this record at submission time.
    if (self->coalesced_)
      event_reset_coalesced_notices<<<1, 1, 0, self->work_>>>(self->notices_);
    else
      event_reset_notices<<<1, 1, 0, self->work_>>>(self->notices_);
    check(cudaGetLastError());
    check(cudaEventRecord(self->reset_done_, self->work_));
    for (int source = 0; source < 8; ++source) {
      auto stream = reinterpret_cast<cudaStream_t>(channels[source]);
      check(cudaStreamWaitEvent(stream, self->reset_done_, 0));
      driver_check(cuStreamWaitValue64(reinterpret_cast<CUstream>(stream),
          reinterpret_cast<CUdeviceptr>(ready + source * packed_ready.stride(0)),
          gen, CU_STREAM_WAIT_VALUE_GEQ));
      event_publish_notice<<<1, 1, 0, stream>>>(self->notices_, self->device_->data + source, gen);
      check(cudaGetLastError());
      driver_check(cuStreamWaitValue64(reinterpret_cast<CUstream>(stream),
          reinterpret_cast<CUdeviceptr>(ack + source * inbound_return_ready.stride(0)),
          gen - 1, CU_STREAM_WAIT_VALUE_GEQ));
      event_publish_notice<<<1, 1, 0, stream>>>(self->notices_, self->device_->ack + source, gen);
      check(cudaGetLastError());
    }
    // Hoisted reset + notices precede the local gate; only a claim/body
    // waits for this rank's send/publish. Notices are monotonic during the
    // epoch, so an ingress arriving before the gate cannot be lost.
    if (local_gate)
      check(cudaStreamWaitEvent(self->work_, reinterpret_cast<cudaEvent_t>(local_gate), 0));
    // Sixteen bounded wakeups, including the final certification wave.
    // Already-ready notices may coalesce in time, but no root waits internally
    // for a new notice. Excess no-work roots still terminate after one scan.
    for (uint64_t wave = 1; wave <= 16; ++wave) {
      driver_check(cuStreamWaitValue64(reinterpret_cast<CUstream>(self->work_),
          reinterpret_cast<CUdeviceptr>(self->notices_), wave, CU_STREAM_WAIT_VALUE_GEQ));
      if (!self->coalesced_) {
        event_start_wave<<<1, 1, 0, self->work_>>>(self->wake_, self->final_, wave == 16,
            self->device_->started + wave - 1, gen);
        check(cudaGetLastError());
      }
      check(cudaGraphLaunch(owner->exec, self->work_));
      if (!self->coalesced_) {
        event_end_wave<<<1, 1, 0, self->work_>>>(self->device_->finished + wave - 1, gen);
        check(cudaGetLastError());
      }
    }
    if (self->coalesced_) check(cudaEventRecord(self->roots_done_, self->work_));
    self->generation_ = gen;
    ++self->epochs_;
  }

  static void begin(int64_t value, int64_t graph, int64_t generation,
                    tvm::ffi::TensorView ready, tvm::ffi::TensorView ack,
                    tvm::ffi::TensorView streams) {
    begin_impl(value, graph, generation, ready, ack, streams, 0);
  }
  static void begin_hoisted(int64_t value, int64_t graph, int64_t generation,
                            tvm::ffi::TensorView ready, tvm::ffi::TensorView ack,
                            tvm::ffi::TensorView streams, int64_t local_gate) {
    begin_impl(value, graph, generation, ready, ack, streams, local_gate);
  }

  static void wait_done(tvm::ffi::TensorView done, int64_t generation, int64_t stream) {
    driver_check(cuStreamWaitValue64(reinterpret_cast<CUstream>(stream),
        reinterpret_cast<CUdeviceptr>(done.data_ptr()), generation, CU_STREAM_WAIT_VALUE_GEQ));
  }

  static void wait_idle(int64_t value) {
    // Explicit audit/destruction only, after the caller's completion fence.
    auto* self = reinterpret_cast<EventScheduler*>(value);
    check(cudaStreamSynchronize(self->work_));
  }

  static void wait_queue(int64_t value, int64_t stream) {
    auto* self = reinterpret_cast<EventScheduler*>(value);
    if (!self || !self->coalesced_) throw std::runtime_error("coalesced scheduler required");
    // Bind this event record now. A later generation may record the same
    // event, but cannot change an already submitted CUDA stream wait.
    check(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream), self->roots_done_, 0));
  }

  static std::string stats(int64_t value) {
    auto* self = reinterpret_cast<EventScheduler*>(value);
    std::lock_guard<std::mutex> guard(self->mutex_);
    const auto gen = self->generation_;
    uint64_t data = 0, ack = 0, started = 0, finished = 0;
    for (int source = 0; source < 8; ++source) {
      data += gen && read(self->host_->data + source) == gen;
      ack += gen && read(self->host_->ack + source) == gen;
    }
    for (int wave = 0; wave < 16; ++wave) {
      started += gen && read(self->host_->started + wave) == gen;
      finished += gen && read(self->host_->finished + wave) == gen;
    }
    const auto previous = self->epochs_ ? self->epochs_ - 1 : 0;
    std::ostringstream text;
    if (self->coalesced_) {
      const auto status = cudaEventQuery(self->roots_done_);
      if (status != cudaSuccess && status != cudaErrorNotReady) check(status);
      text << "{\"implementation\":\"prequeued_gpu_doorbells\",\"coalesced\":true"
           << ",\"stats_version\":2,\"epochs\":" << self->epochs_
           << ",\"graph_launches\":" << 16 * self->epochs_
           << ",\"epoch_launches\":" << (gen ? 16 : 0)
           << ",\"ingress_notifications\":" << 8 * previous + data
           << ",\"ack_notifications\":" << 8 * previous + ack
           << ",\"remaining_notifications\":" << 16 - data - ack
           << ",\"live_callbacks\":0,\"generation\":" << gen
           << ",\"running\":" << (status == cudaErrorNotReady ? "true" : "false")
           << ",\"queued_waves_per_epoch\":16,\"CPU_dispatch_threads\":0"
           << ",\"cumulative_scope\":\"host root submissions; active GPU roots require row history; queue completion uses CUDA event\"}";
      return text.str();
    }
    text << "{\"implementation\":\"prequeued_gpu_doorbells\",\"epochs\":" << self->epochs_
         << ",\"graph_launches\":" << 16 * previous + started
         << ",\"ingress_notifications\":" << 8 * previous + data
         << ",\"ack_notifications\":" << 8 * previous + ack
         << ",\"final_waves\":" << previous + (started == 16)
         << ",\"live_callbacks\":0,\"generation\":" << gen
         << ",\"epoch_launches\":" << started
         << ",\"remaining_notifications\":" << 16 - data - ack
         << ",\"running\":" << (started > finished ? "true" : "false")
         << ",\"queued_waves_per_epoch\":16,\"CPU_dispatch_threads\":0"
         << ",\"cumulative_scope\":\"prior epochs implied by FIFO order; exact after current drain\"}";
    return text.str();
  }

  static void destroy(int64_t value) {
    auto* self = reinterpret_cast<EventScheduler*>(value);
    if (!self) return;
    wait_idle(value);
    check(cudaEventDestroy(self->reset_done_));
    if (self->roots_done_) check(cudaEventDestroy(self->roots_done_));
    check(cudaFree(self->notices_));
    check(cudaFreeHost(self->host_));
    delete self;
  }
};

}  // namespace async_row_graph

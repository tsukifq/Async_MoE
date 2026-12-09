#pragma once
#include "row_event_scheduler.cuh"

namespace async_row_graph {

// Native packed_ready is acquired by the hardware wait before this bounded
// callback. Only ingress contributes to arrivals; no ACK feeds compute.
__global__ void slot_ingress_notice(uint64_t* arrivals, uint64_t* source_notice,
                                     uint64_t generation) {
  if (threadIdx.x == 0) {
    atomicAdd_system(reinterpret_cast<unsigned long long*>(arrivals), 1ull);
    publish_host_stamp(source_notice, generation);
  }
}

class SlotNotifications {
  cudaStream_t work_;
  cudaEvent_t reset_done_ = nullptr, queue_done_ = nullptr;
  uint64_t generation_ = 0, epochs_ = 0;
  uint64_t reset_generation_ = 0;
  void* reset_storage_ = nullptr;
  void* generation_storage_ = nullptr;
  int64_t reset_bytes_ = 0;
  int device_ = -1;
  int64_t sources_ = 0;

  SlotNotifications(int device, cudaStream_t stream) : work_(stream), device_(device) {
    check(cudaSetDevice(device));
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, slot_ingress_notice));
    try {
      check(cudaEventCreateWithFlags(&reset_done_, cudaEventDisableTiming));
      check(cudaEventCreateWithFlags(&queue_done_, cudaEventDisableTiming));
    } catch (...) {
      if (reset_done_) cudaEventDestroy(reset_done_);
      if (queue_done_) cudaEventDestroy(queue_done_);
      throw;
    }
  }

 public:
  static int64_t create(int64_t device, int64_t stream) {
    return reinterpret_cast<int64_t>(new SlotNotifications(device, reinterpret_cast<cudaStream_t>(stream)));
  }

  static void reset(int64_t handle, tvm::ffi::TensorView storage,
                    tvm::ffi::TensorView generation_value, int64_t generation) {
    auto* self = reinterpret_cast<SlotNotifications*>(handle);
    if (!self || generation <= 0 || uint64_t(generation) <= self->generation_ ||
        storage.ndim() != 1 || storage.stride(0) != 1 ||
        storage.numel() <= 0 || storage.numel() > 1024*1024 ||
        storage.dtype().code != kDLUInt || storage.dtype().bits != 8 || storage.dtype().lanes != 1 ||
        generation_value.ndim() != 1 || generation_value.numel() != 1 ||
        generation_value.dtype().code != kDLInt || generation_value.dtype().bits != 64 ||
        generation_value.dtype().lanes != 1 ||
        storage.device().device_type != kDLCUDA || generation_value.device().device_type != kDLCUDA ||
        storage.device().device_id != self->device_ || generation_value.device().device_id != self->device_)
      throw std::runtime_error("invalid bank-private slot reset storage/generation");
    if (self->reset_storage_ && (self->reset_storage_ != storage.data_ptr() ||
        self->reset_bytes_ != storage.numel() || self->generation_storage_ != generation_value.data_ptr()))
      throw std::runtime_error("cannot rebind a captured slot control bank");
    const auto base = reinterpret_cast<CUdeviceptr>(storage.data_ptr());
    const auto tag = reinterpret_cast<CUdeviceptr>(generation_value.data_ptr());
    if (tag >= base && tag < base + storage.numel())
      throw std::runtime_error("generation must be outside the zeroed control span");
    driver_check(cuMemsetD8Async(base, 0, storage.numel(), reinterpret_cast<CUstream>(self->work_)));
    driver_check(cuStreamWriteValue64(reinterpret_cast<CUstream>(self->work_), tag,
                                     generation, CU_STREAM_WRITE_VALUE_DEFAULT));
    self->reset_storage_ = storage.data_ptr();
    self->reset_bytes_ = storage.numel();
    self->generation_storage_ = generation_value.data_ptr();
    self->reset_generation_ = generation;
  }

  static void begin(int64_t handle, int64_t generation,
                    tvm::ffi::TensorView ready, tvm::ffi::TensorView channels,
                    tvm::ffi::TensorView arrivals, tvm::ffi::TensorView notices) {
    auto* self = reinterpret_cast<SlotNotifications*>(handle);
    if (!self || generation <= 0 || uint64_t(generation) <= self->generation_ ||
        self->reset_generation_ != uint64_t(generation) ||
        (ready.numel() != 4 && ready.numel() != 8) || arrivals.numel() != 1 ||
        notices.numel() != ready.numel() || channels.numel() != ready.numel() ||
        (self->sources_ != 0 && ready.numel() != self->sources_) ||
        channels.device().device_type != kDLCPU)
      throw std::runtime_error("invalid finite-slot epoch/channels");
    // The reset is already enqueued on work_, after the previous bank's full
    // queue, native readers and private consumer. This record precedes the
    // local-publish gate: remote ingress can accumulate during attention.
    check(cudaEventRecord(self->reset_done_, self->work_));
    auto streams = static_cast<int64_t*>(channels.data_ptr());
    auto packed = static_cast<uint64_t*>(ready.data_ptr());
    auto count = static_cast<uint64_t*>(arrivals.data_ptr());
    auto stamps = static_cast<uint64_t*>(notices.data_ptr());
    self->sources_ = ready.numel();
    for (int source = 0; source < self->sources_; ++source) {
      auto stream = reinterpret_cast<cudaStream_t>(streams[source]);
      if (stream == self->work_) throw std::runtime_error("notice stream aliases slot producer");
      check(cudaStreamWaitEvent(stream, self->reset_done_, 0));
      driver_check(cuStreamWaitValue64(reinterpret_cast<CUstream>(stream),
          reinterpret_cast<CUdeviceptr>(packed + source * ready.stride(0)),
          generation, CU_STREAM_WAIT_VALUE_GEQ));
      slot_ingress_notice<<<1, 1, 0, stream>>>(count, stamps + source, generation);
      check(cudaGetLastError());
    }
    self->generation_ = generation;
    ++self->epochs_;
  }

  static void wait_arrivals(int64_t handle, tvm::ffi::TensorView arrivals, int64_t threshold) {
    auto* self = reinterpret_cast<SlotNotifications*>(handle);
    if (!self || arrivals.numel() != 1 || threshold < 1 || threshold > self->sources_)
      throw std::runtime_error("invalid slot arrival threshold");
    driver_check(cuStreamWaitValue64(reinterpret_cast<CUstream>(self->work_),
        reinterpret_cast<CUdeviceptr>(arrivals.data_ptr()), threshold, CU_STREAM_WAIT_VALUE_GEQ));
  }

  static void wait_pair(int64_t handle, tvm::ffi::TensorView notices,
                        int64_t pair, int64_t generation) {
    auto* self = reinterpret_cast<SlotNotifications*>(handle);
    if (!self || notices.numel() != self->sources_ || pair < 0 || pair >= self->sources_ / 2 ||
        generation <= 0 || uint64_t(generation) != self->generation_)
      throw std::runtime_error("invalid fixed2 slot pair");
    for (int source = 2 * pair; source < 2 * pair + 2; ++source)
      driver_check(cuStreamWaitValue64(reinterpret_cast<CUstream>(self->work_),
          reinterpret_cast<CUdeviceptr>(static_cast<uint64_t*>(notices.data_ptr()) + source),
          generation, CU_STREAM_WAIT_VALUE_GEQ));
  }

  static void end(int64_t handle) {
    auto* self = reinterpret_cast<SlotNotifications*>(handle);
    check(cudaEventRecord(self->queue_done_, self->work_));
  }
  static void wait_queue(int64_t handle, int64_t stream) {
    auto* self = reinterpret_cast<SlotNotifications*>(handle);
    check(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream), self->queue_done_, 0));
  }
  static void wait_idle(int64_t handle) {
    check(cudaStreamSynchronize(reinterpret_cast<SlotNotifications*>(handle)->work_));
  }
  static void destroy(int64_t handle) {
    if (!handle) return;
    auto* self = reinterpret_cast<SlotNotifications*>(handle);
    wait_idle(handle);
    check(cudaEventDestroy(self->reset_done_));
    check(cudaEventDestroy(self->queue_done_));
    delete self;
  }
};
}  // namespace async_row_graph

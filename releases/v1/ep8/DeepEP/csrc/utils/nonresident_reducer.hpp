#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

namespace deep_ep {

// A CPU dispatcher, not a GPU polling consumer. Resources are created during
// cold preparation. Jobs retain all epoch tensors and run FIFO on one private
// stream, so opportunistic reductions never race each other or the final ACK.
class NonresidentReducer {
public:
    using Job = std::function<void(const at::cuda::CUDAStream&, void*)>;
    std::atomic<uint64_t> submitted{0}, completed{0}, polls{0}, partial_scans{0};

private:
    at::cuda::CUDAStream stream;
    void* snapshot = nullptr;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Job> jobs;
    bool stopping = false;
    std::thread worker;

    void run() noexcept {
        try {
            c10::cuda::CUDAStreamGuard guard(stream);
            for (;;) {
                Job job;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    changed.wait(lock, [&] { return stopping || !jobs.empty(); });
                    if (jobs.empty()) return;
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job(stream, snapshot);
                ++completed;
            }
        } catch (const std::exception& error) {
            // A failed asynchronous producer must never leave its serving
            // stream silently waiting forever on source_done_seq.
            std::fprintf(stderr, "nonresident reducer failed: %s\n", error.what());
            std::fflush(stderr);
            std::abort();
        }
    }

public:
    explicit NonresidentReducer(int device): stream(at::cuda::getStreamFromPool(false, device)) {
        CUDA_RUNTIME_CHECK(cudaMallocHost(&snapshot, 8 * 64));
        worker = std::thread([this] { run(); });
    }
    const at::cuda::CUDAStream& get_stream() const { return stream; }
    void enqueue(Job job) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            EP_HOST_ASSERT(!stopping);
            jobs.push_back(std::move(job));
            ++submitted;
        }
        changed.notify_one();
    }
    ~NonresidentReducer() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        changed.notify_one();
        if (worker.joinable()) worker.join();
        cudaStreamSynchronize(stream.stream());
        cudaFreeHost(snapshot);
    }
};

} // namespace deep_ep

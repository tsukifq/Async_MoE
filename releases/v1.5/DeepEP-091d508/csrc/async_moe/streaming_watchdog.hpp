#pragma once

#include <cuda_runtime.h>
#include <deep_ep/common/exception.cuh>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace deep_ep {

// Diagnostic observer only. No kernels, stream waits on producers, or global
// synchronization. The caller owns all device regions until stop() completes.
class StreamingWatchdog {
public:
    struct Region {
        std::string name;
        const void* device;
        size_t bytes;
    };

private:
    std::vector<Region> regions;
    std::ofstream output;
    void* host = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t copied = nullptr;
    int device, interval_ms;
    std::atomic<bool> stopping{false};
    std::thread worker;

    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool check(cudaError_t status, const char* operation) {
        if (status == cudaSuccess)
            return true;
        output << "{\"kind\":\"cuda_error\",\"time_ns\":" << now_ns()
               << ",\"operation\":\"" << operation << "\",\"code\":"
               << static_cast<int>(status) << "}\n" << std::flush;
        return false;
    }

    void run() {
        if (not check(cudaSetDevice(device), "set_device"))
            return;
        uint64_t sample = 0;
        while (not stopping.load()) {
            size_t offset = 0;
            const auto submitted_ns = now_ns();
            output << "{\"kind\":\"snapshot_begin\",\"sample\":" << sample
                   << ",\"time_ns\":" << submitted_ns << "}\n" << std::flush;
            for (const auto& region : regions) {
                if (not check(cudaMemcpyAsync(static_cast<char*>(host) + offset,
                        region.device, region.bytes, cudaMemcpyDeviceToHost, stream), "copy"))
                    return;
                offset += region.bytes;
            }
            if (not check(cudaEventRecord(copied, stream), "record"))
                return;
            auto last_pending_ns = submitted_ns;
            for (;;) {
                const auto status = cudaEventQuery(copied);
                if (status == cudaSuccess)
                    break;
                if (status != cudaErrorNotReady) {
                    check(status, "query");
                    return;
                }
                const auto current_ns = now_ns();
                if (current_ns - last_pending_ns >= 1000000000LL) {
                    output << "{\"kind\":\"snapshot_pending\",\"sample\":" << sample
                           << ",\"time_ns\":" << current_ns << "}\n" << std::flush;
                    last_pending_ns = current_ns;
                }
                // Finish an already submitted D2H before releasing its host or
                // device allocations. A bounded diagnostic process owns timeout.
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            output << "{\"kind\":\"snapshot\",\"sample\":" << sample
                   << ",\"submitted_ns\":" << submitted_ns
                   << ",\"completed_ns\":" << now_ns()
                   << ",\"atomic_snapshot\":false,\"regions_u64\":{";
            offset = 0;
            bool first_region = true;
            for (const auto& region : regions) {
                output << (first_region ? "" : ",") << "\"" << region.name << "\":[";
                const auto* words = reinterpret_cast<const uint64_t*>(
                    static_cast<const char*>(host) + offset);
                for (size_t i = 0; i < region.bytes / sizeof(uint64_t); ++i)
                    output << (i == 0 ? "" : ",") << words[i];
                output << "]";
                offset += region.bytes;
                first_region = false;
            }
            output << "}}\n" << std::flush;
            ++sample;
            for (int elapsed = 0; elapsed < interval_ms and not stopping.load(); elapsed += 10)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

public:
    StreamingWatchdog(const std::string& path, const int device,
                      std::vector<Region> regions, const int interval_ms):
        regions(std::move(regions)), output(path), device(device), interval_ms(interval_ms) {
        EP_HOST_ASSERT(output.good() and interval_ms >= 10);
        size_t bytes = 0;
        for (const auto& region : this->regions) {
            EP_HOST_ASSERT(region.bytes % sizeof(uint64_t) == 0);
            bytes += region.bytes;
        }
        CUDA_RUNTIME_CHECK(cudaMallocHost(&host, bytes));
        CUDA_RUNTIME_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_RUNTIME_CHECK(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
        output << "{\"kind\":\"started\",\"time_ns\":" << now_ns()
               << ",\"device\":" << device << ",\"bytes_per_snapshot\":" << bytes
               << ",\"interval_ms\":" << interval_ms << "}\n" << std::flush;
        worker = std::thread([this]() { run(); });
    }

    void stop() {
        stopping.store(true);
        if (worker.joinable())
            worker.join();
    }

    ~StreamingWatchdog() {
        stop();
        // Join only this private observer stream, including any partial copy
        // submission before a logged CUDA API error. Never free an in-use
        // pinned destination. This is not a device-wide synchronization.
        cudaStreamSynchronize(stream);
        cudaEventDestroy(copied);
        cudaStreamDestroy(stream);
        cudaFreeHost(host);
    }
};

} // namespace deep_ep

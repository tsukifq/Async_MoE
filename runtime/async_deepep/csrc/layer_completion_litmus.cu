#include <cstdint>
#include <cstdlib>
#include <iostream>

#include <cuda_runtime.h>

#include "layer_completion.cuh"


namespace {

constexpr int kRanks = 8;
constexpr uint64_t kGeneration = 9;

using async_deepep::layer::RouteControl;
using async_deepep::layer::SourceControl;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(status) << "\n";
        std::exit(2);
    }
}

__global__ void run_source_pipeline(
    SourceControl* sources,
    RouteControl* routes,
    int source_rank,
    uint64_t delay_cycles) {
    if (threadIdx.x != 0)
        return;
    if (delay_cycles != 0) {
        const auto start = clock64();
        while (clock64() - start < delay_cycles) {}
    }

    auto* source = sources + source_rank;
    async_deepep::layer::publish_attention_done(source, kGeneration);
    for (int destination = 0; destination < kRanks; ++ destination) {
        auto* route = routes + source_rank * kRanks + destination;
        async_deepep::layer::publish_dispatch_ready(route, kGeneration);
        async_deepep::layer::publish_gemm_done(route, kGeneration);
        async_deepep::layer::publish_return_ready(route, kGeneration);
    }
}

__global__ void combine_source(
    SourceControl* sources, RouteControl* routes, int source_rank) {
    if (threadIdx.x != 0)
        return;
    auto* source = sources + source_rank;
    while (not async_deepep::layer::acquire_attention_done(
        source, kGeneration)) {}
    for (int destination = 0; destination < kRanks; ++ destination) {
        auto* route = routes + source_rank * kRanks + destination;
        while (not async_deepep::layer::acquire_return_ready(
            route, kGeneration)) {}
        async_deepep::layer::publish_combine_done(route, kGeneration);
    }
    async_deepep::layer::publish_source_done(source, kGeneration);
}

}  // namespace

int main() {
    SourceControl* sources = nullptr;
    RouteControl* routes = nullptr;
    check(cudaMalloc(&sources, kRanks * sizeof(SourceControl)), "allocate sources");
    check(
        cudaMalloc(&routes, kRanks * kRanks * sizeof(RouteControl)),
        "allocate routes");
    check(cudaMemset(sources, 0, kRanks * sizeof(SourceControl)), "clear sources");
    check(
        cudaMemset(routes, 0, kRanks * kRanks * sizeof(RouteControl)),
        "clear routes");

    cudaStream_t producer[kRanks], consumer[kRanks];
    cudaEvent_t source_done[kRanks];
    for (int source = 0; source < kRanks; ++ source) {
        check(cudaStreamCreateWithFlags(
            &producer[source], cudaStreamNonBlocking), "create producer");
        check(cudaStreamCreateWithFlags(
            &consumer[source], cudaStreamNonBlocking), "create consumer");
        check(cudaEventCreate(&source_done[source]), "create done event");
        combine_source<<<1, 32, 0, consumer[source]>>>(sources, routes, source);
        const uint64_t delay = source == kRanks - 1 ? 2000000000ull : 0;
        run_source_pipeline<<<1, 32, 0, producer[source]>>>(
            sources, routes, source, delay);
        check(cudaEventRecord(source_done[source], consumer[source]), "record done");
    }
    check(cudaEventSynchronize(source_done[0]), "wait fast source");

    bool slow_complete = false;
    const auto query = cudaEventQuery(source_done[kRanks - 1]);
    if (query == cudaSuccess)
        slow_complete = true;
    else if (query != cudaErrorNotReady)
        check(query, "query slow source");

    SourceControl observed_fast{}, observed_slow{};
    check(cudaMemcpy(
        &observed_fast, sources, sizeof(SourceControl), cudaMemcpyDeviceToHost),
        "read fast source");
    check(cudaMemcpy(
        &observed_slow, sources + kRanks - 1, sizeof(SourceControl),
        cudaMemcpyDeviceToHost), "read slow source");
    const bool pass =
        observed_fast.source_done_seq == kGeneration and
        observed_slow.attention_done_seq == 0 and
        not slow_complete;

    // Drain before releasing storage. This is allocator lifetime, not the
    // serving-stream completion condition inspected above.
    check(cudaDeviceSynchronize(), "drain epoch");
    for (int source = 0; source < kRanks; ++ source) {
        check(cudaEventDestroy(source_done[source]), "destroy event");
        check(cudaStreamDestroy(producer[source]), "destroy producer");
        check(cudaStreamDestroy(consumer[source]), "destroy consumer");
    }
    check(cudaFree(routes), "free routes");
    check(cudaFree(sources), "free sources");

    std::cout
        << "{\"fast_source_done_before_slow_attention\":"
        << (pass ? "true" : "false")
        << ",\"generation\":" << kGeneration << "}\n";
    return pass ? 0 : 1;
}

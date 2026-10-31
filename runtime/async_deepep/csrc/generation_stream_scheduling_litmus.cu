#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

constexpr int kNumSources = 2;
constexpr int kNumGenerations = 2;
constexpr auto kObservationTimeout = std::chrono::seconds(5);

struct alignas(64) Control {
    unsigned int ready[kNumSources];
    unsigned int done[kNumGenerations * kNumSources];
    unsigned int abort;
};

struct ArmResult {
    bool observation_ready = false;
    unsigned int g1_src0 = 0;
    unsigned int g1_src1 = 0;
    unsigned int g2_src0 = 0;
    unsigned int g2_src1 = 0;
    bool pre_release_pass = false;
    bool all_done = false;
};

[[noreturn]] void fail_cuda(
    const char* expression, const cudaError_t error, const char* file, const int line) {
    std::fprintf(
        stderr,
        "{\"result\":\"ERROR\",\"kind\":\"cuda\","
        "\"expression\":\"%s\",\"error\":\"%s\","
        "\"file\":\"%s\",\"line\":%d}\n",
        expression, cudaGetErrorString(error), file, line);
    std::exit(2);
}

#define CUDA_CHECK(expression)                                                   \
    do {                                                                         \
        const cudaError_t error = (expression);                                  \
        if (error != cudaSuccess)                                                \
            fail_cuda(#expression, error, __FILE__, __LINE__);                  \
    } while (false)

__host__ __device__ constexpr int completion_index(
    const unsigned int generation, const int source) {
    return static_cast<int>((generation - 1) * kNumSources + source);
}

unsigned int host_load(const unsigned int* address) {
    return __atomic_load_n(address, __ATOMIC_ACQUIRE);
}

void host_store(unsigned int* address, const unsigned int value) {
    __atomic_store_n(address, value, __ATOMIC_RELEASE);
}

template <typename Predicate>
bool wait_on_host(Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + kObservationTimeout;
    while (not predicate()) {
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

__device__ __forceinline__ unsigned int load_acquire_system(
    const unsigned int* address) {
    unsigned int value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(value)
                 : "l"(address)
                 : "memory");
    return value;
}

__device__ __forceinline__ void store_release_system(
    unsigned int* address, const unsigned int value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :
                 : "l"(address), "r"(value)
                 : "memory");
}

__device__ __forceinline__ void run_source_generation(
    Control* control, const int source, const unsigned int generation) {
    while (load_acquire_system(&control->ready[source]) < generation) {
        if (load_acquire_system(&control->abort) != 0)
            return;
#if __CUDA_ARCH__ >= 700
        __nanosleep(256);
#endif
    }

    // This release-store is the observable stand-in for pack_done_seq.  The
    // payload work is intentionally tiny: the test isolates CUDA scheduling
    // rather than memory-copy or GEMM performance.
    store_release_system(&control->done[completion_index(generation, source)], 1);
}

// Baseline arm: one generation is one two-CTA grid.  CUDA stream ordering does
// not admit generation 2 until every CTA in the generation-1 grid has exited.
__global__ void generation_grid(Control* control, const unsigned int generation) {
    const int source = static_cast<int>(blockIdx.x);
    if (source < kNumSources and threadIdx.x == 0)
        run_source_generation(control, source, generation);
}

// Candidate arm: a one-CTA launch is queued on a stream permanently assigned
// to its source.  Stream FIFO now orders generations only within that source.
__global__ void source_generation(
    Control* control, const int source, const unsigned int generation) {
    if (blockIdx.x == 0 and threadIdx.x == 0)
        run_source_generation(control, source, generation);
}

void reset_control(Control* control) {
    std::memset(control, 0, sizeof(*control));
    // Source 0 has both generations available before either arm starts.
    host_store(&control->ready[0], kNumGenerations);
}

void snapshot(Control* control, ArmResult* result) {
    result->g1_src0 = host_load(&control->done[completion_index(1, 0)]);
    result->g1_src1 = host_load(&control->done[completion_index(1, 1)]);
    result->g2_src0 = host_load(&control->done[completion_index(2, 0)]);
    result->g2_src1 = host_load(&control->done[completion_index(2, 1)]);
}

bool all_completions_visible(Control* control) {
    for (int generation = 1; generation <= kNumGenerations; ++generation) {
        for (int source = 0; source < kNumSources; ++source) {
            if (host_load(&control->done[completion_index(generation, source)]) == 0)
                return false;
        }
    }
    return true;
}

ArmResult run_same_stream_arm(Control* host_control, Control* device_control) {
    reset_control(host_control);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    generation_grid<<<kNumSources, 1, 0, stream>>>(device_control, 1);
    generation_grid<<<kNumSources, 1, 0, stream>>>(device_control, 2);
    CUDA_CHECK(cudaGetLastError());

    ArmResult result;
    result.observation_ready = wait_on_host([&] {
        return host_load(&host_control->done[completion_index(1, 0)]) != 0;
    });
    snapshot(host_control, &result);
    result.pre_release_pass =
        result.observation_ready and result.g1_src0 == 1 and
        result.g1_src1 == 0 and result.g2_src0 == 0 and result.g2_src1 == 0;

    std::printf(
        "{\"arm\":\"same_stream_multi_cta\",\"phase\":\"pre_release\","
        "\"g1_src0\":%u,\"g1_src1\":%u,\"g2_src0\":%u,"
        "\"g2_src1\":%u,\"pass\":%s}\n",
        result.g1_src0, result.g1_src1, result.g2_src0, result.g2_src1,
        result.pre_release_pass ? "true" : "false");
    std::fflush(stdout);

    // Release source 1 for both generations so every queued grid can drain.
    host_store(&host_control->ready[1], kNumGenerations);
    if (not result.observation_ready)
        host_store(&host_control->abort, 1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    result.all_done = all_completions_visible(host_control);
    CUDA_CHECK(cudaStreamDestroy(stream));
    return result;
}

ArmResult run_per_source_arm(Control* host_control, Control* device_control) {
    reset_control(host_control);

    cudaStream_t streams[kNumSources] = {nullptr, nullptr};
    for (auto& stream : streams)
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Submit the blocked source first so source 0 demonstrably bypasses an
    // already-resident waiter rather than merely winning host launch order.
    for (const int source : {1, 0}) {
        source_generation<<<1, 1, 0, streams[source]>>>(device_control, source, 1);
        source_generation<<<1, 1, 0, streams[source]>>>(device_control, source, 2);
    }
    CUDA_CHECK(cudaGetLastError());

    ArmResult result;
    result.observation_ready = wait_on_host([&] {
        return host_load(&host_control->done[completion_index(1, 0)]) != 0 and
               host_load(&host_control->done[completion_index(2, 0)]) != 0;
    });
    snapshot(host_control, &result);
    result.pre_release_pass =
        result.observation_ready and result.g1_src0 == 1 and
        result.g1_src1 == 0 and result.g2_src0 == 1 and result.g2_src1 == 0;

    std::printf(
        "{\"arm\":\"per_source_streams\",\"phase\":\"pre_release\","
        "\"g1_src0\":%u,\"g1_src1\":%u,\"g2_src0\":%u,"
        "\"g2_src1\":%u,\"pass\":%s}\n",
        result.g1_src0, result.g1_src1, result.g2_src0, result.g2_src1,
        result.pre_release_pass ? "true" : "false");
    std::fflush(stdout);

    host_store(&host_control->ready[1], kNumGenerations);
    if (not result.observation_ready)
        host_store(&host_control->abort, 1);
    for (auto& stream : streams)
        CUDA_CHECK(cudaStreamSynchronize(stream));
    result.all_done = all_completions_visible(host_control);
    for (auto& stream : streams)
        CUDA_CHECK(cudaStreamDestroy(stream));
    return result;
}

}  // namespace

int main() {
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    if (not properties.canMapHostMemory) {
        std::fprintf(
            stderr,
            "{\"result\":\"ERROR\",\"kind\":\"unsupported\","
            "\"reason\":\"device_cannot_map_host_memory\"}\n");
        return 2;
    }

    Control* host_control = nullptr;
    Control* device_control = nullptr;
    CUDA_CHECK(cudaHostAlloc(
        reinterpret_cast<void**>(&host_control), sizeof(Control), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(
        reinterpret_cast<void**>(&device_control), host_control, 0));

    std::printf(
        "{\"device\":0,\"name\":\"%s\",\"sm\":%d%d}\n",
        properties.name, properties.major, properties.minor);

    const ArmResult same_stream = run_same_stream_arm(host_control, device_control);
    const ArmResult per_source = run_per_source_arm(host_control, device_control);
    CUDA_CHECK(cudaFreeHost(host_control));

    const bool pass = same_stream.pre_release_pass and same_stream.all_done and
                      per_source.pre_release_pass and per_source.all_done;
    std::printf(
        "{\"result\":\"%s\",\"same_stream_hol_observed\":%s,"
        "\"per_source_bypass_observed\":%s,"
        "\"same_stream_drained\":%s,\"per_source_drained\":%s}\n",
        pass ? "PASS" : "FAIL",
        same_stream.pre_release_pass ? "true" : "false",
        per_source.pre_release_pass ? "true" : "false",
        same_stream.all_done ? "true" : "false",
        per_source.all_done ? "true" : "false");
    return pass ? 0 : 1;
}

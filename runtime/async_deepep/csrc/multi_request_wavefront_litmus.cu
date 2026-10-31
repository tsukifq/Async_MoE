#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

constexpr int kNumRequests = 2;
constexpr int kNumLayers = 2;
constexpr auto kObservationTimeout = std::chrono::seconds(5);

struct alignas(64) Control {
    unsigned int ready[kNumRequests];
    unsigned int done[kNumRequests * kNumLayers];
    unsigned int abort;
};

struct ArmResult {
    bool observation_ready = false;
    unsigned int request_a_layer0 = 0;
    unsigned int request_a_layer1 = 0;
    unsigned int request_b_layer0 = 0;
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
    const int request, const unsigned int layer) {
    return request * kNumLayers + static_cast<int>(layer);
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

// Every launch represents one request/layer pack operation for the same
// source rank. The payload is deliberately tiny: this test isolates the CUDA
// FIFO edge that a request-slot pool removes.
__global__ void request_layer(
    Control* control, const int request, const unsigned int layer) {
    if (blockIdx.x != 0 or threadIdx.x != 0)
        return;
    while (load_acquire_system(&control->ready[request]) <= layer) {
        if (load_acquire_system(&control->abort) != 0)
            return;
#if __CUDA_ARCH__ >= 700
        __nanosleep(256);
#endif
    }
    store_release_system(
        &control->done[completion_index(request, layer)], 1);
}

void reset_control(Control* control) {
    std::memset(control, 0, sizeof(*control));
    // Request A has both layers ready. Request B is the injected long tail.
    host_store(&control->ready[0], kNumLayers);
}

void snapshot(Control* control, ArmResult* result) {
    result->request_a_layer0 = host_load(&control->done[completion_index(0, 0)]);
    result->request_a_layer1 = host_load(&control->done[completion_index(0, 1)]);
    result->request_b_layer0 = host_load(&control->done[completion_index(1, 0)]);
}

bool all_completions_visible(Control* control) {
    return host_load(&control->done[completion_index(0, 0)]) != 0 and
           host_load(&control->done[completion_index(0, 1)]) != 0 and
           host_load(&control->done[completion_index(1, 0)]) != 0;
}

ArmResult run_shared_source_fifo_arm(
    Control* host_control, Control* device_control) {
    reset_control(host_control);

    cudaStream_t source_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&source_stream, cudaStreamNonBlocking));
    request_layer<<<1, 1, 0, source_stream>>>(device_control, 0, 0);
    request_layer<<<1, 1, 0, source_stream>>>(device_control, 1, 0);
    request_layer<<<1, 1, 0, source_stream>>>(device_control, 0, 1);
    CUDA_CHECK(cudaGetLastError());

    ArmResult result;
    result.observation_ready = wait_on_host([&] {
        return host_load(&host_control->done[completion_index(0, 0)]) != 0;
    });
    snapshot(host_control, &result);
    result.pre_release_pass =
        result.observation_ready and result.request_a_layer0 == 1 and
        result.request_b_layer0 == 0 and result.request_a_layer1 == 0;

    std::printf(
        "{\"arm\":\"shared_source_fifo\",\"phase\":\"pre_release\","
        "\"request_a_layer0\":%u,\"request_b_layer0\":%u,"
        "\"request_a_layer1\":%u,\"pass\":%s}\n",
        result.request_a_layer0, result.request_b_layer0,
        result.request_a_layer1, result.pre_release_pass ? "true" : "false");
    std::fflush(stdout);

    host_store(&host_control->ready[1], 1);
    if (not result.observation_ready)
        host_store(&host_control->abort, 1);
    CUDA_CHECK(cudaStreamSynchronize(source_stream));
    result.all_done = all_completions_visible(host_control);
    CUDA_CHECK(cudaStreamDestroy(source_stream));
    return result;
}

ArmResult run_request_slot_pool_arm(
    Control* host_control, Control* device_control) {
    reset_control(host_control);

    cudaStream_t request_streams[kNumRequests] = {nullptr, nullptr};
    for (auto& stream : request_streams)
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Submit the delayed request first. Its resident waiter must not prevent
    // request A from advancing through both layers on its own slot stream.
    request_layer<<<1, 1, 0, request_streams[1]>>>(device_control, 1, 0);
    request_layer<<<1, 1, 0, request_streams[0]>>>(device_control, 0, 0);
    request_layer<<<1, 1, 0, request_streams[0]>>>(device_control, 0, 1);
    CUDA_CHECK(cudaGetLastError());

    ArmResult result;
    result.observation_ready = wait_on_host([&] {
        return host_load(&host_control->done[completion_index(0, 0)]) != 0 and
               host_load(&host_control->done[completion_index(0, 1)]) != 0;
    });
    snapshot(host_control, &result);
    result.pre_release_pass =
        result.observation_ready and result.request_a_layer0 == 1 and
        result.request_b_layer0 == 0 and result.request_a_layer1 == 1;

    std::printf(
        "{\"arm\":\"request_slot_pool\",\"phase\":\"pre_release\","
        "\"request_a_layer0\":%u,\"request_b_layer0\":%u,"
        "\"request_a_layer1\":%u,\"pass\":%s}\n",
        result.request_a_layer0, result.request_b_layer0,
        result.request_a_layer1, result.pre_release_pass ? "true" : "false");
    std::fflush(stdout);

    host_store(&host_control->ready[1], 1);
    if (not result.observation_ready)
        host_store(&host_control->abort, 1);
    for (auto& stream : request_streams)
        CUDA_CHECK(cudaStreamSynchronize(stream));
    result.all_done = all_completions_visible(host_control);
    for (auto& stream : request_streams)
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

    const ArmResult shared =
        run_shared_source_fifo_arm(host_control, device_control);
    const ArmResult slot_pool =
        run_request_slot_pool_arm(host_control, device_control);
    CUDA_CHECK(cudaFreeHost(host_control));

    const bool pass = shared.pre_release_pass and shared.all_done and
                      slot_pool.pre_release_pass and slot_pool.all_done;
    std::printf(
        "{\"result\":\"%s\",\"shared_request_hol_observed\":%s,"
        "\"request_slot_bypass_observed\":%s,"
        "\"shared_drained\":%s,\"slot_pool_drained\":%s}\n",
        pass ? "PASS" : "FAIL",
        shared.pre_release_pass ? "true" : "false",
        slot_pool.pre_release_pass ? "true" : "false",
        shared.all_done ? "true" : "false",
        slot_pool.all_done ? "true" : "false");
    return pass ? 0 : 1;
}

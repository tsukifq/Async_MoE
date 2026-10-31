#pragma once

#include <cstdint>

#include <deep_ep/common/ptx.cuh>


namespace async_deepep::layer {

enum class RouteState : uint32_t {
    kWaitAttention = 0,
    kDispatchReady = 1,
    kGemmDone = 2,
    kReturnReady = 3,
    kCombined = 4,
    kAcked = 5,
};

// One cache line per (source, destination). The signals deliberately use the
// epoch generation instead of booleans so a wrapped ring slot cannot accept a
// stale return from an older layer invocation.
struct alignas(64) RouteControl {
    uint64_t generation;
    uint64_t dispatch_done_seq;
    uint64_t gemm_done_seq;
    uint64_t return_done_seq;
    uint64_t combine_done_seq;
    uint64_t ack_seq;

    uint32_t expected_routes;
    uint32_t state;
    uint32_t error;
    uint32_t reserved;
};

static_assert(sizeof(RouteControl) == 64);
static_assert(alignof(RouteControl) == 64);

// Source completion and epoch drain are intentionally distinct. The serving
// stream waits on source_done_seq; the allocator waits on drain_done_seq.
struct alignas(64) SourceControl {
    uint64_t generation;
    uint64_t attention_done_seq;
    uint64_t source_done_seq;
    uint64_t drain_done_seq;

    uint32_t expected_returns;
    uint32_t completed_returns;
    uint32_t acknowledged_returns;
    uint32_t state;

    uint64_t reserved[2];
};

static_assert(sizeof(SourceControl) == 64);
static_assert(alignof(SourceControl) == 64);

#ifdef __CUDACC__
using deep_ep::elastic::ptx::ld_acquire_sys;
using deep_ep::elastic::ptx::st_relaxed_sys;
using deep_ep::elastic::ptx::st_release_sys;

__forceinline__ __device__ void publish_attention_done(
    SourceControl* source, const uint64_t generation) {
    st_relaxed_sys(&source->generation, generation);
    st_release_sys(&source->attention_done_seq, generation);
}

__forceinline__ __device__ bool acquire_attention_done(
    const SourceControl* source, const uint64_t generation) {
    return ld_acquire_sys(&source->attention_done_seq) == generation;
}

__forceinline__ __device__ void publish_dispatch_ready(
    RouteControl* route, const uint64_t generation) {
    st_relaxed_sys(&route->generation, generation);
    st_relaxed_sys(
        &route->state, static_cast<uint32_t>(RouteState::kDispatchReady));
    st_release_sys(&route->dispatch_done_seq, generation);
}

__forceinline__ __device__ bool acquire_dispatch_ready(
    const RouteControl* route, const uint64_t generation) {
    return ld_acquire_sys(&route->dispatch_done_seq) == generation;
}

__forceinline__ __device__ void publish_gemm_done(
    RouteControl* route, const uint64_t generation) {
    st_relaxed_sys(
        &route->state, static_cast<uint32_t>(RouteState::kGemmDone));
    st_release_sys(&route->gemm_done_seq, generation);
}

__forceinline__ __device__ bool acquire_gemm_done(
    const RouteControl* route, const uint64_t generation) {
    return ld_acquire_sys(&route->gemm_done_seq) == generation;
}

__forceinline__ __device__ void publish_return_ready(
    RouteControl* route, const uint64_t generation) {
    st_relaxed_sys(
        &route->state, static_cast<uint32_t>(RouteState::kReturnReady));
    st_release_sys(&route->return_done_seq, generation);
}

__forceinline__ __device__ bool acquire_return_ready(
    const RouteControl* route, const uint64_t generation) {
    return ld_acquire_sys(&route->return_done_seq) == generation;
}

__forceinline__ __device__ void publish_combine_done(
    RouteControl* route, const uint64_t generation) {
    st_relaxed_sys(
        &route->state, static_cast<uint32_t>(RouteState::kCombined));
    st_release_sys(&route->combine_done_seq, generation);
}

__forceinline__ __device__ void publish_source_done(
    SourceControl* source, const uint64_t generation) {
    st_release_sys(&source->source_done_seq, generation);
}

__forceinline__ __device__ bool acquire_source_done(
    const SourceControl* source, const uint64_t generation) {
    return ld_acquire_sys(&source->source_done_seq) == generation;
}

__forceinline__ __device__ void publish_ack(
    RouteControl* route, const uint64_t generation) {
    st_relaxed_sys(
        &route->state, static_cast<uint32_t>(RouteState::kAcked));
    st_release_sys(&route->ack_seq, generation);
}

__forceinline__ __device__ bool acquire_ack(
    const RouteControl* route, const uint64_t generation) {
    return ld_acquire_sys(&route->ack_seq) == generation;
}

__forceinline__ __device__ void publish_epoch_drained(
    SourceControl* source, const uint64_t generation) {
    st_release_sys(&source->drain_done_seq, generation);
}
#endif

}  // namespace async_deepep::layer

// Compile-only coverage for generation-tagged source-local ingress reuse.
// Taking each kernel address forces SM90 compilation of both the strict
// per-source path and the masked compatibility path without launching them.

#include <deep_ep/impls/dispatch_streaming_reuse.cuh>

using namespace deep_ep::elastic;

static bool instantiate_streaming_reuse() {
    auto* lane_ack = reinterpret_cast<void*>(
        &dispatch_streaming_lane_ack_impl<8, 256, 2000000000ll>);
    auto* masked_ack = reinterpret_cast<void*>(
        &dispatch_streaming_ack_impl<8, 256>);
    auto* reuse_wait = reinterpret_cast<void*>(
        &dispatch_streaming_reuse_wait_impl<8, 256, 2000000000ll>);
    return lane_ack != nullptr and masked_ack != nullptr and
           reuse_wait != nullptr;
}

int main() {
    return instantiate_streaming_reuse() ? 0 : 1;
}

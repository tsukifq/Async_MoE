// Compile-only coverage for the barrier-free lane return and source reduce.
// Build against DeepEP with layer-control and streaming-combine patches.

#include <deep_ep/impls/combine_streaming.cuh>

using namespace deep_ep::elastic;

static bool instantiate_streaming_combine() {
    auto* return_kernel = reinterpret_cast<void*>(
        &combine_streaming_return_impl<
            4, 8, 7168, 256, 256, 8, 8, 2000000000ll>);
    auto* reduce_kernel = reinterpret_cast<void*>(
        &combine_streaming_reduce_impl<4, 8, 7168, 256, 256, 8>);
    return return_kernel != nullptr and reduce_kernel != nullptr;
}

int main() {
    return instantiate_streaming_combine() ? 0 : 1;
}

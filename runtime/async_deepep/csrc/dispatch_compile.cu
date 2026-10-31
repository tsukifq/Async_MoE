#include <deep_ep/impls/dispatch.cuh>

using namespace deep_ep::elastic;

// Compile-only smoke test for the experimental single-node NVLink producer
// specialization. Taking the kernel address forces nvcc to instantiate the
// complete device path without launching it.
static void instantiate_streaming_dispatch() {
    auto* lane_kernel = &dispatch_impl<
        true, false, false, true, true,
        8, 4, 4,
        8, 4096, 0, 4096,
        256, 8, 128,
        8, 2000000000ll>;
    auto* instrumented_bulk_kernel = &dispatch_impl<
        true, false, false, true, false,
        8, 4, 4,
        8, 4096, 0, 4096,
        256, 8, 128,
        8, 2000000000ll>;
    (void)lane_kernel;
    (void)instrumented_bulk_kernel;
}

int main() {
    instantiate_streaming_dispatch();
    return 0;
}

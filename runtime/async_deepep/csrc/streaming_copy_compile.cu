#include <deep_ep/impls/dispatch_streaming_copy.cuh>

using namespace deep_ep::elastic;

// Compile-only smoke test for the M1C DeepGEMM-aligned lane specialization.
static void instantiate_streaming_copy() {
    auto* kernel = &dispatch_streaming_copy_impl<
        4, 8,
        4096, 8,
        256,
        64, 8,
        2000000000ll,
        streaming::kExpertAlignmentRows>;
    (void)kernel;
}

// Retain an explicit launch expression so destination/source/generation ABI
// drift is caught even when merely taking the templated kernel address would
// still compile.
static void instantiate_streaming_copy_launch(cudaStream_t stream) {
    dispatch_streaming_copy_impl<
        4, 8,
        4096, 8,
        256,
        64, 8,
        2000000000ll,
        streaming::kExpertAlignmentRows>
        <<<1, 4 * 32, 0, stream>>>(
            nullptr, nullptr,
            nullptr, nullptr,
            nullptr, nullptr, nullptr,
            0, 0,
            0, 0, 1);
}

int main() {
    instantiate_streaming_copy();
    (void)&instantiate_streaming_copy_launch;
    return 0;
}

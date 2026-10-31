// Compile-only coverage for the DeepEP streaming return/source completion ABI.
// Build against a DeepEP tree with the layer-control patch applied.

#include <deep_ep/common/layout.cuh>

using namespace deep_ep::elastic;

__global__ void compile_streaming_layer_control(void* workspace) {
    const auto layout = layout::WorkspaceLayout(workspace, 1, 8, 256);
    if (threadIdx.x == 0) {
        auto* returned = layout.get_streaming_return_control_ptr(blockIdx.x);
        auto* source = layout.get_streaming_layer_control_ptr();
        streaming::publish_return_ready(returned, 1, 8);
        if (streaming::acquire_return_ready(returned, 1)) {
            streaming::publish_combine_done(returned, 1);
            streaming::publish_source_done(source, 1);
        }
        if (streaming::acquire_source_done(source, 1))
            streaming::publish_return_ack(returned, 1);
    }
}

static_assert(sizeof(streaming::ReturnControl) == 64);
static_assert(sizeof(streaming::LayerControl) == 64);

int main() {
    return layout::WorkspaceLayout::get_num_bytes() > 0 ? 0 : 1;
}

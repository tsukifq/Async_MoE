#include <deep_ep/common/layout.cuh>

using deep_ep::elastic::layout::WorkspaceLayout;
using deep_ep::elastic::streaming::LaneControl;

__global__ void compile_streaming_lane_protocol(void* workspace) {
    WorkspaceLayout layout(workspace, 1, 8, 256);
    auto* lane = layout.get_streaming_lane_control_ptr(0);
    if (threadIdx.x == 0) {
        deep_ep::elastic::streaming::publish_payload_ready(lane, 1);
        (void)deep_ep::elastic::streaming::acquire_payload_ready(lane, 1);
        deep_ep::elastic::streaming::publish_ingress_consumed(lane, 1);
        (void)deep_ep::elastic::streaming::acquire_ingress_consumed(lane, 1);
    }
}

static_assert(sizeof(LaneControl) == 64);

int main() {
    return WorkspaceLayout::get_num_bytes() > 0 ? 0 : 1;
}

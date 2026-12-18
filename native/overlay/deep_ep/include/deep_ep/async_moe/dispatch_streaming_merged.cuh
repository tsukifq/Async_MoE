#pragma once

#include <deep_ep/async_moe/comm.cuh>
#include <deep_ep/async_moe/layout.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/async_moe/ptx.cuh>

namespace deep_ep::elastic {

// Snapshot this group's counts before its source copies can ACK ingress reuse.
// Other groups neither share these offsets nor participate in its readiness.
template <int kNumRanks, int kNumExperts, int kAlignment, int kNumThreads = 32>
__global__ void __launch_bounds__(kNumThreads, 1)
dispatch_streaming_merged_prefix_impl(void* workspace, int* lane_control,
                                    int* merged_offsets, const uint64_t generation,
                                    int source_start, int source_stop, int lane_capacity) {
    if (threadIdx.x != 0)
        return;
    constexpr int kLocalExperts = kNumExperts / kNumRanks;
    const auto merged_workspace = layout::WorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
    for (int source = source_start; source < source_stop; ++source) {
        const auto* control = merged_workspace.get_streaming_lane_control_ptr(source);
        while (ptx::ld_acquire_sys(&control->counts_done_seq) != generation) {}
        lane_control[source * (kLocalExperts + 2)] = static_cast<int>(
            *merged_workspace.get_streaming_lane_token_count_ptr(source));
        lane_control[source * (kLocalExperts + 2) + 1] = 0;
    }
    int lane_end[kNumRanks] = {};
    int merged_end = source_start * lane_capacity;
    for (int expert = 0; expert < kLocalExperts; ++expert) {
        merged_end = math::align(merged_end, kAlignment);
        for (int source = source_start; source < source_stop; ++source) {
            const int count = static_cast<int>(
                *merged_workspace.get_streaming_lane_expert_count_ptr(source, expert));
            EP_DEVICE_ASSERT(count >= 0);
            merged_offsets[source * kLocalExperts + expert] = merged_end;
            merged_end += count;
            lane_end[source] = math::align(lane_end[source], kAlignment) + count;
            lane_control[source * (kLocalExperts + 2) + 2 + expert] = lane_end[source];
            lane_control[source * (kLocalExperts + 2) + 1] += count;
        }
    }
}

}  // namespace deep_ep::elastic

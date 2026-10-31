#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include <deep_ep/impls/dispatch_streaming_copy.cuh>

using namespace deep_ep::elastic;

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(status) << "\n";
        std::exit(2);
    }
}

template <typename T>
void copy_scalar_to_device(T* destination, const T& value) {
    check_cuda(
        cudaMemcpy(destination, &value, sizeof(T), cudaMemcpyHostToDevice),
        "cudaMemcpy scalar H2D");
}

}  // namespace

int main() {
    constexpr int kNumWarps = 4;
    constexpr int kNumRanks = 2;
    constexpr int kHiddenBytes = 32;
    constexpr int kNumSFPacks = 0;
    constexpr int kMaxTokens = 4;
    constexpr int kNumExperts = 4;
    constexpr int kTopk = 2;
    constexpr int kExpertAlignment = streaming::kExpertAlignmentRows;
    constexpr int kRawLaneCapacity = kMaxTokens * kTopk;
    constexpr int kLaneCapacity =
        kRawLaneCapacity + (kNumExperts / kNumRanks - 1) *
            (kExpertAlignment - 1);
    constexpr uint64_t kGeneration = 1;

    const auto token_layout = layout::TokenLayout(
        kHiddenBytes, 0, kTopk, true);
    const auto buffer_layout = layout::BufferLayout<false>(
        token_layout, kNumRanks, kMaxTokens);

    std::vector<uint8_t> host_buffer(buffer_layout.get_num_bytes(), 0);
    auto host_layout = layout::BufferLayout<false>(
        token_layout, kNumRanks, kMaxTokens, host_buffer.data());
    const int hidden[2][8] = {
        {100, 101, 102, 103, 104, 105, 106, 107},
        {200, 201, 202, 203, 204, 205, 206, 207},
    };
    const int topk[2][2] = {{1, 0}, {0, -1}};
    const float weights[2][2] = {{0.1f, 0.2f}, {0.3f, 0.0f}};
    const int source_token[2] = {10, 20};
    for (int token_idx = 0; token_idx < 2; ++ token_idx) {
        auto token = host_layout.get_rank_buffer(1).get_token_buffer(token_idx);
        std::memcpy(token.get_hidden_ptr(), hidden[token_idx], kHiddenBytes);
        std::memcpy(token.get_topk_idx_ptr(), topk[token_idx], sizeof(topk[token_idx]));
        std::memcpy(token.get_topk_weights_ptr(), weights[token_idx], sizeof(weights[token_idx]));
        *token.get_src_token_global_idx_ptr() = source_token[token_idx];
    }

    void *device_buffer = nullptr, *device_workspace = nullptr, *device_packed_x = nullptr;
    float* device_packed_weights = nullptr;
    int *device_metadata = nullptr, *device_packed_lane_control = nullptr;
    check_cuda(cudaMalloc(&device_buffer, buffer_layout.get_num_bytes()), "cudaMalloc buffer");
    check_cuda(cudaMalloc(&device_workspace, layout::WorkspaceLayout::get_num_bytes()), "cudaMalloc workspace");
    check_cuda(cudaMalloc(&device_packed_x, kNumRanks * kLaneCapacity * kHiddenBytes), "cudaMalloc packed_x");
    check_cuda(cudaMalloc(&device_packed_weights, kNumRanks * kLaneCapacity * sizeof(float)), "cudaMalloc weights");
    check_cuda(cudaMalloc(&device_metadata, kNumRanks * kMaxTokens * (2 + kTopk) * sizeof(int)), "cudaMalloc metadata");
    check_cuda(
        cudaMalloc(
            &device_packed_lane_control,
            kNumRanks * (2 + kNumExperts / kNumRanks) * sizeof(int)),
        "cudaMalloc packed lane control");
    check_cuda(
        cudaMemcpy(device_buffer, host_buffer.data(), host_buffer.size(), cudaMemcpyHostToDevice),
        "cudaMemcpy buffer H2D");
    check_cuda(cudaMemset(device_workspace, 0, layout::WorkspaceLayout::get_num_bytes()), "cudaMemset workspace");
    check_cuda(cudaMemset(device_packed_x, 0, kNumRanks * kLaneCapacity * kHiddenBytes), "cudaMemset packed_x");
    check_cuda(cudaMemset(device_packed_weights, 0, kNumRanks * kLaneCapacity * sizeof(float)), "cudaMemset weights");
    check_cuda(cudaMemset(device_metadata, 0xff, kNumRanks * kMaxTokens * (2 + kTopk) * sizeof(int)), "cudaMemset metadata");
    check_cuda(
        cudaMemset(
            device_packed_lane_control, 0xff,
            kNumRanks * (2 + kNumExperts / kNumRanks) * sizeof(int)),
        "cudaMemset packed lane control");

    const auto workspace_layout = layout::WorkspaceLayout(
        device_workspace, 1, kNumRanks, kNumExperts);
    const int64_t num_tokens = 2;
    const int64_t expert_counts[2] = {2, 1};
    copy_scalar_to_device(
        workspace_layout.get_streaming_lane_token_count_ptr(1), num_tokens);
    for (int expert_idx = 0; expert_idx < kNumExperts / kNumRanks; ++ expert_idx) {
        copy_scalar_to_device(
            workspace_layout.get_streaming_lane_expert_count_ptr(1, expert_idx),
            expert_counts[expert_idx]);
    }
    streaming::LaneControl slow_lane{};
    slow_lane.generation = kGeneration;
    slow_lane.state = static_cast<uint32_t>(streaming::LaneState::kPayloadWriting);
    streaming::LaneControl ready_lane{};
    ready_lane.generation = kGeneration;
    ready_lane.payload_done_seq = kGeneration;
    ready_lane.state = static_cast<uint32_t>(streaming::LaneState::kPayloadReady);
    check_cuda(
        cudaMemcpy(
            workspace_layout.get_streaming_lane_control_ptr(0), &slow_lane,
            sizeof(slow_lane), cudaMemcpyHostToDevice),
        "cudaMemcpy slow lane H2D");
    check_cuda(
        cudaMemcpy(
            workspace_layout.get_streaming_lane_control_ptr(1), &ready_lane,
            sizeof(ready_lane), cudaMemcpyHostToDevice),
        "cudaMemcpy ready lane H2D");

    const auto dynamic_smem =
        kNumWarps * token_layout.get_num_bytes<true>();
    cudaStream_t source_streams[kNumRanks], transfer_stream;
    for (auto& stream : source_streams)
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create source stream");
    check_cuda(cudaStreamCreateWithFlags(&transfer_stream, cudaStreamNonBlocking), "create transfer stream");
    // Match the production host launcher: one one-CTA kernel per source on a
    // fixed source stream. Submit the blocked lane first so the ready lane
    // proves that it can bypass an already-resident waiter.
    for (const int source_rank : {0, 1}) {
        dispatch_streaming_copy_impl<
            kNumWarps, kNumRanks,
            kHiddenBytes, kNumSFPacks,
            kMaxTokens,
            kNumExperts, kTopk,
            2000000000ll,
            kExpertAlignment>
            <<<1, kNumWarps * 32, dynamic_smem, source_streams[source_rank]>>>(
                device_buffer, device_workspace,
                device_packed_x, nullptr,
                device_packed_weights, device_metadata,
                device_packed_lane_control,
                0, 0, 0, source_rank, kGeneration);
    }
    check_cuda(cudaGetLastError(), "streaming copy launch");

    // Keep source 0's doorbell closed, then inspect source 1 through the copy
    // engine before releasing source 0.
    streaming::LaneControl* early_ready_lane = nullptr;
    uint64_t *early_slow_seq = nullptr, *publish_seq = nullptr;
    check_cuda(cudaMallocHost(&early_ready_lane, sizeof(*early_ready_lane)), "cudaMallocHost ready lane");
    check_cuda(cudaMallocHost(&early_slow_seq, sizeof(*early_slow_seq)), "cudaMallocHost slow seq");
    check_cuda(cudaMallocHost(&publish_seq, sizeof(*publish_seq)), "cudaMallocHost publish seq");
    *publish_seq = kGeneration;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check_cuda(
        cudaMemcpyAsync(
            early_ready_lane, workspace_layout.get_streaming_lane_control_ptr(1),
            sizeof(*early_ready_lane), cudaMemcpyDeviceToHost, transfer_stream),
        "cudaMemcpyAsync ready lane D2H");
    check_cuda(
        cudaMemcpyAsync(
            early_slow_seq,
            &workspace_layout.get_streaming_lane_control_ptr(0)->payload_done_seq,
            sizeof(*early_slow_seq), cudaMemcpyDeviceToHost, transfer_stream),
        "cudaMemcpyAsync slow seq D2H");
    check_cuda(cudaStreamSynchronize(transfer_stream), "synchronize early observation");
    const int packed_before_slow_payload =
        early_ready_lane->pack_done_seq == kGeneration and *early_slow_seq == 0 ? 1 : 0;
    check_cuda(
        cudaMemcpyAsync(
            &workspace_layout.get_streaming_lane_control_ptr(0)->payload_done_seq,
            publish_seq, sizeof(*publish_seq), cudaMemcpyHostToDevice, transfer_stream),
        "cudaMemcpyAsync release slow lane H2D");
    check_cuda(cudaStreamSynchronize(transfer_stream), "synchronize slow release");
    check_cuda(cudaDeviceSynchronize(), "streaming copy synchronize");

    constexpr int kLaneControlStride = 2 + kNumExperts / kNumRanks;
    int packed_control[kLaneControlStride] = {};
    streaming::LaneControl observed_lane{};
    std::vector<int> observed_x(kNumRanks * kLaneCapacity * 8, 0);
    std::vector<float> observed_weights(kNumRanks * kLaneCapacity, 0.0f);
    std::vector<int> observed_metadata(kNumRanks * kMaxTokens * (2 + kTopk), -1);
    check_cuda(
        cudaMemcpy(
            packed_control,
            device_packed_lane_control + kLaneControlStride,
            sizeof(packed_control), cudaMemcpyDeviceToHost),
        "cudaMemcpy packed lane control D2H");
    check_cuda(
        cudaMemcpy(
            &observed_lane, workspace_layout.get_streaming_lane_control_ptr(1),
            sizeof(observed_lane), cudaMemcpyDeviceToHost),
        "cudaMemcpy lane D2H");
    check_cuda(
        cudaMemcpy(
            observed_x.data(), device_packed_x,
            kNumRanks * kLaneCapacity * kHiddenBytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy packed_x D2H");
    check_cuda(
        cudaMemcpy(
            observed_weights.data(), device_packed_weights,
            kNumRanks * kLaneCapacity * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy weights D2H");
    check_cuda(
        cudaMemcpy(
            observed_metadata.data(), device_metadata,
            observed_metadata.size() * sizeof(int), cudaMemcpyDeviceToHost),
        "cudaMemcpy metadata D2H");

    bool pass = true;
    pass &= packed_control[0] == 2 and packed_control[1] == 3;
    pass &= packed_control[2] == 2 and
            packed_control[3] == kExpertAlignment + 1;
    pass &= observed_lane.generation == kGeneration;
    pass &= observed_lane.num_unique_tokens == 2;
    pass &= observed_lane.num_routes == 3;
    pass &= observed_lane.pack_done_seq == kGeneration;
    pass &= observed_lane.ingress_consumed_seq == kGeneration;
    pass &= observed_lane.state == static_cast<uint32_t>(streaming::LaneState::kGemmReady);

    pass &= packed_before_slow_payload == 1;
    const int metadata_base = kMaxTokens * (2 + kTopk);
    const int packed_base = kLaneCapacity;
    const int token0_expert1_row = observed_metadata[metadata_base + 2];
    const int token0_expert0_row = observed_metadata[metadata_base + 3];
    const int token1_expert0_row = observed_metadata[metadata_base + (2 + kTopk) + 2];
    pass &= token0_expert1_row == packed_base + kExpertAlignment;
    pass &= packed_base <= token0_expert0_row and token0_expert0_row < packed_base + 2;
    pass &= packed_base <= token1_expert0_row and token1_expert0_row < packed_base + 2;
    pass &= token0_expert0_row != token1_expert0_row;
    pass &= observed_metadata[metadata_base] == source_token[0];
    pass &= observed_metadata[metadata_base + 2 + kTopk] == source_token[1];
    pass &= observed_x[token0_expert1_row * 8] == 100;
    pass &= observed_x[token0_expert0_row * 8] == 100;
    pass &= observed_x[token1_expert0_row * 8] == 200;
    pass &= std::fabs(observed_weights[token0_expert1_row] - 0.1f) < 1e-6f;
    pass &= std::fabs(observed_weights[token0_expert0_row] - 0.2f) < 1e-6f;
    pass &= std::fabs(observed_weights[token1_expert0_row] - 0.3f) < 1e-6f;

    check_cuda(cudaFreeHost(publish_seq), "cudaFreeHost publish seq");
    check_cuda(cudaFreeHost(early_slow_seq), "cudaFreeHost slow seq");
    check_cuda(cudaFreeHost(early_ready_lane), "cudaFreeHost ready lane");
    check_cuda(cudaStreamDestroy(transfer_stream), "destroy transfer stream");
    for (auto& stream : source_streams)
        check_cuda(cudaStreamDestroy(stream), "destroy source stream");
    check_cuda(cudaFree(device_packed_lane_control), "cudaFree packed lane control");
    check_cuda(cudaFree(device_metadata), "cudaFree metadata");
    check_cuda(cudaFree(device_packed_weights), "cudaFree weights");
    check_cuda(cudaFree(device_packed_x), "cudaFree packed_x");
    check_cuda(cudaFree(device_workspace), "cudaFree workspace");
    check_cuda(cudaFree(device_buffer), "cudaFree buffer");

    if (not pass) {
        std::cerr << "FAIL: streaming copy litmus invariant mismatch"
                  << " counts=" << packed_control[0] << "," << packed_control[1]
                  << " psum=" << packed_control[2] << "," << packed_control[3]
                  << " generation=" << observed_lane.generation
                  << " tokens=" << observed_lane.num_unique_tokens
                  << " routes=" << observed_lane.num_routes
                  << " pack_done=" << observed_lane.pack_done_seq
                  << " state=" << observed_lane.state
                  << " early=" << packed_before_slow_payload
                  << " rows=" << token0_expert1_row << ","
                  << token0_expert0_row << "," << token1_expert0_row
                  << " markers=" << observed_x[token0_expert1_row * 8] << ","
                  << observed_x[token0_expert0_row * 8] << ","
                  << observed_x[token1_expert0_row * 8] << "\n";
        return 1;
    }
    std::cout << "PASS: ready source packed before delayed source payload; generation-owned counts/psum, mapping, weights, pack_done_seq, and ingress_consumed_seq match\n";
    return 0;
}

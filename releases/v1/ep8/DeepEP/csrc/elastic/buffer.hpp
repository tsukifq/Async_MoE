#pragma once

#include <cuda_runtime.h>
#include <limits>
#include <deque>
#include <array>
#include <memory>
#include <numeric>
#include <vector>
#include <pybind11/functional.h>

#include <deep_ep/common/layout.cuh>
#include <deep_ep/common/compiled.cuh>

#include "../kernels/backend/api.cuh"
#include "../kernels/elastic/api.hpp"
#include "../utils/event.hpp"
#include "../utils/streaming_watchdog.hpp"
#include "../utils/nonresident_reducer.hpp"
#include "utils.hpp"
#include "fast_ffn_graph.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/cuda/Event.h>

namespace deep_ep::elastic {

class ElasticBuffer {
    // Buffer bytes = GPU buffer + CPU buffer (excludes workspace)
    // Memory layout: [[[Workspace] GPU buffer] CPU buffer]
    int64_t num_buffer_bytes;
    int64_t num_gpu_buffer_bytes;
    int64_t num_cpu_buffer_bytes;
    void* buffer;

    // Destructor settings
    bool explicitly_destroy;
    bool destroyed = false;

    // Workspace
    // NOTES: for all workspace, we must keep them as zeros
    void *workspace;
    void *host_workspace, *mapped_host_workspace;
    std::shared_ptr<layout::WorkspaceLayout> workspace_layout_wo_expert;
    std::vector<torch::Tensor> streaming_watchdog_pair_storage;
    std::unique_ptr<StreamingWatchdog> streaming_watchdog;
    mutable std::unique_ptr<NonresidentReducer> nonresident_reducer;

    // CUDA streams
    at::cuda::CUDAStream comm_stream;
    // Preserve the original single-stream rank-ready/merged-epilogue path.
    at::cuda::CUDAStream streaming_copy_stream;
    // Packed streaming ingress owns one fixed FIFO stream per source rank.
    std::vector<at::cuda::CUDAStream> streaming_lane_copy_streams;
    mutable std::optional<torch::Tensor> latest_streaming_packed_x;
    mutable std::optional<torch::Tensor> latest_route_to_token;
    mutable std::optional<torch::Tensor> latest_streaming_packed_sf;
    mutable std::optional<torch::Tensor> latest_streaming_packed_topk_weights;
    mutable std::optional<torch::Tensor> latest_streaming_packed_src_metadata;
    mutable std::optional<torch::Tensor> latest_streaming_packed_lane_control;
    mutable std::optional<EventHandle> streaming_consumer_event;
    mutable std::optional<EventHandle> streaming_lane_drain_event;
    mutable uint64_t streaming_generation = 0;
    mutable uint64_t latest_streaming_generation = 0;
    mutable int latest_streaming_num_ranks = 0;
    mutable int latest_streaming_num_local_experts = 0;
    mutable int latest_streaming_lane_route_capacity = 0;
    mutable void* latest_streaming_return_buffer = nullptr;
    mutable std::vector<bool> streaming_lane_return_submitted;
    mutable std::vector<bool> streaming_lane_ingress_released;
    mutable std::vector<std::optional<EventHandle>> streaming_lane_release_events;
    mutable std::vector<std::optional<EventHandle>> streaming_lane_return_events;
    mutable bool streaming_copy_used = false;
    mutable bool streaming_lane_copy_used = false;
    mutable bool streaming_lane_view_outstanding = false;
    mutable bool streaming_generation_released_per_lane = false;
    mutable bool latest_streaming_x_is_rank_merged = false;
    mutable int latest_streaming_merged_wave_size = 0;

    // Optional bounded storage for exported lanes. The host acquires a slot
    // before allocating dispatch metadata, so GPU waits cannot hide an
    // unbounded number of later generations from the caching allocator.
    struct StreamingPackedSlot {
        std::vector<int64_t> key;
        std::optional<torch::Tensor> x, sf, weights, metadata, control;
        std::optional<torch::Tensor> merged_offsets, route_to_token;
        std::optional<EventHandle> drained;
        std::vector<std::optional<EventHandle>> lane_drained;
    };
    mutable std::vector<StreamingPackedSlot> streaming_packed_slots;
    mutable size_t streaming_packed_next_slot = 0;
    mutable int latest_streaming_packed_slot = -1;
    // Submission credit is independent of ingress/return ACK correctness.
    mutable std::deque<EventHandle> streaming_submission_drains;
    mutable std::vector<int64_t> streaming_async_shape;
    mutable uint64_t streaming_credit_waits = 0;
    mutable uint64_t streaming_device_credit_waits = 0;
    mutable uint64_t streaming_shape_waits = 0;
    mutable size_t streaming_max_queued = 0;
    mutable std::optional<torch::Tensor> prepared_pair_storage;
    mutable uint64_t prepared_pair_generation = 0;
    mutable uint64_t prepared_pair_publication_value = 0;
    mutable uintptr_t prepared_pair_initialized_event = 0;
    mutable std::vector<int64_t> prepared_streaming_return_key;
    mutable std::vector<int64_t> prepared_streaming_mapped_return_key;

    // Whether to use hybrid mode (scale-out with scale-up)
    bool allow_hybrid_mode;

    // Whether to allow multiple reductions
    bool allow_multiple_reduction;

    // Whether to prefer overlapping communication with compute (use more SMs and channels if false)
    bool prefer_overlap_with_compute;

    // Timeout settings
    int num_cpu_timeout_secs;
    int64_t num_gpu_timeout_cycles;

    // NCCL context
    std::shared_ptr<nccl::NCCLSymmetricMemoryContext> nccl_context;

    // Some EP hybrid mode settings
    static constexpr int kNumMaxChannelsPerSM = 8;
    static constexpr int kNumMaxSMs = 160;
    static constexpr int kNumMaxChannels = kNumMaxChannelsPerSM * kNumMaxSMs;

    // Some Engram storage settings
    int num_engram_entries = 0, engram_hidden = 0;
    std::optional<torch::Tensor> engram_sf;

    // PP settings
    int prev_rank_idx = 0, next_rank_idx = 0;
    int64_t num_max_pp_tensor_bytes = 0;
    int num_max_pp_inflight_tensors = 0;

    // AGRS session settings
    int64_t num_max_agrs_session_bytes = 0;
    int num_max_agrs_per_session = 0;
    int agrs_session_idx = 0;
    bool agrs_in_session = false;

    // AGRS in-session settings
    int64_t agrs_buffer_offset = 0;
    int agrs_buffer_slot_idx = 0;

public:
    ElasticBuffer(const int& rank_idx, const int& num_ranks,
                  const int64_t& nccl_comm, const symmetric::cpu_comm_t& cpu_comm,
                  const int64_t& num_buffer_bytes, const int64_t& num_cpu_buffer_bytes,
                  const bool& allow_hybrid_mode,
                  const bool& allow_multiple_reduction,
                  const bool& prefer_overlap_with_compute,
                  const int& sl_idx, const int& num_allocated_qps,
                  const int& num_cpu_timeout_secs, const int& num_gpu_timeout_secs,
                  const bool& explicitly_destroy):
        num_buffer_bytes(num_buffer_bytes),
        num_cpu_buffer_bytes(num_cpu_buffer_bytes),
        explicitly_destroy(explicitly_destroy),
        comm_stream(get_global_comm_stream()),
        streaming_copy_stream(at::cuda::getStreamFromPool(false)),
        allow_hybrid_mode(allow_hybrid_mode),
        allow_multiple_reduction(allow_multiple_reduction),
        prefer_overlap_with_compute(prefer_overlap_with_compute) {
        // Check buffer bytes alignment (2 MB)
        EP_HOST_ASSERT(num_buffer_bytes > 0 and num_buffer_bytes % symmetric::kNumAlignmentBytes == 0);
        EP_HOST_ASSERT(num_cpu_buffer_bytes >= 0 and num_cpu_buffer_bytes % symmetric::kNumAlignmentBytes == 0);
        EP_HOST_ASSERT(num_cpu_buffer_bytes <= num_buffer_bytes);
        num_gpu_buffer_bytes = num_buffer_bytes - num_cpu_buffer_bytes;

        // Workspace is aligned to 2 MB so that it sits cleanly at the front of the GPU segment
        const auto num_workspace_bytes = math::align<int64_t>(
            layout::WorkspaceLayout::get_num_bytes(), symmetric::kNumAlignmentBytes);

        // Create NCCL symmetric memory context
        // Symmetric memory layout: [[[Workspace] GPU buffer] CPU buffer]
        // sym.num_bytes = workspace + buffer, sym.num_cpu_bytes = CPU buffer
        const auto num_sym_bytes = num_workspace_bytes + num_buffer_bytes;
        this->nccl_context = std::make_shared<nccl::NCCLSymmetricMemoryContext>(
            nccl_comm, cpu_comm, num_ranks, rank_idx,
            num_sym_bytes, num_cpu_buffer_bytes,
            allow_hybrid_mode, sl_idx, num_allocated_qps);

        // Source lanes own disjoint payload and doorbell slices, so keep their
        // ingress producers concurrent. A diagnostic fallback can serialize them
        // without changing the protocol if a platform-specific driver issue recurs.
        streaming_lane_copy_streams.reserve(nccl_context->num_ranks);
        const auto serialize_lane_copies =
            get_env<int>("EP_STREAMING_SERIALIZE_LANE_COPIES", 0) != 0;
        const auto shared_lane_copy_stream = at::cuda::getStreamFromPool(false);
        for (int source_rank_idx = 0;
             source_rank_idx < nccl_context->num_ranks;
             ++ source_rank_idx) {
            streaming_lane_copy_streams.emplace_back(
                serialize_lane_copies ? shared_lane_copy_stream
                                      : at::cuda::getStreamFromPool(false));
        }

        // Verify the symmetric memory layout matches our expectations
        EP_HOST_ASSERT(num_workspace_bytes + num_gpu_buffer_bytes == nccl_context->num_gpu_bytes);
        EP_HOST_ASSERT(num_cpu_buffer_bytes == nccl_context->num_cpu_bytes);

        // Timeout
        this->num_cpu_timeout_secs = num_cpu_timeout_secs;
        this->num_gpu_timeout_cycles = static_cast<int64_t>(num_gpu_timeout_secs);
        this->num_gpu_timeout_cycles *= jit::device_runtime->get_clock_rate();

        // Assign workspaces and buffers
        workspace = this->nccl_context->mapped_window_ptr;
        workspace_layout_wo_expert = std::make_shared<layout::WorkspaceLayout>(
            workspace, nccl_context->num_scaleout_ranks, nccl_context->num_scaleup_ranks, 0);
        buffer = static_cast<uint8_t*>(workspace) + num_workspace_bytes;
        CUDA_RUNTIME_CHECK(cudaMemset(workspace, 0, num_workspace_bytes));

        // Allocate host workspaces
        CUDA_RUNTIME_CHECK(cudaMallocHost(&host_workspace, layout::WorkspaceLayout::get_num_bytes(), cudaHostAllocMapped));
        CUDA_RUNTIME_CHECK(cudaHostGetDevicePointer(&mapped_host_workspace, host_workspace, 0));
        std::memset(host_workspace, 0, layout::WorkspaceLayout::get_num_bytes());

        // We should call a barrier at the end
        // The barrier should be called by Python `dist.barrier`
        // NOTES: do not call our barrier, as the workspace is not ready yet
    }

    ~ElasticBuffer() noexcept(false) {
        nonresident_reducer.reset();
        stop_streaming_watchdog();
        if (not explicitly_destroy)
            destroy();

        if (not destroyed) {
            printf("`destroy()` is not called before DeepEP elastic buffer destruction, which can leak resources.\n");
            fflush(stdout);
        }
    }

    void destroy() {
        EP_HOST_ASSERT(not destroyed);
        nonresident_reducer.reset();
        stop_streaming_watchdog();
        EP_HOST_ASSERT(not streaming_lane_view_outstanding and
                       "Call release_streaming_lane_view() before destroy()");

        // The experimental copy consumers run on fixed per-source streams
        // and may outlive the legacy dispatch return event. Drain every one
        // before freeing symmetric workspace or ingress buffers.
        if (streaming_lane_drain_event.has_value())
            stream_wait(comm_stream, streaming_lane_drain_event.value());
        if (streaming_copy_used)
            stream_wait(comm_stream, streaming_copy_stream);
        if (streaming_lane_copy_used) {
            for (const auto& source_stream : streaming_lane_copy_streams)
                stream_wait(comm_stream, source_stream);
        }

        // Finish all works on all GPUs
        barrier(true, true);

        // Deallocate host workspaces
        CUDA_RUNTIME_CHECK(cudaFreeHost(host_workspace));

        // Destroy NCCL context
        nccl_context->finalize();

        // Cannot use anymore
        destroyed = true;
    }

    torch::Stream get_comm_stream() const {
        return comm_stream;
    }

    uint64_t get_streaming_generation() const {
        return streaming_generation;
    }

    void start_streaming_watchdog(const std::string& path, const int num_experts,
                                 const std::vector<torch::Tensor>& pair_storage,
                                 const int interval_ms) {
        EP_HOST_ASSERT(get_env<int>("EP_ASYNCEP_STREAMING_WATCHDOG", 0) == 1);
        EP_HOST_ASSERT(not streaming_watchdog and streaming_generation == 0 and not destroyed);
        EP_HOST_ASSERT(nccl_context->num_scaleout_ranks == 1);
        const auto ranks = nccl_context->num_scaleup_ranks;
        const auto ws = layout::WorkspaceLayout(workspace, 1, ranks, num_experts);
        std::vector<StreamingWatchdog::Region> regions = {
            {"lane_control", ws.get_streaming_lane_control_ptr(0),
                static_cast<size_t>(ranks) * sizeof(streaming::LaneControl)},
            {"return_control", ws.get_streaming_return_control_ptr(0),
                static_cast<size_t>(ranks) * sizeof(streaming::ReturnControl)},
            {"layer_control", ws.get_streaming_layer_control_ptr(), sizeof(streaming::LayerControl)},
            {"return_launch_control", ws.get_streaming_return_launch_control_ptr(0),
                static_cast<size_t>(ranks) * sizeof(streaming::ReturnLaunchControl)}};
        for (size_t i = 0; i < pair_storage.size(); ++i) {
            const auto& tensor = pair_storage[i];
            EP_HOST_ASSERT(tensor.is_cuda() and tensor.is_contiguous() and
                           tensor.scalar_type() == torch::kInt64 and tensor.numel() == 25 and
                           tensor.get_device() == comm_stream.device_index());
            regions.push_back({"pair_slot_" + std::to_string(i), tensor.data_ptr(), 25 * sizeof(uint64_t)});
        }
        streaming_watchdog_pair_storage = pair_storage;
        streaming_watchdog = std::make_unique<StreamingWatchdog>(
            path, comm_stream.device_index(), std::move(regions), interval_ms);
    }

    void stop_streaming_watchdog() {
        streaming_watchdog.reset();
        streaming_watchdog_pair_storage.clear();
    }

    void prepare_streaming_pair_enqueue(const torch::Tensor& storage,
                                       const uint64_t generation,
                                       const uint64_t publication_value,
                                       const uintptr_t initialized_event) const {
        EP_HOST_ASSERT(get_env<int>("EP_STREAMING_PAIR_ENQUEUE_FUSION", 0) == 1);
        EP_HOST_ASSERT(not destroyed and not prepared_pair_storage.has_value());
        EP_HOST_ASSERT(nccl_context->num_ranks == 8 and not streaming_lane_view_outstanding);
        EP_HOST_ASSERT(storage.is_cuda() and storage.is_contiguous() and
                       storage.scalar_type() == torch::kInt64 and storage.dim() == 1 and storage.numel() == 25);
        EP_HOST_ASSERT(storage.get_device() == comm_stream.device_index() and
                       reinterpret_cast<uintptr_t>(storage.data_ptr()) % alignof(uint64_t) == 0);
        EP_HOST_ASSERT(generation == streaming_generation + 1 and
                       generation > 0 and generation < (uint64_t{1} << 63));
        EP_HOST_ASSERT(publication_value > 0 and publication_value < (uint64_t{1} << 63) and
                       initialized_event != 0);
        prepared_pair_storage = storage;
        prepared_pair_generation = generation;
        prepared_pair_publication_value = publication_value;
        prepared_pair_initialized_event = initialized_event;
    }

    std::vector<uint64_t> get_streaming_slot_wait_stats() const {
        return {streaming_credit_waits, streaming_shape_waits,
                static_cast<uint64_t>(streaming_max_queued),
                static_cast<uint64_t>(streaming_submission_drains.size())};
    }

    uint64_t get_streaming_device_credit_waits() const {
        return streaming_device_credit_waits;
    }

    int get_streaming_lane_protocol_version() const {
        // Version 2 makes lane control generation-owned and permits ingress
        // release after the matching pack doorbell has been observed.
        return 2;
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>,
               std::optional<torch::Tensor>, torch::Tensor,
               torch::Tensor, torch::Tensor, uint64_t>
    get_streaming_lane_view() const {
        EP_HOST_ASSERT(streaming_lane_view_outstanding and
                       latest_streaming_packed_x.has_value() and
                       latest_streaming_packed_src_metadata.has_value() and
                       latest_streaming_packed_lane_control.has_value());
        const auto num_ranks = latest_streaming_num_ranks;
        const auto num_local_experts = latest_streaming_num_local_experts;
        const auto lane_capacity = latest_streaming_lane_route_capacity;
        const auto payload_capacity = latest_streaming_packed_x->size(0) / num_ranks;
        const auto workspace_layout = layout::WorkspaceLayout(
            workspace, 1, num_ranks, num_ranks * num_local_experts);
        auto pack_done_seq = torch::from_blob(
            &workspace_layout.get_streaming_lane_control_ptr(0)->pack_done_seq,
            {num_ranks},
            {static_cast<int64_t>(sizeof(streaming::LaneControl) / sizeof(uint64_t))},
            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
        auto lane_sf = std::optional<torch::Tensor>();
        if (latest_streaming_packed_sf.has_value()) {
            const auto& packed_sf = latest_streaming_packed_sf.value();
            EP_HOST_ASSERT(packed_sf.dim() == 3 and
                           packed_sf.size(0) == num_ranks and
                           packed_sf.size(1) == payload_capacity);
            lane_sf = packed_sf;
        }
        return {
            latest_streaming_packed_x->view(
                {num_ranks, payload_capacity, latest_streaming_packed_x->size(1)}),
            lane_sf,
            latest_streaming_packed_topk_weights.has_value() ?
                std::make_optional(latest_streaming_packed_topk_weights->view(
                    {num_ranks, lane_capacity})) : std::nullopt,
            latest_streaming_packed_src_metadata.value(),
            latest_streaming_packed_lane_control->slice(
                1, 2, 2 + num_local_experts),
            pack_done_seq,
            latest_streaming_generation};
    }

    torch::Tensor get_streaming_route_to_token() const {
        EP_HOST_ASSERT(streaming_lane_view_outstanding && latest_route_to_token.has_value());
        return latest_route_to_token.value();
    }

    torch::Tensor get_streaming_inplace_row_output() const {
        EP_HOST_ASSERT(streaming_lane_view_outstanding and latest_streaming_packed_x.has_value());
        const auto& x = latest_streaming_packed_x.value();
        const auto rows = x.size(0), hidden = x.size(1);
        EP_HOST_ASSERT(x.scalar_type() == torch::kFloat8_e4m3fn and
                       x.stride(0) == hidden * 2 and x.stride(1) == 1);
        // Every FP8 input row occupies the first half of its BF16 output row.
        // Its expert task must copy that input to scratch before overwriting it.
        return x.as_strided({rows, hidden * 2}, {hidden * 2, 1})
            .view(torch::kBFloat16)
            .view({latest_streaming_num_ranks, latest_streaming_lane_route_capacity, hidden});
    }

    bool get_streaming_x_is_rank_merged() const {
        EP_HOST_ASSERT(streaming_lane_view_outstanding);
        return latest_streaming_x_is_rank_merged;
    }

    int get_streaming_merged_wave_size() const {
        EP_HOST_ASSERT(streaming_lane_view_outstanding);
        return latest_streaming_merged_wave_size;
    }

    torch::Tensor get_streaming_return_ready_seq() const {
        EP_HOST_ASSERT(streaming_lane_view_outstanding);
        EP_HOST_ASSERT(nccl_context->num_scaleout_ranks == 1 and
                       nccl_context->is_scaleup_nvlink);
        const auto workspace_layout = layout::WorkspaceLayout(
            workspace, 1, latest_streaming_num_ranks,
            latest_streaming_num_ranks * latest_streaming_num_local_experts);
        // Destination-indexed inbound doorbells for this source. Each return
        // publishes this word after its payload; the next generation cannot
        // overwrite it until this source's reduce publishes the return ACK.
        // The caller must retain the buffer through all queued stream waits.
        return torch::from_blob(
            &workspace_layout.get_streaming_return_control_ptr(0)->return_done_seq,
            {latest_streaming_num_ranks},
            {static_cast<int64_t>(sizeof(streaming::ReturnControl) / sizeof(uint64_t))},
            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    }

    void release_streaming_lane_view() const {
        EP_HOST_ASSERT(streaming_lane_view_outstanding);
        EP_HOST_ASSERT(streaming_lane_ingress_released.size() ==
                       static_cast<size_t>(latest_streaming_num_ranks));
        EP_HOST_ASSERT(streaming_lane_release_events.size() ==
                       static_cast<size_t>(latest_streaming_num_ranks));
        EP_HOST_ASSERT(streaming_lane_return_events.size() ==
                       static_cast<size_t>(latest_streaming_num_ranks));
        uint32_t unreleased_source_mask = 0;
        for (int source_rank_idx = 0;
             source_rank_idx < latest_streaming_num_ranks;
             ++ source_rank_idx) {
            if (not streaming_lane_ingress_released[source_rank_idx])
                unreleased_source_mask |= uint32_t{1} << source_rank_idx;
        }
        const auto stream = at::cuda::getCurrentCUDAStream();
        if (unreleased_source_mask != 0) {
            // Backward-compatible whole-view release: the caller's stream is
            // responsible for ordering all remaining consumers before this
            // masked ACK.  Lanes released explicitly are not ACKed twice.
            launch_dispatch_streaming_ack(
                nccl_context->dev_comm, nccl_context->window, workspace,
                nccl_context->scaleup_rank_idx, latest_streaming_generation,
                latest_streaming_num_ranks,
                latest_streaming_num_ranks * latest_streaming_num_local_experts,
                stream, unreleased_source_mask);
            streaming_consumer_event = EventHandle(stream);
            streaming_generation_released_per_lane = false;
        } else {
            // Every source owns an independent device-side reuse dependency;
            // require every generation-owned return to be submitted before
            // making the view reusable, then avoid recreating a
            // destination-wide join on the comm stream.
            EP_HOST_ASSERT(not streaming_consumer_event.has_value());
            for (int source_rank_idx = 0;
                 source_rank_idx < latest_streaming_num_ranks;
                 ++ source_rank_idx) {
                EP_HOST_ASSERT(
                    streaming_lane_return_submitted[source_rank_idx] and
                    streaming_lane_return_events[source_rank_idx].has_value() and
                    "All per-lane returns must be submitted before strict view finalization");
            }
            streaming_generation_released_per_lane = true;
        }
        // Aggregate the per-lane ACK completions only onto this lifetime
        // stream.  The next dispatch does not consume this dependency.
        for (const auto& release_event : streaming_lane_release_events) {
            if (release_event.has_value())
                stream_wait(stream, release_event.value());
        }
        for (size_t i = 0; i < streaming_lane_return_events.size(); ++i) {
            const auto& return_event = streaming_lane_return_events[i];
            const auto& ack = streaming_lane_release_events[i];
            if (return_event && (!ack || return_event->event != ack->event))
                stream_wait(stream, return_event.value());
        }
        // This event is a lifetime fence, not a next-generation dependency.
        // Strict per-lane dispatch intentionally ignores it, while destroy()
        // must retain a path to every outstanding ACK/return kernel.  Chain
        // successive drain streams before replacing the retained event.
        if (streaming_lane_drain_event.has_value())
            stream_wait(stream, streaming_lane_drain_event.value());
        streaming_lane_drain_event = EventHandle(stream);
        if (latest_streaming_packed_slot >= 0) {
            // Includes every lane's return/ACK plus the caller's consumer
            // dependency. No producer may overwrite this slot before it ends.
            auto& slot = streaming_packed_slots.at(latest_streaming_packed_slot);
            slot.drained = streaming_lane_drain_event;
            slot.lane_drained.assign(latest_streaming_num_ranks, std::nullopt);
            for (int source = 0; source < latest_streaming_num_ranks; ++source) {
                // Explicit lane release follows this lane's compute and return
                // on its consuming stream. Whole-view release needs the full
                // caller fence; never infer lane completion from ingress ACK.
                slot.lane_drained[source] = streaming_generation_released_per_lane
                    ? streaming_lane_release_events[source] : slot.drained;
            }
            if (get_env<int>("EP_STREAMING_SLOT_GPU_WAIT", 0) != 0) {
                streaming_submission_drains.push_back(slot.drained.value());
                streaming_max_queued = std::max(streaming_max_queued,
                                                streaming_submission_drains.size());
            }
        }
        streaming_lane_view_outstanding = false;
    }

    void release_streaming_lane(
        const int& source_rank_idx,
        const uint64_t& generation) const {
        EP_HOST_ASSERT(streaming_lane_view_outstanding and
                       "No streaming lane view is outstanding");
        EP_HOST_ASSERT(generation == latest_streaming_generation and
                       "Streaming lane release generation mismatch");
        EP_HOST_ASSERT(0 <= source_rank_idx and
                       source_rank_idx < latest_streaming_num_ranks);
        EP_HOST_ASSERT(streaming_lane_return_submitted.size() ==
                           static_cast<size_t>(latest_streaming_num_ranks) and
                       streaming_lane_ingress_released.size() ==
                           static_cast<size_t>(latest_streaming_num_ranks) and
                       streaming_lane_release_events.size() ==
                           static_cast<size_t>(latest_streaming_num_ranks));
        EP_HOST_ASSERT(not streaming_lane_ingress_released[source_rank_idx] and
                       "Streaming lane was already released");

        const auto stream = at::cuda::getCurrentCUDAStream();
        launch_dispatch_streaming_lane_ack(
            nccl_context->dev_comm, nccl_context->window, workspace,
            nccl_context->scaleup_rank_idx, source_rank_idx, generation,
            latest_streaming_num_ranks,
            latest_streaming_num_ranks * latest_streaming_num_local_experts,
            num_gpu_timeout_cycles, stream);
        streaming_lane_release_events[source_rank_idx] = EventHandle(stream);
        streaming_lane_ingress_released[source_rank_idx] = true;
    }

    void prepare_streaming_combine_return(
        torch::Tensor lane_output, torch::Tensor lane_src_metadata,
        const uint64_t& generation) const {
        EP_HOST_ASSERT(streaming_lane_view_outstanding and
                       generation == latest_streaming_generation);
        EP_HOST_ASSERT(lane_output.dim() == 2 and lane_src_metadata.dim() == 2);
        const std::vector<int64_t> key = {
            lane_output.size(0), lane_output.size(1),
            lane_src_metadata.size(0), lane_src_metadata.size(1),
            latest_streaming_num_ranks, latest_streaming_num_local_experts,
            nccl_context->num_allocated_qps, num_gpu_timeout_cycles,
            get_env<int>("EP_STREAMING_COMBINE_RETURN_BLOCKS", 0),
            get_env<int>("EP_STREAMING_RETURN_ADAPTIVE", 0),
            get_env<int>("EP_STREAMING_RETURN_CTA_BUDGET", 64)};
        if (key == prepared_streaming_return_key)
            return;
        // No device launch and no mutation of the per-lane return/release
        // ledger. The caller must prepare before enqueuing future done waits.
        streaming_combine_return_common(lane_output, lane_src_metadata, 0,
            generation, std::nullopt, std::nullopt, true);
        launch_dispatch_streaming_lane_ack(
            nccl_context->dev_comm, nccl_context->window, workspace,
            nccl_context->scaleup_rank_idx, 0, generation,
            latest_streaming_num_ranks,
            latest_streaming_num_ranks * latest_streaming_num_local_experts,
            num_gpu_timeout_cycles, at::cuda::getCurrentCUDAStream(), true);
        prepared_streaming_return_key = key;
    }

    void streaming_combine_return(
        torch::Tensor lane_output,
        torch::Tensor lane_src_metadata,
        const int& source_rank_idx,
        const uint64_t& generation) const {
        streaming_combine_return_common(lane_output, lane_src_metadata,
                                        source_rank_idx, generation, std::nullopt, std::nullopt);
    }

    void streaming_combine_return_merged(
        torch::Tensor merged_output, torch::Tensor lane_to_merged,
        torch::Tensor lane_weights, torch::Tensor lane_src_metadata,
        const int& source_rank_idx, const uint64_t& generation) const {
        streaming_combine_return_common(merged_output, lane_src_metadata,
                                        source_rank_idx, generation, lane_to_merged, lane_weights);
    }

    std::vector<int64_t> validate_mapped_returns(
        const torch::Tensor& slots, const torch::Tensor& row_map,
        const torch::Tensor& weights, const torch::Tensor& metadata,
        const uint64_t generation) const {
        const int n = latest_streaming_num_ranks;
        EP_HOST_ASSERT(streaming_lane_view_outstanding and (n == 4 or n == 8) and
                       generation == latest_streaming_generation and latest_streaming_packed_x.has_value() and
                       latest_streaming_packed_src_metadata.has_value());
        const auto device = latest_streaming_packed_x->device();
        EP_HOST_ASSERT(slots.device() == device and slots.dim() == 3 and slots.size(0) == n and
                       slots.size(1) > 0 and slots.size(2) == latest_streaming_packed_x->size(1) and
                       slots.size(1) <= std::numeric_limits<int>::max() / n and
                       slots.scalar_type() == torch::kBFloat16 and slots.is_contiguous());
        EP_HOST_ASSERT(row_map.device() == device and row_map.dim() == 2 and row_map.size(0) == n and
                       row_map.size(1) == latest_streaming_lane_route_capacity and
                       row_map.scalar_type() == torch::kInt and row_map.is_contiguous());
        EP_HOST_ASSERT(weights.device() == device and weights.sizes() == row_map.sizes() and
                       weights.scalar_type() == torch::kFloat and weights.is_contiguous());
        EP_HOST_ASSERT(metadata.device() == device and metadata.is_contiguous() and
                       metadata.scalar_type() == torch::kInt and metadata.dim() == 2 and
                       metadata.sizes() == latest_streaming_packed_src_metadata->sizes() and
                       metadata.size(0) > 0 and metadata.size(0) % n == 0);
        return {n, slots.size(1), slots.size(2), row_map.size(1), metadata.size(0), metadata.size(1),
                latest_streaming_num_local_experts, nccl_context->num_allocated_qps, num_gpu_timeout_cycles,
                get_env<int>("EP_STREAMING_COMBINE_RETURN_BLOCKS", 0),
                get_env<int>("EP_STREAMING_RETURN_ADAPTIVE", 0),
                get_env<int>("EP_STREAMING_RETURN_CTA_BUDGET", 64)};
    }

    void prepare_streaming_mapped_returns(
        const torch::Tensor& slots, const torch::Tensor& row_map,
        const torch::Tensor& weights, const torch::Tensor& metadata,
        const uint64_t generation) const {
        const auto key = validate_mapped_returns(slots, row_map, weights, metadata, generation);
        if (key == prepared_streaming_mapped_return_key)
            return;
        streaming_combine_return_common(slots.flatten(0, 1), metadata.narrow(0, 0, metadata.size(0) / latest_streaming_num_ranks),
            0, generation, row_map.select(0, 0), weights.select(0, 0), true, false, true);
        launch_dispatch_streaming_lane_ack(
            nccl_context->dev_comm, nccl_context->window, workspace,
            nccl_context->scaleup_rank_idx, 0, generation, latest_streaming_num_ranks,
            latest_streaming_num_ranks * latest_streaming_num_local_experts,
            num_gpu_timeout_cycles, at::cuda::getCurrentCUDAStream(), true);
        prepared_streaming_mapped_return_key = key;
    }

    pybind11::tuple streaming_submit_mapped_returns(
        const torch::Tensor& slots, const torch::Tensor& row_map, const torch::Tensor& weights,
        const torch::Tensor& metadata, const torch::Tensor& done, const torch::Tensor& certificates,
        const std::vector<int64_t>& lanes, const uint64_t generation) const {
        const auto key = validate_mapped_returns(slots, row_map, weights, metadata, generation);
        EP_HOST_ASSERT(key == prepared_streaming_mapped_return_key and
                       "prepare this mapped return specialization before enqueueing device waits");
        return streaming_submit_returns_impl(slots.flatten(0, 1), row_map, weights, metadata, done,
                                             certificates, lanes, generation);
    }

    pybind11::tuple streaming_submit_returns(
        const torch::Tensor& output, const torch::Tensor& metadata,
        const torch::Tensor& done, const torch::Tensor& certificates,
        const std::vector<int64_t>& lanes, const uint64_t generation) const {
        EP_HOST_ASSERT(output.is_cuda() and output.dim() == 3 and output.size(0) == 4);
        return streaming_submit_returns_impl(output, std::nullopt, std::nullopt, metadata, done,
                                             certificates, lanes, generation);
    }

    pybind11::tuple streaming_submit_returns_impl(
        const torch::Tensor& output, const std::optional<torch::Tensor>& row_map,
        const std::optional<torch::Tensor>& weights, const torch::Tensor& metadata,
        const torch::Tensor& done, const torch::Tensor& certificates,
        const std::vector<int64_t>& lanes, const uint64_t generation) const {
        const int n = latest_streaming_num_ranks;
        EP_HOST_ASSERT((n == 4 || n == 8) && lanes.size() == n && generation == latest_streaming_generation);
        EP_HOST_ASSERT(metadata.device() == output.device() && metadata.dim() == 2 &&
                       metadata.size(0) % n == 0);
        EP_HOST_ASSERT(done.device() == output.device() && certificates.device() == output.device() &&
                       done.scalar_type() == torch::kInt64 && certificates.scalar_type() == torch::kInt64 &&
                       done.dim() == 1 && done.stride(0) > 0 && certificates.is_contiguous() &&
                       done.numel() == n && certificates.numel() == n);
        const auto serving = at::cuda::getCurrentCUDAStream();
        const auto cap = metadata.size(0) / n;
        const auto event_type = pybind11::module_::import("torch.cuda").attr("Event");
        pybind11::tuple handles(n);
        for (int i = 0; i < n; ++i) {
            auto raw = reinterpret_cast<cudaStream_t>(lanes[i]);
            auto stream = c10::cuda::getStreamFromExternal(raw, output.get_device());
            c10::cuda::CUDAStreamGuard guard(stream);
            EP_CUDA_UNIFIED_CHECK(cuStreamWaitValue64(reinterpret_cast<CUstream>(raw),
                reinterpret_cast<CUdeviceptr>(done.data_ptr<int64_t>() + i * done.stride(0)), generation, CU_STREAM_WAIT_VALUE_GEQ));
            if (row_map) {
                streaming_combine_return_common(output, metadata.narrow(0, i * cap, cap), i, generation,
                    row_map->select(0, i), weights->select(0, i), false, true, true);
            } else {
                streaming_combine_return_common(output.select(0, i), metadata.narrow(0, i * cap, cap),
                    i, generation, std::nullopt, std::nullopt, false, true);
            }
            EP_CUDA_UNIFIED_CHECK(cuStreamWriteValue64(reinterpret_cast<CUstream>(raw),
                reinterpret_cast<CUdeviceptr>(certificates.data_ptr<int64_t>() + i), generation, 0));
            release_streaming_lane(i, generation);
            // An ACK on this stream follows both the return and the certificate.
            streaming_lane_return_events[i] = streaming_lane_release_events[i];
            auto event = event_type();
            reinterpret_cast<THCPEvent*>(event.ptr())->cuda_event.record(stream);
            handles[i] = event;
        }
        const auto ready = get_streaming_return_ready_seq();
        for (int i = 0; i < n; ++i) {
            EP_CUDA_UNIFIED_CHECK(cuStreamWaitValue64(reinterpret_cast<CUstream>(serving.stream()),
                reinterpret_cast<CUdeviceptr>(ready.data_ptr<int64_t>() + i * ready.stride(0)),
                generation, CU_STREAM_WAIT_VALUE_GEQ));
        }
        return handles;
    }

    void streaming_combine_return_common(
        torch::Tensor lane_output, torch::Tensor lane_src_metadata,
        const int& source_rank_idx, const uint64_t& generation,
        std::optional<torch::Tensor> lane_to_merged,
        std::optional<torch::Tensor> lane_weights,
        const bool prepare_only = false, const bool share_ack_event = false,
        const bool stable_slots = false) const {
        EP_HOST_ASSERT(get_env<int>("EP_EXPERIMENTAL_STREAMING_LAYER") != 0 and
                       "Streaming layer return is disabled");
        EP_HOST_ASSERT(streaming_lane_view_outstanding and
                       latest_streaming_packed_x.has_value() and
                       latest_streaming_packed_lane_control.has_value());
        EP_HOST_ASSERT(nccl_context->num_scaleout_ranks == 1 and
                       nccl_context->is_scaleup_nvlink and
                       "Streaming layer return requires one NVLink scale-up domain");
        EP_HOST_ASSERT(generation == latest_streaming_generation);
        EP_HOST_ASSERT(latest_streaming_return_buffer != nullptr);
        EP_HOST_ASSERT(0 <= source_rank_idx and
                       source_rank_idx < latest_streaming_num_ranks);
        EP_HOST_ASSERT(streaming_lane_return_submitted.size() ==
                           static_cast<size_t>(latest_streaming_num_ranks) and
                       streaming_lane_ingress_released.size() ==
                           static_cast<size_t>(latest_streaming_num_ranks) and
                       streaming_lane_return_events.size() ==
                           static_cast<size_t>(latest_streaming_num_ranks));
        EP_HOST_ASSERT(not streaming_lane_return_submitted[source_rank_idx] and
                       "Streaming lane return was already submitted");
        EP_HOST_ASSERT(lane_output.dim() == 2 and lane_output.is_cuda() and
                       lane_output.is_contiguous() and
                       lane_output.scalar_type() == torch::kBFloat16);
        const bool merged = lane_to_merged.has_value();
        EP_HOST_ASSERT(merged == lane_weights.has_value());
        EP_HOST_ASSERT(lane_output.size(1) == latest_streaming_packed_x->size(1) and
                       lane_output.size(0) > 0 and lane_output.size(0) <= std::numeric_limits<int>::max());
        if (stable_slots) {
            EP_HOST_ASSERT(merged and (latest_streaming_num_ranks == 4 or latest_streaming_num_ranks == 8));
        } else {
            EP_HOST_ASSERT(lane_output.size(0) == latest_streaming_lane_route_capacity *
                           (merged ? latest_streaming_num_ranks : 1));
        }
        EP_HOST_ASSERT(lane_output.device() == latest_streaming_packed_x->device());
        if (merged) {
            EP_HOST_ASSERT(lane_to_merged->dim() == 1 and lane_to_merged->is_contiguous() and
                           lane_to_merged->scalar_type() == torch::kInt and
                           lane_to_merged->device() == lane_output.device() and
                           lane_to_merged->numel() == latest_streaming_lane_route_capacity);
            EP_HOST_ASSERT(lane_weights->dim() == 1 and lane_weights->is_contiguous() and
                           lane_weights->scalar_type() == torch::kFloat and
                           lane_weights->device() == lane_output.device() and
                           lane_weights->numel() == latest_streaming_lane_route_capacity);
        }
        EP_HOST_ASSERT(lane_src_metadata.dim() == 2 and
                       lane_src_metadata.is_cuda() and
                       lane_src_metadata.is_contiguous() and
                       lane_src_metadata.scalar_type() == torch::kInt);
        const auto lane_control_stride = 2 + latest_streaming_num_local_experts;
        const auto lane_counts =
            latest_streaming_packed_lane_control->data_ptr<int>() +
            source_rank_idx * lane_control_stride;
        const int num_topk = lane_src_metadata.size(1) - 2;
        const int num_max_tokens_per_rank = lane_src_metadata.size(0);
        EP_HOST_ASSERT(num_topk > 0 and num_max_tokens_per_rank > 0);

        const auto stream = at::cuda::getCurrentCUDAStream();
        launch_streaming_combine_return(
            lane_output.data_ptr(), merged ? lane_to_merged->data_ptr<int>() : nullptr,
            merged ? lane_weights->data_ptr<float>() : nullptr, lane_src_metadata.data_ptr<int>(),
            lane_counts,
            source_rank_idx * latest_streaming_lane_route_capacity,
            latest_streaming_lane_route_capacity,
            nccl_context->dev_comm, nccl_context->window,
            latest_streaming_return_buffer, workspace,
            source_rank_idx, nccl_context->scaleup_rank_idx,
            generation,
            latest_streaming_num_ranks, lane_output.size(1),
            num_max_tokens_per_rank,
            latest_streaming_num_ranks * latest_streaming_num_local_experts,
            num_topk, nccl_context->num_allocated_qps,
            num_gpu_timeout_cycles,
            stream, prepare_only, static_cast<int>(lane_output.size(0)));
        if (prepare_only)
            return;
        lane_output.record_stream(stream);
        if (merged) {
            lane_to_merged->record_stream(stream);
            lane_weights->record_stream(stream);
        }
        lane_src_metadata.record_stream(stream);
        latest_streaming_packed_lane_control->record_stream(stream);
        if (!share_ack_event) streaming_lane_return_events[source_rank_idx] = EventHandle(stream);
        streaming_lane_return_submitted[source_rank_idx] = true;
    }

    void streaming_token_return(
        torch::Tensor lane_output, torch::Tensor lane_src_metadata,
        torch::Tensor completed_prefix, torch::Tensor metadata_ready,
        torch::Tensor sent_tokens, torch::Tensor completed_tokens,
        const int& source_rank_idx, const uint64_t& generation,
        const bool& final_scan, const bool& prepare_only) const {
        EP_HOST_ASSERT(get_env<int>("EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE", 0) != 0);
        EP_HOST_ASSERT(get_env<int>("CUDA_DEVICE_MAX_CONNECTIONS", 0) == 32);
        EP_HOST_ASSERT(streaming_lane_view_outstanding and
                       generation == latest_streaming_generation);
        EP_HOST_ASSERT(latest_streaming_num_ranks == 8 and
                       latest_streaming_num_local_experts == 32 and
                       nccl_context->num_scaleout_ranks == 1 and nccl_context->is_scaleup_nvlink);
        EP_HOST_ASSERT(0 <= source_rank_idx and source_rank_idx < 8);
        EP_HOST_ASSERT(not streaming_lane_return_submitted[source_rank_idx]);
        EP_HOST_ASSERT(lane_output.dim() == 2 and lane_output.is_contiguous() and
                       lane_output.scalar_type() == torch::kBFloat16 and
                       lane_output.size(0) == latest_streaming_lane_route_capacity and
                       lane_output.size(1) == latest_streaming_packed_x->size(1));
        EP_HOST_ASSERT(lane_src_metadata.dim() == 2 and lane_src_metadata.is_contiguous() and
                       lane_src_metadata.scalar_type() == torch::kInt);
        const int capacity = lane_src_metadata.size(0);
        const int num_topk = lane_src_metadata.size(1) - 2;
        EP_HOST_ASSERT(capacity > 0 and capacity <= layout::WorkspaceLayout::kNumTokenReturnTokens and num_topk > 0);
        EP_HOST_ASSERT(completed_prefix.dim() == 1 and completed_prefix.is_contiguous() and
                       completed_prefix.numel() == 32 and completed_prefix.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(metadata_ready.numel() == 1 and metadata_ready.scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(sent_tokens.dim() == 1 and sent_tokens.is_contiguous() and
                       sent_tokens.numel() == capacity and sent_tokens.scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(completed_tokens.numel() == 1 and completed_tokens.scalar_type() == torch::kInt);
        const auto stream = at::cuda::getCurrentCUDAStream();
        const auto control = latest_streaming_packed_lane_control->data_ptr<int>() +
                             source_rank_idx * (2 + latest_streaming_num_local_experts);
        for (const auto& tensor : {lane_output, lane_src_metadata, completed_prefix,
                                  metadata_ready, sent_tokens, completed_tokens}) {
            EP_HOST_ASSERT(tensor.is_cuda() and tensor.device() == latest_streaming_packed_x->device());
        }
        launch_streaming_token_return(
            lane_output.data_ptr(), nullptr, nullptr, lane_src_metadata.data_ptr<int>(), control,
            completed_prefix.data_ptr<int>(), reinterpret_cast<const uint64_t*>(metadata_ready.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(sent_tokens.data_ptr<int64_t>()), completed_tokens.data_ptr<int>(), final_scan,
            source_rank_idx * latest_streaming_lane_route_capacity, latest_streaming_lane_route_capacity,
            nccl_context->dev_comm, nccl_context->window, latest_streaming_return_buffer, workspace,
            source_rank_idx, nccl_context->scaleup_rank_idx, generation,
            8, lane_output.size(1), capacity, 8 * 32, num_topk,
            nccl_context->num_allocated_qps, num_gpu_timeout_cycles, stream, prepare_only);
        if (prepare_only) return;
        for (const auto& tensor : {lane_output, lane_src_metadata, completed_prefix,
                                  metadata_ready, sent_tokens, completed_tokens}) tensor.record_stream(stream);
        latest_streaming_packed_lane_control->record_stream(stream);
        if (final_scan) {
            streaming_lane_return_events[source_rank_idx] = EventHandle(stream);
            streaming_lane_return_submitted[source_rank_idx] = true;
        }
    }

    void streaming_token_return_all(
        torch::Tensor output, torch::Tensor metadata, torch::Tensor prefixes,
        torch::Tensor ready, torch::Tensor sent, torch::Tensor completed,
        const uint64_t& generation, const bool& final_scan, const bool& prepare_only,
        std::optional<torch::Tensor> graph_generation,
        std::optional<torch::Tensor> owned_control) const {
        EP_HOST_ASSERT(get_env<int>("EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE", 0) != 0);
        EP_HOST_ASSERT(get_env<int>("CUDA_DEVICE_MAX_CONNECTIONS", 0) == 32);
        EP_HOST_ASSERT(streaming_lane_view_outstanding and generation == latest_streaming_generation);
        EP_HOST_ASSERT(latest_streaming_num_ranks == 8 and latest_streaming_num_local_experts == 32 and
                       nccl_context->num_scaleout_ranks == 1 and nccl_context->is_scaleup_nvlink);
        EP_HOST_ASSERT(output.dim() == 3 and output.is_contiguous() and output.scalar_type() == torch::kBFloat16 and
                       output.size(0) == 8 and output.size(1) == latest_streaming_lane_route_capacity and
                       output.size(2) == latest_streaming_packed_x->size(1));
        EP_HOST_ASSERT(metadata.dim() == 2 and metadata.is_contiguous() and metadata.scalar_type() == torch::kInt and
                       metadata.size(0) % 8 == 0);
        const int capacity = metadata.size(0) / 8, topk = metadata.size(1) - 2;
        EP_HOST_ASSERT(0 < capacity and capacity <= layout::WorkspaceLayout::kNumTokenReturnTokens and topk > 0);
        EP_HOST_ASSERT(prefixes.dim() == 2 and prefixes.is_contiguous() and prefixes.scalar_type() == torch::kInt and
                       prefixes.size(0) == 8 and prefixes.size(1) == 32);
        EP_HOST_ASSERT(ready.dim() == 1 and ready.numel() == 8 and ready.scalar_type() == torch::kInt64 and ready.stride(0) > 0);
        EP_HOST_ASSERT(sent.dim() == 2 and sent.is_contiguous() and sent.scalar_type() == torch::kInt64 and
                       sent.size(0) == 8 and sent.size(1) == capacity);
        EP_HOST_ASSERT(completed.dim() == 1 and completed.numel() == 8 and completed.is_contiguous() and
                       completed.scalar_type() == torch::kInt);
        for (int s = 0; s < 8; ++s) EP_HOST_ASSERT(not streaming_lane_return_submitted[s]);
        const auto stream = at::cuda::getCurrentCUDAStream();
        for (const auto& tensor : {output, metadata, prefixes, ready, sent, completed})
            EP_HOST_ASSERT(tensor.is_cuda() and tensor.device() == latest_streaming_packed_x->device());
        if (graph_generation.has_value())
            EP_HOST_ASSERT(graph_generation->numel() == 1 and graph_generation->scalar_type() == torch::kInt64 and
                           graph_generation->is_cuda() and graph_generation->device() == output.device());
        if (owned_control) {
            EP_HOST_ASSERT(owned_control->is_cuda() and owned_control->device() == output.device() and
                           owned_control->scalar_type() == torch::kInt and owned_control->is_contiguous() and
                           owned_control->dim() == 2 and owned_control->size(0) == 8 and owned_control->size(1) == 34);
        }
        const auto controls = owned_control ? owned_control->data_ptr<int>() :
                                             latest_streaming_packed_lane_control->data_ptr<int>();
        launch_streaming_token_return_all(
            output.data_ptr(), metadata.data_ptr<int>(), controls,
            prefixes.data_ptr<int>(), reinterpret_cast<const uint64_t*>(ready.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(sent.data_ptr<int64_t>()), completed.data_ptr<int>(),
            ready.stride(0), latest_streaming_lane_route_capacity,
            nccl_context->dev_comm, nccl_context->window, latest_streaming_return_buffer, workspace,
            nccl_context->scaleup_rank_idx, generation, 8, output.size(2), capacity, 256, topk,
            nccl_context->num_allocated_qps, num_gpu_timeout_cycles, final_scan, stream, prepare_only,
            graph_generation ? reinterpret_cast<const uint64_t*>(graph_generation->data_ptr<int64_t>()) : nullptr);
        if (prepare_only) return;
        for (const auto& tensor : {output, metadata, prefixes, ready, sent, completed}) tensor.record_stream(stream);
        if (graph_generation) graph_generation->record_stream(stream);
        if (owned_control) owned_control->record_stream(stream);
        latest_streaming_packed_lane_control->record_stream(stream);
        if (final_scan) {
            const EventHandle event(stream);
            for (int s = 0; s < 8; ++s) {
                streaming_lane_return_events[s] = event;
                streaming_lane_return_submitted[s] = true;
            }
        }
    }

    void streaming_token_retire_source(
        torch::Tensor certificate, const int& source_rank_idx, const uint64_t& generation) const {
        EP_HOST_ASSERT(get_env<int>("EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE", 0) != 0 and
                       get_env<int>("CUDA_DEVICE_MAX_CONNECTIONS", 0) == 32);
        EP_HOST_ASSERT(streaming_lane_view_outstanding and generation == latest_streaming_generation);
        EP_HOST_ASSERT(latest_streaming_num_ranks == 8 and latest_streaming_num_local_experts == 32 and
                       0 <= source_rank_idx and source_rank_idx < 8 and
                       not streaming_lane_return_submitted[source_rank_idx]);
        EP_HOST_ASSERT(certificate.is_cuda() and certificate.device() == latest_streaming_packed_x->device() and
                       certificate.scalar_type() == torch::kInt64 and certificate.is_contiguous() and
                       certificate.dim() == 1 and certificate.numel() == 8);
        const auto stream = at::cuda::getCurrentCUDAStream();
        // The already-enqueued graph publishes this generation only after
        // the source's FFN, metadata snapshot and every return CTA have ended.
        EP_CUDA_UNIFIED_CHECK(cuStreamWaitValue64(
            reinterpret_cast<CUstream>(stream.stream()),
            reinterpret_cast<CUdeviceptr>(certificate.data_ptr<int64_t>() + source_rank_idx),
            generation, CU_STREAM_WAIT_VALUE_EQ));
        certificate.record_stream(stream);
        streaming_lane_return_events[source_rank_idx] = EventHandle(stream);
        streaming_lane_return_submitted[source_rank_idx] = true;
    }

    std::optional<EventHandle> streaming_token_reduce(
        torch::Tensor combined_x, torch::Tensor topk_idx, torch::Tensor completed_tokens,
        const uint64_t& generation, const bool& final_scan, const bool& prepare_only) const {
        EP_HOST_ASSERT(get_env<int>("EP_EXPERIMENTAL_STREAMING_TOKEN_COMBINE", 0) != 0);
        EP_HOST_ASSERT(get_env<int>("CUDA_DEVICE_MAX_CONNECTIONS", 0) == 32);
        EP_HOST_ASSERT(streaming_lane_view_outstanding and generation == latest_streaming_generation);
        EP_HOST_ASSERT(latest_streaming_num_ranks == 8 and latest_streaming_num_local_experts == 32 and
                       nccl_context->num_scaleout_ranks == 1 and nccl_context->is_scaleup_nvlink);
        EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous() and
                       topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value);
        const int tokens = topk_idx.size(0), num_topk = topk_idx.size(1);
        const int capacity = latest_streaming_packed_src_metadata->size(0) / 8;
        EP_HOST_ASSERT(0 <= tokens and tokens <= capacity and capacity <= layout::WorkspaceLayout::kNumTokenReturnTokens);
        EP_HOST_ASSERT(combined_x.dim() == 2 and combined_x.is_contiguous() and
                       combined_x.size(0) == tokens and combined_x.size(1) == latest_streaming_packed_x->size(1) and
                       combined_x.scalar_type() == torch::kBFloat16);
        EP_HOST_ASSERT(completed_tokens.dim() == 1 and completed_tokens.is_contiguous() and
                       completed_tokens.numel() == tokens and completed_tokens.scalar_type() == torch::kInt64);
        for (const auto& tensor : {combined_x, topk_idx, completed_tokens}) {
            EP_HOST_ASSERT(tensor.is_cuda() and tensor.device() == latest_streaming_packed_x->device());
        }
        const auto stream = at::cuda::getCurrentCUDAStream();
        launch_streaming_token_reduce(
            combined_x.data_ptr(), topk_idx.data_ptr<topk_idx_t>(),
            reinterpret_cast<uint64_t*>(completed_tokens.data_ptr<int64_t>()),
            nccl_context->dev_comm, nccl_context->window, latest_streaming_return_buffer, workspace,
            nccl_context->scaleup_rank_idx, tokens, generation, 8, combined_x.size(1), capacity, 256, num_topk,
            stream, final_scan, prepare_only);
        if (not prepare_only) {
            combined_x.record_stream(stream); topk_idx.record_stream(stream); completed_tokens.record_stream(stream);
        }
        if (prepare_only or not final_scan) return std::nullopt;
        return EventHandle(stream);
    }

    std::optional<EventHandle> streaming_token_reduce_nonresident(
        torch::Tensor combined_x, torch::Tensor topk_idx, torch::Tensor completed_tokens,
        const uint64_t& generation, const bool& prepare_only) const {
        const int notification_mode = get_env<int>("EP_STREAMING_TOKEN_NONRESIDENT", 0);
        EP_HOST_ASSERT(notification_mode == 1 or notification_mode == 2);
        const bool eos_only = get_env<int>("EP_STREAMING_TOKEN_EOS_ONLY", 0) != 0;
        EP_HOST_ASSERT(not eos_only or notification_mode == 2);
        // Reuse the native shape/device checks and prepare both exact kernels
        // before any future-dependent graph or serving-stream wait is active.
        streaming_token_reduce(combined_x, topk_idx, completed_tokens, generation, false, true);
        const int tokens = topk_idx.size(0), topk = topk_idx.size(1);
        const int capacity = latest_streaming_packed_src_metadata->size(0) / 8;
        const int hidden = combined_x.size(1);
        const auto dev_comm = nccl_context->dev_comm;
        const auto window = nccl_context->window;
        const int source = nccl_context->scaleup_rank_idx;
        auto* return_buffer = latest_streaming_return_buffer;
        auto* job_workspace = workspace;
        const auto job_layout = layout::WorkspaceLayout(workspace, 1, 8, 256);
        auto* controls = job_layout.get_streaming_return_control_ptr(0);
        auto* layer = job_layout.get_streaming_layer_control_ptr();
        if (notification_mode == 2) {
            const auto stream = at::cuda::getCurrentCUDAStream();
            const auto launch = [&](bool final, bool prepare) {
                launch_streaming_token_reduce(combined_x.data_ptr(), topk_idx.data_ptr<topk_idx_t>(),
                    reinterpret_cast<uint64_t*>(completed_tokens.data_ptr<int64_t>()),
                    dev_comm, window, return_buffer, job_workspace, source, tokens, generation,
                    8, hidden, capacity, 256, topk, stream, final, prepare);
            };
            if (prepare_only) {
                launch(true, true);
                return std::nullopt;
            }
            auto* progress = &controls[0].reserved[1];
            const auto wait_for = [&](uint64_t threshold) {
                EP_CUDA_UNIFIED_CHECK(cuStreamWaitValue64(reinterpret_cast<CUstream>(stream.stream()),
                    reinterpret_cast<CUdeviceptr>(progress), (generation << 32) | threshold,
                    CU_STREAM_WAIT_VALUE_GEQ));
            };
            // Coalesce packet notifications into bounded partial reductions.
            // EOS satisfies milestones beyond the actual route count. Every
            // queued wait is outside the conditional FFN graph, occupies no
            // SM, and has already-submitted return producers.
            // The EOS-only ablation retains per-token payload publication and
            // per-source completion, but omits partial scans and their packet
            // notification traffic. The sentinel is still an eight-destination
            // payload-completion proof, never an all-source layer barrier.
            if (tokens and not eos_only) {
                std::vector<uint64_t> thresholds{1, static_cast<uint64_t>((tokens + 1) / 2),
                    static_cast<uint64_t>(tokens), static_cast<uint64_t>(2 * tokens),
                    static_cast<uint64_t>(4 * tokens)};
                thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
                for (const auto threshold : thresholds) {
                    wait_for(threshold);
                    launch(false, false);
                }
            }
            wait_for(0xffffffffull);
            CUDA_RUNTIME_CHECK(cudaMemsetAsync(&layer->reduce_completed_blocks, 0,
                                               sizeof(layer->reduce_completed_blocks), stream.stream()));
            EP_CUDA_UNIFIED_CHECK(cuStreamWriteValue64(reinterpret_cast<CUstream>(stream.stream()),
                reinterpret_cast<CUdeviceptr>(&layer->reduce_generation), generation, 0));
            launch(true, false);
            EP_CUDA_UNIFIED_CHECK(cuStreamWriteValue64(reinterpret_cast<CUstream>(stream.stream()),
                reinterpret_cast<CUdeviceptr>(&layer->drain_done_seq), generation, 0));
            for (auto tensor : {combined_x, topk_idx, completed_tokens}) tensor.record_stream(stream);
            return EventHandle(stream);
        }
        if (not nonresident_reducer)
            nonresident_reducer = std::make_unique<NonresidentReducer>(combined_x.get_device());
        const auto worker_stream = nonresident_reducer->get_stream();
        launch_streaming_token_reduce(combined_x.data_ptr(), topk_idx.data_ptr<topk_idx_t>(),
            reinterpret_cast<uint64_t*>(completed_tokens.data_ptr<int64_t>()),
            dev_comm, window, return_buffer, workspace, source, tokens, generation,
            8, hidden, capacity, 256, topk, worker_stream, true, true);
        if (prepare_only) return std::nullopt;

        const int timeout = num_cpu_timeout_secs;
        const int poll_us = get_env<int>("EP_STREAMING_TOKEN_NOTIFY_POLL_US", 25);
        EP_HOST_ASSERT(0 <= poll_us and poll_us <= 10000);
        auto* observer = nonresident_reducer.get();
        for (auto tensor : {combined_x, topk_idx, completed_tokens}) tensor.record_stream(worker_stream);
        observer->enqueue([=](const at::cuda::CUDAStream& stream, void* snapshot) {
            const auto start = std::chrono::steady_clock::now();
            std::array<uint64_t, 8> previous{};
            for (;;) {
                // A tiny copy-engine observation; no kernel occupies an SM
                // while waiting for remote FFN/return work. Hints only trigger
                // scans; payload reads still acquire native per-token proofs.
                CUDA_RUNTIME_CHECK(cudaMemcpyAsync(snapshot, controls, 8 * sizeof(streaming::ReturnControl),
                                                    cudaMemcpyDeviceToHost, stream.stream()));
                CUDA_RUNTIME_CHECK(cudaStreamSynchronize(stream.stream()));
                ++observer->polls;
                const auto* current = static_cast<const streaming::ReturnControl*>(snapshot);
                bool changed = false, all_ready = true;
                for (int d = 0; d < 8; ++d) {
                    const auto tag = current[d].reserved[0];
                    changed |= (tag >> 32) == generation and tag != previous[d];
                    previous[d] = tag;
                    all_ready &= current[d].return_done_seq == generation;
                }
                if (changed and not all_ready) {
                    launch_streaming_token_reduce(combined_x.data_ptr(), topk_idx.data_ptr<topk_idx_t>(),
                        reinterpret_cast<uint64_t*>(completed_tokens.data_ptr<int64_t>()),
                        dev_comm, window, return_buffer, job_workspace, source, tokens, generation,
                        8, hidden, capacity, 256, topk, stream, false);
                    ++observer->partial_scans;
                }
                if (all_ready) {
                    // Initialize the final grid without any CTA spin loop.
                    CUDA_RUNTIME_CHECK(cudaMemsetAsync(&layer->reduce_completed_blocks, 0,
                                                       sizeof(layer->reduce_completed_blocks), stream.stream()));
                    EP_CUDA_UNIFIED_CHECK(cuStreamWriteValue64(reinterpret_cast<CUstream>(stream.stream()),
                        reinterpret_cast<CUdeviceptr>(&layer->reduce_generation), generation, 0));
                    launch_streaming_token_reduce(combined_x.data_ptr(), topk_idx.data_ptr<topk_idx_t>(),
                        reinterpret_cast<uint64_t*>(completed_tokens.data_ptr<int64_t>()),
                        dev_comm, window, return_buffer, job_workspace, source, tokens, generation,
                        8, hidden, capacity, 256, topk, stream, true);
                    EP_CUDA_UNIFIED_CHECK(cuStreamWriteValue64(reinterpret_cast<CUstream>(stream.stream()),
                        reinterpret_cast<CUdeviceptr>(&layer->drain_done_seq), generation, 0));
                    CUDA_RUNTIME_CHECK(cudaStreamSynchronize(stream.stream()));
                    break;
                }
                EP_HOST_ASSERT(std::chrono::steady_clock::now() - start < std::chrono::seconds(timeout));
                if (poll_us) std::this_thread::sleep_for(std::chrono::microseconds(poll_us));
            }
        });
        // The job is already submitted. This waits in the stream dependency
        // machinery; it is neither a GPU polling kernel nor a host barrier.
        // FIFO completion is monotonic: a delayed consumer may observe N+1
        // after N, so GEQ must accept a completed newer generation.
        const auto serving = at::cuda::getCurrentCUDAStream();
        EP_CUDA_UNIFIED_CHECK(cuStreamWaitValue64(reinterpret_cast<CUstream>(serving.stream()),
            reinterpret_cast<CUdeviceptr>(&layer->drain_done_seq), generation, CU_STREAM_WAIT_VALUE_GEQ));
        return EventHandle(serving);
    }

    std::vector<uint64_t> streaming_token_reducer_stats() const {
        if (not nonresident_reducer) return {};
        return {nonresident_reducer->submitted.load(), nonresident_reducer->completed.load(),
                nonresident_reducer->polls.load(), nonresident_reducer->partial_scans.load()};
    }

    std::optional<EventHandle> streaming_combine_reduce_into(
        torch::Tensor combined_x, torch::Tensor topk_idx,
        const uint64_t& generation, const bool& prepare_only) const {
        EP_HOST_ASSERT(get_env<int>("EP_EXPERIMENTAL_STREAMING_LAYER") != 0);
        EP_HOST_ASSERT(streaming_lane_view_outstanding and
                       latest_streaming_packed_x.has_value() and
                       latest_streaming_packed_src_metadata.has_value());
        EP_HOST_ASSERT(nccl_context->num_scaleout_ranks == 1 and
                       nccl_context->is_scaleup_nvlink);
        EP_HOST_ASSERT(generation == latest_streaming_generation and
                       latest_streaming_return_buffer != nullptr);
        EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_cuda() and
                       topk_idx.is_contiguous() and topk_idx.scalar_type() ==
                           c10::CppTypeToScalarType<topk_idx_t>::value);
        const int tokens = topk_idx.size(0), hidden = latest_streaming_packed_x->size(1);
        const int capacity = latest_streaming_packed_src_metadata->size(0) /
                             latest_streaming_num_ranks;
        EP_HOST_ASSERT(0 <= tokens and tokens <= capacity);
        EP_HOST_ASSERT(combined_x.dim() == 2 and combined_x.is_cuda() and
                       combined_x.is_contiguous() and
                       combined_x.scalar_type() == torch::kBFloat16 and
                       combined_x.size(0) == tokens and combined_x.size(1) == hidden and
                       combined_x.device() == latest_streaming_packed_x->device() and
                       topk_idx.device() == combined_x.device());
        const auto stream = at::cuda::getCurrentCUDAStream();
        launch_streaming_combine_reduce(
            combined_x.data_ptr(), topk_idx.data_ptr<topk_idx_t>(),
            nccl_context->dev_comm, nccl_context->window,
            latest_streaming_return_buffer, workspace,
            nccl_context->scaleup_rank_idx, tokens, generation,
            latest_streaming_num_ranks, hidden, capacity,
            latest_streaming_num_ranks * latest_streaming_num_local_experts,
            topk_idx.size(1), stream, prepare_only);
        if (prepare_only) return std::nullopt;
        combined_x.record_stream(stream);
        topk_idx.record_stream(stream);
        return EventHandle(stream);
    }

    std::tuple<torch::Tensor, EventHandle> streaming_combine_reduce(
        torch::Tensor topk_idx,
        const uint64_t& generation) const {
        EP_HOST_ASSERT(get_env<int>("EP_EXPERIMENTAL_STREAMING_LAYER") != 0 and
                       "Streaming layer reduce is disabled");
        EP_HOST_ASSERT(streaming_lane_view_outstanding and
                       latest_streaming_packed_x.has_value());
        EP_HOST_ASSERT(nccl_context->num_scaleout_ranks == 1 and
                       nccl_context->is_scaleup_nvlink);
        EP_HOST_ASSERT(generation == latest_streaming_generation);
        EP_HOST_ASSERT(latest_streaming_return_buffer != nullptr);
        EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_cuda() and
                       topk_idx.is_contiguous() and
                       topk_idx.scalar_type() ==
                           c10::CppTypeToScalarType<topk_idx_t>::value);
        const int num_combined_tokens = topk_idx.size(0);
        const int num_topk = topk_idx.size(1);
        const int hidden = latest_streaming_packed_x->size(1);
        const int num_max_tokens_per_rank =
            latest_streaming_packed_src_metadata->size(0) /
            latest_streaming_num_ranks;
        // Expert GEMM and weighted return always produce BF16, regardless of
        // whether dispatch transported BF16 or FP8 activations.
        auto combined_x = torch::empty(
            {num_combined_tokens, hidden},
            latest_streaming_packed_x->options().dtype(torch::kBFloat16));
        const auto stream = at::cuda::getCurrentCUDAStream();
        launch_streaming_combine_reduce(
            combined_x.data_ptr(), topk_idx.data_ptr<topk_idx_t>(),
            nccl_context->dev_comm, nccl_context->window,
            latest_streaming_return_buffer, workspace,
            nccl_context->scaleup_rank_idx,
            num_combined_tokens, generation,
            latest_streaming_num_ranks, hidden,
            num_max_tokens_per_rank,
            latest_streaming_num_ranks * latest_streaming_num_local_experts,
            num_topk, stream);
        topk_idx.record_stream(stream);
        combined_x.record_stream(stream);
        return {combined_x, EventHandle(stream)};
    }

    std::tuple<int, int> get_physical_domain_size() const {
        return {nccl_context->num_rdma_ranks, nccl_context->num_nvl_ranks};
    }

    std::tuple<int, int> get_logical_domain_size() const {
        return {nccl_context->num_scaleout_ranks, nccl_context->num_scaleup_ranks};
    }

    // ReSharper disable once CppMemberFunctionMayBeStatic
    void barrier(const bool& use_comm_stream, const bool& with_cpu_sync, const bool& sequential = true) const {
        const auto compute_stream = at::cuda::getCurrentCUDAStream();
        const auto stream = use_comm_stream ? comm_stream : compute_stream;
        if (use_comm_stream)
            stream_wait(comm_stream, compute_stream);

        // Wait all streams to finish on this GPU
        if (with_cpu_sync)
            CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

        // Launch GPU barrier
        launch_barrier(nccl_context->dev_comm, nccl_context->window,
                       workspace,
                       nccl_context->scaleout_rank_idx, nccl_context->scaleup_rank_idx,
                       nccl_context->num_scaleout_ranks, nccl_context->num_scaleup_ranks,
                       num_gpu_timeout_cycles,
                       nccl_context->is_scaleup_nvlink,
                       sequential,
                       stream);

        // Let CPU wait
        if (with_cpu_sync)
            CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

        // Compute stream should also wait for the barrier
        if (use_comm_stream)
            stream_wait(compute_stream, comm_stream);
    }

    void engram_write(const torch::Tensor& storage, const std::optional<torch::Tensor>& sf) {
        // Ensure previous fetch are finished
        barrier(false, true);

        const auto compute_stream = at::cuda::getCurrentCUDAStream();

        // Check storage
        const auto [num_entries, hidden] = get_shape<2>(storage);
        EP_HOST_ASSERT(storage.scalar_type() == torch::kBFloat16 or
                       storage.scalar_type() == torch::kFloat8_e4m3fn);
        EP_HOST_ASSERT(storage.is_cuda() and storage.is_contiguous());
        num_engram_entries = num_entries, engram_hidden = hidden;

        // Store globally-replicated FP8 scaling factors for local gather during fetch.
        if (sf.has_value())
            EP_HOST_ASSERT(sf->dim() == 2 and sf->is_cuda() and sf->is_contiguous() and
                           sf->element_size() == sizeof(sf_pack_t));
        engram_sf = sf;

        // Write storage to CPU segment at back of buffer
        EP_HOST_ASSERT(storage.nbytes() <= num_cpu_buffer_bytes and "Engram storage exceeds CPU buffer size");
        const auto cpu_write_offset = allow_hybrid_mode
            ? static_cast<int64_t>(nccl_context->scaleup_rank_idx) * num_cpu_buffer_bytes : 0;
        CUDA_RUNTIME_CHECK(cudaMemcpyAsync(
            math::advance_ptr(buffer, num_gpu_buffer_bytes + cpu_write_offset),
            storage.data_ptr(), storage.nbytes(),
            cudaMemcpyDeviceToDevice, compute_stream));

        // Ensure data is visible for all ranks
        barrier(false, true);
    }

    std::function<std::tuple<torch::Tensor, std::optional<torch::Tensor>>()>
    engram_fetch(const torch::Tensor& indices, int num_qps, const bool& use_tma_aligned_col_major_sf) const {
        const auto use_fp8 = engram_sf.has_value();
        const auto fetched_dtype = use_fp8 ? torch::kFloat8_e4m3fn : torch::kBFloat16;
        const int elem_size = use_fp8 ? sizeof(__nv_fp8_e4m3) : sizeof(nv_bfloat16);
        const auto [num_tokens, num_entries_per_token] = get_shape<2>(indices);
        EP_HOST_ASSERT(indices.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(indices.is_cuda() and indices.is_contiguous());
        EP_HOST_ASSERT(num_tokens * num_entries_per_token * engram_hidden * elem_size <= num_gpu_buffer_bytes);

        // Calculate a QP count
        if (num_qps == 0)
            num_qps = nccl_context->num_allocated_qps;

        // Return tensor from the raw buffer: each token's entries are concatenated along hidden
        EP_HOST_ASSERT(num_engram_entries > 0);
        const auto fetched = torch::from_blob(
            buffer,
            {num_tokens, engram_hidden * num_entries_per_token},
            torch::TensorOptions().dtype(fetched_dtype).device(torch::kCUDA)
        );

        auto fetched_sf = std::optional<torch::Tensor>();
        void* sf_table_ptr = nullptr;
        void* fetched_sf_ptr = nullptr;
        int num_sf_packs = 0, sf_token_stride = 0, sf_hidden_stride = 0;
        if (use_fp8) {
            num_sf_packs = static_cast<int>(engram_sf->size(1));
            if (use_tma_aligned_col_major_sf) {
                // TMA-aligned column-major layout for the next GEMM input
                sf_token_stride = 1, sf_hidden_stride = math::align(num_tokens, kNumAlignedSFPacks);
            } else {
                sf_token_stride = num_entries_per_token * num_sf_packs, sf_hidden_stride = 1;
            }
            fetched_sf = torch::empty_strided({num_tokens, num_entries_per_token * num_sf_packs},
                                              {sf_token_stride, sf_hidden_stride}, engram_sf->options());
            sf_table_ptr = engram_sf->data_ptr();
            fetched_sf_ptr = fetched_sf->data_ptr();
        }

        // Last issued Gin requests
        const auto num_gin_ranks = allow_hybrid_mode
            ? nccl_context->num_scaleout_ranks
            : nccl_context->num_ranks;
        const auto last_gin_requests = torch::empty(
            {num_gin_ranks * num_qps, sizeof(ncclGinRequest_t)},
            torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA)
        );

        // Launch the fetch kernel
        launch_engram_fetch(
            nccl_context->dev_comm, nccl_context->window,
            math::advance_ptr(buffer, num_gpu_buffer_bytes),
            fetched.data_ptr(),
            indices.data_ptr<int>(),
            static_cast<ncclGinRequest_t*>(last_gin_requests.data_ptr()),
            sf_table_ptr, fetched_sf_ptr, sf_token_stride, sf_hidden_stride,
            num_engram_entries,
            engram_hidden, elem_size, num_sf_packs,
            num_entries_per_token,
            num_tokens,
            nccl_context->num_scaleout_ranks,
            nccl_context->num_scaleup_ranks,
            num_cpu_buffer_bytes,
            num_qps,
            allow_hybrid_mode,
            at::cuda::getCurrentCUDAStream()
        );

        return [=, this]() -> std::tuple<torch::Tensor, std::optional<torch::Tensor>> {
            // Wait for all RDMA gets to complete
            launch_engram_fetch_wait(
                static_cast<ncclGinRequest_t*>(last_gin_requests.data_ptr()),
                nccl_context->dev_comm,
                nccl_context->window,
                nccl_context->num_scaleout_ranks,
                nccl_context->num_scaleup_ranks,
                num_qps,
                allow_hybrid_mode,
                at::cuda::getCurrentCUDAStream()
            );
            return {fetched, fetched_sf};
        };
    }

    void pp_set_config(const int64_t& num_max_tensor_bytes, const int& num_max_inflight_tensors) {
        // Flush previous operations
        barrier(false, true);

        EP_HOST_ASSERT(num_max_tensor_bytes > 0 and num_max_inflight_tensors > 0);
        EP_HOST_ASSERT(num_max_tensor_bytes * num_max_inflight_tensors * 2 * 2 <= num_buffer_bytes);
        this->prev_rank_idx = (nccl_context->rank_idx + nccl_context->num_ranks - 1) % nccl_context->num_ranks;
        this->next_rank_idx = (nccl_context->rank_idx + 1) % nccl_context->num_ranks;
        this->num_max_pp_tensor_bytes = math::align<int64_t>(num_max_tensor_bytes, 32);
        this->num_max_pp_inflight_tensors = num_max_inflight_tensors;
    }

    void pp_send(const torch::Tensor& x, const int& dst_rank_idx, const int& num_sms) const {
        EP_HOST_ASSERT(num_max_pp_tensor_bytes > 0 and num_max_pp_inflight_tensors > 0);
        EP_HOST_ASSERT(x.is_cuda() and x.is_contiguous() and x.nbytes() <= num_max_pp_tensor_bytes);
        EP_HOST_ASSERT(dst_rank_idx == prev_rank_idx or dst_rank_idx == next_rank_idx);

        launch_pp_send(
            nccl_context->dev_comm, nccl_context->window,
            x.data_ptr(), x.nbytes(),
            buffer, workspace,
            nccl_context->rank_idx, dst_rank_idx, nccl_context->num_ranks,
            num_max_pp_tensor_bytes,
            num_max_pp_inflight_tensors,
            num_sms == 0 ? jit::device_runtime->get_num_sms() : num_sms,
            num_gpu_timeout_cycles,
            jit::device_runtime->get_num_smem_bytes(),
            at::cuda::getCurrentCUDAStream()
        );
    }

    void pp_recv(const torch::Tensor& x, const int& src_rank_idx, const int& num_sms) const {
        EP_HOST_ASSERT(num_max_pp_tensor_bytes > 0 and num_max_pp_inflight_tensors > 0);
        EP_HOST_ASSERT(x.is_cuda() and x.is_contiguous() and x.nbytes() <= num_max_pp_tensor_bytes);
        EP_HOST_ASSERT(src_rank_idx == prev_rank_idx or src_rank_idx == next_rank_idx);

        launch_pp_recv(
            nccl_context->dev_comm, nccl_context->window,
            x.data_ptr(), x.nbytes(),
            buffer, workspace,
            nccl_context->rank_idx, src_rank_idx, nccl_context->num_ranks,
            num_max_pp_tensor_bytes,
            num_max_pp_inflight_tensors,
            num_sms == 0 ? jit::device_runtime->get_num_sms() : num_sms,
            num_gpu_timeout_cycles,
            jit::device_runtime->get_num_smem_bytes(),
            at::cuda::getCurrentCUDAStream()
        );
    }

    void agrs_set_config(const int64_t& num_max_session_bytes,
                         const int& new_num_max_agrs_per_session) {
        // Flush previous operations
        barrier(true, true);

        EP_HOST_ASSERT(nccl_context->num_ranks > 1);
        EP_HOST_ASSERT(num_max_session_bytes > 0 and new_num_max_agrs_per_session > 0);
        EP_HOST_ASSERT(num_max_session_bytes <= num_buffer_bytes);
        EP_HOST_ASSERT(new_num_max_agrs_per_session <= layout::WorkspaceLayout::kNumMaxInflightAGRS);
        EP_HOST_ASSERT(nccl_context->num_nvl_ranks == nccl_context->num_ranks);
        this->num_max_agrs_session_bytes = math::align<int64_t>(num_max_session_bytes, 32);
        this->num_max_agrs_per_session = new_num_max_agrs_per_session;
    }

    void create_agrs_session() {
        EP_HOST_ASSERT(not agrs_in_session);
        agrs_in_session = true;
        agrs_buffer_offset = 0;
        agrs_buffer_slot_idx = 0;
        agrs_session_idx += 1;
    }

    void destroy_agrs_session() {
        // Must be in a session
        EP_HOST_ASSERT(agrs_in_session);
        agrs_in_session = false;

        // Wait compute stream
        stream_wait(comm_stream, at::cuda::getCurrentCUDAStream());

        // Notify that the buffer is now available & Wait for the buffer to be ready
        // NOTES: self-wait is guaranteed by in-stream order
        std::vector<void*> write_ptrs(nccl_context->num_ranks - 1);
        std::vector<void*> wait_ptrs(nccl_context->num_ranks - 1);
        for (int i = 0; i < nccl_context->num_ranks - 1; ++ i) {
            const auto dst_rank_idx = (nccl_context->rank_idx + i + 1) % nccl_context->num_ranks;
            write_ptrs[i] = static_cast<int*>(
                nccl_context->get_sym_ptr(workspace_layout_wo_expert->get_agrs_session_signal_ptr(nccl_context->rank_idx), dst_rank_idx));
            wait_ptrs[i] = workspace_layout_wo_expert->get_agrs_session_signal_ptr(dst_rank_idx);
        }
        cuda_driver::batched_write_and_wait(comm_stream, write_ptrs, wait_ptrs, agrs_session_idx);
    }

    std::vector<torch::Tensor> agrs_get_inplace_tensor(const std::vector<int64_t>& num_bytes_list) const {
        EP_HOST_ASSERT(num_bytes_list.size() >= 1);
        EP_HOST_ASSERT(num_max_agrs_session_bytes > 0 and num_max_agrs_per_session > 0 and agrs_in_session);

        std::vector<torch::Tensor> out;
        out.reserve(num_bytes_list.size());
        int64_t offset = agrs_buffer_offset;
        for (const auto& num_bytes: num_bytes_list) {
            EP_HOST_ASSERT(offset + num_bytes * nccl_context->num_ranks <= num_max_agrs_session_bytes and
                           agrs_buffer_slot_idx < num_max_agrs_per_session and
                           "Not enough session buffer size. Did you forget to flush session?");
            out.push_back(torch::from_blob(math::advance_ptr(buffer, offset + num_bytes * nccl_context->rank_idx),
                          {num_bytes}, torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA)));
            offset += math::align<int64_t>(num_bytes * nccl_context->num_ranks, 32);
        }
        return out;
    }

    std::pair<std::vector<torch::Tensor>, std::function<void()>>
    all_gather(const std::vector<torch::Tensor>& tensors) {
        const int num_tensors = tensors.size();
        EP_HOST_ASSERT(num_max_agrs_session_bytes > 0 and num_max_agrs_per_session > 0 and agrs_in_session);
        EP_HOST_ASSERT(num_tensors >= 1);

        int num_copies = 0;
        std::vector<int64_t> offset(num_tensors);
        for (int i = 0; i < num_tensors; ++ i) {
            const auto& x = tensors[i];
            EP_HOST_ASSERT(x.is_contiguous());

            const auto x_offset = math::ptr_diff(x.data_ptr(), buffer);
            const bool is_inplace = 0 <= x_offset and x_offset < num_max_agrs_session_bytes;
            offset[i] = agrs_buffer_offset;
            num_copies += nccl_context->num_ranks - is_inplace;
            agrs_buffer_offset += math::align<int64_t>(x.nbytes() * nccl_context->num_ranks, 32);
            EP_HOST_ASSERT(not is_inplace or x.data_ptr() == math::advance_ptr(buffer, offset[i] + x.nbytes() * nccl_context->rank_idx));
        }
        EP_HOST_ASSERT(agrs_buffer_offset <= num_max_agrs_session_bytes and
                       agrs_buffer_slot_idx < num_max_agrs_per_session and
                       "Not enough session buffer size. Did you forget to flush session?");

        // Wait compute stream
        const auto compute_stream = at::cuda::getCurrentCUDAStream();
        stream_wait(comm_stream, compute_stream);

        // Send data to all ranks
        std::vector<size_t> sizes(num_copies);
        std::vector<void*> dst_ptrs(num_copies), src_ptrs(num_copies);
        int count = 0;
        for (int i = 0; i < nccl_context->num_ranks; ++ i) {
            for (int j = 0; j < num_tensors; ++ j) {
                const auto& x = tensors[j];
                const auto dst_rank_idx = (nccl_context->rank_idx + i) % nccl_context->num_ranks;
                void* src_ptr = x.data_ptr();
                void* dst_ptr =
                    nccl_context->get_sym_ptr(math::advance_ptr(buffer, offset[j] + x.nbytes() * nccl_context->rank_idx), dst_rank_idx);
                if (src_ptr != dst_ptr) {
                    src_ptrs[count] = src_ptr;
                    dst_ptrs[count] = dst_ptr;
                    sizes[count] = x.nbytes();
                    count += 1;
                }
            }
        }
        cudaMemcpyAttributes attrs = {
            .srcAccessOrder = cudaMemcpySrcAccessOrderStream,
            .flags = cudaMemcpyFlagPreferOverlapWithCompute
        };
#if defined(CUDART_VERSION) and CUDART_VERSION >= 13000
        CUDA_RUNTIME_CHECK(cudaMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), num_copies, attrs, comm_stream));
#else
        CUDA_RUNTIME_CHECK(cudaMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), num_copies, attrs, nullptr, comm_stream));
#endif

        // Wait for data from other ranks
        const int current_session = agrs_session_idx;
        const int slot_idx = agrs_buffer_slot_idx;
        agrs_buffer_slot_idx += 1;
        std::vector<void*> write_ptrs(nccl_context->num_ranks - 1);
        std::vector<void*> wait_ptrs(nccl_context->num_ranks - 1);
        for (int i = 0; i < nccl_context->num_ranks - 1; ++ i) {
            const auto dst_rank_idx = (nccl_context->rank_idx + i + 1) % nccl_context->num_ranks;
            write_ptrs[i] = nccl_context->get_sym_ptr(
                workspace_layout_wo_expert->get_agrs_recv_signal_ptr(slot_idx, nccl_context->rank_idx), dst_rank_idx);
            wait_ptrs[i] = workspace_layout_wo_expert->get_agrs_recv_signal_ptr(slot_idx, dst_rank_idx);
        }
        cuda_driver::batched_write_and_wait(comm_stream, write_ptrs, wait_ptrs, current_session);

        // Build output tensors eagerly
        std::vector<torch::Tensor> out(num_tensors);
        for (int i = 0; i < num_tensors; ++ i) {
            auto shape = tensors[i].sizes().vec();
            shape.insert(shape.begin(), nccl_context->num_ranks);
            out[i] = torch::from_blob(math::advance_ptr(buffer, offset[i]), shape, tensors[i].options());
        }

        // Return tensors and a handle to wait for data arrival
        const auto event = EventHandle(comm_stream);
        auto handle = [=, this]() {
            EP_HOST_ASSERT(compute_stream == at::cuda::getCurrentCUDAStream());
            EP_HOST_ASSERT(agrs_in_session and current_session == this->agrs_session_idx);
            stream_wait(compute_stream, event);
        };
        return {std::move(out), std::move(handle)};
    }

    torch::cuda::CUDAStream stream_control_prologue(const std::optional<EventHandle>& previous_event,
                                                    const bool& allocate_on_comm_stream,
                                                    const bool& async_with_compute_stream) const {
        // Allocate all tensors on communication stream if set
        // NOTES: do not allocate tensors upfront!
        const auto compute_stream = at::cuda::getCurrentCUDAStream();
        if (allocate_on_comm_stream)
            at::cuda::setCurrentCUDAStream(comm_stream);

        // Assertion for safety
        // `previous_event` implicitly means the overlapping computation kernels are launched first,
        // in order not to use the memory on the compute stream, we must allocate on the communication stream.
        // If you launch the communication kernels firstly, then `previous_event` must be unnecessary.
        if (previous_event.has_value())
            EP_HOST_ASSERT(allocate_on_comm_stream);

        // Wait previous tasks to finish
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else {
            stream_wait(comm_stream, compute_stream);
        }
        return compute_stream;
    }

    void stream_control_before_epilogue(const std::optional<EventHandle>& previous_event_before_epilogue) const {
        if (previous_event_before_epilogue.has_value())
            stream_wait(comm_stream, previous_event_before_epilogue.value());
    }

    std::optional<EventHandle> stream_control_epilogue_on_stream(
                                                       const std::vector<std::optional<torch::Tensor>>& tensors,
                                                       const at::cuda::CUDAStream& compute_stream,
                                                       const at::cuda::CUDAStream& completion_stream,
                                                       const bool& also_record_comm_stream,
                                                       const bool& allocate_on_comm_stream,
                                                       const bool& async_with_compute_stream) const {
        // Ensure memory access safety between two streams
        std::optional<EventHandle> event;
        if (async_with_compute_stream) {
            event = EventHandle(completion_stream);

            // NOTES: this environment only applies to V2 APIs
            if (get_env<int>("EP_AVOID_RECORD_STREAM", 0)) {
                event->tensors_to_record = tensors;
            } else {
                for (auto& t: tensors) if (t.has_value()) {
                    t->record_stream(compute_stream);
                    t->record_stream(completion_stream);
                    if (also_record_comm_stream and comm_stream.id() != completion_stream.id())
                        t->record_stream(comm_stream);
                }
            }
        } else {
            stream_wait(compute_stream, completion_stream);
        }

        // Switch back compute stream
        if (allocate_on_comm_stream)
            at::cuda::setCurrentCUDAStream(compute_stream);

        // The CUDA event marking the finishing
        return event;
    }

    std::optional<EventHandle> stream_control_epilogue(const std::vector<std::optional<torch::Tensor>>& tensors,
                                                       const at::cuda::CUDAStream& compute_stream,
                                                       const bool& allocate_on_comm_stream,
                                                       const bool& async_with_compute_stream) const {
        return stream_control_epilogue_on_stream(
            tensors, compute_stream, comm_stream, false,
            allocate_on_comm_stream, async_with_compute_stream);
    }

    static int64_t get_dispatch_buffer_size(const int& num_max_tokens_per_rank,
                                            const int& hidden, const int& num_sf_packs, const int& num_topk,
                                            const int& elem_size,
                                            const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                                            const bool& is_scaleup_nvlink) {
        const auto num_ranks = num_scaleup_ranks * num_scaleout_ranks;
        const auto token_layout = get_dispatch_token_layout(hidden, elem_size, num_sf_packs, num_topk);

        if (num_scaleout_ranks == 1) {
            // Direct dispatch
            const auto send_buffer_layout = layout::BufferLayout<false>(
                token_layout, is_scaleup_nvlink ? 0 : 1, num_max_tokens_per_rank);
            const auto recv_buffer_layout = layout::BufferLayout<false>(
                token_layout, num_ranks, num_max_tokens_per_rank);
            return send_buffer_layout.get_num_bytes() + recv_buffer_layout.get_num_bytes();
        } else {
            // Hybrid dispatch
            const auto scaleup_recv_buffer = layout::BufferLayout<false>(
                token_layout, num_scaleup_ranks, num_scaleout_ranks * num_max_tokens_per_rank);
            const auto scaleout_send_buffer = layout::BufferLayout<false>(
                token_layout, 1, num_max_tokens_per_rank);
            const auto scaleout_recv_buffer = layout::BufferLayout<false>(
                token_layout, num_scaleout_ranks,
                /* kNumChannels * kNumMaxTokensPerChannel */ num_max_tokens_per_rank + kNumMaxChannels);
            return scaleup_recv_buffer.get_num_bytes() +
                   scaleout_send_buffer.get_num_bytes() +
                   scaleout_recv_buffer.get_num_bytes();
        }
    }

    static int64_t get_combine_buffer_size(const int& num_max_tokens_per_rank, const int& hidden, const int& num_topk,
                                           const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                                           const bool& is_scaleup_nvlink,
                                           const bool& allow_multiple_reduction) {
        const auto num_ranks = num_scaleup_ranks * num_scaleout_ranks;
        const auto token_layout = get_combine_token_layout(hidden, sizeof(nv_bfloat16), num_topk);

        if (num_scaleout_ranks == 1) {
            // Direct combine
            // Streaming return addresses one slot per destination rank.  The
            // regular multiple-reduction layout needs only min(ranks, top-k),
            // which is too small for EP8 models whose router top-k is smaller.
            const auto num_tokens_in_layout =
                get_env<int>("EP_EXPERIMENTAL_STREAMING_LAYER") != 0
                    ? num_ranks
                    : (allow_multiple_reduction ? std::min(num_ranks, num_topk) : num_topk);
            const auto send_buffer_layout = layout::BufferLayout<false>(
                token_layout, is_scaleup_nvlink ? 0 : num_ranks,
                // For single reduction cases, the maximum number of received tokens is
                // `num_ranks * num_topk * num_max_tokens_per_rank` (we assume the bad case of `do_expand=True`)
                num_max_tokens_per_rank * (allow_multiple_reduction ? 1 : num_topk));
            const auto recv_buffer_layout = layout::BufferLayout<false>(
                token_layout, num_tokens_in_layout, num_max_tokens_per_rank);
            return send_buffer_layout.get_num_bytes() + recv_buffer_layout.get_num_bytes();
        } else {
            // Hybrid combine
            const int num_tokens_in_scaleup_layout = allow_multiple_reduction ? std::min(num_scaleup_ranks, num_topk) : num_topk;
            const int num_tokens_in_scaleout_layout = allow_multiple_reduction ? std::min(num_scaleout_ranks, num_topk) : num_topk;
            const auto scaleup_recv_buffer = layout::BufferLayout<false>(
                token_layout, num_tokens_in_scaleup_layout, num_scaleout_ranks * num_max_tokens_per_rank);
            const auto scaleout_recv_buffer = layout::BufferLayout<false>(
                token_layout, num_tokens_in_scaleout_layout, num_max_tokens_per_rank);
            const auto scaleout_send_buffer = layout::BufferLayout<false>(
                token_layout, allow_multiple_reduction ? 1 : num_topk,
                /* kNumChannels * num_scaleout_ranks * kNumMaxTokensPerChannel */
                num_scaleout_ranks * (num_max_tokens_per_rank + kNumMaxChannels));
            return scaleup_recv_buffer.get_num_bytes() +
                   scaleout_send_buffer.get_num_bytes() +
                   scaleout_recv_buffer.get_num_bytes();
        }
    }

    static int64_t calculate_buffer_size(const int64_t& nccl_comm,
                                         const int& num_max_tokens_per_rank, const int& hidden,
                                         int num_topk, const bool& use_fp8_dispatch,
                                         const bool& allow_hybrid_mode,
                                         const bool& allow_multiple_reduction) {
        EP_HOST_ASSERT(num_max_tokens_per_rank > 0 and hidden > 0);

        // The worst case SF bytes must be less than the main part
        EP_HOST_ASSERT(math::ceil_div(hidden, 32) * sizeof(float) <= hidden);

        // NOTES: there are lots of `kNumTopk <= 32` restrictions, so we use 32 to calculate token size
        num_topk = num_topk == 0 ? 32 : num_topk;

        // Topology
        const auto [num_rdma_ranks, num_nvl_ranks] = nccl::get_physical_domain_size(nccl_comm);
        const auto [num_scaleout_ranks, num_scaleup_ranks] = nccl::get_logical_domain_size(nccl_comm, allow_hybrid_mode);
        const auto is_scaleup_nvlink = num_scaleup_ranks == num_nvl_ranks;

        // Dispatch size
        const auto elem_size = use_fp8_dispatch ? sizeof(__nv_fp8_e4m3) : sizeof(nv_bfloat16);
        const auto num_sf_packs = use_fp8_dispatch ? math::ceil_div(hidden, 32) : 0; // An approximation for number of SF packs
        const auto num_dispatch_bytes = get_dispatch_buffer_size(
            num_max_tokens_per_rank, hidden, num_sf_packs, num_topk, elem_size,
            num_scaleout_ranks, num_scaleup_ranks,
            is_scaleup_nvlink);

        // Combine layout
        const auto num_combine_bytes = get_combine_buffer_size(
            num_max_tokens_per_rank, hidden, num_topk,
            num_scaleout_ranks, num_scaleup_ranks,
            is_scaleup_nvlink, allow_multiple_reduction);

        // The regular path serializes dispatch and combine and can overlay the
        // same region.  Streaming layers overlap them, so reserve disjoint
        // symmetric regions with an aligned boundary between the layouts.
        if (get_env<int>("EP_EXPERIMENTAL_STREAMING_LANES") != 0 and
            get_env<int>("EP_EXPERIMENTAL_STREAMING_LAYER") != 0) {
            return math::align(
                math::align(num_dispatch_bytes, symmetric::kNumAlignmentBytes) +
                    num_combine_bytes,
                symmetric::kNumAlignmentBytes);
        }
        return math::align(
            std::max(num_dispatch_bytes, num_combine_bytes),
            symmetric::kNumAlignmentBytes);
    }

    static symmetric::cpu_handle_t create_cpu_handle(const int64_t& num_cpu_bytes) {
        EP_HOST_ASSERT(num_cpu_bytes > 0 and num_cpu_bytes % symmetric::kNumAlignmentBytes == 0);
        return symmetric::HybridElasticSymmetricMemory::create_cpu_handle(num_cpu_bytes);
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>,
               std::optional<torch::Tensor>, std::optional<torch::Tensor>,
               std::optional<torch::Tensor>,
               int, int,
               std::vector<int>,
               torch::Tensor, torch::Tensor, torch::Tensor,
               torch::Tensor, torch::Tensor,
               std::optional<torch::Tensor>, std::optional<torch::Tensor>,
               std::optional<EventHandle>>
    dispatch(const torch::Tensor& x,
             const std::optional<torch::Tensor>& sf,
             const torch::Tensor& topk_idx,
             const std::optional<torch::Tensor>& topk_weights,
             const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
             const std::optional<int>& cached_num_recv_tokens,
             const std::optional<int>& cached_num_expanded_tokens,
             const std::optional<std::vector<int>>& cached_num_recv_tokens_per_expert_list,
             const std::optional<torch::Tensor>& cached_psum_num_recv_tokens_per_scaleup_rank,
             const std::optional<torch::Tensor>& cached_psum_num_recv_tokens_per_expert,
             const std::optional<torch::Tensor>& cached_num_unaligned_recv_tokens_per_expert,
             const std::optional<torch::Tensor>& cached_dst_buffer_slot_idx,
             const std::optional<torch::Tensor>& cached_token_metadata_at_forward,
             const std::optional<torch::Tensor>& cached_recv_src_metadata,
             const std::optional<torch::Tensor>& cached_channel_linked_list,
             const int& num_max_tokens_per_rank,
             const int& num_experts, const int& expert_alignment,
             const int& num_sms, const int& num_qps,
             const std::optional<EventHandle>& previous_event,
             const std::optional<EventHandle>& previous_event_before_epilogue,
             const bool& async_with_compute_stream,
             const bool& allocate_on_comm_stream,
             const bool& do_handle_copy, const bool& do_cpu_sync,
             const bool& do_expand, const bool& do_zero_padding,
             const bool& use_tma_aligned_col_major_sf,
             const std::optional<std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, uintptr_t>>& single_slot,
             const std::optional<bool>& use_streaming_lanes) const {
        // Check SM count
        EP_HOST_ASSERT(num_sms > 0);

        // Zero padding only makes sense with expand mode
        EP_HOST_ASSERT(not do_zero_padding or do_expand);

        // Cached mode must have responding handles
        const bool cached_mode = cached_num_recv_tokens.has_value();
        if (cached_mode) {
            EP_HOST_ASSERT(cached_num_recv_tokens.has_value());
            EP_HOST_ASSERT(cached_num_recv_tokens_per_expert_list.has_value());
            EP_HOST_ASSERT(cached_num_expanded_tokens.has_value());
            EP_HOST_ASSERT(cached_psum_num_recv_tokens_per_scaleup_rank.has_value());
            EP_HOST_ASSERT(cached_psum_num_recv_tokens_per_expert.has_value());
            EP_HOST_ASSERT(cached_dst_buffer_slot_idx.has_value());

            // Hybrid kernels require more
            if (nccl_context->num_scaleout_ranks > 1) {
                EP_HOST_ASSERT(cached_token_metadata_at_forward.has_value());
                EP_HOST_ASSERT(cached_channel_linked_list.has_value());
            }
        }

        // Check data tensor
        const auto [num_tokens, hidden] = get_shape<2>(x);
        const auto num_hidden_bytes = hidden * static_cast<int>(x.element_size());
        const auto num_local_experts = num_experts / nccl_context->num_ranks;
        EP_HOST_ASSERT(x.is_cuda() and x.is_contiguous());
        EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);
        EP_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);

        // Check SF stuffs
        int num_sf_packs = 0;
        void* sf_ptr = nullptr;
        int sf_token_stride = 0, sf_hidden_stride = 0;
        if (sf.has_value()) {
            // SF must be FP32 or packed UE8M0x4
            const auto [num_tokens_, num_sf_packs_] = get_shape<2>(sf.value());
            EP_HOST_ASSERT(num_tokens == num_tokens_);
            EP_HOST_ASSERT(sf->is_cuda());
            EP_HOST_ASSERT(sf->element_size() == sizeof(sf_pack_t));
            num_sf_packs = num_sf_packs_;
            sf_ptr = sf->data_ptr();
            sf_token_stride = sf->stride(0);
            sf_hidden_stride = sf->stride(1);
        }

        // Check top-k stuffs
        const auto [num_tokens_, num_topk] = get_shape<2>(topk_idx);
        EP_HOST_ASSERT(num_tokens == num_tokens_);
        EP_HOST_ASSERT(topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value);
        EP_HOST_ASSERT(topk_idx.is_cuda() and topk_idx.is_contiguous());

        // Weights are optional for training backward
        float* topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            const auto [num_tokens__, num_topk_] = get_shape<2>(topk_weights.value());
            EP_HOST_ASSERT(num_tokens == num_tokens__);
            EP_HOST_ASSERT(topk_weights->is_cuda() and topk_weights->is_contiguous());
            topk_weights_ptr = topk_weights->data_ptr<float>();
        }

        // Expert receiving counter
        int* cumulative_local_expert_recv_stats_ptr = nullptr;
        if (cumulative_local_expert_recv_stats.has_value()) {
            const auto [num_local_experts_] = get_shape<1>(cumulative_local_expert_recv_stats.value());
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->is_cuda() and
                           cumulative_local_expert_recv_stats->is_contiguous());
            EP_HOST_ASSERT(num_local_experts == num_local_experts_);
            cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();
        }

        // Stream control
        // All new tensor allocations should happen after this
        // v2 can alternate stock bulk and lane dispatches on one ElasticBuffer.
        // Existing callers that omit the argument keep the original env selection.
        const bool allow_lane_options = use_streaming_lanes.value_or(true);
        const bool export_streaming_lanes = use_streaming_lanes.value_or(
            get_env<int>("EP_EXPERIMENTAL_STREAMING_LANES") != 0);
        EP_HOST_ASSERT(!single_slot || export_streaming_lanes);
        const bool skip_streaming_bulk_alloc =
            allow_lane_options && get_env<int>("EP_STREAMING_SKIP_BULK_ALLOC", 0) != 0;
        const bool direct_merged_x = allow_lane_options && get_env<int>("EP_STREAMING_DIRECT_MERGED_X", 0) != 0;
        const int merged_wave_size = direct_merged_x ?
            get_env<int>("EP_STREAMING_MERGED_WAVE_SIZE", nccl_context->num_ranks) : 0;
        EP_HOST_ASSERT(not direct_merged_x or
                       (merged_wave_size > 0 and merged_wave_size <= nccl_context->num_ranks and
                        nccl_context->num_ranks % merged_wave_size == 0));
        EP_HOST_ASSERT(not direct_merged_x or
                       (export_streaming_lanes and not cached_mode and
                        x.scalar_type() == torch::kFloat8_e4m3fn and
                        sf.has_value() and sf->scalar_type() == torch::kFloat and
                        get_env<int>("EP_EXPERIMENTAL_STREAMING_LAYER") != 0));
        const int packed_slots = allow_lane_options ? get_env<int>("EP_STREAMING_PACKED_BUFFER_SLOTS", 0) : 0;
        EP_HOST_ASSERT(packed_slots >= 0 and packed_slots <= 2);
        EP_HOST_ASSERT(not skip_streaming_bulk_alloc or export_streaming_lanes);
        EP_HOST_ASSERT(packed_slots == 0 or
                       (export_streaming_lanes and not cached_mode and
                        get_env<int>("EP_EXPERIMENTAL_STREAMING_LAYER") != 0));
        const bool slot_gpu_wait = allow_lane_options && get_env<int>("EP_STREAMING_SLOT_GPU_WAIT", 0) != 0;
        const bool slot_lane_drain = allow_lane_options && get_env<int>("EP_STREAMING_SLOT_LANE_DRAIN", 0) != 0;
        const bool pair_enqueue_fusion = allow_lane_options && get_env<int>("EP_STREAMING_PAIR_ENQUEUE_FUSION", 0) != 0;
        const bool inplace_row_output = allow_lane_options && get_env<int>("EP_STREAMING_INPLACE_ROW_OUTPUT", 0) != 0;
        const bool compact_source = allow_lane_options && get_env<int>("EP_STREAMING_COMPACT_SOURCE_X", 0) != 0;
        if (single_slot) {
            const auto& [source, input, scales, psum, available] = *single_slot;
            EP_HOST_ASSERT(compact_source and (num_experts == 256 or num_experts == 256 + 2 * nccl_context->num_ranks) and sf.has_value() and
                           sf->device() == x.device() and sf->scalar_type() == torch::kFloat and
                           num_sf_packs == 32 and not cached_mode and available != 0);
            EP_HOST_ASSERT(0 <= source and source < nccl_context->num_ranks and input.device() == x.device() and
                           input.scalar_type() == torch::kFloat8_e4m3fn and input.dim() == 2 and
                           input.is_contiguous() and input.size(1) == 4096 and input.size(0) % 64 == 0 and
                           input.size(0) >= static_cast<int64_t>(num_max_tokens_per_rank) * 6 + 63 * num_local_experts and
                           input.size(0) <= std::numeric_limits<int>::max());
            EP_HOST_ASSERT(scales.device() == x.device() and scales.scalar_type() == torch::kFloat and
                           scales.dim() == 2 and scales.size(0) == 32 and scales.size(1) == input.size(0) and
                           scales.is_contiguous() and psum.device() == x.device() and psum.scalar_type() == torch::kInt and
                           psum.dim() == 1 and psum.numel() == num_local_experts and psum.is_contiguous());
        }
        EP_HOST_ASSERT(not compact_source or (inplace_row_output and (nccl_context->num_ranks == 4 or nccl_context->num_ranks == 8) and
                       sf.has_value() and topk_weights.has_value() and hidden == 4096 and num_topk == 6));
        EP_HOST_ASSERT(not inplace_row_output or
                       (export_streaming_lanes and not cached_mode and packed_slots == 1 and
                        not direct_merged_x and slot_lane_drain and not pair_enqueue_fusion and
                        x.scalar_type() == torch::kFloat8_e4m3fn and
                        get_env<int>("EP_EXPERIMENTAL_STREAMING_LAYER") != 0));
        EP_HOST_ASSERT(pair_enqueue_fusion == prepared_pair_storage.has_value());
        EP_HOST_ASSERT(not pair_enqueue_fusion or
            (export_streaming_lanes and not cached_mode and not direct_merged_x and
             packed_slots == 1 and slot_gpu_wait and slot_lane_drain and
             get_env<int>("EP_STREAMING_SLOT_MAX_INFLIGHT", 3) == 3 and
             nccl_context->num_ranks == 8 and x.scalar_type() == torch::kFloat8_e4m3fn and
             sf.has_value() and topk_weights.has_value() and
             prepared_pair_generation == streaming_generation + 1));
        const int max_queued = get_env<int>("EP_STREAMING_SLOT_MAX_INFLIGHT", 3);
        EP_HOST_ASSERT(not slot_gpu_wait or (packed_slots > 0 and max_queued >= 1 and max_queued <= 8));
        EP_HOST_ASSERT(not slot_lane_drain or (slot_gpu_wait and not direct_merged_x));
        if (slot_gpu_wait) {
            const std::vector<int64_t> shape = {
                nccl_context->num_ranks, num_max_tokens_per_rank, hidden, num_topk,
                num_experts, num_sf_packs, static_cast<int64_t>(x.scalar_type()),
                sf.has_value() ? static_cast<int64_t>(sf->scalar_type()) : -1,
                static_cast<int64_t>(topk_weights.has_value()),
                static_cast<int64_t>(use_tma_aligned_col_major_sf),
                static_cast<int64_t>(direct_merged_x), static_cast<int64_t>(inplace_row_output),
                static_cast<int64_t>(compact_source)};
            // Changing capacity changes the shared symmetric region layout,
            // not just packed tensors. Drain every previous user before that.
            if (not streaming_async_shape.empty() and streaming_async_shape != shape and
                streaming_lane_drain_event.has_value()) {
                streaming_lane_drain_event->event->synchronize();
                ++streaming_shape_waits;
                streaming_submission_drains.clear();
            }
            streaming_async_shape = shape;
            while (not streaming_submission_drains.empty() and
                   streaming_submission_drains.front().event->query())
                streaming_submission_drains.pop_front();
            const bool submit_ahead = get_env<int>("EP_STREAMING_CREDIT_LOOKAHEAD", 0) != 0;
            if (submit_ahead) {
                EP_HOST_ASSERT(max_queued == 3 and nccl_context->num_ranks == 4 and
                               packed_slots == 1 and slot_lane_drain and inplace_row_output and
                               not cached_mode and not direct_merged_x and not do_cpu_sync and
                               allocate_on_comm_stream and async_with_compute_stream);
            }

            // Keep at most one extra generation's host allocations and event handles.
            // The lifetime drain is chained across generations; retire in FIFO order.
            const size_t host_limit = static_cast<size_t>(max_queued) + submit_ahead;
            if (streaming_submission_drains.size() >= host_limit) {
                streaming_submission_drains.front().event->synchronize();
                ++streaming_credit_waits;
                streaming_submission_drains.pop_front();
            }
            if (submit_ahead and streaming_submission_drains.size() == static_cast<size_t>(max_queued)) {
                // The gate for g is drain(g-3). Both the peer ingress streams and
                // local dispatch can start independently. Gate them all before reuse.
                // previous_event may already have been captured on the compute stream.
                const auto& credit = streaming_submission_drains.front();
                stream_wait(at::cuda::getCurrentCUDAStream(), credit);
                stream_wait(comm_stream, credit);
                for (const auto& source_stream : streaming_lane_copy_streams)
                    stream_wait(source_stream, credit);
                ++streaming_device_credit_waits;
            }
        }
        latest_streaming_packed_slot = -1;
        if (packed_slots > 0) {
            EP_HOST_ASSERT(not streaming_lane_view_outstanding and
                           "Release the previous lane view before acquiring a packed slot");
            if (streaming_packed_slots.empty())
                streaming_packed_slots.resize(packed_slots);
            EP_HOST_ASSERT(streaming_packed_slots.size() == static_cast<size_t>(packed_slots) and
                           "Packed buffer slot count cannot change on a live ElasticBuffer");
            latest_streaming_packed_slot = streaming_packed_next_slot++ % packed_slots;
            auto& slot = streaming_packed_slots[latest_streaming_packed_slot];
            if (slot.drained.has_value()) {
                if (not slot_gpu_wait) {
                    slot.drained->event->synchronize();
                } else if (slot_lane_drain) {
                    EP_HOST_ASSERT(slot.lane_drained.size() == streaming_lane_copy_streams.size());
                    for (size_t source = 0; source < streaming_lane_copy_streams.size(); ++source) {
                        EP_HOST_ASSERT(slot.lane_drained[source].has_value());
                        stream_wait(streaming_lane_copy_streams[source], slot.lane_drained[source].value());
                    }
                } else {
                    for (const auto& source_stream : streaming_lane_copy_streams)
                        stream_wait(source_stream, slot.drained.value());
                    if (direct_merged_x)
                        stream_wait(streaming_copy_stream, slot.drained.value());
                }
            }
        }
        const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream, async_with_compute_stream);

        // The number of received tokens per expert
        // This is useful for expanding mode
        EP_HOST_ASSERT(num_experts % nccl_context->num_ranks == 0);
        auto psum_num_recv_tokens_per_expert = cached_psum_num_recv_tokens_per_expert.value_or(torch::Tensor());
        if (cached_mode) {
            const auto& [num_local_experts_] = get_shape<1>(psum_num_recv_tokens_per_expert);
            EP_HOST_ASSERT(num_local_experts == num_local_experts_);
            EP_HOST_ASSERT(psum_num_recv_tokens_per_expert.is_cuda() and psum_num_recv_tokens_per_expert.is_contiguous());
            EP_HOST_ASSERT(psum_num_recv_tokens_per_expert.scalar_type() == torch::kInt);
        } else {
            // NOTES: for expand mode, the input is exclusive prefix sum, while for non-expand, it is inclusive
            psum_num_recv_tokens_per_expert = torch::empty(
                {num_local_experts + 1}, at::TensorOptions(torch::kCUDA).dtype(torch::kInt));
        }

        // The unaligned (actual) number of received tokens per expert
        // Written by the dispatch kernel's notify warps, used by the epilogue for zero padding
        auto num_unaligned_recv_tokens_per_expert = cached_num_unaligned_recv_tokens_per_expert.value_or(torch::Tensor());
        int* num_unaligned_recv_tokens_per_expert_ptr = nullptr;
        if (cached_mode) {
            const auto& [num_local_experts_] = get_shape<1>(num_unaligned_recv_tokens_per_expert);
            EP_HOST_ASSERT(num_local_experts == num_local_experts_);
            EP_HOST_ASSERT(num_unaligned_recv_tokens_per_expert.is_cuda() and num_unaligned_recv_tokens_per_expert.is_contiguous());
            EP_HOST_ASSERT(num_unaligned_recv_tokens_per_expert.scalar_type() == torch::kInt);
        } else {
            num_unaligned_recv_tokens_per_expert = torch::empty(
                {num_local_experts}, at::TensorOptions(torch::kCUDA).dtype(torch::kInt));
        }
        num_unaligned_recv_tokens_per_expert_ptr = num_unaligned_recv_tokens_per_expert.data_ptr<int>();

        // The prefix sum tensor of number of received tokens from each rank
        // Will also be used in combine as the dispatch handle
        auto psum_num_recv_tokens_per_scaleup_rank = cached_psum_num_recv_tokens_per_scaleup_rank.value_or(torch::Tensor());
        if (cached_mode) {
            const auto [num_scaleup_ranks] = get_shape<1>(psum_num_recv_tokens_per_scaleup_rank);
            EP_HOST_ASSERT(num_scaleup_ranks == nccl_context->num_scaleup_ranks);
            EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.is_cuda() and psum_num_recv_tokens_per_scaleup_rank.is_contiguous());
            EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.scalar_type() == torch::kInt);
        } else {
            psum_num_recv_tokens_per_scaleup_rank = torch::empty(
                {nccl_context->num_scaleup_ranks}, at::TensorOptions(torch::kCUDA).dtype(torch::kInt));
        }

        // Decide number of channels by shared memory consumption
        // Only for hybrid version
        int num_channels_per_sm = 1, num_channels = 1;
        const int num_smem_bytes = jit::device_runtime->get_num_smem_bytes();
        if (nccl_context->num_scaleout_ranks > 1) {
            const auto dispatch_token_layout = get_dispatch_token_layout(hidden, x.element_size(), num_sf_packs, num_topk);
            const auto combine_token_layout = get_combine_token_layout(hidden, sizeof(nv_bfloat16), num_topk);
            EP_HOST_ASSERT(num_sms <= kNumMaxSMs);
            num_channels_per_sm = std::min<int>(
                (num_smem_bytes - get_num_notify_smem_bytes(nccl_context->num_ranks, num_experts)) / dispatch_token_layout.get_num_bytes<true>(),
                32 - kNumNotifyWarps);
            num_channels_per_sm = std::min<int>(
                num_smem_bytes / combine_token_layout.get_num_bytes<true>(),
                num_channels_per_sm);
            num_channels_per_sm = std::min<int>(
                /* 2 kinds of warps */ num_channels_per_sm / 2, kNumMaxChannelsPerSM);
            if (not prefer_overlap_with_compute)
                num_channels_per_sm = std::min<int>(num_channels_per_sm, 4);
            num_channels = num_sms * num_channels_per_sm;
            if (get_env<int>("EP_BUFFER_DEBUG"))
                printf("Elastic buffer uses %d channels per SM\n", num_channels_per_sm);
        }

        // Non-hybrid mode handles
        auto dst_buffer_slot_idx = cached_dst_buffer_slot_idx.value_or(torch::Tensor());
        if (nccl_context->num_scaleout_ranks == 1) {
            if (cached_mode) {
                const auto [num_tokens__, num_topk_] = get_shape<2>(dst_buffer_slot_idx);
                EP_HOST_ASSERT(num_tokens == num_tokens__ and num_topk == num_topk_);
                EP_HOST_ASSERT(dst_buffer_slot_idx.is_cuda() and dst_buffer_slot_idx.is_contiguous());
                EP_HOST_ASSERT(dst_buffer_slot_idx.scalar_type() == torch::kInt);
            } else {
                // Allocate a new tensor
                dst_buffer_slot_idx = torch::empty(
                    {num_tokens, num_topk}, torch::TensorOptions(torch::kCUDA).dtype(torch::kInt));
            }
        }

        // Hybrid mode handles
        std::optional<torch::Tensor> token_metadata_at_forward, channel_linked_list;
        int *token_metadata_at_forward_ptr = nullptr, *channel_linked_list_ptr = nullptr;
        if (nccl_context->num_scaleout_ranks > 1) {
            // The token destination slot idx during forward
            // `[i, j, k, l]` means: from channel i from scale-out peer k, the j-th token's index in the l-th rank buffer
            // NOTES: Used primarily for cached mode
            // TODO: May make it a linked list to remove the redundant info in `token_metadata_at_forward`
            const auto num_max_tokens_per_channel = math::ceil_div(num_max_tokens_per_rank, num_channels);
            if (cached_mode) {
                const auto [num_channels_, num_scaleout_ranks_, num_max_tokens_per_channel_, num_topk_] =
                    get_shape<4>(dst_buffer_slot_idx);
                EP_HOST_ASSERT(num_channels == num_channels_ and nccl_context->num_scaleout_ranks == num_scaleout_ranks_ and
                               num_max_tokens_per_channel == num_max_tokens_per_channel_ and num_topk == num_topk_);
                EP_HOST_ASSERT(dst_buffer_slot_idx.is_cuda() and dst_buffer_slot_idx.is_contiguous());
                EP_HOST_ASSERT(dst_buffer_slot_idx.scalar_type() == torch::kInt);
            } else {
                dst_buffer_slot_idx = torch::empty(
                    {num_channels, nccl_context->num_scaleout_ranks, num_max_tokens_per_channel, num_topk},
                    torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt)
                );
            }

            // The token metadata during forward
            // `[i, j]` means: in channel i, the j-th forwarded token's metadata
            // Info contains:
            //   - Scaleout rank index and source token index in the original rank (0)
            //   - Whether the token is the last one in the chunk (1)
            //   - cached top-k scaleup peer indices (top-k)
            //   - each selections' destination slot indices (top-k)
            const auto num_max_forwarded_tokens = nccl_context->num_scaleout_ranks * num_max_tokens_per_channel + 1;
            const auto num_forward_metadata_dims = 2 + num_topk * 2;
            if (cached_mode) {
                token_metadata_at_forward = cached_token_metadata_at_forward;
                const auto [num_channels_, num_max_forwarded_tokens_, num_forward_metadata_dims_] = get_shape<3>(token_metadata_at_forward.value());
                EP_HOST_ASSERT(num_channels == num_channels_ and num_max_forwarded_tokens == num_max_forwarded_tokens_
                               and num_forward_metadata_dims == num_forward_metadata_dims_);
                EP_HOST_ASSERT(token_metadata_at_forward->is_cuda() and token_metadata_at_forward->is_contiguous());
                EP_HOST_ASSERT(token_metadata_at_forward->scalar_type() == torch::kInt);
            } else {
                token_metadata_at_forward = torch::empty(
                    {num_channels, num_max_forwarded_tokens, num_forward_metadata_dims},
                    torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt)
                );
            }
            token_metadata_at_forward_ptr = token_metadata_at_forward->data_ptr<int>();

            // Per-scaleup-peer-per-channel linked list
            // `[i, j, k]` means: from channel i from scaleup peer k, the j-th token's index in the combine's input
            if (cached_mode) {
                channel_linked_list = cached_channel_linked_list;
                const auto [num_channels__, d1_, d2_] = get_shape<3>(channel_linked_list.value());
                channel_linked_list_ptr = channel_linked_list->data_ptr<int>();
                EP_HOST_ASSERT(num_channels == num_channels__);
                EP_HOST_ASSERT(d1_ == nccl_context->num_scaleout_ranks * num_max_tokens_per_channel + 1);
                EP_HOST_ASSERT(d2_ == nccl_context->num_scaleup_ranks);
                EP_HOST_ASSERT(channel_linked_list->is_cuda() and channel_linked_list->is_contiguous());
                EP_HOST_ASSERT(channel_linked_list->scalar_type() == torch::kInt);
            } else {
                channel_linked_list = torch::empty(
                    // Index 0 of the list means the starting item
                    {num_channels,
                    nccl_context->num_scaleout_ranks * num_max_tokens_per_channel + 1,
                    nccl_context->num_scaleup_ranks},
                    torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt)
                );
            }
            channel_linked_list_ptr = channel_linked_list->data_ptr<int>();
        }

        // Clone `topk_idx` for saving in the handle (to prevent users' modification)
        auto copied_topk_idx = std::optional<torch::Tensor>();
        topk_idx_t* copied_topk_idx_ptr = nullptr;
        if (do_handle_copy and not cached_mode) {
            copied_topk_idx = torch::empty_like(topk_idx);
            copied_topk_idx_ptr = copied_topk_idx->data_ptr<topk_idx_t>();
        }

        // Check buffer size
        EP_HOST_ASSERT(get_dispatch_buffer_size(
                       num_max_tokens_per_rank, hidden, num_sf_packs, num_topk, x.element_size(),
                       nccl_context->num_scaleout_ranks, nccl_context->num_scaleup_ranks,
                       nccl_context->is_scaleup_nvlink) <= num_buffer_bytes);

        // Ready and clean host workspace for this round
        const auto host_workspace_layout = layout::WorkspaceLayout(
            host_workspace,
            nccl_context->num_scaleout_ranks,
            nccl_context->num_scaleup_ranks,
            num_experts);
        std::fill_n(host_workspace_layout.get_scaleup_rank_count_ptr<false>(), nccl_context->num_scaleup_ranks, 0);
        std::fill_n(host_workspace_layout.get_scaleup_expert_count_ptr<false>(), num_local_experts, 0);
        std::atomic_thread_fence(std::memory_order_seq_cst);

        // Do dispatch into the buffers (with SM limitation)
        EP_HOST_ASSERT(num_sms <= jit::device_runtime->get_num_sms());
        const bool run_streaming_shadow = allow_lane_options && get_env<int>("EP_EXPERIMENTAL_STREAMING_COPY_SHADOW") != 0;
        const bool run_rank_ready = allow_lane_options && get_env<int>("EP_EXPERIMENTAL_RANK_READY") != 0;
        const bool instrument_streaming_bulk =
            allow_lane_options && get_env<int>("EP_EXPERIMENTAL_STREAMING_INSTRUMENTED_BULK") != 0;
        const bool request_streaming_signals =
            allow_lane_options && get_env<int>("EP_EXPERIMENTAL_STREAMING_SIGNALS") != 0;
        EP_HOST_ASSERT(static_cast<int>(export_streaming_lanes) +
                       static_cast<int>(run_streaming_shadow) +
                       static_cast<int>(run_rank_ready) +
                       static_cast<int>(instrument_streaming_bulk) <= 1);
        const bool run_streaming_copy = export_streaming_lanes or run_streaming_shadow;
        // Preserve the original signal-only switch as a safe bulk arm. It
        // publishes the control plane, but still materializes and consumes
        // the ordinary merged layout.
        const bool run_signal_only =
            request_streaming_signals and not run_streaming_copy and
            not run_rank_ready and not instrument_streaming_bulk;
        const bool emit_streaming_signals =
            run_streaming_copy or run_rank_ready or instrument_streaming_bulk or
            run_signal_only;
        // Shadow/instrumented arms publish the generation control plane while
        // retaining the upstream barrier, count exchange, and merged epilogue.
        // Only a real lane consumer or rank-ready replacement may bypass it.
        const bool bypass_legacy_completion =
            export_streaming_lanes or run_rank_ready;
        EP_HOST_ASSERT(not emit_streaming_signals or
                       (nccl_context->num_scaleout_ranks == 1 and
                        nccl_context->is_scaleup_nvlink and not cached_mode));
        EP_HOST_ASSERT(not run_streaming_copy or
                       (do_expand and not do_cpu_sync and not do_zero_padding));
        EP_HOST_ASSERT(not run_rank_ready or
                       (do_expand and not do_cpu_sync and not do_zero_padding and
                        not cached_mode and nccl_context->num_scaleout_ranks == 1));
        EP_HOST_ASSERT(not run_rank_ready or get_env<int>("EP_AVOID_RECORD_STREAM", 0) == 0);
        const uint64_t current_streaming_generation =
            emit_streaming_signals ? ++ streaming_generation : 0;
        if (export_streaming_lanes and
            get_env<int>("EP_EXPERIMENTAL_STREAMING_LAYER") != 0) {
            const auto dispatch_region_bytes = math::align(
                get_dispatch_buffer_size(
                    num_max_tokens_per_rank, hidden, num_sf_packs, num_topk,
                    x.element_size(), nccl_context->num_scaleout_ranks,
                    nccl_context->num_scaleup_ranks,
                    nccl_context->is_scaleup_nvlink),
                symmetric::kNumAlignmentBytes);
            const auto return_region_bytes = get_combine_buffer_size(
                num_max_tokens_per_rank, hidden, num_topk,
                nccl_context->num_scaleout_ranks,
                nccl_context->num_scaleup_ranks,
                nccl_context->is_scaleup_nvlink,
                allow_multiple_reduction);
            EP_HOST_ASSERT(dispatch_region_bytes + return_region_bytes <=
                           num_gpu_buffer_bytes and
                           "Streaming dispatch and combine require disjoint symmetric regions");
            latest_streaming_return_buffer =
                math::advance_ptr(buffer, dispatch_region_bytes);
        } else {
            latest_streaming_return_buffer = nullptr;
        }
        if (emit_streaming_signals) {
            EP_HOST_ASSERT(not streaming_lane_view_outstanding and
                           "Previous streaming lane view was not released");
            if (not streaming_generation_released_per_lane) {
                if (streaming_consumer_event.has_value()) {
                    stream_wait(comm_stream, streaming_consumer_event.value());
                    streaming_consumer_event.reset();
                }
                // Legacy/shadow release still has destination-wide lifetime
                // semantics.  Preserve its local joins exactly.
                if (streaming_copy_used)
                    stream_wait(comm_stream, streaming_copy_stream);
                if (streaming_lane_copy_used) {
                    for (const auto& source_stream : streaming_lane_copy_streams)
                        stream_wait(comm_stream, source_stream);
                }
            } else {
                // Per-source ACKs are consumed by the source-side reuse wait
                // below.  Joining this destination's unrelated lane streams
                // here would recreate an implicit rank barrier.
                EP_HOST_ASSERT(not streaming_consumer_event.has_value());
                // The caller can enqueue the next model layer before the
                // current stream's source-reduce wait has retired.  On SM100,
                // allowing that next dispatch to reuse the shared symmetric
                // ingress while lane GEMMs/returns are still outstanding can
                // race the device-side reuse protocol.  Preserve asynchronous
                // work within a generation, but fence generation reuse on the
                // accumulated lane lifetime event.
                if (not slot_lane_drain and streaming_lane_drain_event.has_value())
                    stream_wait(comm_stream, streaming_lane_drain_event.value());
                // Opt-in lane mode protects local packed reads above. Source
                // ingress reuse still waits for generation-1 ACK below;
                // return kernels still wait for the source's reduce ACK.
                // Do not couple new source dispatch to unrelated local lanes.
            }
            streaming_generation_released_per_lane = false;
        }
        if (run_rank_ready or run_streaming_shadow) {
            streaming_copy_used = true;
        }
        if (run_streaming_copy)
            streaming_lane_copy_used = true;
        if (emit_streaming_signals and current_streaming_generation > 1) {
            launch_dispatch_streaming_reuse_wait(
                workspace, nccl_context->scaleup_rank_idx,
                current_streaming_generation - 1,
                nccl_context->num_ranks, num_experts,
                num_gpu_timeout_cycles, comm_stream);
        }
        launch_dispatch(x.data_ptr(), sf_ptr,
                        topk_idx.data_ptr<topk_idx_t>(), topk_weights_ptr,
                        copied_topk_idx_ptr,
                        run_rank_ready ? nullptr : cumulative_local_expert_recv_stats_ptr,
                        psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                        psum_num_recv_tokens_per_expert.data_ptr<int>(),
                        num_unaligned_recv_tokens_per_expert_ptr,
                        dst_buffer_slot_idx.data_ptr<int>(),
                        token_metadata_at_forward_ptr,
                        num_tokens, num_max_tokens_per_rank,
                        hidden, x.element_size(),
                        num_sf_packs, sf_token_stride, sf_hidden_stride,
                        num_experts, num_topk, expert_alignment,
                        nccl_context->dev_comm, nccl_context->window,
                        buffer,
                        workspace, mapped_host_workspace,
                        nccl_context->scaleout_rank_idx, nccl_context->scaleup_rank_idx,
                        nccl_context->num_scaleout_ranks, nccl_context->num_scaleup_ranks,
                        nccl_context->is_scaleup_nvlink,
                        num_sms, num_channels_per_sm,
                        num_smem_bytes,
                        num_qps, num_gpu_timeout_cycles,
                        cached_mode, emit_streaming_signals,
                        bypass_legacy_completion,
                        current_streaming_generation, do_cpu_sync,
                        comm_stream);

        // Received token counters
        int num_recv_tokens = 0, num_expanded_tokens = 0;
        int counter_scaleup_rank_idx = 0, counter_local_expert_idx = 0;
        std::vector<int> num_recv_tokens_per_expert_list;

        // Assign these values according to modes
        if (cached_mode) {
            // Cached mode
            EP_HOST_ASSERT(not do_cpu_sync and "Cannot do CPU sync with cached mode");
            num_recv_tokens = cached_num_recv_tokens.value();
            num_recv_tokens_per_expert_list = cached_num_recv_tokens_per_expert_list.value();
            num_expanded_tokens = cached_num_expanded_tokens.value();
        } else if (do_cpu_sync) {
            // Non-cached mode with sync
            const auto start_cpu_time = std::chrono::high_resolution_clock::now();
            while (true) {
                bool ready = true;

                // Read number of received tokens from each scaleup rank
                while (counter_scaleup_rank_idx < nccl_context->num_scaleup_ranks and ready) {
                    const auto count = math::encode_decode_positive(
                        host_workspace_layout.get_scaleup_rank_count_ptr<false>()[counter_scaleup_rank_idx]);
                    if ((ready = math::is_decoded_positive_ready(count))) {
                        num_recv_tokens += count;
                        ++ counter_scaleup_rank_idx;
                    }
                }

                // Read expert counts
                while (counter_local_expert_idx < num_local_experts and ready) {
                    const auto count = math::encode_decode_positive(
                        host_workspace_layout.get_scaleup_expert_count_ptr<false>()[counter_local_expert_idx]);
                    if ((ready = math::is_decoded_positive_ready(count))) {
                        num_recv_tokens_per_expert_list.push_back(count);
                        num_expanded_tokens += count;
                        ++ counter_local_expert_idx;
                    }
                }

                // Ready and do next steps
                const auto get_buffer_info = [&]() {
                    std::stringstream ss;
                    ss << "CPU side received count (scaleup: " << nccl_context->scaleup_rank_idx << "): ";
                    for (int i = 0; i < nccl_context->num_scaleup_ranks + num_local_experts; ++ i) {
                        ss << host_workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[i];
                        ss << (i == nccl_context->num_scaleup_ranks - 1 ? " # ": " ");
                    }
                    return ss.str();
                };
                if (ready) {
                    if (get_env<int>("EP_BUFFER_DEBUG"))
                        printf("%s\n", get_buffer_info().c_str());
                    break;
                }

                // Timeout checks
                const auto now = std::chrono::high_resolution_clock::now();
                if (std::chrono::duration_cast<std::chrono::seconds>(now - start_cpu_time).count() > num_cpu_timeout_secs)
                    throw EPExceptionWithLineInfo("Dispatch CPU wait", get_buffer_info());
            }
        } else {
            // Non-cached mode without CPU sync, allocate with the worst case
            num_recv_tokens = num_max_tokens_per_rank * nccl_context->num_ranks;
            num_expanded_tokens = nccl_context->num_ranks * num_max_tokens_per_rank * std::min(num_topk, num_local_experts);
            num_expanded_tokens += (expert_alignment - 1) * num_local_experts;
            num_expanded_tokens = math::align(num_expanded_tokens, expert_alignment);
        }

        // Allocate received tensors
        // `recv_src_metadata` includes source token indices and buffer slot indices
        // Exported lanes consume the sidecar only; the ordinary bulk epilogue
        // below is skipped. Preserve the return types with empty data tensors
        // instead of allocating unused worst-case payload/scale storage.
        const auto num_allocated_tokens = skip_streaming_bulk_alloc ? 0 :
            (do_expand ? num_expanded_tokens : num_recv_tokens);
        auto recv_x = torch::empty({num_allocated_tokens, hidden}, x.options());
        auto recv_sf = std::optional<torch::Tensor>();
        auto recv_topk_idx = std::optional<torch::Tensor>();
        auto recv_topk_weights = std::optional<torch::Tensor>();
        auto recv_src_metadata = cached_mode ?
            cached_recv_src_metadata.value() :
            torch::empty({num_recv_tokens, num_topk + 2},
                         torch::TensorOptions(torch::kCUDA).dtype(torch::kInt));

        // Optional tensors
        void* recv_sf_ptr = nullptr;
        topk_idx_t* recv_topk_idx_ptr = nullptr;
        float* recv_topk_weights_ptr = nullptr;
        int recv_sf_token_stride = 0, recv_sf_hidden_stride = 0;
        if (sf.has_value()) {
            if (not use_tma_aligned_col_major_sf) {
                recv_sf_token_stride = num_sf_packs, recv_sf_hidden_stride = 1;
            } else {
                // TMA-aligned layout for the next GEMM input
                recv_sf_token_stride = 1, recv_sf_hidden_stride = math::align(num_allocated_tokens, kNumAlignedSFPacks);
            }
            recv_sf = torch::empty_strided({num_allocated_tokens, num_sf_packs},
                                           {recv_sf_token_stride, recv_sf_hidden_stride},
                                           sf->options());
            recv_sf_ptr = recv_sf->data_ptr();
        }
        if (not do_expand) {
            recv_topk_idx = torch::empty({num_allocated_tokens, num_topk}, topk_idx.options());
            recv_topk_idx_ptr = recv_topk_idx->data_ptr<topk_idx_t>();
        }
        if (topk_weights.has_value()) {
            recv_topk_weights = do_expand ?
                torch::empty({num_allocated_tokens}, topk_weights->options()) :
                torch::empty({num_allocated_tokens, num_topk}, topk_weights->options());
            recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
        }

        // M1C sidecar output uses DeepGEMM-compatible source-lane psum layout.
        // EP_EXPERIMENTAL_STREAMING_LANES exports it to the grouped-GEMM
        // consumer; the shadow-only mode retains it as a diagnostic.
        auto streaming_packed_x = std::optional<torch::Tensor>();
        auto streaming_packed_sf = std::optional<torch::Tensor>();
        std::optional<torch::Tensor> route_to_token;
        auto streaming_packed_topk_weights = std::optional<torch::Tensor>();
        auto streaming_packed_src_metadata = std::optional<torch::Tensor>();
        auto streaming_packed_lane_control = std::optional<torch::Tensor>();
        auto streaming_merged_offsets = std::optional<torch::Tensor>();
        if (run_streaming_copy) {
            // Row slots gather native lanes into their own BM64-aligned GEMM
            // slab. Each packed native route remains a distinct full-width row.
            const int native_expert_alignment =
                inplace_row_output ? 1 : streaming::kExpertAlignmentRows;
            const int64_t raw_lane_route_capacity =
                static_cast<int64_t>(num_max_tokens_per_rank) * std::min(num_topk, num_local_experts);
            const int64_t unaligned_lane_route_capacity = raw_lane_route_capacity +
                static_cast<int64_t>(num_local_experts - 1) *
                    (native_expert_alignment - 1);
            const int64_t lane_route_capacity = math::align(
                unaligned_lane_route_capacity, static_cast<int64_t>(native_expert_alignment));
            const int64_t num_streaming_packed_tokens =
                nccl_context->num_ranks * lane_route_capacity;
            EP_HOST_ASSERT(
                num_streaming_packed_tokens <= std::numeric_limits<int>::max());
            const int64_t payload_capacity = compact_source ? num_max_tokens_per_rank : lane_route_capacity;
            int streaming_sf_lane_stride = 0;
            int streaming_sf_token_stride = 0, streaming_sf_hidden_stride = 0;
            if (sf.has_value()) {
                if (not use_tma_aligned_col_major_sf) {
                    streaming_sf_token_stride = num_sf_packs;
                    streaming_sf_hidden_stride = 1;
                    streaming_sf_lane_stride =
                        payload_capacity * num_sf_packs;
                } else {
                    streaming_sf_token_stride = 1;
                    streaming_sf_hidden_stride = math::align(
                        static_cast<int>(payload_capacity), kNumAlignedSFPacks);
                    streaming_sf_lane_stride =
                        streaming_sf_hidden_stride * num_sf_packs;
                }
            }
            StreamingPackedSlot* slot = latest_streaming_packed_slot >= 0 ?
                &streaming_packed_slots[latest_streaming_packed_slot] : nullptr;
            const std::vector<int64_t> packed_key = {
                nccl_context->num_ranks, num_max_tokens_per_rank, hidden, num_topk,
                num_local_experts, num_sf_packs, static_cast<int64_t>(x.scalar_type()),
                sf.has_value() ? static_cast<int64_t>(sf->scalar_type()) : -1,
                static_cast<int64_t>(topk_weights.has_value()),
                static_cast<int64_t>(use_tma_aligned_col_major_sf),
                static_cast<int64_t>(direct_merged_x), static_cast<int64_t>(inplace_row_output),
                static_cast<int64_t>(compact_source)};
            const bool reuse_packed = slot != nullptr and slot->key == packed_key;
            if (reuse_packed) {
                streaming_packed_x = slot->x;
                route_to_token = slot->route_to_token;
                streaming_packed_sf = slot->sf;
                streaming_packed_topk_weights = slot->weights;
                streaming_packed_src_metadata = slot->metadata;
                streaming_packed_lane_control = slot->control;
                streaming_merged_offsets = slot->merged_offsets;
            } else {
                if (compact_source) {
                    streaming_packed_x = torch::empty({nccl_context->num_ranks * payload_capacity, hidden}, x.options());
                    route_to_token = torch::empty({nccl_context->num_ranks, lane_route_capacity}, x.options().dtype(torch::kInt));
                } else if (inplace_row_output) {
                    streaming_packed_x = torch::empty(
                        {num_streaming_packed_tokens, hidden * 2}, x.options()).slice(1, 0, hidden);
                } else {
                    streaming_packed_x = torch::empty(
                        {num_streaming_packed_tokens, hidden}, x.options());
                }
                if (sf.has_value()) {
                    streaming_packed_sf = torch::empty_strided(
                        {nccl_context->num_ranks, payload_capacity, num_sf_packs},
                        {streaming_sf_lane_stride, streaming_sf_token_stride,
                         streaming_sf_hidden_stride}, sf->options());
                }
                if (topk_weights.has_value()) {
                    streaming_packed_topk_weights = torch::empty(
                        {num_streaming_packed_tokens}, topk_weights->options());
                }
                streaming_packed_src_metadata = torch::empty(
                    {static_cast<int64_t>(nccl_context->num_ranks) * num_max_tokens_per_rank,
                     num_topk + 2}, torch::TensorOptions(torch::kCUDA).dtype(torch::kInt));
                // Downstream control must not alias the single-slot ingress
                // workspace. A pooled slot retains it through consumer drain.
                streaming_packed_lane_control = torch::empty(
                    {nccl_context->num_ranks, 2 + num_local_experts},
                    torch::TensorOptions(torch::kCUDA).dtype(torch::kInt));
                if (direct_merged_x)
                    streaming_merged_offsets = torch::empty(
                        {nccl_context->num_ranks, num_local_experts},
                        torch::TensorOptions(torch::kCUDA).dtype(torch::kInt));
                if (slot != nullptr) {
                    slot->key = packed_key;
                    slot->x = streaming_packed_x;
                    slot->route_to_token = route_to_token;
                    slot->sf = streaming_packed_sf;
                    slot->weights = streaming_packed_topk_weights;
                    slot->metadata = streaming_packed_src_metadata;
                    slot->control = streaming_packed_lane_control;
                    slot->merged_offsets = streaming_merged_offsets;
                    // First use (or a shape change) may get allocator-reused
                    // storage. Order the copy streams after its allocation
                    // stream once; steady slot reuse already drained on host.
                    const auto allocated = EventHandle(at::cuda::getCurrentCUDAStream());
                    if (direct_merged_x)
                        stream_wait(streaming_copy_stream, allocated);
                    for (const auto& source_stream : streaming_lane_copy_streams)
                        stream_wait(source_stream, allocated);
                }
            }

            if (direct_merged_x) {
                for (int start = 0; start < nccl_context->num_ranks; start += merged_wave_size) {
                    const auto& prefix_stream = streaming_lane_copy_streams[start];
                    if (slot == nullptr)
                        stream_wait(prefix_stream, at::cuda::getCurrentCUDAStream());
                    launch_streaming_merged_prefix(workspace, streaming_packed_lane_control->data_ptr<int>(),
                        streaming_merged_offsets->data_ptr<int>(), nccl_context->num_ranks, num_experts,
                        current_streaming_generation, start, start + merged_wave_size,
                        lane_route_capacity, prefix_stream);
                    streaming_packed_lane_control->record_stream(prefix_stream);
                    streaming_merged_offsets->record_stream(prefix_stream);
                    const auto offsets_ready = EventHandle(prefix_stream);
                    for (int source = start + 1; source < start + merged_wave_size; ++source)
                        stream_wait(streaming_lane_copy_streams[source], offsets_ready);
                }
            }

            launch_dispatch_streaming_copy(
                buffer, workspace,
                single_slot ? std::get<1>(*single_slot).mutable_data_ptr() : streaming_packed_x->mutable_data_ptr(),
                single_slot ? std::get<2>(*single_slot).mutable_data_ptr() :
                    (streaming_packed_sf.has_value() ? streaming_packed_sf->mutable_data_ptr() : nullptr),
                get_data_ptr<float>(streaming_packed_topk_weights),
                streaming_packed_src_metadata->data_ptr<int>(),
                streaming_packed_lane_control->data_ptr<int>(),
                get_data_ptr<int>(streaming_merged_offsets),
                native_expert_alignment, streaming_packed_x->stride(0) * x.element_size(),
                single_slot ? 0 : streaming_sf_lane_stride,
                single_slot ? 1 : streaming_sf_token_stride,
                single_slot ? static_cast<int>(std::get<1>(*single_slot).size(0)) : streaming_sf_hidden_stride,
                nccl_context->scaleup_rank_idx,
                current_streaming_generation,
                nccl_context->num_ranks,
                num_hidden_bytes, num_sf_packs,
                num_max_tokens_per_rank,
                num_experts, num_topk,
                jit::device_runtime->get_num_smem_bytes(),
                num_gpu_timeout_cycles,
                streaming_lane_copy_streams,
                prepared_pair_storage,
                prepared_pair_publication_value,
                prepared_pair_initialized_event, get_data_ptr<int>(route_to_token),
                single_slot ? std::get<3>(*single_slot).data_ptr<int>() : nullptr,
                single_slot ? std::get<0>(*single_slot) : -1, single_slot ? std::get<4>(*single_slot) : 0,
                !reuse_packed && compact_source && get_env<int>("ASYNCEP_FFN_SINGLE_SOURCE_SLOT", 0) != 0);
            if (single_slot) {
                const auto& [source, input, scales, psum, available] = *single_slot;
                const auto& writer = streaming_lane_copy_streams[source];
                input.record_stream(writer);
                scales.record_stream(writer);
                psum.record_stream(writer);
            }
            if (pair_enqueue_fusion) {
                EP_HOST_ASSERT(current_streaming_generation == prepared_pair_generation);
                prepared_pair_storage.reset();
                prepared_pair_generation = prepared_pair_publication_value = 0;
                prepared_pair_initialized_event = 0;
            }

            // Every source stream touches a disjoint slice of every packed
            // allocation. Record all producers so the allocator cannot reuse
            // storage until the slowest source kernel has retired.
            for (const auto& source_stream : streaming_lane_copy_streams) {
                streaming_packed_x->record_stream(source_stream);
                if (route_to_token) route_to_token->record_stream(source_stream);
                if (streaming_packed_sf.has_value())
                    streaming_packed_sf->record_stream(source_stream);
                if (streaming_packed_topk_weights.has_value())
                    streaming_packed_topk_weights->record_stream(source_stream);
                streaming_packed_src_metadata->record_stream(source_stream);
                streaming_packed_lane_control->record_stream(source_stream);
                if (streaming_merged_offsets.has_value())
                    streaming_merged_offsets->record_stream(source_stream);
            }

            if (export_streaming_lanes) {
                latest_streaming_packed_x = streaming_packed_x;
                latest_route_to_token = route_to_token;
                latest_streaming_x_is_rank_merged = direct_merged_x;
                latest_streaming_merged_wave_size = merged_wave_size;
                latest_streaming_packed_sf = streaming_packed_sf;
                latest_streaming_packed_topk_weights = streaming_packed_topk_weights;
                latest_streaming_packed_src_metadata = streaming_packed_src_metadata;
                latest_streaming_packed_lane_control = streaming_packed_lane_control;
                latest_streaming_generation = current_streaming_generation;
                latest_streaming_num_ranks = nccl_context->num_ranks;
                latest_streaming_num_local_experts = num_local_experts;
                latest_streaming_lane_route_capacity = lane_route_capacity;
                streaming_lane_return_submitted.assign(
                    nccl_context->num_ranks, false);
                streaming_lane_ingress_released.assign(
                    nccl_context->num_ranks, false);
                streaming_lane_release_events.clear();
                streaming_lane_release_events.resize(nccl_context->num_ranks);
                streaming_lane_return_events.clear();
                streaming_lane_return_events.resize(nccl_context->num_ranks);
                streaming_lane_view_outstanding = true;
            }
        }

        // The rank-ready path owns separate counters: dispatch notify warps
        // may still be blocked in the legacy all-rank count exchange while
        // the destination-local prefix kernel consumes lane-local counts.
        auto bulk_psum_num_recv_tokens_per_scaleup_rank = std::optional<torch::Tensor>();
        auto bulk_psum_num_recv_tokens_per_expert = std::optional<torch::Tensor>();
        auto bulk_num_unaligned_recv_tokens_per_expert = std::optional<torch::Tensor>();
        if (run_rank_ready) {
            bulk_psum_num_recv_tokens_per_scaleup_rank = psum_num_recv_tokens_per_scaleup_rank;
            bulk_psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert;
            bulk_num_unaligned_recv_tokens_per_expert = num_unaligned_recv_tokens_per_expert;
            psum_num_recv_tokens_per_scaleup_rank = torch::empty(
                {nccl_context->num_scaleup_ranks},
                at::TensorOptions(torch::kCUDA).dtype(torch::kInt));
            psum_num_recv_tokens_per_expert = torch::empty(
                {num_local_experts},
                at::TensorOptions(torch::kCUDA).dtype(torch::kInt));
            num_unaligned_recv_tokens_per_expert = torch::empty(
                {num_local_experts},
                at::TensorOptions(torch::kCUDA).dtype(torch::kInt));
            num_unaligned_recv_tokens_per_expert_ptr =
                num_unaligned_recv_tokens_per_expert.data_ptr<int>();
        } else if (not cached_mode) {
            if (do_expand) {
                // Slice the exclusive part and do atomic additions into inclusive
                psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert.slice(0, 0, num_local_experts);
            } else {
                // Slice the inclusive part (and will not be used in the epilogue)
                psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert.slice(0, 1, num_local_experts + 1);
            }
        }
        EP_HOST_ASSERT(psum_num_recv_tokens_per_expert.size(0) == num_local_experts);

        // Legacy and rank-ready modes still materialize the ordinary merged
        // receive layout. The exported lane path consumes its independently
        // released sidecar and must not queue this unused bulk epilogue.
        const auto completion_stream = run_rank_ready ? streaming_copy_stream : comm_stream;
        if (not export_streaming_lanes) {
            if (previous_event_before_epilogue.has_value())
                stream_wait(completion_stream, previous_event_before_epilogue.value());
            if (run_rank_ready) {
                launch_dispatch_rank_ready_prefix(
                    workspace,
                    psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                    psum_num_recv_tokens_per_expert.data_ptr<int>(),
                    num_unaligned_recv_tokens_per_expert_ptr,
                    cumulative_local_expert_recv_stats_ptr,
                    nccl_context->scaleup_rank_idx,
                    current_streaming_generation,
                    nccl_context->num_ranks,
                    num_experts,
                    expert_alignment,
                    num_gpu_timeout_cycles,
                    completion_stream);
            }
            launch_dispatch_copy_epilogue(buffer, workspace,
                                          psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                                          psum_num_recv_tokens_per_expert.data_ptr<int>(),
                                          recv_x.data_ptr(), recv_sf_ptr,
                                          recv_topk_idx_ptr, recv_topk_weights_ptr,
                                          recv_src_metadata.data_ptr<int>(),
                                          channel_linked_list_ptr,
                                          num_unaligned_recv_tokens_per_expert_ptr,
                                          num_recv_tokens, num_max_tokens_per_rank,
                                          num_hidden_bytes,
                                          num_sf_packs, recv_sf_token_stride, recv_sf_hidden_stride,
                                          num_experts, num_topk, expert_alignment,
                                          nccl_context->scaleout_rank_idx, nccl_context->scaleup_rank_idx,
                                          nccl_context->num_scaleout_ranks, nccl_context->num_scaleup_ranks,
                                          jit::device_runtime->get_num_sms(),
                                          jit::device_runtime->get_num_smem_bytes(),
                                          num_channels,
                                          do_expand, cached_mode,
                                          do_zero_padding,
                                          not run_rank_ready,
                                          completion_stream);
            if (instrument_streaming_bulk or run_signal_only or run_rank_ready) {
                // These modes consume the ordinary merged layout instead of
                // exporting a lane view. Acknowledge the generation after the
                // merged epilogue so a later streaming arm can safely reuse
                // the same single-slot ingress workspace.
                launch_dispatch_streaming_ack(
                    nccl_context->dev_comm, nccl_context->window, workspace,
                    nccl_context->scaleup_rank_idx,
                    current_streaming_generation,
                    nccl_context->num_ranks, num_experts,
                    completion_stream);
            } else if (run_streaming_shadow) {
                // Shadow mode has two local readers: the ordinary merged
                // epilogue and every sidecar source copy. Aggregate them on
                // the original auxiliary stream before publishing the
                // destination acknowledgement used by the next epoch.
                stream_wait(streaming_copy_stream, completion_stream);
                for (const auto& source_stream : streaming_lane_copy_streams)
                    stream_wait(streaming_copy_stream, source_stream);
                launch_dispatch_streaming_ack(
                    nccl_context->dev_comm, nccl_context->window, workspace,
                    nccl_context->scaleup_rank_idx,
                    current_streaming_generation,
                    nccl_context->num_ranks, num_experts,
                    streaming_copy_stream);
            }
        }

        // Stream control
        const auto event = stream_control_epilogue_on_stream(
            {x, sf, topk_idx, topk_weights,
             recv_x, recv_sf, recv_topk_idx, recv_topk_weights,
             cumulative_local_expert_recv_stats,
             copied_topk_idx,
             psum_num_recv_tokens_per_scaleup_rank,
             psum_num_recv_tokens_per_expert,
             num_unaligned_recv_tokens_per_expert,
             recv_src_metadata,
             dst_buffer_slot_idx,
             token_metadata_at_forward,
             channel_linked_list,
             bulk_psum_num_recv_tokens_per_scaleup_rank,
             bulk_psum_num_recv_tokens_per_expert,
             bulk_num_unaligned_recv_tokens_per_expert},
            compute_stream,
            completion_stream,
            run_rank_ready,
            allocate_on_comm_stream, async_with_compute_stream);

        return {recv_x, recv_sf,
                recv_topk_idx, recv_topk_weights,
                copied_topk_idx,
                num_recv_tokens, num_expanded_tokens,
                num_recv_tokens_per_expert_list,
                psum_num_recv_tokens_per_scaleup_rank,
                psum_num_recv_tokens_per_expert,
                num_unaligned_recv_tokens_per_expert,
                recv_src_metadata,
                dst_buffer_slot_idx,
                token_metadata_at_forward,
                channel_linked_list,
                event};
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    combine(const torch::Tensor& x,
            const std::optional<torch::Tensor>& topk_weights,
            const std::optional<torch::Tensor>& bias_0,
            const std::optional<torch::Tensor>& bias_1,
            const torch::Tensor& src_metadata,
            const torch::Tensor& combined_topk_idx,
            const torch::Tensor& psum_num_recv_tokens_per_scaleup_rank,
            const std::optional<torch::Tensor>& token_metadata_at_forward,
            const std::optional<torch::Tensor>& channel_linked_list,
            const int& num_experts,
            const int& num_max_tokens_per_rank,
            const int& num_sms, const int& num_qps,
            const std::optional<EventHandle>& previous_event,
            const std::optional<EventHandle>& previous_event_before_epilogue,
            const bool& async_with_compute_stream,
            const bool& allocate_on_comm_stream,
            const bool& use_expanded_layout) const {
        // Check SM count
        EP_HOST_ASSERT(num_sms > 0);

        // Check data
        const auto [num_tokens, hidden] = get_shape<2>(x);
        EP_HOST_ASSERT(x.is_cuda() and x.is_contiguous());
        EP_HOST_ASSERT(x.scalar_type() == torch::kBFloat16);
        EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);

        // Check tensors at dispatch
        const auto [num_combined_tokens, num_topk] = get_shape<2>(combined_topk_idx);
        const auto [num_scaleup_ranks] = get_shape<1>(psum_num_recv_tokens_per_scaleup_rank);
        EP_HOST_ASSERT(combined_topk_idx.is_cuda() and combined_topk_idx.is_contiguous());
        EP_HOST_ASSERT(combined_topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value);
        EP_HOST_ASSERT(num_scaleup_ranks == nccl_context->num_scaleup_ranks);
        EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.is_cuda() and psum_num_recv_tokens_per_scaleup_rank.is_contiguous());
        EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(num_combined_tokens <= num_max_tokens_per_rank);

        // Check metadata
        // For reduction mode, `num_tokens_` means the number of unexpanded tokens
        const auto [num_reduced_tokens, num_topk_p2] = get_shape<2>(src_metadata);
        EP_HOST_ASSERT(num_reduced_tokens == (use_expanded_layout ? num_reduced_tokens : num_tokens));
        EP_HOST_ASSERT(num_topk_p2 == num_topk + 2);
        EP_HOST_ASSERT(src_metadata.is_cuda() and src_metadata.is_contiguous());
        EP_HOST_ASSERT(src_metadata.scalar_type() == torch::kInt);

        // Check optional tensors
        if (topk_weights.has_value()) {
            if (use_expanded_layout) {
                const auto [num_tokens__] = get_shape<1>(topk_weights.value());
                EP_HOST_ASSERT(num_tokens == num_tokens__);
            } else {
                const auto [num_tokens__, num_topk__] = get_shape<2>(topk_weights.value());
                EP_HOST_ASSERT(num_tokens == num_tokens__ and num_topk == num_topk__);
            }
            EP_HOST_ASSERT(topk_weights->is_cuda() and topk_weights->is_contiguous());
            EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat);
        }

        const auto bias_opts = std::vector({bias_0, bias_1});
        void* bias_ptrs[2] = {nullptr, nullptr};
        for (int i = 0; i < 2; ++ i) {
            if (bias_opts[i].has_value()) {
                auto bias = bias_opts[i].value();
                EP_HOST_ASSERT(bias.dim() == 2 and bias.is_contiguous());
                EP_HOST_ASSERT(bias.scalar_type() == x.scalar_type());
                EP_HOST_ASSERT(bias.size(0) == num_combined_tokens and bias.size(1) == hidden);
                bias_ptrs[i] = bias.data_ptr();
            }
        }

        // Stream control
        // All new tensor allocations should happen after this
        const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream, async_with_compute_stream);

        // Check buffer size
        EP_HOST_ASSERT(get_combine_buffer_size(num_max_tokens_per_rank, hidden, num_topk,
                                               nccl_context->num_scaleout_ranks, nccl_context->num_scaleup_ranks,
                                               nccl_context->is_scaleup_nvlink, allow_multiple_reduction) <= num_buffer_bytes);

        // Optional configs and metadata for hybrid combine
        int num_channels = 1;
        int* token_metadata_at_forward_ptr = nullptr;
        int* channel_linked_list_ptr = nullptr;
        if (nccl_context->num_scaleout_ranks > 1) {
            // The token metadata during forward
            const auto [num_channels_, d1, d2] = get_shape<3>(token_metadata_at_forward.value());
            const auto num_max_tokens_per_channel = math::ceil_div(num_max_tokens_per_rank, num_channels_);
            num_channels = num_channels_;
            token_metadata_at_forward_ptr = token_metadata_at_forward->data_ptr<int>();
            EP_HOST_ASSERT(d1 == nccl_context->num_scaleout_ranks * num_max_tokens_per_channel + 1);
            EP_HOST_ASSERT(d2 == 2 + num_topk * 2);
            EP_HOST_ASSERT(token_metadata_at_forward->is_cuda() and token_metadata_at_forward->is_contiguous());
            EP_HOST_ASSERT(token_metadata_at_forward->scalar_type() == torch::kInt);

            // Per-scaleup-peer-per-channel linked list
            const auto [num_channels__, d1_, d2_] = get_shape<3>(channel_linked_list.value());
            channel_linked_list_ptr = channel_linked_list->data_ptr<int>();
            EP_HOST_ASSERT(num_channels == num_channels__);
            EP_HOST_ASSERT(d1_ == nccl_context->num_scaleout_ranks * num_max_tokens_per_channel + 1);
            EP_HOST_ASSERT(d2_ == nccl_context->num_scaleup_ranks);
            EP_HOST_ASSERT(channel_linked_list->is_cuda() and channel_linked_list->is_contiguous());
            EP_HOST_ASSERT(channel_linked_list->scalar_type() == torch::kInt);
        }

        // Push data into remote buffers
        // NOTES: we don't use `num_hidden_bytes` due to enable later quantization possibility
        const bool bypass_combine_entry_barrier =
            get_env<int>("EP_EXPERIMENTAL_ASYNC_COMBINE_ENTRY") != 0;
        EP_HOST_ASSERT((not bypass_combine_entry_barrier or
                        (get_env<int>("EP_EXPERIMENTAL_RANK_READY") != 0 and
                         nccl_context->num_scaleout_ranks == 1 and
                         nccl_context->is_scaleup_nvlink)) and
                       "Asynchronous combine entry is inference-only and requires rank-ready dispatch in a single NVLink scale-up domain");
        const auto reduce_buffer = launch_combine(
            x.data_ptr(),
            topk_weights.has_value() ? topk_weights->data_ptr() : nullptr,
            src_metadata.data_ptr<int>(),
            psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
            token_metadata_at_forward_ptr,
            channel_linked_list_ptr,
            nccl_context->dev_comm, nccl_context->window,
            buffer, workspace,
            num_reduced_tokens, num_max_tokens_per_rank,
            hidden, num_experts, num_topk,
            num_qps, num_gpu_timeout_cycles,
            nccl_context->num_scaleout_ranks, nccl_context->num_scaleup_ranks,
            nccl_context->scaleout_rank_idx, nccl_context->scaleup_rank_idx,
            nccl_context->is_scaleup_nvlink,
            num_sms, jit::device_runtime->get_num_smem_bytes(),
            num_channels,
            use_expanded_layout, allow_multiple_reduction,
            bypass_combine_entry_barrier,
            comm_stream);

        // Allocate output tensors
        auto combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
        auto combined_topk_weights = std::optional<torch::Tensor>();
        float* combined_topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            combined_topk_weights = torch::empty({num_combined_tokens, num_topk}, topk_weights->options());
            combined_topk_weights_ptr = combined_topk_weights->data_ptr<float>();
        }

        // Combine pushed data
        stream_control_before_epilogue(previous_event_before_epilogue);
        launch_combine_reduce_epilogue(combined_x.data_ptr(),
                                       combined_topk_weights_ptr,
                                       combined_topk_idx.data_ptr<topk_idx_t>(),
                                       num_combined_tokens, num_max_tokens_per_rank,
                                       hidden,
                                       num_experts, num_topk,
                                       reduce_buffer,
                                       bias_ptrs[0], bias_ptrs[1],
                                       nccl_context->num_scaleout_ranks, nccl_context->num_scaleup_ranks,
                                       nccl_context->scaleout_rank_idx, nccl_context->scaleup_rank_idx,
                                       jit::device_runtime->get_num_sms(),
                                       jit::device_runtime->get_num_smem_bytes(),
                                       use_expanded_layout, allow_multiple_reduction,
                                       comm_stream);

        // Stream control
        const auto event = stream_control_epilogue(
            {x, topk_weights, bias_0, bias_1,
             src_metadata,
             combined_topk_idx,
             combined_x, combined_topk_weights,
             psum_num_recv_tokens_per_scaleup_rank,
             token_metadata_at_forward,
             channel_linked_list},
            compute_stream,
            allocate_on_comm_stream, async_with_compute_stream);
        return {combined_x, combined_topk_weights, event};
    }
};

static void register_apis(pybind11::module_& m) {
    pybind11::class_<FastFfnGraph>(m, "FastFfnGraph")
        .def(pybind11::init<uint64_t, const std::vector<uint64_t>&>())
        .def("launch", &FastFfnGraph::launch);
    pybind11::class_<ElasticBuffer>(m, "ElasticBuffer")
        .def(pybind11::init<int, int, int64_t, symmetric::cpu_comm_t, int64_t, int64_t, bool, bool, bool, int, int, int, int, bool>())
        .def("destroy", &ElasticBuffer::destroy)
        .def("get_comm_stream", &ElasticBuffer::get_comm_stream)
        .def("get_streaming_generation", &ElasticBuffer::get_streaming_generation)
        .def("start_streaming_watchdog", &ElasticBuffer::start_streaming_watchdog)
        .def("stop_streaming_watchdog", &ElasticBuffer::stop_streaming_watchdog)
        .def("prepare_streaming_pair_enqueue", &ElasticBuffer::prepare_streaming_pair_enqueue)
        .def("get_streaming_slot_wait_stats", &ElasticBuffer::get_streaming_slot_wait_stats)
        .def("get_streaming_device_credit_waits", &ElasticBuffer::get_streaming_device_credit_waits)
        .def("get_streaming_lane_protocol_version", &ElasticBuffer::get_streaming_lane_protocol_version)
        .def("get_streaming_lane_view", &ElasticBuffer::get_streaming_lane_view)
        .def("get_streaming_route_to_token", &ElasticBuffer::get_streaming_route_to_token)
        .def("get_streaming_inplace_row_output", &ElasticBuffer::get_streaming_inplace_row_output)
        .def("get_streaming_return_ready_seq", &ElasticBuffer::get_streaming_return_ready_seq)
        .def("get_streaming_x_is_rank_merged", &ElasticBuffer::get_streaming_x_is_rank_merged)
        .def("get_streaming_merged_wave_size", &ElasticBuffer::get_streaming_merged_wave_size)
        .def("release_streaming_lane", &ElasticBuffer::release_streaming_lane)
        .def("release_streaming_lane_view", &ElasticBuffer::release_streaming_lane_view)
        .def("prepare_streaming_combine_return", &ElasticBuffer::prepare_streaming_combine_return)
        .def("prepare_streaming_mapped_returns", &ElasticBuffer::prepare_streaming_mapped_returns)
        .def("streaming_submit_mapped_returns", &ElasticBuffer::streaming_submit_mapped_returns)
        .def("streaming_submit_returns", &ElasticBuffer::streaming_submit_returns)
        .def("streaming_combine_return", &ElasticBuffer::streaming_combine_return)
        .def("streaming_combine_return_merged", &ElasticBuffer::streaming_combine_return_merged)
        .def("streaming_token_return", &ElasticBuffer::streaming_token_return)
        .def("streaming_token_return_all", &ElasticBuffer::streaming_token_return_all)
        .def("streaming_token_retire_source", &ElasticBuffer::streaming_token_retire_source)
        .def("streaming_token_reduce", &ElasticBuffer::streaming_token_reduce)
        .def("streaming_token_reduce_nonresident", &ElasticBuffer::streaming_token_reduce_nonresident)
        .def("streaming_token_reducer_stats", &ElasticBuffer::streaming_token_reducer_stats)
        .def("streaming_combine_reduce", &ElasticBuffer::streaming_combine_reduce)
        .def("streaming_combine_reduce_into", &ElasticBuffer::streaming_combine_reduce_into)
        .def("get_physical_domain_size", &ElasticBuffer::get_physical_domain_size)
        .def("get_logical_domain_size", &ElasticBuffer::get_logical_domain_size)
        .def("barrier", &ElasticBuffer::barrier)
        .def("engram_write", &ElasticBuffer::engram_write)
        .def("engram_fetch", &ElasticBuffer::engram_fetch)
        .def("pp_set_config", &ElasticBuffer::pp_set_config)
        .def("pp_send", &ElasticBuffer::pp_send)
        .def("pp_recv", &ElasticBuffer::pp_recv)
        .def("create_agrs_session", &ElasticBuffer::create_agrs_session)
        .def("destroy_agrs_session", &ElasticBuffer::destroy_agrs_session)
        .def("agrs_set_config", &ElasticBuffer::agrs_set_config)
        .def("agrs_get_inplace_tensor", &ElasticBuffer::agrs_get_inplace_tensor)
        .def("all_gather", &ElasticBuffer::all_gather)
        .def("dispatch", &ElasticBuffer::dispatch,
             pybind11::arg("x"), pybind11::arg("sf"), pybind11::arg("topk_idx"),
             pybind11::arg("topk_weights"), pybind11::arg("cumulative_local_expert_recv_stats"), pybind11::arg("cached_num_recv_tokens"),
             pybind11::arg("cached_num_expanded_tokens"), pybind11::arg("cached_num_recv_tokens_per_expert_list"), pybind11::arg("cached_psum_num_recv_tokens_per_scaleup_rank"),
             pybind11::arg("cached_psum_num_recv_tokens_per_expert"), pybind11::arg("cached_num_unaligned_recv_tokens_per_expert"), pybind11::arg("cached_dst_buffer_slot_idx"),
             pybind11::arg("cached_token_metadata_at_forward"), pybind11::arg("cached_recv_src_metadata"), pybind11::arg("cached_channel_linked_list"),
             pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_experts"), pybind11::arg("expert_alignment"),
             pybind11::arg("num_sms"), pybind11::arg("num_qps"), pybind11::arg("previous_event"),
             pybind11::arg("previous_event_before_epilogue"), pybind11::arg("async_with_compute_stream"), pybind11::arg("allocate_on_comm_stream"),
             pybind11::arg("do_handle_copy"), pybind11::arg("do_cpu_sync"), pybind11::arg("do_expand"),
             pybind11::arg("do_zero_padding"), pybind11::arg("use_tma_aligned_col_major_sf"),
             pybind11::arg("single_slot") = std::nullopt,
             pybind11::arg("use_streaming_lanes") = std::nullopt)
        .def("combine", &ElasticBuffer::combine);
    m.def("create_cpu_handle", &ElasticBuffer::create_cpu_handle);
    m.def("calculate_elastic_buffer_size", &ElasticBuffer::calculate_buffer_size);
    m.def("get_elastic_buffer_alignment", [=]() {
        return symmetric::kNumAlignmentBytes;
    });

    // NCCL communicator handle
    m.def("get_local_nccl_unique_id", &nccl::get_local_unique_id);
    m.def("create_nccl_comm", &nccl::create_nccl_comm);
    m.def("destroy_nccl_comm", &nccl::destroy_nccl_comm);

    // Communication domain utilities
    m.def("get_physical_domain_size", &nccl::get_physical_domain_size);
    m.def("get_logical_domain_size", &nccl::get_logical_domain_size);
}

}  // namespace deep_ep

#pragma once

// Experimental token-ready return/reduce for EP8. Native combine arithmetic
// below is copied verbatim from combine_streaming.cuh; only readiness,
// opportunistic scanning and publication boundaries differ.
#include <deep_ep/async_moe/combine_streaming.cuh>

namespace deep_ep::elastic {

// A token may release its shared staging buffer once TMA has read it. The
// packet's full wait below still precedes every payload-completion flag.
__device__ __forceinline__ void token_tma_read_wait() {
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

constexpr int kTokenPacketSize = 8;

// Notification-only counters occupy previously reserved control words. Each
// source epoch must consume the EOS sentinel before ACK, so every old counter
// update precedes the first packet of a newer epoch. No initialization race
// with the host or another destination, and no GPU retry/poll loop is needed.
__device__ __forceinline__ void token_notice_add(uint64_t* pointer, uint64_t generation,
                                                uint64_t amount) {
    EP_DEVICE_ASSERT(generation < (1ull << 31));
    auto* value = reinterpret_cast<unsigned long long*>(pointer);
    atomicMax_system(value, generation << 32);
    atomicAdd_system(value, amount);
}

__device__ __forceinline__ void token_notice_eos(uint64_t* progress, uint64_t* destinations,
                                                uint64_t generation) {
    ptx::fence_acq_rel_sys();
    auto* counter = reinterpret_cast<unsigned long long*>(destinations);
    atomicMax_system(counter, generation << 32);
    const auto completed = atomicAdd_system(counter, 1ull) + 1ull;
    if (static_cast<uint32_t>(completed) == 8u) {
        ptx::fence_acq_rel_sys();
        atomicMax_system(reinterpret_cast<unsigned long long*>(progress),
                         (generation << 32) | 0xffffffffull);
    }
}


template <int kNumBlocks,
          int kNumWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles, bool kMergedInput, bool kFinal,
          int kNotify = 0,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16)>
__device__ __forceinline__ void
combine_streaming_token_return_body(
    nv_bfloat16* lane_output,
    const int* lane_to_merged,
    const float* lane_weights,
    int* lane_src_metadata,
    const int* lane_counts,
    const int* completed_prefix,
    const uint64_t* metadata_ready,
    uint64_t* sent_tokens,
    int* completed_tokens,
    const int lane_base_row,
    const int lane_capacity,
    const ncclDevComm_t nccl_dev_comm,
    const ncclWindow_t nccl_window,
    void* buffer, void* workspace,
    const int source_rank_idx,
    const int destination_rank_idx,
    const uint64_t generation,
    const int local_block_idx) {
    EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    EP_DEVICE_ASSERT(local_block_idx < kNumBlocks);
    EP_DEVICE_ASSERT(0 <= source_rank_idx and source_rank_idx < kNumRanks);
    EP_DEVICE_ASSERT(0 <= destination_rank_idx and destination_rank_idx < kNumRanks);
    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
    const auto tma_buffer = layout::BufferLayout<true>(
        token_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);
    const auto recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumRanks, kNumMaxTokensPerRank, buffer);
    const auto workspace_layout = layout::WorkspaceLayout(
        workspace, 1, kNumRanks, kNumExperts);
    // These scans never wait for future FFN work. The caller submits an
    // event after post-scatter prefix publication and serializes scans for
    // each source. The final scan may wait only for previous slot retirement.
    const auto* ack_control =
        workspace_layout.get_streaming_return_control_ptr(source_rank_idx);
    __shared__ bool eligible;
    if (thread_idx == 0) {
        eligible = ptx::ld_acquire_sys(metadata_ready) == generation;
        // Prior-slot retirement is an epoch-entry check, not a check on
        // every opportunistic scan. Once a token has been returned (or the
        // empty lane marked -1), this generation owns the return slot.
        // Its source may already acknowledge generation N before the final
        // no-op scan; waiting for exact ACK N-1 again would deadlock.
        const bool entering_epoch = atomicAdd(completed_tokens, 0) == 0;
        if constexpr (kFinal) {
            EP_DEVICE_ASSERT(eligible);
            if (entering_epoch and generation > 1) {
                comm::timeout_while<kNumTimeoutCycles>([=](const bool&) {
                    return streaming::acquire_return_ack(ack_control, generation - 1);
                });
            }
        } else if (entering_epoch and generation > 1) {
            eligible = eligible and streaming::acquire_return_ack(ack_control, generation - 1);
        }
    }
    // Readiness can change while a CTA loads it. Only its leader decides
    // eligibility, so no subset of threads can exit before a later barrier.
    __syncthreads();
    if (not eligible) return;
    const int num_source_tokens = lane_counts[0];
    const int num_source_routes = lane_counts[1];
    EP_DEVICE_ASSERT(0 <= num_source_tokens and num_source_tokens <= kNumMaxTokensPerRank);
    EP_DEVICE_ASSERT(num_source_routes >= 0);

    // Give each concurrent source/block CTA a distinct virtual SM/QP whenever
    // enough QPs exist. get_qp_mode safely falls back to GPU sharing otherwise.
    const auto [qp_idx, sharing_mode] =
        comm::get_qp_mode<kNumRanks * kNumBlocks, kNumQPs, kNumWarps>(
            source_rank_idx * kNumBlocks + static_cast<int>(local_block_idx), warp_idx);
    const auto gin = handle::NCCLGin(
        nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    if (num_source_tokens == 0) {
        if (thread_idx == 0 and local_block_idx == 0 and
            atomicCAS(completed_tokens, 0, -1) == 0) {
            auto* local_control = workspace_layout.get_streaming_return_control_ptr(destination_rank_idx);
            auto* remote_control = gin.get_sym_ptr<ncclTeamTagLsa>(local_control, source_rank_idx);
            EP_DEVICE_ASSERT(remote_control != nullptr);
            ptx::st_relaxed_sys(&remote_control->generation, generation);
            streaming::publish_return_ready(remote_control, generation, 0);
            if constexpr (kNotify == 2 or kNotify == 3) {
                auto* p = gin.get_sym_ptr<ncclTeamTagLsa>(
                    workspace_layout.get_streaming_return_control_ptr(0), source_rank_idx);
                auto* e = gin.get_sym_ptr<ncclTeamTagLsa>(
                    workspace_layout.get_streaming_return_control_ptr(1), source_rank_idx);
                token_notice_eos(&p->reserved[1], &e->reserved[1], generation);
            }
        }
        return;
    }

    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    constexpr int kMetadataStride = 2 + kNumTopk;
    using combine_vec_t = typename CombineVecTraits<kNumHiddenBytes>::vec_t;
    constexpr int kHiddenVec = kNumHiddenBytes / sizeof(combine_vec_t);
    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
    static_assert(kNumExperts / kNumRanks == 32);
    const int expert_end = __ldg(lane_counts + 2 + lane_idx);
    const int previous_end = lane_idx == 0 ? 0 : __ldg(lane_counts + 1 + lane_idx);
    const int expert_count = expert_end - (previous_end + 127) / 128 * 128;
    const bool source_complete = __all_sync(
        0xffffffff, ptx::ld_acquire_sys(completed_prefix + lane_idx) >= expert_count);
    // Every payload-reading lane observes all expert-prefix acquires.
    __syncwarp();
    int packet_tokens[kTokenPacketSize], packet_source_tokens[kTokenPacketSize];
    int packet_size = 0;
    const auto publish_packet = [&]() {
        ptx::tma_store_wait();
        __syncwarp();
        if (ptx::elect_one_sync()) {
            ptx::fence_acq_rel_sys();
            for (int i = 0; i < packet_size; ++i) {
                auto* local_ready = workspace_layout.get_streaming_token_return_ready_ptr(
                    destination_rank_idx, packet_source_tokens[i]);
                auto* remote_ready = gin.get_sym_ptr<ncclTeamTagLsa>(local_ready, source_rank_idx);
                EP_DEVICE_ASSERT(remote_ready != nullptr);
                ptx::st_release_sys(remote_ready, generation);
                ptx::st_release_sys(sent_tokens + packet_tokens[i], generation);
            }
            if constexpr (kNotify == 2) {
                auto* notice = gin.get_sym_ptr<ncclTeamTagLsa>(
                    workspace_layout.get_streaming_return_control_ptr(0), source_rank_idx);
                // Complete every packet notification before the final native
                // counter can publish this destination's whole-source proof.
                token_notice_add(&notice->reserved[1], generation, packet_size);
            }
            const int returned_count = atomicAdd(completed_tokens, packet_size) + packet_size;
            auto* local_control = workspace_layout.get_streaming_return_control_ptr(destination_rank_idx);
            auto* remote_control = gin.get_sym_ptr<ncclTeamTagLsa>(local_control, source_rank_idx);
            EP_DEVICE_ASSERT(remote_control != nullptr);
            if constexpr (kNotify == 1) {
                // A wake-up hint, never a payload-readiness proof. Monotonic
                // generation/count tags cannot regress under concurrent CTAs.
                EP_DEVICE_ASSERT(generation < (1ull << 32));
                atomicMax_system(reinterpret_cast<unsigned long long*>(&remote_control->reserved[0]),
                                 (generation << 32) | static_cast<uint64_t>(returned_count));
            }
            if (returned_count == num_source_tokens) {
                ptx::st_relaxed_sys(&remote_control->generation, generation);
                streaming::publish_return_ready(remote_control, generation, num_source_routes);
                if constexpr (kNotify == 2 or kNotify == 3) {
                    auto* p = gin.get_sym_ptr<ncclTeamTagLsa>(
                        workspace_layout.get_streaming_return_control_ptr(0), source_rank_idx);
                    auto* e = gin.get_sym_ptr<ncclTeamTagLsa>(
                        workspace_layout.get_streaming_return_control_ptr(1), source_rank_idx);
                    token_notice_eos(&p->reserved[1], &e->reserved[1], generation);
                }
            }
        }
        __syncwarp();
    };
    for (int token_idx = static_cast<int>(local_block_idx) * kNumWarps + warp_idx;
         token_idx < num_source_tokens;
         token_idx += kNumBlocks * kNumWarps) {
        if (ptx::ld_acquire_sys(sent_tokens + token_idx) == generation)
            continue;
        const auto metadata = lane_src_metadata + token_idx * kMetadataStride;
        const int source_token_idx = __ldg(metadata) % kNumMaxTokensPerRank;
        int stored_row = lane_idx < kNumTopk ? __ldg(metadata + 2 + lane_idx) : -1;
        const bool valid =
            lane_base_row <= stored_row and stored_row < lane_base_row + lane_capacity;
        const auto valid_mask = ptx::gather(valid);
        EP_DEVICE_ASSERT(valid_mask != 0);
        bool route_ready = source_complete or not valid;
        if (valid and not source_complete) {
            const int row = stored_row - lane_base_row;
            int expert = 0;
            while (expert < kNumExperts / kNumRanks and row >= __ldg(lane_counts + 2 + expert))
                ++expert;
            EP_DEVICE_ASSERT(expert < kNumExperts / kNumRanks);
            const int previous = expert == 0 ? 0 : __ldg(lane_counts + 1 + expert);
            const int start = (previous + 127) / 128 * 128;
            EP_DEVICE_ASSERT(row >= start);
            route_ready = ptx::ld_acquire_sys(completed_prefix + expert) >= row - start + 1;
        }
        const auto incomplete = ptx::gather(not route_ready);
        if (incomplete) {
            if constexpr (kFinal) EP_DEVICE_ASSERT(false);
            continue;
        }
        __syncwarp();

        int route_rows[kNumTopk];
        compute_topk_slots(
            route_rows, valid_mask,
            [=](const int& idx) {
                return ptx::exchange(stored_row, idx) - lane_base_row;
            });
        combine_reduce<kHiddenVec, kUnrollFactor, kNumTopk>(
            lane_idx, route_rows,
            static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
            [=](const int& row) {
                const int output_row = kMergedInput ?
                    (row >= 0 ? __ldg(lane_to_merged + row) : 0) : row;
                return math::advance_ptr<combine_vec_t>(
                    lane_output,
                    output_row * static_cast<int64_t>(kNumHiddenBytes));
            },
            [=]() {
                token_tma_read_wait();
                __syncwarp();
            }, static_cast<combine_vec_t*>(nullptr), static_cast<combine_vec_t*>(nullptr),
            [=](combine_vec_t values, const int& row) {
                if constexpr (kMergedInput) {
                    // Match weighted BF16 scatter before the existing reduction:
                    // each contribution rounds separately, including the <=2
                    // BF16-add fast path. Invalid slots must remain zero.
                    if (row >= 0) {
                        const float weight = __ldg(lane_weights + row);
                        auto pairs = reinterpret_cast<nv_bfloat162*>(&values);
                        #pragma unroll
                        for (int i = 0; i < sizeof(combine_vec_t) / sizeof(nv_bfloat162); ++i) {
                            auto value = __bfloat1622float2(pairs[i]);
                            value.x *= weight;
                            value.y *= weight;
                            pairs[i] = __float22bfloat162_rn(value);
                        }
                    }
                }
                return values;
            });
        ptx::tma_store_fence();
        __syncwarp();

        auto remote_token = recv_buffer.get_rank_buffer(destination_rank_idx)
            .get_token_buffer(source_token_idx);
        remote_token.set_base_ptr(gin.get_sym_ptr<ncclTeamTagLsa>(
            remote_token.get_base_ptr(), source_rank_idx));
        EP_DEVICE_ASSERT(remote_token.get_base_ptr() != nullptr);
        if (ptx::elect_one_sync()) {
            ptx::tma_store_1d(
                remote_token.get_base_ptr(), tma_buffer.get_base_ptr(),
                kNumHiddenBytes);
            ptx::tma_store_commit();
        }
        __syncwarp();
        packet_tokens[packet_size] = token_idx;
        packet_source_tokens[packet_size++] = source_token_idx;
        if (packet_size == kTokenPacketSize) {
            publish_packet();
            packet_size = 0;
        }
    }
    if (packet_size) publish_packet();

    ptx::tma_store_wait();
    __syncthreads();

}

template <int kNumBlocks,
          int kNumWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles, bool kMergedInput, bool kFinal,
          int kNotify = 0,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16)>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_streaming_token_return_impl(
    nv_bfloat16* lane_output,
    const int* lane_to_merged,
    const float* lane_weights,
    int* lane_src_metadata,
    const int* lane_counts,
    const int* completed_prefix,
    const uint64_t* metadata_ready,
    uint64_t* sent_tokens,
    int* completed_tokens,
    const int lane_base_row,
    const int lane_capacity,
    const ncclDevComm_t nccl_dev_comm,
    const ncclWindow_t nccl_window,
    void* buffer, void* workspace,
    const int source_rank_idx,
    const int destination_rank_idx,
    const uint64_t generation) {
    const int local_block_idx = blockIdx.x;
    combine_streaming_token_return_body<kNumBlocks,kNumWarps,kNumRanks,kHidden,
        kNumMaxTokensPerRank,kNumExperts,kNumTopk,kNumQPs,kNumTimeoutCycles,kMergedInput,kFinal>(
            lane_output, lane_to_merged, lane_weights, lane_src_metadata, lane_counts,
            completed_prefix, metadata_ready, sent_tokens, completed_tokens,
            lane_base_row, lane_capacity, nccl_dev_comm, nccl_window, buffer, workspace,
            source_rank_idx, destination_rank_idx, generation, local_block_idx);
}

template <int kNumBlocks,
          int kNumWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles, bool kFinal,
          int kNotify = 0,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16)>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_streaming_token_return_all_impl(
    nv_bfloat16* all_output, int* all_metadata, const int* all_counts,
    const int* all_prefixes, const uint64_t* all_ready,
    uint64_t* all_sent, int* all_completed,
    const int ready_stride, const int lane_capacity,
    const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
    void* buffer, void* workspace, const int destination_rank_idx,
    const uint64_t generation_value, const uint64_t* generation_ptr) {
    const uint64_t generation = generation_ptr == nullptr ? generation_value : *generation_ptr;
    const int source_rank_idx = blockIdx.x / kNumBlocks;
    const int local_block_idx = blockIdx.x % kNumBlocks;
    EP_DEVICE_ASSERT(source_rank_idx < kNumRanks);
    auto* lane_output = all_output + static_cast<int64_t>(source_rank_idx) * lane_capacity * kHidden;
    const int* lane_to_merged = nullptr;
    const float* lane_weights = nullptr;
    auto* lane_src_metadata = all_metadata + source_rank_idx * kNumMaxTokensPerRank * (2 + kNumTopk);
    const auto* lane_counts = all_counts + source_rank_idx * (2 + kNumExperts / kNumRanks);
    const auto* completed_prefix = all_prefixes + source_rank_idx * (kNumExperts / kNumRanks);
    const auto* metadata_ready = all_ready + source_rank_idx * ready_stride;
    auto* sent_tokens = all_sent + source_rank_idx * kNumMaxTokensPerRank;
    auto* completed_tokens = all_completed + source_rank_idx;
    const int lane_base_row = source_rank_idx * lane_capacity;
    combine_streaming_token_return_body<kNumBlocks,kNumWarps,kNumRanks,kHidden,
        kNumMaxTokensPerRank,kNumExperts,kNumTopk,kNumQPs,kNumTimeoutCycles,false,kFinal,kNotify>(
            lane_output, lane_to_merged, lane_weights, lane_src_metadata, lane_counts,
            completed_prefix, metadata_ready, sent_tokens, completed_tokens,
            lane_base_row, lane_capacity, nccl_dev_comm, nccl_window, buffer, workspace,
            source_rank_idx, destination_rank_idx, generation, local_block_idx);
}

template <int kNumBlocks,
          int kNumWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          bool kDirectStore, bool kCompactSlots, bool kFinal,
          bool kNoWaitFinal = false,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16)>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_streaming_token_reduce_impl(
    nv_bfloat16* combined_x,
    topk_idx_t* combined_topk_idx,
    uint64_t* completed_tokens,
    const ncclDevComm_t nccl_dev_comm,
    const ncclWindow_t nccl_window,
    void* buffer, void* workspace,
    const int source_rank_idx,
    const int num_combined_tokens,
    const uint64_t generation) {
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    EP_DEVICE_ASSERT(blockIdx.x < kNumBlocks);
    EP_DEVICE_ASSERT(0 <= source_rank_idx and source_rank_idx < kNumRanks);

    const auto workspace_layout = layout::WorkspaceLayout(
        workspace, 1, kNumRanks, kNumExperts);
    auto* layer_control = workspace_layout.get_streaming_layer_control_ptr();
    if constexpr (kFinal and not kNoWaitFinal) {
      if (thread_idx == 0) {
        if (blockIdx.x == 0) {
            ptx::st_relaxed_sys(&layer_control->reduce_completed_blocks, 0u);
            ptx::st_release_sys(&layer_control->reduce_generation, generation);
        } else {
            while (ptx::ld_acquire_sys(&layer_control->reduce_generation) !=
                   generation) {}
        }
    }
      __syncthreads();
    }

    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
    const auto comm_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
    const auto comm_buffer = layout::BufferLayout<false>(
        comm_layout, kNumRanks, kNumMaxTokensPerRank, buffer);
    const auto output_layout = layout::TokenLayout(kNumHiddenBytes, 0, 0, false);
    const auto output_buffer = layout::BufferLayout<false>(
        output_layout, 1, num_combined_tokens, combined_x);
    const auto tma_buffer = layout::BufferLayout<false>(
        output_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);

    using combine_vec_t = typename CombineVecTraits<kNumHiddenBytes>::vec_t;
    constexpr int kHiddenVec = kNumHiddenBytes / sizeof(combine_vec_t);
    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    int packet_tokens[kTokenPacketSize];
    int packet_size = 0;
    const auto publish_packet = [&]() {
        ptx::tma_store_wait();
        // Retain the original per-writer fence; amortize it over the packet.
        ptx::fence_acq_rel_sys();
        __syncwarp();
        if (ptx::elect_one_sync()) {
            for (int i = 0; i < packet_size; ++i)
                ptx::st_release_sys(completed_tokens + packet_tokens[i], generation);
        }
        __syncwarp();
    };
    // A late token cannot hold ready tokens behind it. Each warp repeatedly
    // scans its disjoint token set and reduces only acquired current-generation
    // contributions. Per-token arithmetic and slot order are unchanged.
    bool pending = true;
    while (pending) {
      pending = false;
      const bool destination_complete = lane_idx < kNumRanks and
          streaming::acquire_return_ready(
              workspace_layout.get_streaming_return_control_ptr(lane_idx), generation);
      const auto complete_destinations = ptx::gather(destination_complete);
      // The native whole-source certificate is an acquire of every payload
      // from that destination; share it before any lane reads the payload.
      __syncwarp();
      for (int token_idx = static_cast<int>(blockIdx.x) * kNumWarps + warp_idx;
           token_idx < num_combined_tokens;
           token_idx += kNumBlocks * kNumWarps) {
        if (ptx::ld_acquire_sys(completed_tokens + token_idx) == generation)
            continue;
        int destination = -1;
        if (lane_idx < kNumTopk) {
            const int expert = static_cast<int>(
                combined_topk_idx[token_idx * kNumTopk + lane_idx]);
            destination = expert >= 0 ? expert / kNumExpertsPerRank : -1;
        }
        __syncwarp();
        const auto valid_mask = ptx::gather(
            ptx::deduplicate(destination, lane_idx) and destination >= 0);
        bool acquired = true;
        if (lane_idx < kNumTopk and destination >= 0) {
            const auto* ready = workspace_layout.get_streaming_token_return_ready_ptr(destination, token_idx);
            acquired = (complete_destinations & (1u << destination)) or
                       ptx::ld_acquire_sys(ready) == generation;
        }
        if (ptx::gather(not acquired)) {
            pending = true;
            continue;
        }
        __syncwarp();
        constexpr int kNumSlots = kCompactSlots and kNumTopk < kNumRanks ?
            kNumTopk : kNumRanks;
        int destination_slots[kNumSlots];
        compute_topk_slots(
            destination_slots, valid_mask,
            [=](const int& idx) {
                return ptx::exchange(destination, idx);
            });
        auto* output_ptr = static_cast<combine_vec_t*>(
            output_buffer.get_token_buffer(token_idx).get_base_ptr());
        combine_reduce<kHiddenVec, kUnrollFactor, kNumSlots>(
            lane_idx, destination_slots,
            kDirectStore ? output_ptr :
                static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
            [=](const int& destination_rank) {
                return static_cast<combine_vec_t*>(
                    comm_buffer.get_rank_buffer(destination_rank)
                        .get_token_buffer(token_idx).get_base_ptr());
            },
            [=]() {
                if constexpr (not kDirectStore) {
                    token_tma_read_wait();
                    __syncwarp();
                }
            });
        if constexpr (not kDirectStore) {
            ptx::tma_store_fence();
            __syncwarp();
            if (ptx::elect_one_sync()) {
                ptx::tma_store_1d(output_ptr, tma_buffer.get_base_ptr(), kNumHiddenBytes);
                ptx::tma_store_commit();
            }
            __syncwarp();
        }
        if constexpr (kDirectStore) {
            ptx::fence_acq_rel_sys();
            __syncwarp();
            if (ptx::elect_one_sync())
                ptx::st_release_sys(completed_tokens + token_idx, generation);
            __syncwarp();
        } else {
            packet_tokens[packet_size++] = token_idx;
            if (packet_size == kTokenPacketSize) {
                publish_packet();
                packet_size = 0;
            }
        }
      }
      if constexpr (not kDirectStore) {
          if (packet_size) publish_packet();
          packet_size = 0;
      }
      if constexpr (kNoWaitFinal) {
          EP_DEVICE_ASSERT(not pending);
          break;
      }
      if constexpr (not kFinal) break;
    }

    if constexpr (not kDirectStore)
        ptx::tma_store_wait();
    // Direct global stores belong to every writing thread. Publish them before
    // the CTA leader increments completion and the last CTA releases the ACKs.
    if constexpr (kDirectStore)
        ptx::fence_acq_rel_sys();
    if constexpr (not kFinal) return;
    __syncthreads();

    __shared__ bool is_last_block;
    if (thread_idx == 0) {
        ptx::fence_acq_rel_sys();
        is_last_block =
            atomicAdd(&layer_control->reduce_completed_blocks, 1u) + 1u ==
            kNumBlocks;
    }
    __syncthreads();
    if (not is_last_block)
        return;

    if (thread_idx == 0) {
        for (int destination = 0; destination < kNumRanks; ++ destination) {
            const auto* control = workspace_layout.get_streaming_return_control_ptr(destination);
            if constexpr (kNoWaitFinal) {
                EP_DEVICE_ASSERT(streaming::acquire_return_ready(control, generation));
            } else {
                while (not streaming::acquire_return_ready(control, generation)) {}
            }
        }
        for (int destination = 0; destination < kNumRanks; ++ destination) {
            auto* control =
                workspace_layout.get_streaming_return_control_ptr(destination);
            streaming::publish_combine_done(control, generation);
        }
        streaming::publish_source_done(layer_control, generation);
        if constexpr (not kNoWaitFinal)
            ptx::st_release_sys(&layer_control->drain_done_seq, generation);
    }
    __syncthreads();

    // Let each destination independently reuse the return slot that it owns
    // for this source.  The reduction above has consumed every returned row.
    if (thread_idx < kNumRanks) {
        const auto gin = handle::NCCLGin(
            nccl_dev_comm, nccl_window, 0, NCCL_GIN_RESOURCE_SHARING_CTA);
        auto* local_ack =
            workspace_layout.get_streaming_return_control_ptr(source_rank_idx);
        auto* remote_ack = gin.get_sym_ptr<ncclTeamTagLsa>(
            local_ack, thread_idx);
        EP_DEVICE_ASSERT(remote_ack != nullptr);
        ptx::fence_acq_rel_sys();
        ptx::st_release_sys(&remote_ack->ack_seq, generation);
    }
}

}  // namespace deep_ep::elastic

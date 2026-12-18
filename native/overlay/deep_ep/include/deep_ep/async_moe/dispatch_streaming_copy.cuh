#pragma once

#include <cooperative_groups.h>

#include <deep_ep/async_moe/comm.cuh>
#include <deep_ep/async_moe/layout.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/async_moe/ptx.cuh>


namespace deep_ep::elastic {

// One CTA per known-empty source, using the same generation-owned sidecars
// and readiness protocol as a regular direct input copy.
template <int kRanks, int kExperts>
__global__ void dispatch_empty_sources_impl(void* workspace, int* counts, int active,
                                            uint64_t generation) {
    const int source = blockIdx.x;
    if (source == active) return;
    constexpr int experts = kExperts / kRanks;
    auto ws = layout::WorkspaceLayout(workspace, 1, kRanks, kExperts);
    auto* lane = ws.get_streaming_lane_control_ptr(source);
    auto* snapshot = counts + source * (2 + experts);
    // The stream waits for payload publication and every previous reader.
    EP_DEVICE_ASSERT(streaming::acquire_payload_ready(lane, generation));
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        EP_DEVICE_ASSERT(*ws.get_streaming_lane_expert_count_ptr(source, e) == 0);
        snapshot[2 + e] = 0;
    }
    if (threadIdx.x == 0) {
        EP_DEVICE_ASSERT(*ws.get_streaming_lane_token_count_ptr(source) == 0);
        snapshot[0] = snapshot[1] = 0;
        lane->generation = generation;
        lane->num_unique_tokens = lane->num_routes = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        ptx::fence_acq_rel_sys();
        streaming::publish_pack_ready(lane, generation);
        streaming::publish_ingress_consumed(lane, generation);
    }
}

// One grid owns one source lane. Multiple CTAs form a single Hopper cluster
// so they can share small per-expert histograms without allocating scratch
// or issuing a second kernel to publish the lane's completion.
template <int kNumWarps,
          int kNumRanks,
          int kNumHiddenBytes, int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int64_t kNumTimeoutCycles,
          int kExpertAlignment = 1,
          bool kDirectMergedX = false,
          bool kPairEnqueue = false,
          int kClusterCTAs = 1, int kClusterMinTokens = 1,
          bool kCompactX = false, bool kSingleSlot = false, bool kBorrowIngress = false,
          int kNumThreads = kNumWarps * 32>
__global__ void __launch_bounds__(kNumThreads, 1)
dispatch_streaming_copy_impl(void* buffer, void* workspace,
                             void* packed_x, sf_pack_t* packed_sf,
                             float* packed_topk_weights,
                             int* packed_src_metadata,
                             int* packed_lane_control,
                             const int* merged_offsets,
                             const int packed_x_row_stride_bytes,
                             const int packed_sf_lane_stride,
                             const int packed_sf_token_stride,
                             const int packed_sf_hidden_stride,
                             const int destination_rank_idx,
                             const int source_rank_idx,
                             const uint64_t generation,
                             unsigned long long* pair_control,
                             const uint64_t pair_publication_value, int* row_map,
                             int* slot_psum, const int slot_source) {
    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr int kRawLaneRouteCapacity =
        kNumMaxTokensPerRank * (kNumTopk < kNumExpertsPerRank ? kNumTopk : kNumExpertsPerRank);
    constexpr int kUnalignedLaneRouteCapacity = kRawLaneRouteCapacity +
        (kNumExpertsPerRank - 1) * (kExpertAlignment - 1);
    constexpr int kLaneRouteCapacity =
        (kUnalignedLaneRouteCapacity + kExpertAlignment - 1) /
        kExpertAlignment * kExpertAlignment;
    constexpr int kMetadataStride = 2 + kNumTopk;
    EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid expert/rank shape");
    EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
    EP_STATIC_ASSERT(kExpertAlignment > 0, "Invalid expert alignment");
    EP_STATIC_ASSERT(kNumExpertsPerRank <= layout::WorkspaceLayout::kNumMaxExpertsPerRank,
                     "Too many local experts");

    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    static_assert(kClusterCTAs == 1 || kClusterCTAs == 2 || kClusterCTAs == 4 || kClusterCTAs == 8);
    static_assert(kClusterMinTokens > 0);
    static_assert(!kDirectMergedX || (kClusterCTAs == 1 && !kCompactX));
    EP_DEVICE_ASSERT(gridDim.x == kClusterCTAs);
    static_assert(!kSingleSlot || (!kCompactX && !kDirectMergedX && kExpertAlignment == 1));
    static_assert(!kBorrowIngress || (kCompactX && !kSingleSlot && !kPairEnqueue));
    __shared__ int slot_delta[kSingleSlot ? kNumExpertsPerRank : 1];
    const bool owner = blockIdx.x == 0;
    EP_DEVICE_ASSERT(0 <= source_rank_idx and source_rank_idx < kNumRanks);

    const auto workspace_layout = layout::WorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
    auto* lane_control = workspace_layout.get_streaming_lane_control_ptr(source_rank_idx);

    __shared__ int lane_num_tokens;
    __shared__ int lane_expert_cursor[kNumExpertsPerRank];
    __shared__ int lane_expert_begin[kNumExpertsPerRank];
    __shared__ int shard_count[kClusterCTAs > 1 ? kNumExpertsPerRank : 1];
    __shared__ int shard_end[kClusterCTAs > 1 ? kNumExpertsPerRank : 1];

    // Each CTA waits only for its own source. A slow lower-numbered source
    // therefore cannot block a ready higher-numbered lane.
    if (thread_idx == 0) {
        comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
            if (streaming::acquire_payload_ready(lane_control, generation))
                return true;
            if (is_last_check) {
                printf("DeepEP streaming payload timeout, dst: %d, src: %d, expected generation: %llu, observed: %llu\n",
                       destination_rank_idx, source_rank_idx,
                       static_cast<unsigned long long>(generation),
                       static_cast<unsigned long long>(ptx::ld_acquire_sys(&lane_control->payload_done_seq)));
            }
            return false;
        });

        const auto num_tokens = kDirectMergedX ?
            packed_lane_control[source_rank_idx * (kNumExpertsPerRank + 2)] :
            *workspace_layout.get_streaming_lane_token_count_ptr(source_rank_idx);
        EP_DEVICE_ASSERT(0 <= num_tokens and num_tokens <= kNumMaxTokensPerRank);
        if constexpr (kSingleSlot)
            EP_DEVICE_ASSERT(source_rank_idx == slot_source || num_tokens == 0);
        lane_num_tokens = static_cast<int>(num_tokens);
    }
    if (owner && thread_idx == 0) {
        int64_t packed_end = 0;
        int64_t raw_routes = 0;
        int slot_end = 0;
        for (int expert_idx = 0; expert_idx < kNumExpertsPerRank; ++ expert_idx) {
            const auto packed_start = math::align(
                packed_end, static_cast<int64_t>(kExpertAlignment));
            const auto count = kDirectMergedX ?
                packed_lane_control[source_rank_idx * (kNumExpertsPerRank + 2) + 2 + expert_idx] - packed_start :
                *workspace_layout.get_streaming_lane_expert_count_ptr(source_rank_idx, expert_idx);
            EP_DEVICE_ASSERT(count >= 0);
            packed_end = packed_start + count;
            raw_routes += count;
            if constexpr (kSingleSlot) {
                const int base = math::align(slot_end, 64);
                slot_delta[expert_idx] = base - static_cast<int>(packed_start);
                slot_end = base + static_cast<int>(count);
                if (source_rank_idx == slot_source)
                    slot_psum[expert_idx] = slot_end;
            }
            EP_DEVICE_ASSERT(packed_end <= kLaneRouteCapacity);
            packed_lane_control[
                source_rank_idx * (kNumExpertsPerRank + 2) + 2 + expert_idx] =
                static_cast<int>(packed_end);
            lane_expert_cursor[expert_idx] = static_cast<int>(packed_start);
            if constexpr (kDirectMergedX || kClusterCTAs > 1)
                lane_expert_begin[expert_idx] = static_cast<int>(packed_start);
        }
        EP_DEVICE_ASSERT(raw_routes <= kRawLaneRouteCapacity);
        const auto lane_num_routes = static_cast<int>(raw_routes);
        packed_lane_control[source_rank_idx * (kNumExpertsPerRank + 2) + 0] =
            lane_num_tokens;
        packed_lane_control[source_rank_idx * (kNumExpertsPerRank + 2) + 1] =
            lane_num_routes;
        lane_control->generation = generation;
        // Workspace mirrors are diagnostic only. Downstream consumers own
        // generation-private count and psum sidecars.
        lane_control->num_unique_tokens = lane_num_tokens;
        lane_control->num_routes = lane_num_routes;
        ptx::st_relaxed_sys(
            &lane_control->state, static_cast<uint32_t>(streaming::LaneState::kPacking));
    }
    __syncthreads();

    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
    const auto token_layout = layout::TokenLayout(
        kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);
    const auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, kNumRanks, kNumMaxTokensPerRank, buffer);

    const int expert_start_idx = destination_rank_idx * kNumExpertsPerRank;
    const int expert_end_idx = expert_start_idx + kNumExpertsPerRank;
    int active_ctas = 1;
    if constexpr (kClusterCTAs > 1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
        const auto cluster = cooperative_groups::this_cluster();
        // All siblings have acquired this generation and read its token count
        // before the owner can publish completion (including empty lanes).
        cluster.sync();
        if (lane_num_tokens < kClusterMinTokens) {
            if (!owner) return;
        } else {
            active_ctas = kClusterCTAs;
            for (int e = thread_idx; e < kNumExpertsPerRank; e += kNumThreads)
                shard_count[e] = 0;
            __syncthreads();
            // Read only routing IDs. Each CTA will transfer the X/SF payload
            // for exactly this stripe once in the main loop.
            for (int token = blockIdx.x * kNumWarps + warp_idx; token < lane_num_tokens;
                 token += kNumWarps * kClusterCTAs) {
                if (lane_idx < kNumTopk) {
                    const auto input = scaleup_buffer.get_rank_buffer(source_rank_idx).get_token_buffer(token);
                    const auto expert = input.get_topk_idx_ptr()[lane_idx];
                    if (expert_start_idx <= expert && expert < expert_end_idx)
                        atomicAdd_block(shard_count + (expert - expert_start_idx), 1);
                }
            }
            cluster.sync();
            const int* base = cluster.map_shared_rank(lane_expert_begin, 0);
            for (int e = thread_idx; e < kNumExpertsPerRank; e += kNumThreads) {
                int begin = base[e];
                for (unsigned prior = 0; prior < blockIdx.x; ++prior)
                    begin += cluster.map_shared_rank(shard_count, prior)[e];
                if constexpr (kSingleSlot) {
                    // Only the owner computed the physical starts. All cluster
                    // members use those same starts, including the one-CTA small lane.
                    if (!owner) slot_delta[e] = cluster.map_shared_rank(slot_delta, 0)[e];
                }
                lane_expert_cursor[e] = begin;
                shard_end[e] = begin + shard_count[e];
                if (blockIdx.x + 1 == kClusterCTAs)
                    EP_DEVICE_ASSERT(shard_end[e] ==
                        packed_lane_control[source_rank_idx * (kNumExpertsPerRank + 2) + 2 + e]);
            }
            __syncthreads();
        }
#else
        static_assert(kClusterCTAs == 1, "Cluster ingress requires SM90 or newer");
#endif
    }

    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if constexpr (!kBorrowIngress) {
        if (ptx::elect_one_sync())
            ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    }
    __syncwarp();

    for (int token_idx = blockIdx.x * kNumWarps + warp_idx; token_idx < lane_num_tokens;
         token_idx += kNumWarps * active_ctas) {
        const auto buffer_token = scaleup_buffer.get_rank_buffer(source_rank_idx)
            .get_token_buffer(token_idx);

        // The per-warp TMA staging slot can be reused only after its previous
        // output copies have completed.
        if constexpr (!kBorrowIngress) {
            ptx::tma_store_wait();
            __syncwarp();
            if (ptx::elect_one_sync()) {
                ptx::tma_load_1d(tma_buffer.get_base_ptr(), buffer_token.get_base_ptr(),
                                 mbarrier_ptr, tma_buffer.get_num_bytes<false>());
                ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, tma_buffer.get_num_bytes<false>());
            }
        }
        __syncwarp();

        int dst_expert_idx = lane_idx < kNumTopk ?
            buffer_token.get_topk_idx_ptr()[lane_idx] : -1;
        __syncwarp();
        const bool in_range = expert_start_idx <= dst_expert_idx and dst_expert_idx < expert_end_idx;
        const auto master_src_topk_idx = ptx::get_master_lane_idx(ptx::gather(in_range));
        const int local_expert_idx = in_range ? dst_expert_idx - expert_start_idx : -1;
        EP_DEVICE_ASSERT(ptx::deduplicate(local_expert_idx, lane_idx) or local_expert_idx == -1);

        int dst_tensor_idx = -1;
        int x_tensor_idx = -1;
        if (in_range) {
            const int lane_row = atomicAdd_block(lane_expert_cursor + local_expert_idx, 1);
            EP_DEVICE_ASSERT(lane_row < kLaneRouteCapacity);
            dst_tensor_idx = source_rank_idx * kLaneRouteCapacity + lane_row;
            if constexpr (kDirectMergedX) {
                x_tensor_idx = merged_offsets[source_rank_idx * kNumExpertsPerRank + local_expert_idx]
                    + lane_row - lane_expert_begin[local_expert_idx];
                EP_DEVICE_ASSERT(0 <= x_tensor_idx and x_tensor_idx < kNumRanks * kLaneRouteCapacity);
            } else if constexpr (kSingleSlot) {
                x_tensor_idx = slot_delta[local_expert_idx] + lane_row;
                row_map[dst_tensor_idx] = x_tensor_idx;
            } else {
                x_tensor_idx = dst_tensor_idx;
            }
        }
        __syncwarp();

        if constexpr (!kBorrowIngress) {
            if (ptx::elect_one_sync())
                ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
        }
        __syncwarp();

        if constexpr (kCompactX) {
            if (dst_tensor_idx >= 0)
                row_map[dst_tensor_idx] = token_idx;
        }
        // All local routes of this received token share its quantized X/SF.
        // Keep per-route weights and inverse route metadata in their original layout.
        if (!kBorrowIngress && (kCompactX ? ptx::elect_one_sync() : dst_tensor_idx >= 0)) {
            const int64_t x_row = kCompactX ?
                static_cast<int64_t>(source_rank_idx) * kNumMaxTokensPerRank + token_idx : x_tensor_idx;
            ptx::tma_store_1d(
                math::advance_ptr(packed_x, x_row * packed_x_row_stride_bytes),
                tma_buffer.get_hidden_ptr(), kNumHiddenBytes);
            ptx::tma_store_commit();
        }
        __syncwarp();

        if constexpr (kNumSFPacks > 0 && !kBorrowIngress) {
            constexpr int kNumFullIters = kNumSFPacks / 32;
            constexpr bool kHasLastIter = kNumSFPacks % 32 != 0;
            const bool do_last_iter = kHasLastIter and kNumFullIters * 32 + lane_idx < kNumSFPacks;
            EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");

            const auto smem_src_ptr = tma_buffer.get_sf_ptr();
            sf_pack_t reg_src[kNumFullIters + 1];
            #pragma unroll
            for (int k = 0; k < kNumFullIters; ++ k)
                reg_src[k] = smem_src_ptr[k * 32 + lane_idx];
            if (do_last_iter)
                reg_src[kNumFullIters] = smem_src_ptr[kNumFullIters * 32 + lane_idx];

            auto mask = kCompactX ? 1u : ptx::gather(dst_tensor_idx >= 0);
            while (mask) {
                const int valid_lane_idx = __ffs(mask) - 1;
                const int valid_dst_tensor_idx =
                    ptx::exchange(dst_tensor_idx, valid_lane_idx);
                const int valid_lane_row = kSingleSlot ? ptx::exchange(x_tensor_idx, valid_lane_idx) :
                    (kCompactX ? token_idx : valid_dst_tensor_idx - source_rank_idx * kLaneRouteCapacity);
                const auto gmem_dst = math::advance_ptr<sf_pack_t>(
                    packed_sf,
                    (static_cast<int64_t>(source_rank_idx) *
                         packed_sf_lane_stride +
                     static_cast<int64_t>(valid_lane_row) *
                         packed_sf_token_stride) *
                        sizeof(sf_pack_t));
                #pragma unroll
                for (int k = 0; k < kNumFullIters; ++ k)
                    gmem_dst[(k * 32 + lane_idx) * static_cast<int64_t>(packed_sf_hidden_stride)] = reg_src[k];
                if (do_last_iter)
                    gmem_dst[(kNumFullIters * 32 + lane_idx) *
                        static_cast<int64_t>(packed_sf_hidden_stride)] = reg_src[kNumFullIters];
                mask ^= 1 << valid_lane_idx;
            }
        }

        const auto& metadata = kBorrowIngress ? buffer_token : tma_buffer;
        if (packed_topk_weights != nullptr and dst_tensor_idx >= 0)
            packed_topk_weights[dst_tensor_idx] = metadata.get_topk_weights_ptr()[lane_idx];
        __syncwarp();

        const int metadata_idx = source_rank_idx * kNumMaxTokensPerRank + token_idx;
        if (ptx::elect_one_sync()) {
            packed_src_metadata[metadata_idx * kMetadataStride + 0] =
                *metadata.get_src_token_global_idx_ptr();
            packed_src_metadata[metadata_idx * kMetadataStride + 1] =
                source_rank_idx * kNumTopk + master_src_topk_idx;
        }
        if (lane_idx < kNumTopk)
            packed_src_metadata[metadata_idx * kMetadataStride + 2 + lane_idx] = dst_tensor_idx;
        __syncwarp();
    }

    if constexpr (!kBorrowIngress) ptx::tma_store_wait();
    __syncwarp();
    __syncthreads();
    if (thread_idx == 0) {
        for (int expert_idx = 0; expert_idx < kNumExpertsPerRank; ++ expert_idx) {
            const auto expected_end = active_ctas > 1 ? shard_end[expert_idx] :
                packed_lane_control[source_rank_idx * (kNumExpertsPerRank + 2) + 2 + expert_idx];
            if (lane_expert_cursor[expert_idx] != expected_end) {
                printf("DeepEP streaming pack count mismatch, dst: %d, src: %d, generation: %llu, expert: %d, actual end: %d, expected end: %d, tokens: %d, routes: %d\n",
                       destination_rank_idx, source_rank_idx,
                       static_cast<unsigned long long>(generation), expert_idx,
                       lane_expert_cursor[expert_idx],
                       expected_end,
                       lane_num_tokens, packed_lane_control[source_rank_idx * (kNumExpertsPerRank + 2) + 1]);
            }
            EP_DEVICE_ASSERT(lane_expert_cursor[expert_idx] == expected_end);
        }
    }
    if constexpr (kClusterCTAs > 1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
        if (active_ctas > 1) {
            // All TMA groups were drained above. Publish X, scales, inverse
            // maps and route weights from *every* CTA before the owner signals.
            ptx::fence_acq_rel_sys();
            cooperative_groups::this_cluster().sync();
            if (!owner) return;
        }
#endif
    }
    if (thread_idx == 0) {
        ptx::fence_acq_rel_sys();
        if constexpr (kPairEnqueue) {
            // Every source, including an empty lane, reaches this tail once.
            // Reserve only after all TMA stores/metadata are globally visible.
            // Reservation is not publication: consumers wait both tickets.
            const auto ticket = atomicAdd(pair_control, 1ULL);
            EP_DEVICE_ASSERT(ticket < kNumRanks);
            pair_control[1 + ticket] = static_cast<unsigned long long>(source_rank_idx);
            ptx::st_release_sys(pair_control + 1 + kNumRanks + ticket,
                                static_cast<unsigned long long>(pair_publication_value));
        }
        streaming::publish_pack_ready(lane_control, generation);
        // The copy CTA is now done with the remote single-slot ingress. The
        // consumer must observe pack_done on its lane stream before queuing
        // the ACK that waits on this marker.
        // Borrowed X/SF stay live until every slot reading this source retires.
        if constexpr (!kBorrowIngress)
            streaming::publish_ingress_consumed(lane_control, generation);
    }
}

}  // namespace deep_ep::elastic

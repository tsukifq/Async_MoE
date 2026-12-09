#pragma once

#include "combine.hpp"

namespace deep_ep::elastic {

class StreamingTokenReturnRuntime final :
    public LaneLauncher<StreamingTokenReturnRuntime> {
public:
    struct Args {
        int num_blocks, num_warps, num_ranks, hidden, num_max_tokens_per_rank;
        int num_experts, num_topk, num_qps;
        int64_t num_timeout_cycles;
        nv_bfloat16* lane_output;
        const int* lane_to_merged;
        const float* lane_weights;
        int* lane_src_metadata;
        const int* lane_counts;
        const int* completed_prefix;
        const uint64_t* metadata_ready;
        uint64_t* sent_tokens;
        int* completed_tokens;
        bool final_scan;
        int lane_base_row, lane_capacity;
        deep_jit::NoRefPtr nccl_dev_comm;
        ncclWindow_t nccl_window;
        void* buffer;
        void* workspace;
        int source_rank_idx, destination_rank_idx;
        uint64_t generation;
        LaneLaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return std::format(R"(
#include <deep_ep/async_moe/combine_streaming_tokens.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&combine_streaming_token_return_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)",          args.num_blocks, args.num_warps, args.num_ranks, args.hidden,
             args.num_max_tokens_per_rank, args.num_experts, args.num_topk,
             args.num_qps, args.num_timeout_cycles, args.lane_to_merged != nullptr, args.final_scan);
    }

    static void launch_impl(
        const std::shared_ptr<deep_jit::cuda::Kernel>& kernel, const deep_jit::cuda::LaunchOptions& config,
        Args args) {
        ::deep_ep::jit->launch(kernel, config,
            args.lane_output, args.lane_to_merged, args.lane_weights,
            args.lane_src_metadata, args.lane_counts,
            args.completed_prefix, args.metadata_ready, args.sent_tokens, args.completed_tokens,
            args.lane_base_row, args.lane_capacity,
            args.nccl_dev_comm, args.nccl_window,
            args.buffer, args.workspace,
            args.source_rank_idx, args.destination_rank_idx,
            args.generation);
    }
};

static void launch_streaming_token_return(
    void* lane_output, const int* lane_to_merged, const float* lane_weights,
    int* lane_src_metadata, const int* lane_counts,
    const int* completed_prefix, const uint64_t* metadata_ready,
    uint64_t* sent_tokens, int* completed_tokens, const bool final_scan,
    const int& lane_base_row, const int& lane_capacity,
    const deep_jit::NoRefPtr& nccl_dev_comm, const ncclWindow_t& nccl_window,
    void* buffer, void* workspace,
    const int& source_rank_idx, const int& destination_rank_idx,
    const uint64_t& generation,
    const int& num_ranks, const int& hidden,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk, const int& num_qps,
    const int64_t& num_timeout_cycles,
    const at::cuda::CUDAStream& stream,
    const bool prepare_only = false) {
    const int default_num_blocks =
        num_qps >= 4 * num_ranks ? 4 :
        (num_qps >= 2 * num_ranks ? 2 : 1);
    const int num_blocks = get_env<int>(
        "EP_STREAMING_TOKEN_RETURN_BLOCKS", std::min(2, default_num_blocks));
    EP_HOST_ASSERT(1 <= num_blocks and num_blocks <= 8);
    constexpr int kNumWarps = 4;
    const auto token_layout = layout::TokenLayout(
        hidden * sizeof(nv_bfloat16), 0, num_topk, false);
    const auto num_smem_bytes =
        kNumWarps * token_layout.get_num_bytes<true>();
    const StreamingTokenReturnRuntime::Args args = {
        .num_blocks = num_blocks,
        .num_warps = kNumWarps,
        .num_ranks = num_ranks,
        .hidden = hidden,
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .num_experts = num_experts,
        .num_topk = num_topk,
        .num_qps = num_qps,
        .num_timeout_cycles = num_timeout_cycles,
        .lane_output = static_cast<nv_bfloat16*>(lane_output),
        .lane_to_merged = lane_to_merged,
        .lane_weights = lane_weights,
        .lane_src_metadata = lane_src_metadata,
        .lane_counts = lane_counts,
        .completed_prefix = completed_prefix,
        .metadata_ready = metadata_ready,
        .sent_tokens = sent_tokens,
        .completed_tokens = completed_tokens,
        .final_scan = final_scan,
        .lane_base_row = lane_base_row,
        .lane_capacity = lane_capacity,
        .nccl_dev_comm = nccl_dev_comm,
        .nccl_window = nccl_window,
        .buffer = buffer,
        .workspace = workspace,
        .source_rank_idx = source_rank_idx,
        .destination_rank_idx = destination_rank_idx,
        .generation = generation,
        .launch_args = LaneLaunchArgs(
            num_blocks, kNumWarps * 32, num_smem_bytes),
    };
    const auto runtime = ::deep_ep::jit->compile(
        "streaming_token_return", StreamingTokenReturnRuntime::generate(args));
    StreamingTokenReturnRuntime::launch(runtime, args, stream, prepare_only);
}

class StreamingTokenReturnAllRuntime final :
    public LaneLauncher<StreamingTokenReturnAllRuntime> {
public:
    struct Args {
        int source_blocks, num_warps, num_ranks, hidden, capacity;
        int num_experts, num_topk, num_qps;
        int64_t timeout_cycles;
        bool final_scan;
        int notify;
        nv_bfloat16* output;
        int* metadata;
        const int* counts;
        const int* prefixes;
        const uint64_t* ready;
        uint64_t* sent;
        int* completed;
        int ready_stride, lane_capacity;
        deep_jit::NoRefPtr nccl_dev_comm;
        ncclWindow_t nccl_window;
        void* buffer;
        void* workspace;
        int destination_rank;
        uint64_t generation;
        const uint64_t* generation_ptr;
        LaneLaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& a) {
        return std::format(R"(
#include <deep_ep/async_moe/combine_streaming_tokens.cuh>
using namespace deep_ep::elastic;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&combine_streaming_token_return_all_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", a.source_blocks, a.num_warps, a.num_ranks, a.hidden, a.capacity,
             a.num_experts, a.num_topk, a.num_qps, a.timeout_cycles, a.final_scan, a.notify);
    }

    static void launch_impl(const std::shared_ptr<deep_jit::cuda::Kernel>& k, const deep_jit::cuda::LaunchOptions& c, Args a) {
        ::deep_ep::jit->launch(k, c,
            a.output, a.metadata, a.counts, a.prefixes, a.ready, a.sent, a.completed,
            a.ready_stride, a.lane_capacity, a.nccl_dev_comm, a.nccl_window,
            a.buffer, a.workspace, a.destination_rank, a.generation, a.generation_ptr);
    }
};

static void launch_streaming_token_return_all(
    void* output, int* metadata, const int* counts, const int* prefixes,
    const uint64_t* ready, uint64_t* sent, int* completed,
    const int ready_stride, const int lane_capacity,
    const deep_jit::NoRefPtr& comm, const ncclWindow_t& window, void* buffer, void* workspace,
    const int destination_rank, const uint64_t generation,
    const int num_ranks, const int hidden, const int capacity,
    const int num_experts, const int num_topk, const int num_qps,
    const int64_t timeout_cycles, const bool final_scan,
    const at::cuda::CUDAStream& stream, const bool prepare_only,
    const uint64_t* generation_ptr = nullptr) {
    const int blocks = get_env<int>("EP_STREAMING_TOKEN_RETURN_BLOCKS", 2);
    EP_HOST_ASSERT(1 <= blocks and blocks <= 8);
    const int notification_mode = get_env<int>("EP_STREAMING_TOKEN_NONRESIDENT", 0);
    const bool eos_only = get_env<int>("EP_STREAMING_TOKEN_EOS_ONLY", 0) != 0;
    EP_HOST_ASSERT(not eos_only or notification_mode == 2);
    constexpr int kWarps = 4;
    const auto token_layout = layout::TokenLayout(hidden * sizeof(nv_bfloat16), 0, num_topk, false);
    const StreamingTokenReturnAllRuntime::Args a = {
        .source_blocks=blocks, .num_warps=kWarps, .num_ranks=num_ranks, .hidden=hidden,
        .capacity=capacity, .num_experts=num_experts, .num_topk=num_topk, .num_qps=num_qps,
        .timeout_cycles=timeout_cycles, .final_scan=final_scan,
        .notify=eos_only ? 3 : notification_mode,
        .output=static_cast<nv_bfloat16*>(output), .metadata=metadata, .counts=counts,
        .prefixes=prefixes, .ready=ready, .sent=sent, .completed=completed,
        .ready_stride=ready_stride, .lane_capacity=lane_capacity,
        .nccl_dev_comm=comm, .nccl_window=window, .buffer=buffer, .workspace=workspace,
        .destination_rank=destination_rank, .generation=generation,
        .generation_ptr=generation_ptr,
        .launch_args=LaneLaunchArgs(blocks * num_ranks, kWarps * 32,
                                    kWarps * token_layout.get_num_bytes<true>())
    };
    const auto runtime = ::deep_ep::jit->compile("streaming_token_return_all", StreamingTokenReturnAllRuntime::generate(a));
    StreamingTokenReturnAllRuntime::launch(runtime, a, stream, prepare_only);
}

class StreamingTokenReduceRuntime final :
    public LaneLauncher<StreamingTokenReduceRuntime> {
public:
    struct Args {
        int num_blocks, num_warps, num_ranks, hidden, num_max_tokens_per_rank;
        int num_experts, num_topk;
        bool direct_store, compact_slots, final_scan, no_wait_final;
        nv_bfloat16* combined_x;
        topk_idx_t* combined_topk_idx;
        uint64_t* completed_tokens;
        deep_jit::NoRefPtr nccl_dev_comm;
        ncclWindow_t nccl_window;
        void* buffer;
        void* workspace;
        int source_rank_idx;
        int num_combined_tokens;
        uint64_t generation;
        LaneLaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return std::format(R"(
#include <deep_ep/async_moe/combine_streaming_tokens.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&combine_streaming_token_reduce_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)",          args.num_blocks, args.num_warps, args.num_ranks, args.hidden,
             args.num_max_tokens_per_rank, args.num_experts, args.num_topk,
             args.direct_store, args.compact_slots, args.final_scan, args.no_wait_final);
    }

    static void launch_impl(
        const std::shared_ptr<deep_jit::cuda::Kernel>& kernel, const deep_jit::cuda::LaunchOptions& config,
        Args args) {
        ::deep_ep::jit->launch(kernel, config,
            args.combined_x, args.combined_topk_idx, args.completed_tokens,
            args.nccl_dev_comm, args.nccl_window,
            args.buffer, args.workspace,
            args.source_rank_idx,
            args.num_combined_tokens, args.generation);
    }
};

static void launch_streaming_token_reduce(
    void* combined_x, topk_idx_t* combined_topk_idx, uint64_t* completed_tokens,
    const deep_jit::NoRefPtr& nccl_dev_comm, const ncclWindow_t& nccl_window,
    void* buffer, void* workspace,
    const int& source_rank_idx,
    const int& num_combined_tokens, const uint64_t& generation,
    const int& num_ranks, const int& hidden,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const at::cuda::CUDAStream& stream, const bool final_scan, const bool prepare_only = false) {
    const int num_blocks = get_env<int>(
        "EP_STREAMING_TOKEN_REDUCE_BLOCKS", 4);
    // Resident consumers must leave room for FFN producers. Finite scans may
    // use a wider grid; their compute/communication contention is measured.
    const int max_blocks = get_env<int>("EP_STREAMING_TOKEN_NONRESIDENT", 0) ? 64 : 8;
    EP_HOST_ASSERT(1 <= num_blocks and num_blocks <= max_blocks);
    const bool direct_store = get_env<int>("EP_STREAMING_REDUCE_DIRECT_STORE", 0) != 0;
    const bool compact_slots = get_env<int>("EP_STREAMING_REDUCE_COMPACT_SLOTS", 0) != 0;
    constexpr int kNumWarps = 4;
    const auto output_layout = layout::TokenLayout(
        hidden * sizeof(nv_bfloat16), 0, 0, false);
    const auto num_smem_bytes = direct_store ? 0 :
        kNumWarps * output_layout.get_num_bytes<false>();
    const StreamingTokenReduceRuntime::Args args = {
        .num_blocks = num_blocks,
        .num_warps = kNumWarps,
        .num_ranks = num_ranks,
        .hidden = hidden,
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .num_experts = num_experts,
        .num_topk = num_topk,
        .direct_store = direct_store,
        .compact_slots = compact_slots,
        .final_scan = final_scan,
        .no_wait_final = get_env<int>("EP_STREAMING_TOKEN_NONRESIDENT", 0) != 0 and final_scan,
        .combined_x = static_cast<nv_bfloat16*>(combined_x),
        .combined_topk_idx = combined_topk_idx,
        .completed_tokens = completed_tokens,
        .nccl_dev_comm = nccl_dev_comm,
        .nccl_window = nccl_window,
        .buffer = buffer,
        .workspace = workspace,
        .source_rank_idx = source_rank_idx,
        .num_combined_tokens = num_combined_tokens,
        .generation = generation,
        .launch_args = LaneLaunchArgs(
            num_blocks, kNumWarps * 32, num_smem_bytes),
    };
    const auto runtime = ::deep_ep::jit->compile(
        "streaming_token_reduce", StreamingTokenReduceRuntime::generate(args));
    StreamingTokenReduceRuntime::launch(runtime, args, stream, prepare_only);
}

}  // namespace deep_ep::elastic

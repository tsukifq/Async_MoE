#pragma once
#include "../runtime/jit.hpp"
#include "../comm/stream.hpp"
#include <deep_ep/async_moe/layout.cuh>

namespace deep_ep::elastic {
struct LaneLaunchArgs {
    std::pair<int, int> grid_dim;
    int num_threads;
    int smem_size;
    int cluster_dim;
    bool cooperative;
    bool pdl_enabled;

    LaneLaunchArgs(const int& grid_dim_x, const int& num_threads, const int& smem_size = 0, const int& cluster_dim = 1, const bool& cooperative = false, const bool& pdl_enabled = false):
        grid_dim({grid_dim_x, 1}), num_threads(num_threads), smem_size(smem_size), cluster_dim(cluster_dim), cooperative(cooperative), pdl_enabled(pdl_enabled) {}

    LaneLaunchArgs(const std::pair<int, int>& grid_dim, const int& num_threads, const int& smem_size = 0, const int& cluster_dim = 1, const bool& cooperative = false, const bool& pdl_enabled = false):
        grid_dim(grid_dim), num_threads(num_threads), smem_size(smem_size), cluster_dim(cluster_dim), cooperative(cooperative), pdl_enabled(pdl_enabled) {}
};


template <typename Derived>
struct LaneLauncher {
    template <typename Args>
    static std::string generate(const Args& args) { return Derived::generate_impl(args); }

    template <typename Args>
    static void launch(const std::shared_ptr<deep_jit::cuda::Kernel>& kernel,
                       const Args& args, std::optional<at::cuda::CUDAStream> stream = std::nullopt,
                       bool prepare_only = false) {
        const auto& cfg = args.launch_args;
        if (prepare_only) {
            if (cfg.smem_size)
                DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuFuncSetAttribute(
                    kernel->kernel_handle, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, cfg.smem_size));
            return;
        }
        const deep_jit::cuda::LaunchOptions options{
            .stream = stream.value_or(at::cuda::getCurrentCUDAStream()).stream(),
            .num_smem_bytes = cfg.smem_size,
            .grid_dim = dim3(cfg.grid_dim.first, cfg.grid_dim.second, 1),
            .block_dim = dim3(cfg.num_threads),
            .cluster_dim = dim3(cfg.cluster_dim),
            .cooperative = cfg.cooperative,
            .enable_pdl = cfg.pdl_enabled,
        };
        Derived::launch_impl(kernel, options, args);
    }
};
}  // namespace deep_ep::elastic

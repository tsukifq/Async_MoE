#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace async_row_slot_nodes {
inline void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message : "slot node configuration failed");
  }
}

// This is a CUDA13 ABI, not an inferred private driver structure. Refuse to
// compile against a different layout instead of silently corrupting updates.
static_assert(sizeof(cudaGraphKernelNodeUpdate) == 40);
static_assert(offsetof(cudaGraphKernelNodeUpdate, node) == 0);
static_assert(offsetof(cudaGraphKernelNodeUpdate, field) == 8);
static_assert(offsetof(cudaGraphKernelNodeUpdate, updateData) == 16);

inline void configure(int64_t graph_address, tvm::ffi::TensorView templates) {
  if (!graph_address || templates.device().device_type != kDLCPU ||
      templates.dtype().code != kDLUInt || templates.dtype().bits != 8 ||
      templates.dtype().lanes != 1 || templates.ndim() != 3 ||
      templates.size(0) != 2 || (templates.size(1) != 5 && templates.size(1) != 6) || templates.size(2) != 40 ||
      templates.stride(0) != templates.size(1) * 40 || templates.stride(1) != 40 || templates.stride(2) != 1)
    throw std::runtime_error("invalid slot update template shape");
  auto graph = reinterpret_cast<CUgraph>(graph_address);
  size_t count = 0;
  check(cuGraphGetNodes(graph, nullptr, &count));
  const size_t updates_per_slot = templates.size(1);
  const bool mapped = updates_per_slot == 6;
  if (count != (mapped ? 8 : 6)) throw std::runtime_error("unexpected slot graph node count: " + std::to_string(count));
  std::vector<CUgraphNode> nodes(count);
  check(cuGraphGetNodes(graph, nodes.data(), &count));
  CUgraphNode plan = nullptr, scatter = nullptr;
  std::vector<CUgraphNode> compute;
  CUDA_KERNEL_NODE_PARAMS scatter_params{};
  int packs = 0, activations = 0, gemms = 0, scales = 0, maps = 0;
  for (auto node : nodes) {
    CUgraphNodeType type;
    check(cuGraphNodeGetType(node, &type));
    if (type != CU_GRAPH_NODE_TYPE_KERNEL)
      throw std::runtime_error("finite slot contains a non-kernel/conditional node");
    CUDA_KERNEL_NODE_PARAMS params{};
    check(cuGraphKernelNodeGetParams(node, &params));
    const char* text = nullptr;
    check(cuFuncGetName(&text, params.func));
    const std::string name(text ? text : "");
    if (name.find("_plan_slot") != std::string::npos) {
      if (plan) throw std::runtime_error("duplicate slot plan");
      plan = node;
    } else if (name.find(mapped ? "_slot_retire_after_write" : "_slot_scatter_") != std::string::npos) {
      if (scatter) throw std::runtime_error("duplicate slot scatter");
      scatter = node;
      scatter_params = params;
    } else {
      packs += name.find("_remap_rank_merged_rows_kernel") != std::string::npos ||
               name.find("_remap_row_expert_kernel") != std::string::npos;
      activations += name.find("silu_mul_quant_psum") != std::string::npos;
      gemms += name.find("sm90_fp8_gemm_1d2d_impl") != std::string::npos;
      scales += name.find("_weight_slot_scales") != std::string::npos;
      maps += name.find("_slot_write_live_pairs") != std::string::npos;
      compute.push_back(node);
    }
  }
  if (!plan || !scatter || packs != 1 || activations != 1 || gemms != 2 || scales != int(mapped) || maps != int(mapped) || compute.size() != count - 2)
    throw std::runtime_error("slot graph kernel roles differ from the prepared variant");
  size_t edge_count = 0;
  check(cuGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &edge_count));
  std::vector<CUgraphNode> from(edge_count), to(edge_count);
  std::vector<CUgraphEdgeData> data(edge_count);
  check(cuGraphGetEdges_v2(graph, from.data(), to.data(), data.data(), &edge_count));
  bool reachable[8][8]{};
  auto index = [&](CUgraphNode node) -> size_t {
    const auto it = std::find(nodes.begin(), nodes.end(), node);
    if (it == nodes.end()) throw std::runtime_error("slot graph edge leaves the prepared graph");
    return std::distance(nodes.begin(), it);
  };
  for (size_t i = 0; i < edge_count; ++i) {
    if (from[i] == plan && data[i].type != CU_GRAPH_DEPENDENCY_TYPE_DEFAULT)
      throw std::runtime_error("device updates require full plan completion before dependents");
    reachable[index(from[i])][index(to[i])] = true;
  }
  for (size_t k = 0; k < count; ++k)
    for (size_t i = 0; i < count; ++i)
      for (size_t j = 0; j < count; ++j)
        reachable[i][j] = reachable[i][j] || (reachable[i][k] && reachable[k][j]);
  for (auto node : nodes) {
    if ((node != plan && !reachable[index(plan)][index(node)]) ||
        (node != scatter && !reachable[index(node)][index(scatter)]) ||
        reachable[index(node)][index(node)])
      throw std::runtime_error("slot graph lacks its plan-to-scatter completion chain");
  }
  // Preserve every captured edge, kernel parameter and PDL attribute. Opt in
  // before the sole graph instantiation; never clone or re-instantiate it.
  // Mapped slots have a separate retire node which must always execute.
  if (!mapped) compute.push_back(scatter);
  // CUDA13's public union contains dim3 and has a deleted implicit default
  // constructor. Serialize its public fields into aligned byte storage; do
  // not construct or alias an object with an inactive nontrivial union arm.
  auto* updates = static_cast<unsigned char*>(templates.data_ptr());
  std::memset(updates, 0, 2 * updates_per_slot * sizeof(cudaGraphKernelNodeUpdate));
  for (size_t i = 0; i < compute.size(); ++i) {
    CUkernelNodeAttrValue value{};
    check(cuGraphKernelNodeGetAttribute(compute[i], CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &value));
    if (value.deviceUpdatableKernelNode.deviceUpdatable)
      throw std::runtime_error("slot graph must be configured exactly once before instantiation");
    value.deviceUpdatableKernelNode.deviceUpdatable = 1;
    check(cuGraphKernelNodeSetAttribute(compute[i], CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &value));
    check(cuGraphKernelNodeGetAttribute(compute[i], CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &value));
    auto handle = reinterpret_cast<cudaGraphDeviceNode_t>(value.deviceUpdatableKernelNode.devNode);
    if (!handle) throw std::runtime_error("device-updatable node returned no device handle");
    for (int nonempty = 0; nonempty < 2; ++nonempty) {
      auto* update = updates + (nonempty * updates_per_slot + i) * sizeof(cudaGraphKernelNodeUpdate);
      std::memcpy(update + offsetof(cudaGraphKernelNodeUpdate, node), &handle, sizeof(handle));
      if (mapped || i + 1 < updates_per_slot) {
        const auto field = cudaGraphKernelNodeFieldEnabled;
        const unsigned enabled = nonempty;
        std::memcpy(update + offsetof(cudaGraphKernelNodeUpdate, field), &field, sizeof(field));
        std::memcpy(update + offsetof(cudaGraphKernelNodeUpdate, updateData), &enabled, sizeof(enabled));
      } else {
        // Keep a real scatter/retire kernel even for an empty slot, so the
        // journal, zero-source completion and measured endpoint remain real.
        const auto field = cudaGraphKernelNodeFieldGridDim;
        const dim3 grid = nonempty ? dim3(scatter_params.gridDimX, scatter_params.gridDimY, scatter_params.gridDimZ) : dim3(1, 1, 1);
        std::memcpy(update + offsetof(cudaGraphKernelNodeUpdate, field), &field, sizeof(field));
        std::memcpy(update + offsetof(cudaGraphKernelNodeUpdate, updateData), &grid, sizeof(grid));
      }
    }
  }
}

inline void upload(int64_t executable, int64_t stream) {
  if (!executable || !stream) throw std::runtime_error("cold graph executable and work stream required");
  check(cuGraphUpload(reinterpret_cast<CUgraphExec>(executable), reinterpret_cast<CUstream>(stream)));
}
}  // namespace async_row_slot_nodes

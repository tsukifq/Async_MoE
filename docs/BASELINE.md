# 核心基线与收益核验

主线范围：source-lane dispatch → ready lane/expert layout → FFN W13/activation/W2 → weighted scatter → per-lane return → source-local reduce。generation、ACK、buffer 生命周期和最后的输出依赖保持完整。

## engineering 主线保留版本

| 组件 | 主线 Git submodule 提交 | 选择原因 |
|---|---|---|
| DeepEP | `d76a17bf6ee4e00c7d9d065459b7b460147a3caa` | source-lane 协议、空 return、通信/QP 与 return/reduce 分片修复 |
| DeepGEMM | `ce6de02c2596a7ebd4f266f656499d8d662220cb` | 核心 FFN 及重复权重对照支持，不包含 row-weight epilogue |
| SGLang | `7df0ac0cd82defcc6820dcd34d690a7a53e7d9e4` | rank-merge layout + FFN，保留非侵入 profiling 修复；不含后续 prepared/resident/split 集成 |

layout/pack/scatter kernel 与已提交 rank-merge 版本 `766de675` 逐字节相同，SHA256：`e9c4c064788859e1d674c5d7e61fabf0d01d97ae7765836c003e4c4e01bcece7`。

## 本次复算

`tools/verify_baseline.py` 从六份原始 JSON 中重算，核对 SHA256、rank/generation、warmup 选择、样本数、原聚合及每个测量代的 checksum，没有筛选快样本。

| 每 rank token 数 | 旧 wave4 p50 | layout merge + FFN p50 | 延迟下降 |
|---:|---:|---:|---:|
| 256 | 3.365 ms | 2.029 ms | 39.72% |
| 512 | 3.765 ms | 2.624 ms | 30.32% |
| 1024 | 5.784 ms | 4.293 ms | 25.78% |

测量条件：4×B200/SM100、H=7168、I=2048、top-k=8、FP8 activation/MXFP4 权重。每臂 4 rank × 10 测量代，排除前 6 代 warmup；共 240 个 rank-generation 样本，不能算作 240 次独立服务重复。分位数沿用原 runner 的 nearest-index 定义。

rank merge 也增加 scratch 成本：512-token 点的 rank0 peak allocated 从 4.276 GiB 增到 5.452 GiB，约 +1.176 GiB。此次核心基线没有为回收这部分成本引入尚未资格验证的 prepared pool。

所有测量代的对应 rank checksum 匹配；这支持组件稳定性，但不替代逐元素 oracle 或完整模型数值等价。较大的收益来自合并同 owner expert 的行、减少重复权重和 GEMM pass 开销，不能全部归因于 attention/FFN 重叠。

完整 owner-rank wave 的 FFN 仍等该 wave 的 source lanes 就绪。单 lane 模式可以更早计算，但会增加 GEMM pass；这两个模式的机制和对照不能混为一谈。

历史单层记录使用 DeepEP `42b888b` 和开发中的 rank-merge 实现；当前选择另外保留后续通信/QP、profiling 修复。此次复算验证历史证据，不证明精简后整个源码组合在真实硬件上有相同耗时。

## 后续实验暂不进入主线

- batched/merged return、preweight、W2 weighted epilogue、early reduce；
- prepared plan、workspace/entry/scheduler descriptor、compiled input、native submit 和服务绑定；
- scale-row packing 的进一步特化、动态 source splitting、resident remap、weight fetch/迁移规划；
- 分裂 wave 的自动策略和布局扩展。

这些工作的源码和原有检查仍在 `deferred/extended-runtime`，需要单独验证后再选择性合入。它们并非全部无局部收益，但缺少足够的稳定服务收益或不是当前最小基线的必要部分。

## 精简主线时的验证及硬件边界

- 13 项核心 CPU 单测通过。
- `tools/check_layout.py` 使用 Triton CPU interpreter 执行当前实际 layout/pack/scatter kernels，6 组包含 int32/int64 prefix、空 lane、128-row 边界、column-major scale 和 weighted scatter 的 case 通过；未改写 padding。
- 本机为 H20/SM90，现有环境没有 DeepEP、DeepGEMM、SGLang 扩展；CUDA toolkit 12.4、PyTorch CUDA 12.8、NCCL 2.28.9，与历史 B200 构建条件不同。
- 所选 DeepGEMM 的 packed-int32/MXFP4 grouped GEMM 使用 SM100 分支。不能将这组 B200 测量在 H20 上原样重跑或称为 H20 新性能结果。

在 B200 上重新构建所选组合，并运行同 workload 的 rank-merge 0/1 对照，才是精简后版本的新 GPU 性能资格。

2026-10-01 已在 `feature/h20-validation` 完成新的 Hopper FP8 组件测试，使用独立容器构建依赖，并补上 FP8/float-scale rank merge 和激活量化修复。实测与源码区别见 [H20 测试记录](H20.md)；该结果不替代此处的 B200/MXFP4 基线。

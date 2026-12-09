# Async_MoE

| 项目版本 | 通信后端 | H20 发布记录 | 运行配置 |
|---|---|---|---|
| [v0](releases/v0/README.md) | DeepEP v1 | 封存于 2026-12-02 | 八卡 P0 / L2-4s，四卡 rawopt |
| [v1](releases/v1/README.md) | DeepEP v2.1 direct | 2026-12-02 | H20 四卡和八卡独立发布，支持 public、async、rawopt |
| [v1.5](releases/v1.5/README.md) | DeepEP v2.6.0 | 2026-12-07 至 12-08 | H20 四卡和八卡 public / async，包含 W2 加权精度修正 |

运行源码、依赖和验证记录位于各版本目录。检出此版本可运行 `git switch --detach v1.5`。

## 早期工程快照

主线保留 source-lane dispatch、owner-rank expert layout 转换、异步 FFN 和 per-lane return/source reduce。后续无稳定收益的实验保存在 `deferred/extended-runtime` 分支。

| 路径 | 内容 |
|---|---|
| `third_party/` | 固定提交的 DeepEP、DeepGEMM、SGLang 源码 |
| `runtime/async_deepep/` | 核心协议、generation/ACK、FFN 适配和生命周期模型 |
| `profiler/` | 可选 timeline 支持 |
| `tests/unit/` | 核心协议与 benchmark 测量契约的 CPU 检查 |
| `tools/` | 日常检查、layout 正确性和收益复算 |
| `benchmarks/` | 核心层 smoke 与小型 kernel 工具 |
| `validation/source_lane/` | 六份历史 B200 组件样本，约 260 KiB |

开发测量入口：[`tools/bench.py`](tools/bench.py) 提供配置校验、实验记录、历史数据分析与配对比较；使用方式见 [benchmark 说明](benchmarks/README.md)，后续 profiler/pipeline 设计见 [测量方案](docs/PROFILING_BENCHMARKS.md)。

```bash
git submodule update --init --recursive
python -m pip install -r requirements-dev.txt
python tools/check.py
python tools/verify_baseline.py
```

历史组件样本复算显示：rank merge 相比旧 wave4 重复权重路径，单层 p50 降低 **25.78%–39.72%**。这是组件结果，不能等同于完整服务吞吐增益。版本选择、验证结果和边界见 [核心基线](docs/BASELINE.md)。

GitHub 开发主线为 `main`，Git 工作流见 [开发说明](docs/DEVELOPMENT.md)。服务器原工作区和旧分支的保留位置见 [归档说明](ARCHIVE.md)。

`feature/h20-validation` 的 4×H20 FP8 实测：相对逐 lane FFN，rank merge 单层延迟降低约 19%–51%，对照输出逐元素一致。配置、激活量化修复与测试边界见 [H20 测试记录](docs/H20.md)。

`feature/agentx-public-comparison` 的 8×H20 AgentX 固定子集对照已完成：4 个完整 trace、91 次请求，两侧覆盖和输出长度检查通过。该配置下 AsyncEP 吞吐下降20.09%、总耗时增加25.14%，未获得端到端收益。全量试跑过慢，按用户要求停止。口径、固定版本和复现入口见 [AgentX 对照](docs/AGENTX.md)，子集结果不能代表全部 98,827 次请求。

回退的配对 CUDA/CPU profiling 已完成：主要问题是 Hopper activation 按最大容量处理 padding、跨流事件管理增加，以及 full-wave 调度没有分波 FFN 重叠。证据、独立消融与优化顺序见 [H20 profiling](docs/H20_PROFILING.md)。

参考 eval 的 chunk 复测：固定 89k 冷 prefill 中，full-wave 每卡 2048 将请求完成时间从 24.57 降到 20.15 秒；每卡 4096 因显存分配重试升到 37.88 秒。相同 chunk 的公版分别为 14.81/13.30 秒，full-wave 仍未取得公版对照收益。配置和阶段证据见 [chunk 复测](docs/H20_PROFILING.md#参考-eval-的-chunk-复测)。

`feature/h20-active-ffn` 已实现有效行 activation 和带 GPU fence 的两槽 scratch 池。20 组 FP8/Float32 scale 逐位检查通过；同一 89k 冷输入，每卡 2048 从 19.92 降到 18.59 秒，仍慢于同轮公版 14.82 秒。每卡 4096 的池消融将 activation-only 的 26.52 降到 19.56 秒，消除本轮 CUDA 分配失败；此前旧路径为 37.88 秒。新开关默认关闭，未合入 engineering。结果和剩余等待见 [优化验证](docs/H20_ACTIVE_FFN.md)。

# H20 AgentX 公版对照

本轮已按用户要求从全量切换到快速固定子集，结果以对应运行目录中的 `comparison.json` 和覆盖检查为准。准备阶段的 EP8 检查不是完整服务性能结果。

## 当前固定子集

全量公版试跑约2小时20分钟，仅完成236/98,827次请求、235,481个输出 tokens，观测吞吐28.10 tokens/s，无请求错误；按该初期速度线性外推，仅公版需约44天。外推不保证后续速度相同，但足以说明全量不适合本轮迭代。全量后台单元已停止，原日志、逐请求记录和公版容器保留，见 `full-run-stopped.json`。

现在选取记录输出量最小的4个完整 trace（按 root id 打破同值排序），保留源 JSONL 原始字节和顺序。共有91次请求（72次主请求、19次子请求）、16,348个输出 tokens、记录输入4,523,456 tokens；峰值上下文约49k–114k，包含一个明示子会话。保留全部轮次、子链与原始输出长度，两侧使用同一个校验和固定的文件、并发4和相同服务配置，并分别从新服务开始。预计每侧15–30分钟，实际耗时以记录为准。样本刻意偏向低成本 trace，用于快速工程迭代，不能代表完整分布，未覆盖256k以上上下文。

子集校验和为 `582d436e9a0dcd95b8e247ff10d8df3c607b939a066af1243f958bc6a8d5e1c0`。生成器会完整校验父语料的 SHA256，并保留完整 trace；结果审计要求这91次请求恰好一次、无错误且实际输出长度完整，并核对两侧输入 token 数。

```bash
/home/o_qinjin/.venvs/agentx/bin/python tools/select_agentx_subset.py \
  --source /home/o_qinjin/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl \
  --output-directory .runtime-cache/agentx-subset
/home/o_qinjin/.venvs/agentx/bin/python tools/run_agentx_compare.py \
  --run --subset-manifest .runtime-cache/agentx-subset/subset-manifest.json
```

后台单元 `asyncep-agentx-subset-20261001.service` 已于2026-10-01 16:28:50（北京时间）完成公版和 AsyncEP。运行日志位于 `.runtime-cache/agentx-subset/`；子集 manifest、启动计划、两侧覆盖报告和最终对照保留在 `validation/agentx/2026-10-01/subset/`。下文保留原全量口径供追溯。

## 子集最终结果

两侧各完成91/91次请求，实际输出均16,348 tokens；无缺失、重复、未知请求、错误或输出长度不符。逐请求服务端 prompt token 数完全相同。覆盖报告均为 PASS，这是运行完整性校验，不是回答质量评测。

| 指标 | 公版 | AsyncEP |
| --- | ---: | ---: |
| 请求 makespan | 858.95s（14分19秒） | 1074.92s（17分55秒） |
| 输出吞吐 | 19.03 tokens/s | 15.21 tokens/s |
| 请求延迟 p50 / p95 | 27.47s / 92.85s | 34.20s / 116.07s |
| TTFT p50 / p95 | 4.26s / 13.52s | 5.20s / 16.56s |
| 平均 token interval p50 / p95 | 165.45ms / 184.55ms | 206.41ms / 230.35ms |

此 H20 EP8、DeepSeek-V4-Flash-FP8、并发4且 CUDA graphs关闭的样本上，AsyncEP 吞吐下降20.09%，总耗时增加25.14%，没有获得端到端收益。此前 EP4/不同形状的组件提升不能直接作为本配置整模型收益。子集成绩不能外推到完整 AgentX 分布。原始结果见 [comparison.json](../validation/agentx/2026-10-01/subset/comparison.json)。

后续配对 CUDA/CPU profiling 和独立 padding 消融已完成：新增请求耗时约87%发生在 decode；Hopper activation 对80,896行容量处理padding，跨流事件与生命周期管理明显增加，wave=8没有分波FFN重叠。Attention和expert GEMM不是主要退化点。量化结果、采样边界与原始trace索引见 [H20 profiling](H20_PROFILING.md)。

## 两侧配置

- 公版：SGLang v0.5.16 上游 `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`，仅加同一项 H20 float-scale fused activation 正确性修复；对照提交 `f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb`。这是与本项目同版本的公版，不是最新 nightly。
- AsyncEP：SGLang `8e5a2d5838ff0cdd5d37f24fd0047c3484f4dcab`；source-lane dispatch、full-wave8 rank-merge layout、async FFN。保持 prepared/resident 等后续实验关闭。
- 相同模型：本机 `DeepSeek-V4-Flash-FP8`，H4096、I2048、256 experts、top-k6、SwiGLU limit10。
- 相同 TP8/DP8 attention/EP8、DeepEP normal、DeepGEMM、FP8 KV、1,048,576 context、全局 prefill chunk8,192（每 rank1,024）、max-running32、mem-fraction0.70、CUDA graphs关闭、shared-expert fusion关闭。公版该版本对 DeepEP capacity 有1,024的构造限制，因此两側统一使用这一容量和 chunk。
- 相同 CUDA13 镜像，Torch2.11.0+cu130、Triton3.6.0、sglang-kernel0.4.5。DeepEP/DeepGEMM 按工程 gitlink 重建。镜像默认的 Torch2.13/kernel 接口不兼容该源码；第一次失败启动不计入结果。

`public-sglang` 是独立 Git worktree，对照分支已保存到本机 `/home/o_qinjin/git/sglang.git` 的 `baseline/h20-public-fp8`。测试工具和证据保留在外层 `feature/agentx-public-comparison`，不合入 `engineering`。

## 全量口径

固定 `semianalysisai/cc-traces-weka-062126` revision `23f152f6f0f9399a85901b89a6458def0ef16729`、原始 JSONL SHA256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276`；harness commit `56a0cf70f4c0359454ee4bd15a17770b541a3e3e`。

393 个根 trace，56,798 次主请求和42,029 次子请求，合计98,827次；trace 明示1,697个子会话，harness 根据 hash/LCP 进一步拆分为9,450条子链。规划审计确认没有丢弃请求。

每侧从第一轮开始顺序取393个完整根会话，root concurrency4；保留所有子链、SPAWN/JOIN及上下文重建。取消原 trace 的等待时间，无输入/输出上限、无256k筛选、无限时截止、无中途 trajectory sampling。每侧冷服务开始，沿用 harness 的确定性 trace assistant 重建，后续输入不使用本次模型生成的回答。两侧 client/server 共享 seed20261001和 mmap 语料缓存。请求使用 `ignore_eos:true`、`temperature:0`、嵌套 JSON `reasoning:{"effort":"none"}`；已检查该参数在公版服务中解析为关闭 thinking。harness 会把扁平参数中的字符串 `none` 转成空值，因此不使用 `reasoning_effort:none`。

原 trace 输出106,474,498 tokens，其中41次记录为零输出，harness 按 API 要求提升为1，所以每侧预期实际输出106,474,539 tokens。最长记录 input+output996,579；实际 prompt 长度由服务端 usage 核对，不能把原记录当成聊天模板后的准确长度。

这是完整语料的服务性能对照，不是限时采样的官方 AgentX MVP submission，也不是回答质量评测。完成条件：每个 `(source_trace_id, source_outer_idx, source_inner_idx)` 恰好一次、无错误/取消/上下文跳过、实际输出长度完整，并核对两侧每个请求的 prompt token 数相同。比较完整 makespan、output tok/s、TTFT/请求延迟/平均 token interval 分布；缓存指标保留在服务 metrics。一次 A/B 长跑不提供独立重复运行的置信区间。

## 已验证及执行

EP8、H4096/I2048、top-k6、clamp10、FP8 随机 expert 权重的逐 lane/full-wave merge 两侧 dense FP32 oracle 通过；八个 rank 的最终输出逐元素相同。最终 Torch2.11/Triton3.6 环境重验同样通过。该小 token 点只验证正确性，不用于端到端收益判断。原始证据位于 [validation/agentx/2026-10-01](../validation/agentx/2026-10-01/ep8-verification.json)。

使用本机 harness 环境生成并检查具体启动计划，默认不启动服务：

```bash
/home/o_qinjin/.venvs/agentx/bin/python tools/run_agentx_compare.py
```

完成依赖准备并释放8张GPU后，执行两侧完整数据：

```bash
/home/o_qinjin/.venvs/agentx/bin/python tools/run_agentx_compare.py --run
```

若公版已通过该工具启动，使用 `--run --reuse-public`。工具只停止带本任务 owner label 的容器；发现其他占卡进程会拒绝新启动。

本次先使用 `--run --reuse-public --qualify` 让两侧完整模型分别通过短请求和长 prefill 请求；随后修正 harness 对 `none` 的解析并固定 server seed。重启的后台单元 `asyncep-agentx-full-20261001.service` 使用 `--run`。正式全量使用新服务，避免带入资格检查的 KV cache。

两侧完整服务已通过资格检查：短请求13个输入 tokens、长 prefill12,293个输入 tokens，均完整返回32个输出 tokens。原始响应保存在验证目录的 `public-qualification.json` 和 `asyncep-qualification.json`。这些请求用于验证服务集成；短请求的生成文本存在差异，不能据此宣称完整模型输出逐元素一致或回答质量相同。

正式公版回放于2026-10-01 13:19:18（北京时间）进入 profiling，harness 确认9,843条会话链、98,827个 turn。最初6条完成记录无错误、重复或未知请求，服务实际输出长度全部匹配源 trace；见 `initial-public-replay.json`。该报告仍有98,821条未完成请求，所以覆盖状态为 FAIL、`sample_valid:true`；这只证明全量任务已经开始，不能作为完整性能结果。

本机运行目录 `.runtime-cache/agentx/` 保存 `plan.json`、解析后的 client 配置、`status.json`、逐侧 server/profile日志、逐请求JSONL、覆盖报告和最终 `comparison.json`。大型依赖、mmap语料和二进制输出不进Git。启动问题修复前的日志和容器保留用于追溯。

当前占卡的 `codex-h20-r1fix-20260923` 内 DeepSeek-R1 launcher 经用户指示停止，容器本身保留；原脚本 `/home/s_wangrui/opx/run_r1awq_l2.sh`、`SIGDBG_LAYER_T=1`、端口8039已记录。对照期间不自动重启该服务。

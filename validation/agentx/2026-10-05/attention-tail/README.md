# AgentX 真实 prefill 的 attention 长尾

实测存在可以持续到多层的 source 耗时差异。主要解释变量是**当前 chunk 的已处理 prefix 长度、query 长度和 attention 层类型**。本轮 C4 层的错峰负载中，source 完成 attention 的时间差中位数为 2.17–4.26 ms，观察最大值为 5.99 ms。这个窗口支持继续验证早到 source 先计算；它本身不能换算成 AsyncEP 的端到端收益。

## 负载与配置

- 8 张 H20，公版 SGLang `f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb`，DP8 + EP8，DeepSeek-V4-Flash-FP8，DSV4 attention，DeepEP normal，DeepGEMM。
- 全局 chunk 32768，每个 DP chunk 4096；关闭 radix cache、CUDA graph，未启用 TBO。
- 从冻结的 AgentX 64-turn 子集中选择 **23 个不同 turn**。保持原始历史和工具信息；没有截断、填充或复制 prompt 来合成长度。
- 7 个诊断 cohort，每组 8 个请求，共 **56 个捕获请求、3,519,083 个输入 token**；每组另有 8 个预热请求。每个请求只生成 1 token。
- 所有请求均完成，客户端验证 prompt/output token 用量；trace 侧逐请求验证 prefix 区间从 0 连续覆盖到完整输入长度，无遗漏、重叠或缺失末尾 chunk。
- `burst` 使用近同时提交（固定间隔 1 微秒）；`staggered` 使用固定 **0.5 RPS**，每 2 秒提交一个请求。提交时刻、实际发送时刻和完成记录均保留在 ledger。这里是有限负载的诊断 profiling，未使用 Poisson 到达，也没有容量或 SLO 结论。

| Cohort | 原始输入长度（token） | 到达方式 |
| --- | --- | --- |
| short | 2945–2951，8 个不同 turn | burst |
| matched-long | 35269、36431、36518、36884、36938、37443、41060、43145 | burst |
| wide-long | 32800、43145、65607、81992、98929、109470、119446、129325 | burst |
| mixed | 4 个约 2.9k 请求 + 98929、109470、119446、129325 | burst |
| wide-reversed | wide-long 的相同请求，反序提交 | burst |
| wide-staggered | wide-long 的相同请求 | 0.5 RPS |
| wide-staggered-reversed | wide-long 的相同请求，反序提交 | 0.5 RPS |

同时提交也会因服务端处理、tokenization 和 admission 时刻不同，形成不同的 prefix 进度；分析使用实际调度元数据，没有假定 HTTP 提交顺序就是 DP rank 映射。

## 实测结果

下表比较同一个 forward、同一层、每个参与 rank 的 query 都为 4096 的 C4 层。只纳入至少两个正在执行 prefill 的 DP rank，排除空闲、decode 和不足一个完整 chunk 的 rank。`完成时间差`是各参与 source 的最后一个 attention kernel 完成时刻的最大值减最小值。

| Cohort | 层观测数 | 完成时间差 p50（ms） | p95（ms） | max（ms） |
| --- | ---: | ---: | ---: | ---: |
| matched-long | 147 | 0.636 | 1.053 | 1.751 |
| wide-long | 504 | 0.576 | 1.043 | 1.372 |
| mixed | 567 | 0.284 | 0.361 | 1.016 |
| wide-reversed | 483 | 0.544 | 0.786 | 1.099 |
| wide-staggered | 840 | 2.170 | 3.694 | 4.722 |
| wide-staggered-reversed | 546 | 4.259 | 5.535 | 5.988 |

相应的 attention 起始时间差 p95 只有约 **0.023–0.039 ms**。C4 的完成时间差主要对应实际 kernel 执行时间差。公版每层 MoE 的同步会把下一层的起点拉得很近，这份 trace 描述的是该执行条件下重新产生的 attention 差异。

固定 query=4096，按 prefix 分桶后的 C4 层 GPU kernel 时间中位数如下。总时间使用 self-attention 模块内 kernel 区间的并集，包含投影、KV/压缩处理、indexer 和 attention core；不含 CPU 阻塞、kernel 间空隙或独立 memcpy/memset 活动。

| Prefix | Attention kernel 总时间（ms） | Indexer logits + top-k（ms） | Sparse attention core（ms） |
| --- | ---: | ---: | ---: |
| 0–16k | 9.308 | 0.678 | 2.662 |
| 16–32k | 10.434 | 1.793 | 2.667 |
| 32–64k | 11.992 | 3.321 | 2.659 |
| 64–128k | 14.665 | 6.019 | 2.651 |

C4 层随 prefix 增长的成本主要出现在 indexer。C128 层走另一条路径：上述四个 prefix 桶的 attention core 中位数分别为 **1.187、1.683、2.197、3.657 ms**。因此 profiler 和成本模型需要保留层类型，不能把 43 层的耗时混成一个 attention 常数。

在表中符合条件的全部 C4 观测中，最晚完成 attention 的 source 都属于当前 prefix 最长的 source 集合（允许并列）。同一 forward 内，两个错峰 cohort 的 21 个 C4 层都保持相同的最晚 source；跨 forward 则会随请求结束和新请求进入而变化。部分 burst 和反序场景中 DP1 持续最晚，它同时拥有更长的当前 prefix；这些数据支持使用进度信息解释慢 source，不能据此归因于固定设备性能差异。

总输入长度不直接代表当前层成本。例如 matched-long 中，最晚 source 并不是输入总长度最大的请求；反序错峰时，最长输入先开始执行，它的当前 prefix 也更长。预测 source 到达应使用实际 query/prefix 和层类型。

如果按 source 0–3、4–7 固定分成两组，并要求两边都有活跃 source，C4 的两组 attention 完成窗口 p95 分别约为 **3.343 ms**（正序错峰）和 **3.515 ms**（反序错峰）。这是 attention 阶段的观测窗口；routing、量化、dispatch 发布和网络传输还会改变实际组就绪时间。

## 分配阻塞也会制造长尾

正序错峰的 forward 98、layer 21（C128），完成时间差达到 **11.875 ms**。DP4 的 self-attention CPU 区间中有一次 **15.819 ms `cudaMalloc`**；GPU attention span 为 18.204 ms，而 kernel 时间并集只有 6.805 ms。对应 rank 之间的实际 kernel 时间差约 **1.025 ms**，其中最大的 kernel 间空隙为 11.187 ms。

另外还观察到约 5.9–6.4 ms 的 attention 内 `cudaMalloc`。所有较慢 API 的名称、耗时和所在 request/forward/layer/DP 已记录在分析数据中。后续 profiler 应继续同时显示 kernel 执行、GPU span、CPU API 阻塞，才能区分算法成本和 allocator 带来的长尾。此轮没有修改 allocator 或模型功能。

## 口径与验证

通过 scheduler NVTX tag 显式关联 request ID、DP rank、forward 编号、query/prefix 长度；通过 CUDA runtime correlation ID 将 kernel 关联到 `self_attn` CPU launch 区间。分析要求每个捕获 forward 都有完整的 8 rank × 43 层。Nsight 的 host/global PID 与 Docker 内 PID 分开记录，GPU 到 DP 的映射由 tag 和 kernel correlation 交叉确认。

跨卡完成时间差使用同一次 Nsight capture 的时间戳，不使用跨设备 CUDA event 相减。所有层级分位数都是**这批相关观测的描述性统计**，不是 AgentX 全量请求的独立 p95/p99；也不是 profiler-off 的性能 benchmark。完整 prefill 已捕获到 126976-token prefix。

本轮可以确认真实 AgentX 数据中存在几毫秒、具有层内稳定性的 source 差异。接下来验证早到 source 先计算时，需要将这份 attention 进度与 routing/量化后的 producer-ready、dispatch 发布、group-ready 和 W13 开始时刻连起来，检查同步点修复后是否真正利用了这个窗口。不能把 attention 完成时间差直接作为性能提升。

## 产物与复现

- [图表](attention-tail.svg)：完成时间差 CDF、prefix 与 indexer 成本、prefix 分桶、错峰时间线。
- [汇总](summary.json)：分层统计、source 稳定性、最长 prefix、两组窗口和最长 CPU API。
- `public-cohorts/` 与 `public-staggered/`：执行 plan、逐请求 ledger、预热/捕获结果、scheduler 元数据、完整分析数据（gzip）。
- [数据选择来源](subset-manifest.json)：冻结子集的 dataset revision 和采样口径；plan 保留原始 turn ID、子集索引、请求 body hash。
- [原始产物索引](artifact-index.json)：本地 `.nsys-rep`、SQLite、服务日志路径及 SHA256；原始大文件保留在 `.runtime-cache/h20/attention-tail-20261005/`。
- [实现](run_profile.py)、[分析器](analyze.py)、[制图/归档](build_report.py)。运行服务必须有空闲的 8 张 GPU；脚本结束自动停止自己创建的容器。使用独立 run-id 重放，已有数据不会覆盖。

```bash
/home/o_qinjin/.venvs/llm-base/bin/python validation/agentx/2026-10-05/attention-tail/run_profile.py --run-id repeat1
/home/o_qinjin/.venvs/llm-base/bin/python validation/agentx/2026-10-05/attention-tail/run_profile.py --scenario staggered --rate 0.5 --run-id repeat1
```

本轮已结束，自建服务已停止，8 张 GPU 均恢复为 0 MiB 占用。

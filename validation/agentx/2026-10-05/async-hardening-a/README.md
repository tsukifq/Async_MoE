# 异步时间链分析器阶段 A 验证

统一分析器已经实现，并在调优公版、固定 2-source、固定 2-source 加 lane drain（K=3）的真实 AgentX prefill trace 上通过资格检查。lane 臂 87.69% 的 rank-layer 触发 credit 主机等待，跨代提前只出现 37/78,072 次，最慢 attention source 所在 GPU 的非计算空档中位数没有改善。这些是机制诊断数据；credit 等待频繁本身不构成异步失败。

本报告原先采用的 hardening 完成标准已被 [异步门槛计划](../async-gate/gate-plan.md) 取代。新的迁移基础为 formal 固定 2-source，lane 仅作为后续迁移实验的开关；D0、D1 和热路径优化不阻塞基础门槛验收。门槛结果见 [async-gate](../async-gate/README.md)。

本阶段提供可复核的测量工具和诊断证据。这里没有 profiler-off 的正式端到端成绩，不能据此判定 1% 回退门槛，也没有完成多代压力测试或 30 分钟 soak。

## 实验和身份校验

8 张 H20，DeepSeek V4 Flash FP8，DP8+EP8，global chunk 32768，每 DP chunk 4096。关闭 radix cache，完成两组 burst warmup 后，以固定间隔 0.5 RPS 提交两个错峰 cohort。这里的 0.5 RPS 是 cohort 的提交率，不能替代 AgentX64 的正式 rate sweep。

选用冻结 AgentX64 子集的索引 `11,1,4,7,17,12,48,14`，长度分别为 `32800,43145,65607,81992,98929,109470,119446,129325`；第二组反向提交。每臂 capture 16 请求，全部完成，保存服务命令、请求 ledger、usage、发送偏差和 scheduler metadata。公版复用之前完成的同一组错峰采样。请求是有限 cohort，未测长期容量。

| 臂 | 完整 prefill forward | rank-layer | 排除的非 prefill forward |
|---|---:|---:|---:|
| 调优公版 | 91 | 31,304 | 2 |
| 固定 2-source | 92 | 31,648 | 2 |
| lane drain，K=3 | 92 | 31,648 | 2 |

公版 SGLang revision 为 `f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb`，异步运行时来自隔离的 `9736c7d615e55d1e91372523f42bbd3a671bfbc9` worktree 和已构建的 host-slot 修复 overlay。镜像、具体开关、构建 manifest 指纹和 source-copy 顺序证据保存在各臂 `plan.json`、`context.json` 中。

分析器以 scheduler NVTX 的 request/prefix/query/mode 和 CUDA correlation 建立身份，使用 Nsight 的共同时间轴。没有按 forward 序号、容器 PID 数值或 token 数量猜测身份。固定与 lane 的 **3,956 个完整全局 chunk frontier 全部匹配**，无 unmatched 或 ambiguous 状态；forward 序号本身不同。

公版与 fixed2 只有 860 个状态可精确匹配，另有公版 3,053、fixed2 3,096 个状态无法匹配。分析器明确保留这个差异，不将剩余状态按序号强行对齐。因此公版采样证明工具兼容公版，不构成完整配对性能结论。

所有 group 的 W13 都在其 source copy 完成之后开始，未发现 readiness 顺序违例。source-copy 顺序经 native `launch_dispatch_streaming_copy` 的 FIFO launch loop 和构建指纹审核；return/source/group/generation 使用显式 NVTX 标签。

## 主机等待仍然频繁

| 臂 | MoE event synchronize 次数 | lane credit wait 次数 | credit 阻塞比例 | 单次 event synchronize 平均 |
|---|---:|---:|---:|---:|
| 固定 2-source | 31,648 | 0，走原始槽同步 | 不适用 | 9.35 ms |
| lane drain，K=3 | 27,752 | 27,752 | 87.69% | 9.72 ms |

lane 的 native credit 计数与 Nsight `cudaEventSynchronize` 次数逐项一致，shape wait 为 0，最大 queued 为 3。这支持“主机槽等待大量转移到提前量上限”的解释；还没有证明移除哪个后续 GPU 依赖就能消除这些等待，不能仅凭这张表修改 K 或取消安全上限。

三臂都有 attention `cudaStreamSynchronize`，每个 cohort 172 次；它们不是每一层都触发，但仍需定位是否必要。lane 最大一次为 24.48 ms。热路径分配也存在：

| 臂 | attention cudaMalloc 次数 | MoE cudaMalloc 次数 | attention 最大单次 |
|---|---:|---:|---:|
| 调优公版 | 130 | 890 | 15.82 ms |
| 固定 2-source | 233 | 320 | 8.65 ms |
| lane drain，K=3 | 244 | 343 | 4.54 ms |

这些统计涵盖 capture 中所有完整 prefill forward，已有 warmup；尚未按动态 shape 区分“一次性新 shape 分配”和“相同 shape 反复分配”。公版与异步均存在此项，后续优化须公平处理两侧。各 API 的累计时长是跨 rank/layer 的求和，不能当作端到端墙钟时间；查询和 GPU 依赖提交也不会自动归类为阻塞。

## 长尾窗口和实际利用

以下 C4 attention 完成差涵盖至少两个 active DP 的所有 query/prefix 状态，**没有限定 query 全部等于 4096**，因此不直接替代之前等 query 的 attention-tail 分桶结果。

| cohort | 固定 2-source C4 完成差 p50 | lane C4 完成差 p50 |
|---|---:|---:|
| wide staggered | 3.238 ms | 3.491 ms |
| reversed | 5.464 ms | 5.196 ms |

独立公版 attention-tail 数据冻结了 117 个 prefix/query/layer-type 成本桶。离线预测最慢 DP 在两个异步臂 C4 上命中约 98.6–99.8%；C0 命中弱，不能直接上线所有层的分组预测。公版校准数据本身的命中不算独立验证。还没有安装任何运行时预测或分组策略。

只统计至少两个 active DP 的层，以同层最晚 active source 的 publish 完成为截止，按 GPU 的 GEMM interval union 累计。下面先列有 prefill attention 的 rank：

| 臂 | 截止前已计算 | 同组条件上限 | 已捕获比例 | 截止前 W2 完整结束的 eligible group |
|---|---:|---:|---:|---:|
| 固定 2-source | 17,898.282 GPU-ms | 25,795.553 GPU-ms | 69.39% | 8,408 / 25,477 |
| lane drain，K=3 | 16,530.763 GPU-ms | 21,656.036 GPU-ms | 76.33% | 8,192 / 24,318 |

有 prefill attention 的 rank 上，lane 比例更高，同时绝对已捕获时间更低、窗口上限更小。只承担 expert 计算的其他 EP rank 也有工作；所有 EP rank 合计如下，不能混用两种范围：

| 臂 | 所有 EP rank 截止前已计算 | 同组条件上限 | 已捕获比例 | 截止前 W2 完整结束的 eligible group |
|---|---:|---:|---:|---:|
| 固定 2-source | 27,848.477 GPU-ms | 40,093.451 GPU-ms | 69.46% | 15,278 / 41,119 |
| lane drain，K=3 | 28,240.094 GPU-ms | 35,596.468 GPU-ms | 79.33% | 16,223 / 39,880 |

所有 EP rank 的已捕获时间增加约 1.41%，并非活跃 attention rank 上的改善。**两张表都不能证明关键路径或端到端优化有效。** 分子是截止前实际执行的 GEMM 片段；完整完成 group 另行统计，不能把部分执行说成整组完成。空 source group 不计入 eligible。

分母固定实测分组、GEMM 成本和 ingress，忽略 pack/scatter、scratch、credit、SM 竞争及其他依赖，是条件乐观上限，不是精确可实现的端到端加速上限。另保存以各 rank 最晚 local copy 完成为截止的指标，避免混淆 source publish 与接收完成。

真正跨代的证据弱：fixed2 下一代 W13 在上一代最慢 attention source 的 return 完成前启动 **0/78,072**，lane 为 **37/78,072（0.0474%）**；其中 31 次超过 0.1 ms，最大提前 2.042 ms。实测最大 generation distance 仍为 1，没有验证 K 代提前。

精确匹配 control 后，最慢 attention source 所在 GPU 的“attention 开始至 reduce 完成”窗口，control-minus-lane 差值为：

| 指标 | 平均减少 | 中位减少 |
|---|---:|---:|
| GPU activity gap | 0.00845 ms | −0.00034 ms |
| 无已归属计算的时间 | −0.03342 ms | −0.01352 ms |
| 计算、return、reduce 之外的时间 | −0.02377 ms | −0.00811 ms |

负数表示 lane 更长。这个单对 trace 没有显示明确的最慢 GPU 空档改善；也不能用它做 1% 正式性能判定。GPU activity gap 排除了所有 kernel、memcpy、memset，包括其他代。非计算时间可能包含通信轮询，不能称为纯 GPU idle。

![最大跨代提前样例，与精确匹配的 fixed2 对照](best-lead.svg)

图刻意选择最大提前样例，不代表典型表现；attention 色块是首末 kernel 之间的跨度，GEMM 色块才是实际执行区间。红色为主机等待，黑叉为上一代最后一个 return 完成，虚线为当前层最晚 active source 发布。选择记录见 `figure-selection.json`。

## 分析器可以准确回答什么

- attention/routing/publish、source copy、group GEMM、source return/reduce 和下一层 attention 的实测时间链；最后一层不猜测下一 forward 的逻辑关系。
- 到达差、最慢 source 在 forward 内的稳定性、带校准域标记的 prefix/query 成本预测。
- GPU interval union、主机 API 计数/时长、native credit/shape 等待、实际可观察到的跨代提前。
- 固定实测分组的条件窗口上限、截止前已计算的 GEMM 时间、整组 W2 完成比例，以及精确 frontier 对照的空档差。

混合 source 的 GEMM 不能从 Nsight 获得自身行与其他 source 行的精确时长，输出未知值及 group kernel-sum 边界；通信驻留不能还原 payload 传输耗时；未测的 group 策略、critical-path 反事实收益、K 代安全性、正式吞吐提升均不能由本阶段推出。当前只支持单节点 DP=EP 和每 group 独立 GEMM stream。

## 复现和后续验收

在本实验 worktree 使用 Python 3.11+：

```bash
python tools/analyze_async_chain.py /path/to/trace.sqlite /tmp/chain.json.gz \
  --model-config /home/o_qinjin/models/DeepSeek-V4-Flash-FP8/config.json \
  --context validation/agentx/2026-10-05/async-hardening-a/lane/context.json \
  --attention-cost-model validation/agentx/2026-10-05/async-hardening-a/attention-cost.json
python tools/summarize_async_chain.py /tmp/chain.json.gz /tmp/summary.json
python tools/compare_async_chains.py /path/to/fixed2.json.gz /tmp/chain.json.gz /tmp/comparison.json
python -m pytest -q tests/unit/test_async_chain.py
```

`tools/profile_async_chain.py --project-root /home/o_qinjin/Async_MoE --arm lane --run-id NEW_UNIQUE_ID` 可以重跑 bounded qualification capture，需要原项目的冻结子集、已验证 host-slot runtime/build manifest、Docker 和空闲 GPU。默认不开 hook；只有采样服务显式添加它。formal benchmark 必须关闭 hook 和 Nsight。

各臂目录包含紧凑全量时间链、summary、服务计划、scheduler tags、warmup/capture ledger 和原始 trace 指纹。大型 SQLite/Nsight 保存在 `raw-artifacts.json` 指向的 runtime cache。`checks.json` 保存代码指纹、GPU 清理状态和验证信息；原始全 API 版与紧凑版的所有 GPU 指标及 API 聚合已逐项比对相同。

10 项单元测试覆盖跨 stream union、条件上限防重复计数、公版路径、模型 specialization、source 身份证据、旧标签显式模式、frontier 匹配、独立成本预测、query 压缩/D2H memory activity 对 gap 的影响，以及单 active source 不能计入长尾窗口。没有将 CPU 分析器测试当成 runtime 正确性测试。

本阶段没有进行多代提前压力或长期运行，不能从这些 trace 推出 K 代安全性。新计划复用既有 formal 到达率和单请求对照，仅补 fixed2 的 30 分钟 soak 与 profiler-off wide-long burst；结果和判定规则记录在 async-gate。lane 开关保持实验状态。

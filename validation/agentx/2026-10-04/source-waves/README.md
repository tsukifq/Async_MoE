# H20 source-wave 实现与端到端验证

本轮实现了真正按 source 分组的异步 FFN。固定 24 请求 AgentX 子集、0.5 req/s 下，2-source 相对原 AsyncEP full-wave 的请求延迟几何均值变化 **-6.41%**；5 个独立配对的 95% bootstrap 区间为 **[-7.13%, -5.06%]**。这是同一代码、同一二进制下的比较，不是与公版的新增配对。

89K 单请求的探索性配对变化为 **+0.96%**（2 组），说明分组收益随负载变化。默认仍为 full-wave；新路径通过 `--source-wave-size 2` 显式启用。4-source 也通过数值检查，但本轮没有测其端到端速度。

## 实现范围

- 每 2 个 source 组成一组；每层 4 组 W13/W2，共 8 次 GEMM kernel。每组只等待自己的 ingress event，再启动 layout、W13、activation、W2、scatter 和 return。
- 不同组使用互不重叠的 activation/scale scratch 区间。移除组内计算和 return 路径上的整批 transport 等待。
- DeepEP 导出本 source 的入站 return 完成信号。source stream 使用 CUDA memory wait 等待所有 destination 的当前代贡献，再执行 reduce；等待本身不占 SM。
- 全量 transport、outgoing return、ACK 的 drain 保留为生命周期屏障，保护 packed/scratch 复用与析构。

本对照测量的是分组计算与入站 return 等待的组合收益。没有单独消融 return 等待方式，不能将全部改善归给 GEMM 提前启动。

## 固定配置与来源

SGLang `35978746a48bed8252d23f7ce2bc6a1d3cc98b2b`；DeepEP `cbfb3a12f1ac053d893eddba55561c9bbe4bd1c4`；测量时主仓库 `f5096b0`。两份子模块实现位于 `experiment/h20-source-waves` 分支。

双方均为 H20×8、DeepSeek V4 Flash FP8、TP/DP/EP=8、DeepEP normal、global chunk 32768（每卡 4096）、GEMM 78 SM、M hint off、active activation、scratch reuse、copy 8 warps/device wait、scale pack、X pack 32、return 8 CTA、reduce 64 CTA/compact slots、packed 单槽；direct merged X 和 merged return 关闭。CUDA graph/shared expert fusion 保持上一轮固定设置。

manifest 比较确认实际差异只有：

| 环境变量 | full-wave | 2-source |
|---|---:|---:|
| `SGLANG_DEEPEP_STREAMING_WAVE_SIZE` | 8 | 2 |
| `SGLANG_DEEPEP_STREAMING_HOPPER_SOURCE_WAVES` | 0 | 1 |

源代码指纹、overlay SHA、GPU 环境、请求和发送计划均随原始 manifest 归档。内核 trace 也确认两侧 W13/W2 都使用 78 CTA，未降低 GEMM SM 配额。

## 无 profiler 的端到端结果

| 场景 | 两侧进程统计量中位数 / s | 配对延迟变化 | 95% 区间 | 判定 |
|---|---:|---:|---|---|
| AgentX，5 组独立重启 | 14.847697 → 13.947557 | -6.41% | [-7.13%, -5.06%] | IMPROVEMENT |
| 89K 单请求，2 组独立重启 | 12.918378 → 13.042940 | +0.96% | 未给出：少于 5 个独立配对 | INCONCLUSIVE |

此前估算对应 78 个 forward 的延迟；这里测的是包含服务调度/排队的端到端请求延迟，工作负载也不同。收益量级接近，不代表已逐项复现那个预测模型。

AgentX 每次发送相同的 24 请求、1,507,017 输入 token，发送窗口 48 秒并等待全部完成。每次均 24/24 完成，sender 和 GPU 环境检查通过。整批吞吐按最后请求完成的 makespan 计算，不是饱和容量。单请求为 89,016 输入/1 输出，每次预热 2 次、测 3 次，进程内取中位数。

| AgentX 次要指标 | full-wave → 2-source，跨进程中位数 |
|---|---:|
| 请求 P50 / s | 17.840841 → 16.379664 |
| 请求 P95 / s | 29.935200 → 27.876989 |
| 整批完成时间 / s | 65.897490 → 64.716331 |
| 整批输入 token/s | 22869.110679 → 23286.502501 |

两侧中位数与配对比值的中位数采用不同计算顺序，百分比不一定等于直接相除。最初安排 2 个配对；首组显示收益后扩展到 5 个，全部保留，顺序 AB/BA 交替。报告保留扩展记录和最初两组的统计，不将这次顺序扩展包装为事先固定的确认实验。1% 是实用改善门槛；5 组仍是有限样本，单请求 2 组只作探索性回归检查。

逐 DP 的 token/chunk 观测和实际差异逐项保存在 `report.json`。本轮已观察到 2-source 的 DP3 chunk 次数为 35、full-wave 为 36，其 prefill 计算 token 总量相同；相同请求不代表运行时 batching、逐 expert 路由完全一致，`ep_workload_verified=false`。

## Trace：确认流水，避免把等待算成 kernel 工作

每侧另开独立服务，使用冻结子集前 8 条请求并发，采集 8 个 forward。每侧保留 2,752 个完整的层/卡样本，排除截断的下一 forward。请求到达造成 `frame=1` 的活跃 DP 数不同，因此 kernel 成本比较只使用双方相同的 **全 8 DP、每卡 4096 token** 的 `frame=2`（从 0 开始编号）：43 层×8 卡，共 344 个描述性样本，不视为 344 个独立实验。

2-source 中，2,585/2,752 个样本在所有 copy 完成前启动 W13；排除空组、只检查有 prefill 数据的 source 后为 2,216/2,752（80.5%）。full-wave 对应计数均为 0。全 8 DP 样本的 344/344 都在最后一组 W2 完成前启动了某组 return；其中 19/344 的本 source 输出早于该卡全部 outgoing return 完成。

| 全 8 DP 的每层/卡均值 | full-wave | 2-source |
|---|---:|---:|
| W13 时长总和 / ms | 3.3162 | 4.7430 |
| W2 时长总和 / ms | 1.6891 | 2.6821 |
| GEMM 区间并集 / ms | 5.0054 | 5.9911 |
| activation/quant 时长总和 / ms | 0.2637 | 0.6115 |
| 输入 layout/pack 时长总和 / ms | 0.0800 | 0.2920 |
| 输出 scatter 时长总和 / ms | 0.1556 | 0.4918 |

这些是原生 GPU kernel 的执行区间；dispatch/return/reduce 的轮询驻留、host 等待、事件间隙均未计入以上工作成本。不同组存在并发和资源竞争，所以时长总和不是墙钟延迟，GEMM 去重后的区间并集仍增加约 19.7%。activation/layout/scatter 时长增加也不等于搬运字节数同比增加。

全 8 DP 的原 full-wave trace 中，两源分组最早就绪到全部就绪的平均窗口仅约 0.17 ms。新流水改变后续通信和跨卡到达时序，不能将新 trace 中较长的“W13 提前量”直接当作原来可隐藏的通信时间。W13 结束到同组 W2 开始的平均间隔从 0.268 ms 增至 1.682 ms；这是调度与 activation 的合并间隔，不是 activation 本体代价。

![固定 frame=2、layer=21、CUDA 0 的原生 kernel 时间线](source-waves-timeline.svg)

图只展示一个固定样本，两个独立 capture 分别以本卡输入量化结束对齐。W13 可以提前启动，但其他组会推迟其后续 W2/return。端到端多请求收益需要结合整个 workload 判断，不能只看这一层的 GEMM 总时长。

## 正确性与数值证据

共检查 384 个 rank-generation：小输入、全空、部分 source 空闲、重复 destination、路由变化、每卡 4096→2048 token 容量变化、单槽/双槽、关闭 packed/scratch 复用。8/4/2-source 输出全部逐位一致，allocator retry 为 0。336 个小输入结果还通过独立 FP32 oracle，最大 NRMSE 0.023539、最小 cosine 0.999723，阈值分别为 0.03 和 0.999；大输入检查使用 full-wave 输出作参照。

单请求服务计时结束后，另收集 8 个并发 teacher-forced 提示的 logprob。跨实现对照 top-1 一致率为 96.14%, 96.55%，平均绝对 logprob 差为 0.084222, 0.080757。双方自身重启对照分别为 96.40% 和 95.94%。完整偏差和输出 token 比较见 `report.json`；未设模型质量验收阈值，不将请求成功计量中的 PASS 解释为模型质量等价。

## 使用与复核

在原推荐 benchmark 命令上增加 `--source-wave-size 2`，并使用本目录记录的 DeepEP overlay。新选项要求 `--async-gemm`、M hint off 和普通 input/return；不兼容 direct merged X/merged return，缺少 native capability 时在启动前拒绝。

```bash
/home/o_qinjin/.venvs/llm-base/bin/python validation/agentx/2026-10-04/source-waves/analyze_results.py NEW_REPORT.json
```

该分析器校验全部注册 artifact 的 SHA、请求/计量约束和配置差异，再重算配对结果。metrics 原始遥测采用无损 gzip，校验时恢复原字节。`measurement-source` 保存实际 benchmark 源码；`trace-index.json` 记录本机原始 Nsight/SQLite 路径和 SHA，较大的 trace 不进入 Git。正确性重放命令见 `correctness-plan.json`，性能命令见两份 plan 和各 ledger。

`summarize_trace.py NEW_TRACE_SUMMARY.json` 可从归档 kernel 行重算 GEMM 区间并集、分组就绪窗口与有效 source 的提前执行计数；原生 trace 解析器为 `analyze_trace_extended.py`。本轮相关 CPU 单元检查 29 项通过，CLI 不兼容配置检查通过。

当前证据支持继续测试 2-source 作为 H20 多请求 prefill 配置。剩余优化重点是减少每组 layout/activation/scatter 提交与资源竞争，以及单独消融入站 return 等待的贡献；本轮未修改全局默认、未测试 B200、完整 AgentX 数据集或默认 auto-mode decode。

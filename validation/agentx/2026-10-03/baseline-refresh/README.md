# H20 默认公版、调优公版与 AsyncEP 的独立重启对照

本轮完成此前建议的重复测量：89K 单请求和冻结 AgentX 子集各 5 组公版/AsyncEP 独立服务重启，AB/BA 交替。同时复核已有的默认公版/调优公版各 5 组结果。这里只归档测试与分析，未改变 kernel 或全局默认配置。

当前 AsyncEP 对调优公版的 89K 延迟改善 0.82%，AgentX 延迟几何均值改善 0.98%，均未确认稳定超过 1% 实用门槛。AgentX 整批吞吐基本持平，P50 略高、P95 略低，同时预热后显存快照多约 6.4–7.7 GiB/卡；现有证据不支持宣称全面的端到端提速。

## 先澄清“默认 setup”与两个禁用开关

“默认公版”指既有 benchmark 的固定服务 setup 使用 DeepEP 默认 normal 通信配置，并非 SGLang 所有参数都采用默认值。本轮依然固定 TP/DP/EP=8、`deepep_mode=normal`、global chunk 32768、FP8 KV、radix disabled；公版版本为 `f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb`。

| 配置 | 通用参数默认 | 当前 DeepSeek V4 + DeepEP normal 的实际默认行为 |
|---|---|---|
| CUDA graph | CUDA 上 decode=full，prefill=breakable | DeepEP normal 自动关闭 decode 和 prefill graph |
| shared-expert fusion | `disable_shared_experts_fusion=False`，允许模型选择启用 | DeepSeek V4 除非显式 enforce，否则自动关闭 |
| DeepEP mode | auto，prefill normal / decode low_latency | 实验显式选择 normal，未覆盖默认 auto 的 decode 表现 |

因此，当前两个显式 disable 参数没有额外关闭这个固定组合下本来会自动启用的优化。先前命名为 public-fusion 的尝试只是移除了 disable 参数；实际日志仍明确显示 fusion 被自动关闭，不能视为已开启 fusion 的性能数据。默认值、源码位置与 SHA、该日志证据见 [defaults-audit.json](defaults-audit.json) 和 [defaults-evidence.json](defaults-evidence.json)。

## 对照配置

| 公版 DeepEP normal 通信参数 | 默认 | H20 调优 |
|---|---:|---:|
| dispatch / combine SM | 20 / 20 | 64 / 64 |
| dispatch NVL send chunk | 6 | 12 |
| combine NVL send chunk | 4 | 6 |
| NVL recv / RDMA send / RDMA recv | 256 / 6 / 128 | 256 / 6 / 128 |

上述是通信配置，不是 GEMM SM 或 prefill chunk。文件见 [deepep-normal-h20.json](measurement-source/benchmarks/configs/deepep-normal-h20.json)。公版基线固定为 upstream `fdebc938` 加此前已有的 float-scale FP8 fused-activation 修复 `f9ac9b24e`，修复所在 kernel 文件在双方逐字节相同；补丁与 SHA 见 [public-baseline-audit.json](public-baseline-audit.json) 和 [public-baseline.patch](public-baseline.patch)。

AsyncEP 保持上一轮推荐：GEMM 78 SM、async GEMM、active activation / scratch reuse、copy 8 warps / device wait、scale pack、原 return 8 CTA、reduce 64 CTA / compact 6 slots / TMA、X pack 32 行、packed 单槽。direct merged X、merged return、reduce direct store 均关闭。SGLang `4c67794af`，DeepEP `22a7611`，完整环境与源码身份见 [provenance.json](provenance.json) 和各 run manifest。

manifest 中公版的 `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024` 是 low-latency 路径的容量参数；当前 normal 路径按通信配置计算 buffer-size hint，不使用它限制 prefill token 数。双方 global chunk 都是 32768、每 source 4096，AsyncEP 的 streaming capacity 显式设为 4096。

## 主要性能结果

每一行单独包含 5 个独立配对。89K 使用 89,016 输入 / 1 输出，每次服务预热 2 次、测 3 次，进程内取中位数；AgentX 使用每进程的请求延迟几何均值。冷请求统一使用 send-to-stream-end，包含可见文本为空但 usage 为 89,016/1 的样本。表中两端是各自 5 个进程统计量的中位数，百分比则先逐对取比值再取中位数，因此不必等于两端数值直接相除。

| 对照 | 两端进程统计量中位数 | 配对延迟变化 | 95% 配对 bootstrap 区间 | 1% 实用门槛判定 |
|---|---:|---:|---:|---|
| 历史默认公版 → 调优公版，89K | 13.302034 → 13.057687 s | -1.78% | [-2.61%, -1.69%] | IMPROVEMENT |
| 历史默认公版 → 调优公版，AgentX | 15.376513 → 15.077512 s | -2.09% | [-4.25%, -0.92%] | INCONCLUSIVE |
| 本轮调优公版 → AsyncEP，89K | 13.040501 → 12.922569 s | -0.82% | [-1.08%, -0.79%] | INCONCLUSIVE |
| 本轮调优公版 → AsyncEP，AgentX | 15.050742 → 14.920947 s | -0.98% | [-1.42%, -0.47%] | INCONCLUSIVE |

区间使用 5,000 次独立 restart block 重采样。`INCONCLUSIVE` 表示区间跨越“收益超过 1%”或“落在 ±1%”的判定边界，不等于没有方向性变化。历史默认/调优 89K 的原报告用 3% 门槛；此处明确以统一 1% 门槛复算，原报告另存 `comparison-recorded.json`，没有改写原数据。

历史默认→调优与本轮调优→AsyncEP 是不同时间段的两组对照，不把百分比相乘包装成新的默认→AsyncEP 配对结论。前一轮单次服务测量也不与本轮样本混合。

## AgentX 次要指标与工作量核对

冻结 24 请求、1,507,017 输入 token，固定顺序、0.5 req/s，48 秒发送窗口并等待全部完成。以下为各 5 次进程统计量的中位数，吞吐按实际请求完成 makespan 计算，不能解释成饱和容量；它也不同于旧 pilot 的 runner-exit/drain 计时口径。

| 对照侧 | input token/s | 请求 P50 | 请求 P95 | 请求完成 makespan |
|---|---:|---:|---:|---:|
| 历史 默认公版 | 22,570.01 | 18.356 s | 31.228 s | 66.771 s |
| 历史 调优公版 | 22,817.82 | 18.014 s | 30.328 s | 66.046 s |
| 本轮 调优公版 | 22,899.25 | 17.558 s | 30.276 s | 65.811 s |
| 本轮 AsyncEP | 22,867.15 | 17.859 s | 29.927 s | 65.903 s |

所有服务 24/24 请求完成，sender 与 GPU 环境检查通过；每组内请求身份、body SHA、输入 token、发送计划相同，每 DP 各 3 请求。运行时观测另行核对：

- 历史默认→调优：DP3 的 chunk 观测在调优 repeat 0/2 为 35，其他运行均为 36。
- 本轮调优→AsyncEP：DP3 的 chunk 观测在公版 repeat 0/1/3 为 35，其余公版和全部 AsyncEP 为 36。

其余 DP 的 chunk 观测、所有 DP 的 prefill 计算 token 和 forward 观测一致。完整差异逐项保存在 `report.json`。

没有逐 expert 的服务路由计数，`ep_workload_verified=false`。这些是端到端延迟，包含排队及依赖等待，未将它们归因于 GPU kernel 本体。本轮没有新增 GPU profiling，不能据此重新计算无等待的 kernel 性能。

## 数值重复性与显存

新测的每个 89K 服务计时结束后，额外并发发送同一组 8 个 teacher-forced 提示，取最后 512 个位置，实际有效比较 4,088 个位置。固定输入 token 与位置，检查有限值；5 个跨实现对照，另枚举每个实现自身 5 次重启的 10 个组合。下表为每个对照集合的中位数，top-1 方括号为范围；自身组合共享重启样本，不当作 10 次独立实验。

| 对照 | 比较数 | top-1 一致率 | 平均绝对 logprob 差 | P99 绝对 logprob 差 | 输出 token 相同数 |
|---|---:|---:|---:|---:|---:|
| 公版 vs AsyncEP | 5 | 95.94% [95.67%, 96.33%] | 0.089617 | 0.948976 | 7–8/8 |
| 公版自身重启 | 10 | 96.31% [95.91%, 96.65%] | 0.082460 | 0.855518 | 7–8/8 |
| AsyncEP 自身重启 | 10 | 96.02% [95.79%, 96.38%] | 0.083800 | 0.899594 | 7–8/8 |

各实现自身重复运行也存在差异，但跨实现的平均 logprob 差略高。没有预设的模型质量验收阈值，这组结果只量化偏差，不能证明质量等价或精度通过；性能 schema 的 `correctness=PASS` 仅表示请求完成与计量约束通过。完整逐提示结果与极值保存在 [report.json](report.json)。

新测 89K 的预热后 NVML 显存快照，按每卡跨 5 次运行的中位数相减，AsyncEP 比调优公版多 **6.36–7.68 GiB/卡**。这是 device memory 快照，不是峰值、也不是纯 allocator 占用；本轮未启用上一轮可节省约 892 MiB/卡的 direct merged X。

## 复核与归档

```bash
python validation/agentx/2026-10-03/baseline-refresh/analyze.py NEW_REPORT.json
```

分析器逐一校验注册 artifact 的 SHA、服务状态、环境资格和输入一致性，列出实际配置差异后重新配对计算，拒绝同一侧配置或源码变化。各服务原始结果、数值探针、GPU monitor、manifest、计划及 runner ledger 随本目录归档。重复 metrics telemetry 无损 gzip，验证时恢复原字节校验 SHA；全文件索引见 `artifact-index.json`。

`measurement-source` 保存本轮实际使用的 benchmark 源码快照，当前工作区其他 benchmark 开发不在本次提交范围内。历史和本轮结果保留独立分组，没有删掉较慢样本、没有把请求或 DP rank 当作独立服务重启，也没有执行完整 AgentX 数据集或默认 auto-mode decode 评估。

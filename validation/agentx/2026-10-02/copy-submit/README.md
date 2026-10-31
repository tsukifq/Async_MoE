# H20 copy 与提交优化实测

当前保留 **8-warp source copy + payload-ready GPU gate**，继续使用原 SGLang 主机就绪门控。提前排入 full-wave GEMM 的实验回退，已移到根工程与 SGLang 的 `deferred/h20-full-wave-device-wait` 分支。默认配置未改变，未合入 `engineering`。

该轮最终 SGLang：`6073226e002e617051e87961c3c4c9fac0b17577`；核心 `deepep_streaming.py` 与优化前 `abe0f2c526a31ef7941fca7bb9cc273e22ae4495` 字节一致。DeepEP：`cbe4f03389dbffed0de7a1e7045e4e94f5355d0c`，完整版本、运行库二进制和头文件哈希见 [构建记录](gated-v2-build-manifest.json)。后续可开关的异步 GEMM 实验见末节，默认关闭。

## 端到端结果

8×H20，DeepSeek-V4-Flash-FP8，TP8/DP8/EP8；全局 chunk 32768，每 DP chunk/capacity 4096，DeepGEMM 78 SM，M hint off，active activation 与 scratch reuse 开启。下面的延迟均来自独立的 **profiler off** 服务进程；一枚输出 token 可能没有可见文本，因此主指标是请求发送到流结束的耗时。

| 固定 89,016-token 单请求 | 三次测量的中位数 |
|---|---:|
| 原异步路径：copy 2 warp、主机就绪门控 | 19.2563 s |
| copy 2 warp、提前提交 GEMM | 24.0704 s |
| copy 8 warp、提前提交 GEMM | 23.7785 s |
| copy 8 warp、payload gate、原主机门控 | 15.5425 s |
| 移除 GEMM 提交实验后的最终版本 | **15.5843 s** |

最终三次为 15.5909 / 15.5729 / 15.5843 s，相对原路径减少 **19.07%**。两次优化版独立重启结果一致，但只有一次原路径重启，未满足五对独立重启的统计资格。单请求只激活一个 DP。

32-token 短请求输出均为相同 SHA256：`a2482ce086421acfb922c2559777218332c88b0c6448281f0c6e71cf4b4499ca`。这是输出一致性检查，不是完整模型质量评测。[原始服务记录](service/)包含注册 artifact、源码快照和具体命令。

### 固定 24 条 AgentX 子集

0.5 req/s、发送窗口 48 s、输出 1 token、radix cache 禁用；两边 24/24 完成，8 个 DP 各完成 3 条请求，逐请求 body、token 数、发送计划一致，每 DP 输入计算量也一致。

| 同轮对照 | 公版 | 优化版 |
|---|---:|---:|
| input token/s（含 cohort drain） | 22,554.58 | 20,924.18 |
| cohort 总耗时 | 66.816 s | 72.023 s |
| 请求 p50 | 18.384 s | 22.600 s |
| 请求 p95 | 31.247 s | 37.455 s |

优化版吞吐仍比公版低 **7.23%**。上一轮同子集的 SM78 异步路径为 17,557.1 input token/s，本轮提升约 19.2%，这是跨轮历史对照。当前仍是有限 cohort 探索，不能宣称饱和 EP8 容量、p99 或 SLO 达标。

计数器归因：公版/优化版平均 server e2e 为 18.299/21.819 s，其中 queue 为 2.821/4.309 s，prefill interval 为 14.963/16.876 s。并发请求的累计区间会重叠，不能加总成节点耗时。[配对数据和归因](rate-pair/)保留了全部请求与前后 metrics；重复 telemetry 已无损 gzip，完整 artifact 校验前需将 `r*/metrics-samples.jsonl.gz` 解压回原名，哈希见 `compressed-artifacts.json`。

## Profiling 证据

独立 Nsight/NVTX 采样：排除第一枚 forward，匹配 6 个 steady forward × 43 层 × 8 rank，共 **2064** 组 layer/rank。使用活跃 source 的输入 FP8 quantization GPU end 作为共同起点，避免将上游 attention/projection 和原 copy 的提前等待归为纯 packing。

| 平均每层阶段 | 原路径 | 优化版 |
|---|---:|---:|
| input quant end → 最后一枚 payload publish end | 0.2282 ms | 0.2263 ms |
| 最后一枚 publish end → 最后一枚 copy end，包含调度等待 | 0.8975 ms | 0.4206 ms |
| 最后一枚 copy end → W13 start | 0.5350 ms | 0.5458 ms |
| input quant end → W13 start | 1.6607 ms | 1.1927 ms |

三个阶段逐样本累加与完整尾部一致。优化后的最长 copy kernel 自身平均持续 0.4057 ms，原来为 13.6195 ms；原值包含长时间等待，不能称为纯 copy 的 33× 加速。剩余 0.015 ms 左右来自 publication 到 copy 实际启动的调度间隔，已单独纳入完整尾部。

W13/W2 kernel 总时间基本不变：每 rank/forward W13 27.118 → 27.141 ms，W2 13.989 → 13.999 ms。活跃 DP 的输入 quant launch → GPU start 从 404.010 → 337.699 ms/rank/forward 缩短。主要改善来自 copy 并行和取消输入到达前 copy CTA 的常驻等待；layout、事件汇合和 GEMM 提交的约 0.54 ms 尾部仍在。

前置区间包含其他模块及跨 rank 等待，上述 rank 内区间不能独立相加归因全部请求收益；kernel 活跃也不等于有效计算。原始 Nsight 报告/SQLite 留在 `.runtime-cache/h20/agentx-chunk-32768-20261002-copy8-payload-gate-profile/asyncep/`，与原 SM78 capture 的路径和 SHA256 均见 [分析数据](profile/)。

## 数值与实现范围

27 组 EP8 检查，每组连续 4 generation，涵盖分散路由、空 lane、零 token source 和单 source：参考 FP32 oracle 最大 NRMSE 0.02327、最小 cosine 0.99973，与原 FP8 路径一致。其中最终精简版复测 3 组，全部通过。单层旧提交实验的数据是 isolated layer 测量，不能代替服务收益。

一枚 CTA 仍对应一个 source，generation/pack/ACK 协议保持原样。warp 调整只增加 CTA 内的 TMA staging 并行度；payload gate 使用 CUDA stream memory wait，数据发布后才启动 copy kernel。H20 的 legacy `cuStreamWaitValue64` 返回 801，显式 v2 symbol 返回成功；首个旧 API 失败日志及一次缓存清理失败的服务轮次均保留，未当成通过结果。

最终 opt-in 环境设置：

```sh
EP_STREAMING_COPY_NUM_WARPS=8
EP_STREAMING_COPY_DEVICE_WAIT=1
SGLANG_DEEPEP_STREAMING_DEEPGEMM_NUM_SMS=78
SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION=1
SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE=1
```

隔离 runtime 位于 `.runtime-cache/h20/copy-submit-gated-v2-20261002/runtime`，未覆盖公版或原运行库。源码/build 工具、实验命令、manifest 和原始数据保存在本地 Git；工作区已有的 P0 benchmark 修改保留为原状，测量时的快照见各服务 run/source。CPU 检查 48 项通过。

## 后续：与公版的详细差距

补测公版 profiler-off 服务，固定同一 89,016-token 输入、global chunk 32768、每 DP 4096、输出 1 token，三次为 13.2721 / 13.2320 / 13.2702 s，中位数 **13.2702 s**。当前异步版 15.5843 s，仍慢 **2.3141 s / 17.44%**。每侧只有一次独立服务重启，三次请求不能算三个独立实验。原始公版 run 和重新对齐的分析见 [public-gap-detail](../public-gap-detail/)。

### 同轮子集的延迟与排队

24 条 AgentX 子集，0.5 req/s，radix disabled、profiler off；输入共 1,507,017 token，两边全部完成。

| 指标 | 公版 | 当前异步版 | 差异 |
|---|---:|---:|---:|
| input token/s，含 drain | 22,554.58 | 20,924.18 | -7.23% |
| cohort 总时间 | 66.816 s | 72.023 s | +5.206 s |
| 请求 p50 | 18.384 s | 22.600 s | +22.93% |
| 请求 p95 | 31.247 s | 37.455 s | +19.87% |
| 平均 server e2e | 18.299 s | 21.819 s | +3.520 s |
| 平均首次 forward 前排队 | 2.821 s | 4.309 s | +1.488 s |
| 平均 prefill interval | 14.963 s | 16.876 s | +1.914 s |
| 平均 residual | 0.515 s | 0.633 s | +0.118 s |

累计请求延迟差的 54.36% 来自 prefill interval、42.27% 来自首次 forward 前排队、3.36% 来自 residual。这些请求区间会重叠，不能加成节点耗时。Prefill interval 包含 chunk 间调度与等待，也不是纯 GPU kernel 时间。

逐请求配对后 **24/24 都更慢**。短/中/长请求平均耗时分别为公版 10.045 / 4.047 / 21.112 s、异步版 14.447 / 4.689 / 24.794 s，样本数为 3 / 2 / 19。短请求受排队影响，因此不能把这个均值称为短输入 kernel 性能。逐请求结果见 [CSV](../public-gap-detail/paired-requests.csv)。

每 DP 都是 3 条请求，计算 token 数与 chunk 次数一致；每 DP 的平均 prefill interval 均增加约 12%–14%。DP 4/5/6 几乎没有首次排队，但 prefill 仍分别从 13.404 / 14.053 / 9.169 s 增至 15.171 / 15.967 / 10.433 s。剩余差距确实包含执行路径成本，不能全部解释为排队。

### 对齐输入就绪与实际输出的 GPU 时间线

两份独立 capture 均为单活跃 attention DP、8 个 expert rank。排除第一枚 forward，比较 6 枚 4096-token steady forward、43 层。共同起点是活跃 source 的输入 FP8 quantization **GPU end**，终点是该 source 的实际 expert 输出 GPU end；公版的本地 `ep_gather` 在 DeepEP combine **之前**，已包含在 W2→输出区间。每枚 forward 的 43 层区间分别相加，下面给出每层均值。

| 活跃 source 上的阶段 | 公版 | 当前异步版 | 每层差值 |
|---|---:|---:|---:|
| 输入就绪 → 本 rank W13 开始 | 0.7298 ms | 1.2342 ms | +0.5044 ms |
| W13 GPU 执行 | 0.7075 ms | 0.6128 ms | -0.0947 ms |
| W13 结束 → W2 开始 | 0.1726 ms | 0.0373 ms | -0.1353 ms |
| W2 GPU 执行 | 0.3632 ms | 0.3163 ms | -0.0469 ms |
| W2 结束 → source 输出完成 | 1.0006 ms | 3.2764 ms | +2.2758 ms |
| 共同起点到输出合计 | 2.9738 ms | 5.4770 ms | +2.5032 ms |

在这个 **单活跃 source capture** 中，FFN 局部净差约 90.9% 落在 W2 后；前置阶段贡献约 20.1%，GEMM/activation 收益抵消约 11.1%。不能把这组比例直接推广为并发 24 请求 cohort 的 kernel 归因。

GEMM 的模板参数两侧均为 78 SM；该 capture 中活跃 source 的 W13/W2 GPU 执行分别较公版少约 13.4% / 12.9%。八 rank 平均 W13/W2 为公版 31.343 / 16.088 ms、异步版 27.141 / 13.999 ms 每 rank/forward。观察到的 GEMM 总执行时间没有退化；这不是同有效 FLOP 的独立 GEMM 效率测试。

前置差异继续拆分如下，均为活跃 source 的每层均值：

- 公版：input quant end → notify end 0.0523 ms；notify end → dispatch end 0.6510 ms；dispatch end → W13 0.0265 ms，总计 0.7298 ms。
- 异步版：input quant end → 最后一枚 copy end 0.7254 ms；copy end → 首枚 layout start 0.3102 ms；layout 首尾区间 0.1591 ms；layout end → W13 0.0395 ms，总计 1.2342 ms。
- 异步版 layout GPU kernel union 仅 0.0570 ms；0.1591 ms 首尾区间含约 0.1020 ms kernel 间隙。copy end → 首枚 layout **CPU launch** 为 0.3018 ms，之后到 GPU start 约 0.0084 ms。主机就绪检查、事件汇合与提交值得优先缩短，不能把前置差全部归为 packing kernel。

后置差异：公版 source 的 W2 end → combine GPU start 为 0.4264 ms，combine kernel 0.5741 ms；异步版 W2 end → reduce GPU start 为 0.7789 ms，reduce kernel **2.4974 ms**。后者约 3.3× 的完整后置区间里，既有 return/scatter/ACK/事件等待，也有 reduce 内的远端就绪等待和归并。

所有 258 个 layer/forward 中，64 枚 source-lane return kernel 都在活跃 source 的 reduce 结束前完成；最后一枚 return GPU end 到 reduce GPU end 为 1.650–1.715 ms，平均 **1.6791 ms**。这支持归并执行本身需要进一步优化，但 kernel 完成不等于精确测出了每次远端写入可见时刻，仍不能称为纯带宽或独立 reduce 耗时。

实际 launch：异步 reduce **4 CTA × 128 threads**，每个 CTA 4 warp；4096 个 token 均分给 16 个 warp，每 warp 约 256 个 token。公版 combine 为 20 CTA × 768 threads，另有 cached notify 阶段。两种算法不同，CTA 数不能直接换算加速倍数。后续应先独立消融 reduce 的 8/16 CTA 与 TMA/store 循环，再缩短 copy 后门控与 layout 提交；目前没有执行或提升这些新候选为默认。

把局部每 forward 的差值 107.64 ms 乘以这个 89K 输入需要的约 22 个 chunk，得到约 2.37 s，与 profiler-off 的 2.31 s 端到端差距接近。这只是量级交叉检查：capture 只覆盖前部 6 个 steady forward，后部 attention 成本会变，不能视为完整请求的精确分摊。

### 数值边界与复现

本轮公版 1799-input / 32-output 短请求 SHA 为 `5141ed629e37270c2d2a0443285316accb32a160f32f7f99c4e372adf0a49fde`，异步优化前后均为 `a2482ce086421acfb922c2559777218332c88b0c6448281f0c6e71cf4b4499ca`，**两条模型路径并非文本逐位等价**。先前“输出一致”只指异步版 copy 优化前后；EP8 dense oracle 容差检查通过，不等同于完整模型质量等价。生成预算和输入仍匹配，可比较本轮 prefill 的耗时，但尚未做模型质量评估或定位公版/异步文本差异的具体来源。

[详细 JSON](../public-gap-detail/report.json)包含每 DP 的 queue/prefill、逐请求与所有阶段数值；[分析脚本](../public-gap-detail/analyze_comparison.py)校验注册 artifact 后重算报告。重新分析 trace 时使用新的输出文件：

```bash
python tools/analyze_ffn_gaps.py \
  .runtime-cache/h20/agentx-chunk-32768-20261002-sm78-stage/public/nsys.1.sqlite NEW_PUBLIC.json
python tools/analyze_ffn_gaps.py \
  .runtime-cache/h20/agentx-chunk-32768-20261002-copy8-payload-gate-profile/asyncep/nsys.1.sqlite NEW_ASYNCEP.json
python validation/agentx/2026-10-02/public-gap-detail/analyze_comparison.py NEW_REPORT.json
```

## Reduce CTA 的端到端消融

针对上面的输出归并瓶颈，使用现有 `EP_STREAMING_COMBINE_REDUCE_BLOCKS` 调节 4/8/16 CTA；没有修改 native 算法、GEMM、chunk、copy、activation 或提交路径。其余配置保持 global chunk 32768、每 DP 4096、GEMM 78 SM、copy 8 warp + payload gate、active activation + scratch reuse，全部端到端测量均 **profiler off**。

### 单请求，89,016 输入 token / 1 输出 token

每档独立重启，预热一次后测三次，逐请求 flush cache。

| 配置 | 请求耗时中位数 | 三次范围 | 相对 4 CTA 耗时降低 | 相对公版更慢 |
|---|---:|---:|---:|---:|
| 公版 | 13.2554 s | 13.2397–13.2606 s | — | — |
| 异步 4 CTA | 15.6244 s | 15.5547–15.7081 s | — | 17.87% |
| 异步 8 CTA | 14.8368 s | 14.8135–14.8489 s | 5.04% | 11.93% |
| 异步 16 CTA | **14.5190 s** | 14.4408–14.8272 s | **7.07%** | **9.53%** |

16 CTA 比本轮基线减少 1.1054 s，公版差距由 2.3690 s 缩至 1.2636 s。16 CTA 在这份三次测量的中位数上最快，仍有波动；每档只有一次独立重启，不能宣称独立重复置信区间或全局最优。

### 固定 24 条 AgentX 子集，0.5 req/s

复用同一冻结子集，输入共 1,507,017 token，发送窗口 48 s、输出 1 token、radix disabled。第一组 public → 4 CTA，第二组 16 CTA → public，反转顺序。四次服务执行均 24/24 完成，每 DP 3 条请求；逐请求 body SHA、输入 token、发送计划和各 DP 计算量/chunk 次数一致。

| 配置 | input token/s，含 drain | cohort 总耗时 | 请求 p50 | 请求 p95 |
|---|---:|---:|---:|---:|
| 第一组公版 | 22,554.20 | 66.8176 s | 18.3374 s | 31.2059 s |
| 异步 4 CTA | 20,925.08 | 72.0197 s | 22.6531 s | 37.5095 s |
| 异步 16 CTA | **21,898.50** | **68.8183 s** | **20.6009 s** | **34.1332 s** |
| 第二组公版 | 22,554.69 | 66.8161 s | 18.2755 s | 31.1157 s |

4 → 16 CTA：吞吐 **+4.65%**，cohort 少 3.2014 s，p50/p95 分别降低 **9.06% / 9.00%**，逐请求 22/24 更快。相对于各自配对公版，吞吐差距由 **7.22% 缩小到 2.91%**。8 CTA 没有进行本轮子集回放，因此这个实验没有穷举并发负载下的最佳配置。

平均 server e2e 从 21.8566 降到 19.9742 s。其中首次排队 4.3104 → 3.5341 s，prefill interval 16.8754 → 15.8947 s，residual 0.6707 → 0.5454 s。请求累计区间有重叠，不能加成节点耗时，residual 也不是独立 tokenization/HTTP 时间。这里只证明固定 cohort 中收益延续到模型端到端；不升级为全量 AgentX 或饱和 EP8 容量成绩，仍无 SLO/p99/五对独立重启资格。

### 校验、配置与数据

8/16 CTA 各三组 EP8 dense-oracle/协议检查，每组四代，覆盖分散路由、单 destination/空 lane、单 source/空输入；共六组通过，最大 NRMSE 0.0232674、最小 cosine 0.9997293。4/8/16 CTA 的 1799-input / 32-output 短请求均保持异步基线 SHA `a2482ce086421acfb922c2559777218332c88b0c6448281f0c6e71cf4b4499ca`。公版仍为前述不同 SHA，不能扩大为两条模型路径质量等价。

CPU 检查 48 项通过，测试服务已全部停止，GPU 无遗留计算进程。增加 benchmark opt-in 参数 `--combine-reduce-blocks {4,8,16}`，默认仍为 4；16 的实测推荐范围是本轮 H20 纯 prefill 配置，未合入 engineering。

```sh
EP_STREAMING_COMBINE_REDUCE_BLOCKS=16
```

[完整报告](../reduce-e2e/report.json)包含所有单请求、两组 cohort、逐请求、均值归因和数值检查。[注册原始 run](../reduce-e2e/)保留 manifest、日志、源码快照和复现命令。重复 metrics telemetry 无损 gzip，原 SHA 与压缩 SHA 见 `compressed-artifacts.json`，原始 cache 不修改。

[归档分析脚本](../reduce-e2e/analyze_e2e.py)使用记录的 benchmark 源码，直接在内存解压并校验所有注册 artifact 后重算报告；重算已与原报告逐字段一致。输出使用新文件：

```bash
python validation/agentx/2026-10-02/reduce-e2e/analyze_e2e.py NEW_REPORT.json
```

## 16 CTA 后剩余的差距

本节是**包含等待的阶段延迟分解**，不代表纯 kernel 工作成本。按“不计等待”的口径，应使用后面的“排除等待后的 kernel 工作对比”；这里的 84.09% 不能用于纯执行成本归因。

新增 **16 CTA** Nsight capture，与已归档公版及 4 CTA capture 使用相同 source 输入 FP8 quant GPU end → source 输出 GPU end 对齐。排除第一枚 forward，三侧均 6 枚 steady forward × 43 层 × 8 rank，2064 对完整 layer/rank；下面为活跃 source 的每层均值。新 trace 实际 reduce launch 为 **16 CTA × 128 threads**，expert GEMM grid 为 78。

| 阶段 | 公版 | 异步 16 CTA | 差值 |
|---|---:|---:|---:|
| 输入就绪 → W13 开始 | 0.7298 ms | 1.1998 ms | +0.4699 ms |
| W13 | 0.7075 ms | 0.6101 ms | -0.0974 ms |
| W13 → W2 | 0.1726 ms | 0.0373 ms | -0.1354 ms |
| W2 | 0.3632 ms | 0.3149 ms | -0.0483 ms |
| W2 → 输出完成 | 1.0006 ms | 1.9982 ms | +0.9976 ms |
| 合计 | 2.9738 ms | 4.1602 ms | +1.1864 ms |

局部净差缩至 **51.0137 ms/forward**；W2 后贡献 84.09%，前置贡献 39.61%，GEMM/activation 收益抵消 23.70%。这些是带正负号的局部净差比例，不能直接当作并发 cohort 的端到端归因。此前 4 CTA 的 90.9% 不再代表当前配置。

后置仍是最大项，继续拆分：

- source W2 end → reduce GPU start：4 CTA 0.7789 ms、16 CTA **0.7834 ms**，公版到 combine start 为 0.4264 ms。这部分几乎没有随 CTA 增加改善，包含 return、跨 rank 就绪和提交等待。
- reduce GPU duration：4 CTA 2.4974 ms → 16 CTA **1.2147 ms**，公版 combine 为 0.5741 ms。增加 CTA 主要缩短了这一段；reduce 时长含远端就绪等待，不能称为纯归并带宽。
- 所有 258 个观察中，64 枚 return kernel 均在 source 输出之前结束；最后 return end → 输出均值从 1.6791 降到 **0.4456 ms**，范围 0.4351–0.4655 ms。它不是 active source ready flag 可见的精确时刻。
- native reduce 的 CTA 0 先等待 8 个 destination 的 generation-ready，再释放其他 CTA 开始 token 归并；每 warp 重复使用单份 shared TMA 输出 buffer，下一 token 要等待前一 store。这两个结构仍限制 return 与归并重叠以及尾部并行度。下一步候选是 source return 调度/事件汇合、归并写出流水和就绪粒度，需要各自端到端消融；本轮没有修改协议。

前置 **1.1998 ms** 分为 input ready → 最后 copy end 0.7239 ms、copy end → 首 layout GPU start **0.2840 ms**、layout 首尾区间 **0.1550 ms**、layout end → W13 0.0368 ms。其中 layout GPU union 仅 **0.0565 ms**，copy end → 首 layout CPU launch 为 **0.2763 ms**。公版到 dispatch end 为 0.7033 ms，主体通信区间已接近；额外差距主要落在 copy 后的主机就绪检查、事件汇合、layout kernel 间隙与提交，不能全部归为 packing。

端到端采用前一轮 **profiler-off** 结果：89K 请求 14.5190 vs 13.2554 s，差 1.2636 s / 9.53%；24 请求子集吞吐低 2.91%。当前配对 cohort 的平均请求差 **1.7520 s**：prefill interval 多 **0.9620 s（54.90%）**，首次排队多 **0.7556 s（43.12%）**，residual 多 0.0345 s（1.97%）。排队差与较慢执行并存，不能据此认定需要单独改 scheduler；prefill interval 含 chunk 间调度，不是纯 kernel 时间。仍是固定 24 条子集、一次独立配对，未验证全数据集/饱和容量/模型质量等价。

新 capture 的运行记录、源码 patch、日志、launch 校验和阶段报告见 [reduce16-gap](../reduce16-gap/)。大体积 `.nsys-rep`/SQLite 保留于本机 cache，路径及 SHA 注册在 `provenance.json`；SQLite SHA 为 `3b5d82744862fe0a3202be7bbb5cd4ebd5a30ebacbfa909a1863b4c22ff96dec`。分析器已验证各阶段严格分割、完整匹配与 return 数量，诊断服务已停止。报告可重算，输出使用新路径：

```bash
python tools/analyze_ffn_gaps.py \
  .runtime-cache/h20/agentx-chunk-32768-20261002-reduce16-remaining-profile/asyncep/nsys.1.sqlite NEW_ALIGNED.json
python validation/agentx/2026-10-02/reduce16-gap/analyze_remaining.py NEW_REPORT.json
```

## 排除等待后的 kernel 工作对比

按用户要求，不把请求排队、主机/提交间隙、跨 rank 就绪等待计入工作成本，也不把 kernel 内含协议轮询的驻留时长当作纯执行时间。因此此前 W2 → 输出的 1.9982 ms、reduce 的 1.2147 ms、copy 后等待 0.2840 ms，以及 84.09% 的阶段净差归因，都不能直接用于本口径。W13 → W2 区间也改为只累计实际 activation/quant/transform kernel。

重新分析相同公版与 16 CTA trace，仍排除第一枚 forward，6 个 steady forward × 43 层 × 8 rank。下面是**已确认计算/变换 kernel 的 GPU duration**，只累计各 kernel 自身，排除 kernel 间隙；正常指令和显存访问 stall 仍是 kernel 执行的一部分。

| 活跃 source，每层均值 | 公版 | 异步 16 CTA | 差值 |
|---|---:|---:|---:|
| W13 | 0.7075 ms | 0.6101 ms | -0.0974 ms |
| activation/quant/transform | 0.1658 ms | 0.0347 ms | -0.1312 ms |
| W2 | 0.3632 ms | 0.3149 ms | -0.0483 ms |
| layout/pack 变换 kernel | 0.0137 ms | 0.0565 ms | **+0.0428 ms** |
| 输出 scatter/gather kernel | 0.0143 ms | 0.0499 ms | **+0.0356 ms** |
| 上述已知子集合计 | 1.2646 ms | 1.0661 ms | **-0.1985 ms** |

可确认的本地变换退化是 layout + 输出 scatter 多 **0.0784 ms/层**；GEMM + activation 少 **0.2769 ms/层**，已知子集总体仍更快。八 expert rank 平均也同方向：layout/pack 0.0139 → 0.0618 ms，输出 scatter/gather 0.0149 → 0.0526 ms，已知子集总和 1.2999 → 1.1065 ms。它们是 kernel duration 观测，并非同有效 FLOP 的独立 GEMM 效率成绩，也不能据此宣称完整 FFN 的工作成本更低。

**dispatch/copy、return、reduce、notify、ACK 的无等待工作成本尚未测出。**已有 Nsight Systems 时间戳不能直接分离 kernel 内的 generation/ready/ACK 轮询；这些驻留时长从纯工作对比中全部排除，而非当作零成本。最后一枚 return kernel end 也不是 active source ready 可见或 reduce 工作开始的准确边界，因此 0.4456 ms 同样不能充当纯 reduce 的估计。完整通信/FFN 的无等待耗时与净差暂不提供数值。

下一次若需要测全，应在**两侧** native kernel 的协议就绪检查之后、payload/reduce 循环前后打设备时间戳，并按 source、generation、CTA 匹配。它可以去掉前置 ready/ACK 等待，但 TMA 写出等正常数据路径 stall 应保留并单独解释；本次没有改 native 协议或运行新的 GPU benchmark。

工具 `tools/analyze_ffn_gaps.py` 增加严格白名单的工作项和 excluded/unresolved 驻留项，每 layer/rank 保存实际 kernel 数量。两侧均 2064 对完整匹配，所有既有阶段字段重算不变。[工作报告](../kernel-work/report.json)与无损压缩的逐 layer/rank 原始分析在 [kernel-work](../kernel-work/)，支持重算：

```bash
python validation/agentx/2026-10-02/kernel-work/analyze_work.py NEW_WORK_REPORT.json
```

## GPU 事件门控的异步 GEMM 提交实验

本轮将 GEMM 的**提交前主机门控**改成可开关的 GPU 门控。GEMM CUDA launch 原本已异步；新开关 `SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM=1` 跳过 `_iter_ready_cuda_events`，把 layout、W13、activation、W2 提前排在已有的 8 个 ingress wait/event join 之后。GPU 数据依赖、scratch epoch 复用、W2/scatter → source return/ACK 与输出 reduce 依赖保留。只支持 Hopper FP8 rank-merge 的单个 full wave，其他模式显式报错；默认 **0**。

SGLang 实验分支 `experiment/h20-async-gemm-submit`，commit `de8a23c175f20922fb509226bc645e28fff6b73a`。根工程 feature 分支使用这个可切换版本，两侧服务源码相同，只改变开关；未合入 `engineering`。测试跨越北京时间 10 月 2/3 日午夜，归档按开始日期保存于 [async-gemm](../async-gemm/)。

其余固定为 8×H20、TP8/DP8/EP8、global chunk 32768/每 DP 4096、GEMM 78 SM、M hint off、copy 8 warp + payload gate、reduce 16 CTA、active activation + scratch reuse。端到端进程均 profiler off，各配置独立重启；单请求是基线 → 异步顺序，cohort 反转为异步 → 基线。

| 指标 | 主机就绪门控基线 | GPU 门控异步提交 | 改变 |
|---|---:|---:|---:|
| 89,016 输入 / 1 输出请求，中位数 | 14.4455 s | 20.1664 s | **+39.60%** |
| 24 请求 input token/s，含 drain | 21,771.74 | 16,518.23 | **-24.13%** |
| cohort 完整耗时 | 69.2189 s | 91.2336 s | +22.0146 s |
| 请求 p50 | 20.9166 s | 33.8059 s | +61.62% |
| 请求 p95 | 34.0285 s | 55.7793 s | +63.92% |

单请求基线三次 14.4683 / 14.4389 / 14.4455 s，异步三次 20.0358 / 20.3066 / 20.1664 s。每侧预热一次，逐请求 flush cache。两侧 1799-input / 32-output 短请求 SHA 均为 `a2482ce086421acfb922c2559777218332c88b0c6448281f0c6e71cf4b4499ca`。

同一冻结 24 条 AgentX 子集，0.5 req/s、48 s 发送窗口、radix disabled，共 1,507,017 输入 token。两侧均 24/24 完成，**0/24 请求变快**。逐请求 ID、body SHA、输入 token 与发送计划一致；每 DP 都 3 条请求，每 DP 计算 token 与 chunk 次数一致，sender lag 达标。仅一次独立对照，不宣称统计置信区间或饱和容量。端到端指标必然包含等待与排队，它们不作为纯 kernel 工作成本的归因。

异步提交的三组 EP8 dense-oracle/协议检查通过，各连续四 generation，覆盖分散路由、单 destination/空 lane、单 source/空输入；最大 NRMSE 0.0232674，最小 cosine 0.9997293。48 项 CPU 检查通过，submodule pin 已核对。单层数值通过不代表完整模型质量等价，也不能代替实际服务收益。

**这版提前提交没有端到端收益，默认保持关闭。**benchmark 增加 `--async-gemm` opt-in；cohort runner 支持 `--arms asyncep` 只跑指定服务侧，默认仍测两侧。已有 P0 benchmark 工作区代码没有整体纳入 Git，本轮使用的源码完整快照保存在归档 `measurement-source/`。主机门控移除后的跨 rank 推进节奏、计算与通信资源竞争是后续假设，需要独立实验证明，不把本轮端到端退化全部归为 GEMM 本体变慢。

### 实际 kernel 工作检查，不计协议等待

独立补采异步 Nsight capture，排除第一枚 forward，与此前 16 CTA 主机门控 capture 均为 6 枚 steady forward × 43 层 × 8 rank，2064 对完整匹配。下面为八 expert rank 平均的每层 kernel GPU duration，只累计白名单计算/变换 kernel，不含 kernel 间隙或 dispatch/return/reduce/ACK 驻留时长。

| 工作项 | 主机门控 capture | 异步提交 capture |
|---|---:|---:|
| W13 | 0.6308 ms | 0.6313 ms |
| activation/quant/transform | 0.0360 ms | 0.0362 ms |
| W2 | 0.3254 ms | 0.3259 ms |
| layout/pack | 0.0618 ms | 0.0626 ms |
| 输出 scatter | 0.0526 ms | 0.0527 ms |

这几类已知 kernel 基本不变，不能把 39.60% 端到端退化解释为 GEMM 算术执行成本增加。提交节奏和跨 rank/协议调度的影响仍未分离，没有提供无等待的完整 FFN/通信耗时，也不把时长差分当作某段纯通信成本。诊断的主机 expert NVTX 范围中 CUDA EventQuery 总调用量没有减少（每 layer/rank 245.62 → 270.28）；无法仅按 API 名称区分这些 query 的来源，不能据此计算移除的 Python readiness 门控的等待时长。上述 baseline 是此前独立 capture，性能成绩仍以本轮 profiler-off 两侧为准。

新 SQLite SHA `4d2b4c15665a4abbb8090fd138e9c0a24afa1238426e34c6c52ebb7fbe2b9e96`，路径与 `.nsys-rep` SHA 注册在 `async-gemm/provenance.json`。逐 layer/rank 分析、诊断 run 和 query 计数在 `async-gemm/profile/`；大体积 trace 留在本机 cache。诊断服务已停止。

所有 profiler-off 原始 run、日志、数值检查和冻结测量源码已注册。重复 metrics telemetry 无损 gzip，原始 cache 不修改；分析脚本逐项校验注册 artifact 的原始 SHA，再验证 workload 对齐并重算：

```bash
python validation/agentx/2026-10-02/async-gemm/analyze_experiment.py NEW_ASYNC_GEMM_REPORT.json
```

### 异步 GEMM 退化的进一步定位：分配失败与显存回收

对上述两份 SQLite 继续分析，无新增 GPU 测试或执行路径改动。完整匹配仍为 258 个 layer/forward、2064 个 layer/rank。**已确认主要长尾发生在 copy 提交之前的显存分配失败、同步回收与重试；GEMM 本体时长基本不变。**这比仅观察 EventQuery 总量或 reduce 驻留时长更具体。

只统计 expert CPU NVTX 内、排除首 forward 的 CUDA runtime 调用：

| API / 结果 | 主机门控基线 | 提前异步提交 |
|---|---:|---:|
| cudaMalloc 调用 | 0 | 4758 |
| 其中 returnValue=2（分配失败） | 0 | **249** |
| cudaFree | 0 | **4686** |
| cudaEventSynchronize | 0 | **59462** |

249 次失败全部在该层第一枚 copy launch 前。该区间每 layer/rank 的 API 均值：cudaMalloc 1.4283 ms、cudaEventSynchronize 7.7461 ms、cudaFree 4.4069 ms；copy 提交后、首 layout 提交前另有 0.6852 ms 的 cudaMalloc。这些是**含阻塞的主机 API 时长**，不进入纯 kernel 工作表，也不能跨 rank 相加为请求延迟。这里的分配失败被回收/重试恢复，两侧请求均完成，不能表述为服务 OOM 退出。

运行时调用序列与 [PyTorch 2.11 caching allocator 的失败重试逻辑](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDACachingAllocator.cpp) 一致：分配失败后回收缓存，`release_cached_blocks` 先同步未完成事件，再释放缓存块并重试。官方文档也说明这种 [sync-and-reclaim-all](https://docs.pytorch.org/docs/main/notes/cuda.html#memory-management) 会造成延迟。错误码 2 的定义见 [CUDA Runtime](https://docs.nvidia.com/cuda/archive/10.0/cuda-runtime-api/group__CUDART__TYPES.html)。本 trace 未采调用栈或 allocator snapshot，因此不能确定每次分配对应哪一个 tensor，也不能量化容量压力与碎片各占多少。

跨 rank 证据进一步把它和慢层对应起来：

| 调度观察，不计为 kernel 工作 | 基线 | 异步提交 |
|---|---:|---:|
| 同层 W13 启动跨度，均值 | 0.3360 ms | **6.5013 ms** |
| 同层 W13 启动跨度，P50 | 0.3186 ms | 0.5959 ms |
| 同层 W13 启动跨度，P95 | 0.6113 ms | **28.9201 ms** |
| 启动跨度 >5 ms 的层数 | 0/258 | **85/258** |
| 最后一个 W2 end → source 输出完成 | 1.5216 ms | 1.4090 ms |
| 最后一个 return end → source 输出完成 | 0.4456 ms | 0.4559 ms |

85 个 >5 ms 的层，其最晚启动 W13 的 GPU **全部**在同层 copy 提交前出现 cudaMalloc 失败、cudaEventSynchronize 与 cudaFree，而且 copy 的 CPU launch 已晚于 active source 输入就绪。说明这批主要长尾并非 copy/GEMM 已提交后单纯排在 GPU 队列中。两个 output 尾部区间只是事件间隔，不能视为纯 reduce 成本。

最大跨度样本是 frame 6、`model.model.layers.7.mlp.experts`、Nsight GPU 5（不假定等于 EP rank 5）。以 active source 输入 quant GPU end 为 0：

- -66.51 ms：cudaMalloc 返回 2；之后同步待释放事件，再执行一串 cudaFree。
- +47.82 至 +49.50 ms：cudaMalloc 重试成功。
- +49.79 ms：承载输入的 copy 才提交，+49.80 ms 开始，实际驻留约 0.3410 ms。
- +52.77 ms：该 GPU W13 开始；最早 GPU 在 +0.7820 ms 已开始，相差 51.9883 ms。

这是最大长尾示例，不能当作平均层。反过来，异步 trace 中跨度 ≤1 ms 的 155 个层，active source copy end → W13 start 均值仅 0.0972 ms；此前基线全体 258 个层为 0.4758 ms。这个筛选后观察说明提前提交在顺畅层确实缩短提交间隙，但不构成独立消融收益。

源码解释了为什么 scratch reuse 没有防住问题：

1. `_acquire_hopper_scratch` 最多两份 GEMM/activation scratch，GPU epoch 事件只限制这些存储的重写。`buffer.dispatch` 在调用它之前已申请自己的接收与 packed lane 缓冲，仍为逐 generation 的 `torch::empty`。
2. `elastic/buffer.hpp` 的 exported streaming lanes 已跳过普通 bulk epilogue，但前面的 `recv_x/recv_sf` 仍分配，并进入 `stream_control_epilogue_on_stream` 的生命周期管理。SGLang 的 `dispatch_streaming` 将它们接为 `_recv_x`，实际专家输入使用独立 packed lane view。
3. 当前 4096 token/rank、top-k 6、32 local experts、hidden 4096 时，按源码容量公式：普通 recv_x **784 MiB**、recv_sf **24.5 MiB**；packed_x **892 MiB**、packed_sf **27.875 MiB**。仅这四项每 rank、每 generation 的逻辑申请共 **1.688 GiB**。这是申请尺寸推算，不是同时存活峰值，也不表示每次 torch 分配都调用 cudaMalloc。
4. 移除 host ingress gate 后，主机可以提前提交多个层。packed tensors 被多条 copy/compute/return stream 记录使用，旧 generation 的存储尚不能回收；scratch 的 GPU wait 也不会限制后续 dispatch 的主机分配。结合失败重试与调用时间线，推断这是本轮显存压力和跨 rank 长尾的主要来源，需要内存快照和消融进一步确认。

先前 EventQuery 计数现已核对线程：506953 / 557848 次都在所属 expert NVTX 的同一主机线程，并非后台线程混入；具体调用者仍无栈信息，不能全部归为 `_iter_ready_cuda_events`。目前没有证据把主要退化归为 CUDA connection 数不足或 GEMM 78 SM 抢占。

后续优先级是：先消除 exported streaming 路径不用的 bulk 大缓冲，再对 dispatch 的 packed payload/metadata 做有界复用，按 generation 的实际消费者完成事件保护；同时限制主机在途 generation 数，避免把逐层 poll 换成全局显存回收。保留 GPU 事件门控的异步 GEMM，分别做消融和协议/数值检查。上述修改本轮尚未实施，收益不能提前承诺；异步开关仍默认关闭。

排除等待后，相对公版仍能确认的额外工作是本地 layout 和输出 scatter，活跃 source 多 0.0784 ms/层；GEMM 与 activation 的收益仍保留。dispatch/return/reduce 的无等待纯工作尚不能从此 Systems trace 分离。不要用本节回收阻塞、跨卡跨度或 output 尾部替代这部分纯工作成本。

[详细报告](../async-gemm-diagnosis/report.json)与逐 layer/rank 数据保存在 [async-gemm-diagnosis](../async-gemm-diagnosis/)。可直接重放 SQLite 分析，或校验归档后重算摘要，输出都需使用新路径：

```bash
python validation/agentx/2026-10-02/async-gemm-diagnosis/analyze_launches.py \
  .runtime-cache/h20/agentx-chunk-32768-20261003-gemm-async78-profile/asyncep/nsys.1.sqlite NEW_LAUNCHES.json
python validation/agentx/2026-10-02/async-gemm-diagnosis/summarize.py NEW_DIAGNOSIS.json
```

## 2026-10-03：去除 bulk 分配并有界复用 streaming 缓冲

实现位于 DeepEP `experiment/h20-streaming-buffer-pool`，commit `51bacc7e4d78eae169fb06aaad77341661d7c24d`；SGLang 仍为异步提交实验版本 `de8a23c175f20922fb509226bc645e28fff6b73a`。独立构建的 overlay 保留旧基线运行包。新开关默认关闭，未合入 engineering。

- `EP_STREAMING_SKIP_BULK_ALLOC=1`：exported lanes 不再申请不用的普通 bulk payload、scale、weights，返回同类型空数据 tensor；handle metadata 保留。普通 bulk/shadow 路径保持原行为。
- `EP_STREAMING_PACKED_BUFFER_SLOTS=1` 或 `2`：按固定槽位复用 packed x、scale、route weights、source metadata 和 lane control。取得槽位时，在任何本轮 dispatch tensor 分配前等待该槽位的 consumer-drained 事件；限制主机在途代数，避免仅在 GPU 排队却继续扩张显存申请。形状、dtype 或 scale 布局变化时，旧消费者完成后重新分配。
- slot 的 drain 记录于所有本地 return/ACK 与调用者消费依赖之后；原有 generation、ingress reuse、scratch epoch 和输出依赖保留。GEMM 仍通过 GPU ingress 事件提前提交。此方案有明确的**上一代槽位复用等待**，不能称为完全无主机等待；它不进入纯 kernel 工作统计。

benchmark 对应 `--skip-streaming-bulk --streaming-buffer-slots {1,2}`，需加载支持这两个能力且 checksum 合格的新 overlay。其余固定为 8×H20、TP8/DP8/EP8、chunk 32768/每 DP 4096、78 SM、M hint off、copy 8 warp + payload gate、reduce 16 CTA、active activation + scratch reuse。

四组 profiler-off 服务分别独立重启，89,016 输入/1 输出，每侧预热一次后测三次并逐请求 flush cache：

| 方案 | 三次请求耗时，s | 中位数 | 相对原基线 |
|---|---|---:|---:|
| 原主机门控基线，新开关全关 | 14.4776 / 14.4103 / 14.4457 | 14.4457 s | — |
| 异步 GEMM + 仅去 bulk 分配 | 16.5089 / 16.3676 / 16.4857 | 16.4857 s | +14.12% |
| 异步 GEMM + 去 bulk + 双槽复用 | 13.9880 / 13.9947 / 13.9683 | 13.9880 s | **-3.17%** |
| 异步 GEMM + 去 bulk + 单槽复用 | 13.9787 / 13.9839 / 13.9488 | 13.9787 s | **-3.23%** |

原基线与前一轮 14.4455 s 一致。此前未修复的异步提交为 20.1664 s，仅作为历史参考；本轮受控比较是上述四侧。不能将组合优化的 3.23% 全归因于 GEMM 异步开关，因为没有补测“同样缓冲复用、关闭异步 GEMM”的独立消融。

单槽与双槽速度仅差约 0.066%，不宣称速度差有统计意义；选择单槽是因为显存更低。预热后的 nvidia-smi 快照，七张普通卡约为：基线 **90224 MiB**、双槽 **85672 MiB**、单槽 **78016 MiB**。活跃 source 卡另有较高占用，完整八卡数值在报告中。单槽比双槽约少 7.5 GiB/卡、比基线约少 11.9 GiB/卡；这是同一采样边界的使用量，**不是峰值统计**。单槽还限制了后续 scratch 的同时占用，不能把全部节省归于 packed 缓冲本身。

然后反转顺序，单槽候选 → 原基线，回放冻结的 24 条 AgentX 子集，0.5 req/s、48 s 发送窗口、radix disabled，共 1,507,017 输入 token，profiler off：

| 指标 | 原基线 | 单槽候选 | 改变 |
|---|---:|---:|---:|
| input token/s，含 drain | 21709.20 | 22156.01 | **+2.06%** |
| cohort 完整耗时 | 69.4183 s | 68.0184 s | -1.3999 s |
| 请求 P50 | 20.5545 s | 20.0287 s | **-2.56%** |
| 请求 P95 | 34.1687 s | 33.0354 s | **-3.32%** |

两侧 24/24 完成、每 DP 3 请求，sender 达标；逐请求身份、body SHA、输入 token、发送计划，以及每 DP 计算 token、chunk/forward 次数均一致。22/24 请求更快。只有一对独立服务重启，不宣称置信区间、饱和吞吐或完整 AgentX 结果。本轮未重跑公版，不将历史公版成绩称为本轮配对对照。

数值与协议：原有三组 EP8 检查通过；另有五组连续八代检查，覆盖单槽/双槽、单 source/空 lane、全 source、容量由 128 改为 64，以及相邻代在分散路由、单 destination、空 source 间切换。每代输入/路由权重不同，排完八代才进行主机数值检查；native 槽位获取允许预期的有界反压。逐代与独立 FP32 oracle 比较，并验证静态容量段中的 storage 地址按槽位复用。最大 NRMSE 0.0236646、最小 cosine 0.9997199，所有队列检查的八卡 allocator retry 都为 0；这不是服务 trace 的替代。四组服务的 1799-input/32-output 短请求 SHA 均为 `a2482ce086421acfb922c2559777218332c88b0c6448281f0c6e71cf4b4499ca`。18 项相关 CPU 检查通过，submodule pins 一致；单层和短请求检查不扩大为完整模型质量等价。

执行源码、原始 run、数值检查、实现 patch、配置选择与分析脚本位于 [streaming-buffers](../../2026-10-03/streaming-buffers/)。此前的 P0 benchmark 工作区修改保留原样，测试使用的源码已冻结，未整体纳入实现提交。原始 cache 不改动，归档中重复 metrics telemetry 可以无损压缩；重算时逐项验证注册 artifact SHA：

```bash
python validation/agentx/2026-10-03/streaming-buffers/analyze_experiment.py NEW_BUFFER_REPORT.json
```

### 单槽方案的独立 trace 核验

同样排除首 forward，6 个 steady forward × 43 层 × 8 rank，2064 对完整匹配。对照沿用前两轮已归档 capture，性能成绩仍采用上面独立 profiler-off 服务。

| 观察 | 原主机门控 | 未修复异步提交 | 单槽修复后 |
|---|---:|---:|---:|
| 稳态 expert 内 cudaMalloc | 0 | 4758 | **0** |
| 其中分配失败 | 0 | 249 | **0** |
| 同范围 cudaFree | 0 | 4686 | **0** |
| 同层 W13 启动跨度，均值 | 0.3360 ms | 6.5013 ms | **0.4147 ms** |
| 同层 W13 启动跨度，P95 | 0.6113 ms | 28.9201 ms | **0.7528 ms** |
| 同层 W13 启动跨度，最大值 | 0.7986 ms | 51.9883 ms | **0.8907 ms** |

整个新 capture 的其他位置仍有 133 次成功 cudaMalloc，零失败；因此结论是**所测稳态 expert 热路径不再发生设备分配/回收**，不能表述为服务完全没有分配或 torch.empty 都已消失。

active source copy end → 首 layout GPU start 从原主机门控 **0.2840 ms 降到 0.0118 ms**；layout 首尾区间 0.1550 → 0.0641 ms，layout end → W13 0.0368 → 0.0003 ms。输入就绪到最后 copy end 基本相同：0.7239 → 0.7274 ms。最后 return end → source 输出为 0.4464 ms，接近基线 0.4456 ms。上述是调度区间，不是纯工作成本。

槽位复用在每 layer/rank 有一次 cudaEventSynchronize，共 2064 次，API 区间均值 **9.6057 ms**；它等待上一代消费完成，限制 CPU 提前量，常与其他流上正在推进的模型工作重叠。这些时间没有进入 kernel 表，也不能跨卡或逐层相加为额外请求成本。修复消除的是分配失败后的大量非预期回收同步，并未消除所有等待。

白名单计算/变换 kernel、八 expert rank 的每层均值：W13 **0.6296 ms**、activation/quant **0.0360 ms**、W2 **0.3249 ms**、layout/pack **0.0622 ms**、输出 scatter **0.0525 ms**，与原基线基本相同。capture 中 SM90 GEMM grid 均为 78。dispatch/return/reduce 内的纯工作与协议等待仍未分离，不新增其“无等待成本”估计。

大体积 `.nsys-rep` 与 SQLite 留在 `.runtime-cache/h20/agentx-chunk-32768-20261003-buffers-pool1-profile/asyncep/`，路径和 SHA 注册在本轮 `provenance.json`。完整逐层分析及诊断 run 已归档于 `diagnostic/`。测试服务已停止，GPU 无遗留计算进程。

## 2026-10-03：补采完整请求的 prefill 长尾 trace

保持上述 async GEMM + 去 bulk + 单槽复用配置，global chunk 32768、每 DP 4096、78 SM，radix disabled。一次独立服务启动，四种场景各采两次，共 **8 份完整请求 trace**：22,137-token 单请求、89,016-token 单请求、8 条相同的 22,137-token 请求，以及 8 条 2,947–128,455-token 的混合请求。每个场景先预热一次；capture 在发送请求前开始，全部请求完成且 cache flush 成功后结束，包含最后输出步。

八份分别匹配 7 / 7 / 23 / 23 / 8 / 8 / 34 / 36 个 forward，共 **146 个 forward、50,224 个 layer/rank**；每个 forward 均有 43 层、8 rank，无丢失。36 个被捕获请求均完成，输出预算均为 1 token。请求身份、body SHA、输入 token 与每 DP 的 prefill 计算 token 全部核验；8 路场景每 DP 各一请求。混合请求两次的 DP 分配不同，保留原始分配，不能按相同 GPU 的层耗时作严格配对。

GPU/source 映射从两份混合 trace 中各 GPU 唯一的 prefill token 总量与服务端 DP metrics 独立对应，两个映射一致，并在全部八份 trace 再次核验。未直接把 `TARGET_INFO_CUDA_DEVICE` 的 ID 当作 kernel 表 ID。相邻 GPU kernel 时间戳可有亚微秒重叠，因此 activation/layout 分类使用 CPU launch 顺序，kernel 工作量仍用其实际 GPU duration，原始有符号间隔保留。

下面合并同场景两次 capture，排除首 forward 与 aggregate tokens ≤32 的输出步。每条数据是 layer 或 layer/rank 的分布，不能当独立运行的置信区间；以下均为**调度/依赖间隔，不计为纯 kernel 工作**：

| 场景 | W13 跨卡启动跨度 P95 | copy 完成 → layout，均值 / P95 | 最后 W2 → 最后 prefill source 输出，均值 |
|---|---:|---:|---:|
| 单请求 22K | 0.7475 ms | 10.87 / 13.92 μs | 1.3311 ms |
| 单请求 89K | 0.7836 ms | 9.85 / 13.54 μs | 1.5053 ms |
| 8 路 22K | 1.1761 ms | 13.31 / 18.30 μs | 1.6817 ms |
| 8 路混合长度 | 0.8748 ms | 11.98 / 16.22 μs | 1.6858 ms |

八份整个 capture 均无 cudaMalloc 失败。稳态 expert 区间共有 30 次成功 cudaMalloc、零 cudaFree，说明完整请求中的形状变化仍可能触发少量设备分配；不能扩大此前固定六个 forward 的“热路径零分配”结论。整个 capture 还记录了首轮及 cache flush 周围的分配/释放，详见逐 capture 统计。当前没有复现未受控异步版本几十毫秒的 W13 启动长尾。

### full-wave 尚未覆盖的到达窗口

按原生 copy 的 source 0–7 提交顺序，把 lane 分为连续两组 0–3 / 4–7；计算两组最后一枚 copy 的完成时间差。仅当两组都含实际 prefill source（该 source 本轮 tokens >32）时，才纳入“有数据的半 wave”统计；空 lane 和 1-token 输出/辅助步不算可提前执行的 prefill 数据。所有完整匹配行仍满足最后 copy 完成后才开始 layout/W13。

- **8 个 DP 都是完整 4096 chunk**：344 个 layer、2752 个 layer/rank，连续两组的就绪差均值 **0.2016 ms**、P50 **0.1748 ms**、P95 **0.6240 ms**；若仅观察任意最早四个 lane，就绪窗口均值为 0.2456 ms，但这不对应当前固定分组。full-wave W13/W2 纯 kernel 均值分别为 3.3062 / 1.6845 ms。拆 wave 的额外 GEMM/布局成本及 SM 竞争仍需实测，不能直接把窗口当收益。
- **混合长度**：两组均有 prefill 数据的 18,920 个 layer/rank 中，就绪差均值 **0.4647 ms**、P95 **0.6314 ms**；723 个超过 1 ms，343 个超过 5 ms，334 个超过 10 ms。这些样本跨层、跨 rank 相关，不能换算成请求比例。两次 capture 分别均值 0.6268 / 0.2552 ms，最大 18.7899 / 4.3728 ms，说明长尾与该轮 token 分布和 source 分组有关。
- 最大样本为混合 capture 7、frame 31（从 0 计）、layer 16、接收 rank 5。两个 prefill source 分别是 rank 2 的 **4096 token** 和 rank 6 的 **317 token**；以 rank 6 输入 quant 完成为零，rank 2 输入 quant 在 **17.9419 ms** 完成。两份 copy 在 **18.8909 / 0.1011 ms** 完成，差 **18.7899 ms**。同一 frame 的两组就绪差中位数 11.9200 ms。这说明主要差异已经存在于上游输入产出时，不能归为 copy kernel 搬运本体慢，也不计入其纯工作成本。
- 输出端仍有可见尾部：最后 return → 最后实际 prefill source 输出，均值约 0.39–0.44 ms。它包含依赖、调度和 reduce，不能解释为独立 reduce kernel 工作量。

这批 trace 支持继续评估**不均衡批次的部分 wave 提前执行**；均匀 full chunk 的可见窗口较小，需要保护 GEMM 效率。单个 source 的 prefill 无法通过 source 分组获得这种重叠。当前 full-wave 提前提交已基本压缩 copy 后的主机提交间隙，尚未覆盖上述不同 source 的到达差异。

为避免混淆，所有 ≤32-token 形状步独立保留；两份 8 路 22K capture 各有一枚额外的 1-token NVTX 形状，未与服务报告的 decode token 一一对应，不将形状直接解释为有效输出 token。prefill 的未填充与填充后 token 核验均通过；到达窗口统计排除了这些小形状 source。GEMM/activation/layout/scatter 的工作统计与所有等待、协议 kernel 驻留、API 阻塞分开存储。

[报告与重放脚本](../../2026-10-03/prefill-tail-traces/)以及[混合请求逐 forward 图](../../2026-10-03/prefill-tail-traces/mixed-prefill-tails.png)已归档；`.nsys-rep` 和 SQLite 共约 2.0 GiB，位于 `.runtime-cache/h20/prefill-tail-traces-20261003-a/`，16 个文件的路径、大小和 SHA 在 `provenance.json` 中。本轮没有修改运行时实现，没有补测 profiler-off 公版或基线，所有请求耗时仅作诊断。测试服务已停止、GPU 已释放。

```bash
python validation/agentx/2026-10-03/prefill-tail-traces/summarize.py NEW_TAIL_REPORT.json
python validation/agentx/2026-10-03/prefill-tail-traces/analyze_traces.py \
  .runtime-cache/h20/prefill-tail-traces-20261003-a/nsys.7.sqlite NEW_TRACE.json.gz \
  --rank-map validation/agentx/2026-10-03/prefill-tail-traces/source-rank-map.json
```

## 2026-10-03：端到端 layout / scatter / return 数据路径审计

复用上述八份完整请求 capture，从原始 SQLite 按 NVTX 和 runtime correlation 拆分 transform kernel；与已归档分析逐个核对 W13/W2、layout/scatter 时长，共 **50,224 个 layer/rank 全部匹配**。本轮没有改动运行时或重跑服务。下面仅统计四枚不含协议轮询的变换 kernel，排除首 forward 和输出小步，再按实际 source token 数筛选；不包括 host/event 等待、dispatch/return/reduce 驻留，也不把耗时跨卡累加为端到端收益。小规模 expert-psum contiguous metadata copy 不在这四枚 kernel 小计中。

| 每层每卡均值 | 单 source 恰好 4096 token，其余为零 | 八 source 均为 4096 token |
|---|---:|---:|
| 构建 merged offsets | 4.603 μs | 4.603 μs |
| FP8 X：lane → merged | 29.345 μs | 93.263 μs |
| FP32 scales：lane → merged | 26.220 μs | 45.155 μs |
| BF16 输出：带权 merged → lane scatter | 51.209 μs | 148.501 μs |
| 四枚 kernel 小计 | **111.378 μs** | **291.521 μs** |
| layer/rank 样本数 | 16,856 | 2,752 |

scale 每路由行只有 32 个 FP32，即 128 B；X 是 4096 B。scale 数据量为 X 的 1/32，耗时却达到 X 的约 89% / 48%，说明优化不能只按 payload 字节占比排序。当前 X/SF 共用 `BLOCK_M=8, BLOCK_N=256` 的 remap：SF 仅 32 列有效，grid 为 `(256,1)`，每个 lane/expert CTA 串行循环自己的行。源码显示 merged SF 按行方向连续、按 scale 列跨步；应优先试行方向更宽、列方向更窄的 SF 专用 tile，并增加行方向并行度。具体低效来自布局、循环、占用还是内存事务的比例，尚无 Nsight Compute 证据，不仅凭 mask 数量推算加速比。X+SF 融合可减少提交及重复 metadata 读取，但不会消除主要 X 搬运量，也不保证能兼顾两种 stride。

### 已确认的数据路径

```text
dispatch ingress
  → source-lane copy：按 expert fanout 到 lane X/SF，记录 lane row 和权重
  → merged offsets + X pack + SF pack
  → W13 → activation/quant → W2，写 merged BF16 output
  → weighted scatter：读 merged，乘权重，舍入 BF16，写 lane output
  → return：重新读 lane output，合并同 token 的本地 expert，NVLink 写回
  → source reduce：按 destination 去重，读取返回值，合并并写最终 BF16 output
```

return 已经在发送前合并同一 token 的本地 expert。其通信单位是 **(source token, destination)** 的一个 H 维 BF16 向量，source reduce 也会对 top-k 中重复的 destination 去重；不能用“把每条 expert route 分别直接发回”替代，否则可能增加通信。带权 scatter 已融合 route weight，当前 rank-merge 分支没有额外独立的 weight-mul kernel。

### 首选结构改动：让 return 直接消费 merged W2 output

保留 GEMM 与现有返回缓冲协议，在输入 pack 时顺便生成 int32 `lane_row → merged_row` 映射（只由一个列 tile 写入），或生成专供 return 使用的 merged-row metadata。return 用原 lane row 取权重、用映射取 W2 输出，在寄存器内完成乘权重和本地 expert reduction，随后沿原 NVLink 返回路径写出。原始 metadata 只有 lane row；**不能只替换输入指针而沿用现有索引**。

- 消除中间 lane output 的一次 BF16 写入和一次读取，保留必须的 merged output 读取。六条有效 route/token、H=4096 时，单 source 4096 为 **384 MiB/层/整节点**；八 source 全满为 **3 GiB/层/整节点**，均匀分布时约 384 MiB/卡。它们是逻辑本地 payload 字节，未扣小规模映射读写，不是实测 HBM/NVLink 流量。
- 当前最大 source 容量 4096，32 个本地 expert，128 行对齐，lane capacity 为 28,544。可删除的 `lane_output` 容量为 **1,784 MiB/卡/每个 scratch slot**；完整 int32 row map 约 **892 KiB**。这是缓冲容量推导，不是已测峰值显存下降，scratch pool 最多有两个槽。
- 必须保持每条 route 的 `BF16 W2 → FP32 乘权重 → BF16 舍入 → 本地归并` 顺序；归并 helper 的 ≤2 个贡献 BF16 加法与 >2 个贡献 FP32 累加路径也需保留。直接改成所有加权贡献 FP32 求和会改变当前数值语义。
- merged output、映射、权重需保持到所有对应 return 完成。现有 epoch drain 会等待 source 输出和本地全部 return，可沿用这个生命周期边界；同时修正 return 的参数、tensor stream 记录及 scratch ownership，避免提前复用。

表中的 51 / 149 μs 是可删除 scatter kernel 的原始成本，不是端到端收益预测：映射、融合权重会增加 return 的工作，必须用包含它们的完整路径对照验证。

### return / source reduce 的进一步检查

八份 trace 的 return 配置一致：**每个 source 2 CTA × 128 threads**，每层每卡提交八枚；kernel signature 的 QP 数为 17。source reduce 为 **16 CTA × 128 threads**。return 每个 source 只有 8 个 warp 分担收到的 token，不能由 W13/W2 使用 78 SM 推断 return 也有同样并行度。可用现有 `EP_STREAMING_COMBINE_RETURN_BLOCKS` 单独测试 2 / 4 / 8；4 / 8 会让源码的 QP 分配从 CTA sharing 分支进入 GPU sharing 分支，需记录这一变化，不能预设更多 CTA 必然更快。当前单节点实际 payload 通过 TMA/NVLink 写入，QP 分支变化本身也不是已证实的瓶颈。

return 和 source reduce 均为每 warp 一个 shared-memory TMA 输出槽：下一 token 覆写前需确认上次 store 完成。对 return 可比较双槽交错；对 source 本地输出可比较向量化直接 global store，消除 shared staging/TMA 提交链。当前 reduce 的 destination slots 按 8 rank 展开，而 top-k=6 最多只有 6 个不同 destination；缩为 `min(num_ranks,num_topk)` 可减少无效 slot 指令，**不会省去有效 destination 的 payload 读取**。这些是源码支持的实验方向，尚未测得收益。

依赖审计还发现：Python 在 source reduce 前 join 本卡所有 outgoing return，而 native reduce 又等待本 source 从八个 destination 收到的 ready。这是不同方向的依赖，前者可能约束输出进度。但 return 会等待前一代 ACK，空 lane 也必须发布 ready，reduce 完成后才 ACK 允许复用，因此不能直接删除 join 或空 lane 通知。该项单列为协议/调度问题，未计入上表的纯工作成本。

现有 Nsight Systems 不能拆出 return/reduce 内部的 ACK/ready 轮询与数据处理。下一轮需要记录每 CTA 的“协议就绪后、有效行循环后、最后 store 完成后”设备时间戳，并单列 ACK/doorbell；不累加并发 CTA 时间作为请求成本。先用数据预就绪的单层回放核对循环本体，再用端到端 trace 检查资源竞争和依赖变化。当前没有证据将此前约 0.4 ms 的输出尾段全归为 reduce 搬运。

### 输入侧进一步消除整次 pack 的条件

若 source-lane copy 直接写 merged X/SF，可再省一次 X/SF 中间写读：八 source 全满时 **1,584 MiB/层/整节点**逻辑流量。困难在于 merged row 的 expert/source 前缀依赖其他 source 的 expert counts；目前早到 source 可以先独立 copy。应先设计提前发布 counts 的 metadata 阶段，让 offset 就绪与 payload 到达并行，再做直接写入。简单将所有 source join 前移可能损失现有 copy 重叠，因此该结构改动排在专用 SF pack 与 direct-merged return 之后。

执行顺序建议：SF 专用 pack 做小范围消融；direct-merged return 保留独立开关并做数值/多代协议检查；再比较 return CTA 和 source reduce 写出方式。每项都覆盖单 source、八路满 chunk、混合长度及空 lane，最终使用相同冻结请求集、独立重启、profiler-off 的配对端到端成绩验收。当前结论是可实现方案与成本定位，没有把旧 trace 当成改动后的收益。

本轮[分析脚本、细分报告及 SHA 清单](../../2026-10-03/data-path-analysis/)已保存；报告保留原始 SQLite SHA、输入分析 SHA、核验源码 SHA、kernel 配置和编译签名。重放会再次核对全部 50,224 对并验证输入 SHA：

```bash
python validation/agentx/2026-10-03/data-path-analysis/analyze.py NEW_DATA_PATH_REPORT.json
```

## 2026-10-03：实现 scale 专用 pack、merged return 并做 CTA 消融

实现保留在 SGLang `experiment/h20-layout-return`（`54b451c9236b280a4fca36010ab1b04a11fdce3f`）和 DeepEP `experiment/h20-merged-return`（`333a3ddadc251d4f0003985ba1abcca7f5390efe`）实验分支，两个新增路径默认关闭。DeepEP 使用独立 overlay `.runtime-cache/h20/merged-return-20261003/runtime`，不覆盖旧二进制。所有本轮服务使用同一组新二进制，通过开关控制处理方式。

- `SGLANG_DEEPEP_STREAMING_SCALE_PACK=1`：为窄 FP32 scale 使用 128 行 × 32 列的 tile，每个 lane/expert 分四组行并行，保持 GEMM 所需的 column-major 输出与原始有效行范围。合成 single/full/ragged 三组数据对 16 个 tile 组合逐位核验；预热 CUDA graph 微基准中，所选配置分别约为 1.740 / 2.582 / 13.149 μs，通用 pack 为 3.492 / 4.066 / 110.198 μs。这是缓存及预就绪条件下的微基准，不替代服务 trace 成本。
- `SGLANG_DEEPEP_STREAMING_MERGED_RETURN=1`：X pack 的第一个列 tile 同时生成 int32 lane-row → merged-row 映射；return 直接读取 merged W2 output，在寄存器内乘 route weight 并舍入 BF16，然后沿用原有归并 helper 和 NVLink 返回路径。原输出 scatter 与 lane-output 分配被跳过。scratch pool 把模式纳入 key，映射和 merged output 保留到原有 epoch drain；空 lane 通知、前代 ACK、source reduce 前 join 和 ingress 释放协议保留。
- `EP_STREAMING_COMBINE_RETURN_BLOCKS`：沿用已有 native 旋钮，在服务 runner 新增 `--combine-return-blocks`，可显式测试 2/4/8 CTA。省略时保持按 QP 数选择的默认值，本配置为 2。未改变 source reduce 的 16 CTA，也未改变 GEMM 的 78 SM。

两个新路径限定 Hopper FP8 full-wave rank merge，使用独立 `--scale-pack` / `--merged-return` 入口，overlay capability 与包内文件 SHA 在服务启动前核验。正常未开启路径保留原行为，未将这些试验开关改成全局默认。

### Profiler-off 单请求消融

global chunk 32768、每 source 4096、async GEMM、去 bulk、单槽、active activation 和 scratch reuse 均保持一致。每侧独立服务重启，89,016 输入 / 1 输出，预热一次、测三次，逐次 flush cache：

| 方案 | return CTA/source | 三次耗时，s | 中位数，s | 相对原配置 |
|---|---:|---|---:|---:|
| 原配置，两新开关关 | 2 | 13.9981 / 13.9773 / 13.9924 | 13.9924 | — |
| 仅 scale pack | 2 | 13.9110 / 13.9277 / 13.9375 | 13.9277 | -0.46% |
| 仅 merged return | 2 | 14.5579 / 14.5261 / 14.5711 | 14.5579 | +4.04% |
| scale pack + merged return | 2 | 14.5156 / 14.4652 / 14.4924 | 14.4924 | +3.57% |
| scale pack + merged return | 8 | 13.3287 / 13.2942 / 13.3351 | 13.3287 | -4.74% |
| scale pack，原 return | 8 | 13.2810 / 13.2496 / 13.2534 | **13.2534** | **-5.28%** |
| scale pack，原 return | 4 | 13.4505 / 13.4331 / 13.4293 | 13.4331 | -4.00% |

主要单请求收益来自提高 return 并行度；不能把 8 CTA 组合相对原配置的改善全归于 scatter 融合。同为 8 CTA 时，merged return 比不融合慢约 0.57%。这是每侧一次独立启动、三次请求的有界实验，不宣称置信区间。本轮未重跑公版，历史约 13.25 s 的公版结果不作为本轮配对对照。

七侧 1799-input / 32-output 的短请求输出 SHA 均为 `a2482ce086421acfb922c2559777218332c88b0c6448281f0c6e71cf4b4499ca`。第一次组合实验中，普通卡预热后的 nvidia-smi 快照由 78,016 MiB 降到 76,232 MiB，约少 **1,784 MiB/卡**，与删除 lane-output 缓冲的容量一致；这是快照而非峰值测量。

### Return/reduce 的预就绪本体测量

为排除协议等待，另建合成数据回放：每轮输入和 merged output 准备完成、上一代所有 reduce/ACK 完成，八卡 barrier 后才提交 return；所有 return 完成、再经过八卡 barrier 后才提交 source reduce。Nsight 按 NVTX 与 runtime correlation 选取 native kernel 的 GPU duration，忽略主机同步和间隔，取四次配对回放的后两次。只统计非空 source 的 return；多个 source kernel 并发，以下均值不可跨 source/rank 累加为请求耗时。TMA 传输自身的内存依赖属于数据处理过程。

| 合成负载 | CTA/source | 原 return 本体 | merged return 本体 | 原路径额外 scatter |
|---|---:|---:|---:|---:|
| 单 source 4096 | 2 | 791.4 μs | 1149.5 μs | 15.7 μs |
| 单 source 4096 | 4 | 500.3 μs | 584.9 μs | 15.5 μs |
| 单 source 4096 | 8 | 478.1 μs | 517.7 μs | 15.8 μs |
| 八 source 各 4096 | 2 | 1057.9 μs | 1442.7 μs | 123.7 μs |
| 八 source 各 4096 | 4 | 563.3 μs | 754.5 μs | 123.2 μs |
| 八 source 各 4096 | 8 | 683.9 μs | 634.6 μs | 123.7 μs |

2 CTA 下融合新增的权重计算/索引工作超过了消掉 scatter 的收益；增加 CTA 后明显改善。全 source 场景中，原 return 的 8 CTA 反而比 4 CTA 慢，说明并行度也受到并发带宽竞争约束，不能无限增大。merged 版本寄存器从 174 增至 183，trace 中两者 local-memory 字节均为零，未观察到新增 local-memory 分配；不把退化直接解释为寄存器溢出。

本实验 source reduce 在数据完全就绪后的 native kernel 约为 **472–476 μs**，与 return 的实现和 CTA 选择基本无关。这给出了该合成形状下不含远端到达等待的本体成本；此前服务中“最后 return → 输出”的约 0.4 ms 间隔仍不能直接视作该指标。下一步若继续优化 reduce，应针对其 shared staging、单槽 TMA 写出与 8-slot 展开，不从服务驻留时间倒推纯计算。

预就绪回放的单 source/八 source、2/4/8 CTA 均通过原 return 与 merged return 的逐位对照。完整 FFN 的四开关组合另外覆盖连续多代、单/双槽、空 source、单 destination、两贡献 BF16 归并、容量切换以及每卡 4096 → 2048 的完整形状；大形状使用逐位对照，小形状同时检查独立 FP32 oracle。实测最大 NRMSE 约 0.023624，未发生 allocator retry。保留这些限定，不把短输出或单层验证扩大为完整模型质量评测。

实现、冻结的测试源码、预就绪 profile 分析和逐服务原始记录保存于 [layout-return](../../2026-10-03/layout-return/)。原始 `.nsys-rep` / SQLite 留在 `.runtime-cache/h20/layout-return-20261003/`，路径与 SHA 记录在归档 provenance 中。

### 冻结 AgentX 子集的四侧端到端复核

随后按 fused-8 → unfused-4 → unfused-8 → 原配置的顺序，分别独立重启服务，回放相同 24 条请求、共 1,507,017 输入 token，0.5 req/s、48 s 发送窗口、radix disabled、profiler off：

| 方案 | 含 drain 的 input token/s | 请求 P50 | 请求 P95 | 整批完成时间 |
|---|---:|---:|---:|---:|
| 原配置，2 CTA | 22091.96 | 20.207 s | 33.202 s | 68.216 s |
| scale pack，原 return，4 CTA | 22419.59 | 19.092 s | 31.835 s | 67.219 s |
| scale pack，原 return，8 CTA | **22553.80** | **18.206 s** | **30.992 s** | **66.819 s** |
| scale pack + merged return，8 CTA | 22623.15 | 18.009 s | 30.843 s | 66.614 s |

四侧均 24/24 完成、sender 达标、每 DP 各 3 请求。逐请求身份、body SHA、输入 token、发送计划完全一致；各 DP 的 prefill 计算 token、chunk 和 forward 数也完全一致。未收集逐 expert 的服务路由计数，保持 `ep_workload_verified=false`，不把 DP 计数等同于完整 EP 工作量证明。

推荐先采用 **scale pack + 原 return 8 CTA**：相对本轮原配置，子集 input token/s **+2.09%**、P50 **-9.90%**、P95 **-6.66%**，24/24 条请求更快；对应单请求改善为 **5.28%**。每侧只有一次独立服务启动，属于有界子集结果，不能外推为饱和吞吐、完整 AgentX 或统计置信结论。

同为 8 CTA，merged return 的子集吞吐只高 **0.31%**、P95 只低 **0.48%**，同时单请求慢 **0.57%**。因此其稳定速度收益尚未建立，保留为节省约 1.74 GiB/卡快照占用的实验选项，暂不纳入推荐性能配置，也未合入工程默认路径。直接 return 的代码与数值验证留在实验分支，便于后续针对高并发/显存限制场景复测。

补测关闭 scratch reuse 的单槽、32 代四组合回放也通过逐位和 FP32 oracle 检查，验证 merged output、row map 在常规 allocator/record_stream 路径下的生命周期。16 项相关 CPU 检查通过，Git submodule pins 一致。测试服务和 GPU 检查进程均已结束。

推荐实验配置是在已有 async GEMM / 单槽配置上增加：

```text
SGLANG_DEEPEP_STREAMING_SCALE_PACK=1
EP_STREAMING_COMBINE_RETURN_BLOCKS=8
SGLANG_DEEPEP_STREAMING_MERGED_RETURN=0
```

CLI 对应 `--scale-pack --combine-return-blocks 8`，不传 `--merged-return`。新开关在代码中仍默认关闭。以下命令从已归档原始数据重算，验证注册 artifact SHA；重复 telemetry 无损 gzip，验证时恢复原字节再核对：

```bash
python validation/agentx/2026-10-03/layout-return/analyze_experiment.py NEW_LAYOUT_RETURN_REPORT.json
python validation/agentx/2026-10-03/layout-return/analyze_ready.py \
  .runtime-cache/h20/layout-return-20261003/ready-return.sqlite NEW_READY_REPORT.json
```

## 2026-10-03：进一步优化输入 layout 与 source reduce

本轮完成 reduce CTA、compact slots、direct store、X pack tile 及 direct merged X 的独立消融。实现位于 DeepEP `22a7611` 和 SGLang `4c67794af`，保持 opt-in，未修改工程默认。完整源码版本、原始结果与复算命令见 [reduce-layout 实验报告](../../2026-10-03/reduce-layout/README.md)。

推荐在上一轮 scale pack / 原 return 8 CTA / async GEMM / packed 单槽配置上采用 **source reduce 64 CTA、compact 6 槽、TMA 写出、X pack 32 行**：

- 预就绪、排除远端及主机等待后，八 source 各 4096 的 reduce kernel 从 **473.644 μs 降至 132.514 μs**，约 -72%。主要来自提高并行度；direct global store 未胜过 compact TMA。
- Profiler-off 89K/1-output 单请求从独立基线复测的 **13.252859 s 降至 12.916574 s，-2.54%**。
- 同版本、独立重启的 24 条 AgentX 子集，input token/s 从 **22,622.48 增至 22,827.85，+0.91%**，P95 从 **30.847 s 降至 29.935 s，-2.96%**。

输入直写也已实现：提前发布 counts、快照本代 offsets，各 source copy 直接写 merged X；保留独立 payload-ready、SF pack、原 return 和 ACK/drain。其同版本单请求对照仅改善 **0.15%**，子集相对保留 X pack 高 **0.61%**，但预热后显存快照八卡均减少 **892 MiB/卡**。暂保留为可选显存优化，稳定速度收益未建立。该组合相对本轮原推荐配置的子集吞吐 +1.52%、P95 -4.26%。

CLI 增加 `--combine-reduce-blocks 64 --reduce-compact-slots --x-pack-rows 32`；可选 `--direct-merged-x`，暂不能和 `--merged-return` 同开。所有数值/多代/空 source/容量切换检查通过，direct X 另外覆盖无缓冲池和人为 source 延迟；16 项相关 CPU 检查通过，测试 GPU 进程已退出。每侧一次独立启动，未重跑公版或完整数据集，不作统计置信或完整模型质量声明。


## 2026-10-03：公版调优与独立重启复测

完整结果与复算入口见 [baseline-refresh](../../2026-10-03/baseline-refresh/README.md)。复核历史默认公版→DeepEP 通信调优公版各 5 组配对：89K 延迟中位比改善 1.78%，AgentX 请求延迟几何均值改善 2.09%。本轮另外完成 89K 与 24 请求 AgentX 各 5 组调优公版→当前推荐 AsyncEP 的 AB/BA 独立服务重启，延迟配对中位变化分别为 **-0.82%** 和 **-0.98%**，统一 1% 实用门槛的判定分别为 `INCONCLUSIVE` / `INCONCLUSIVE`。历史与新测分组独立，不将收益相乘当作新的默认公版配对成绩。

AgentX 整批吞吐中位数为调优公版 22,899.25、AsyncEP 22,867.15 input token/s，基本持平；AsyncEP 的 P50 略高、P95 略低，不能概括成全面提速。

本轮没有更改实现或工程默认。固定版本的 DeepEP normal 会自动关闭 decode/prefill CUDA graph，DeepSeek V4 未 enforce 时也会自动关闭 shared-expert fusion；显式 disable 参数没有额外关闭当前组合默认会开启的路径。本实验未覆盖 DeepEP 默认 auto-mode 的 decode。数值探针记录了跨实现与各自重启的非零偏差，不能据性能请求检查宣称完整模型质量通过；显存快照比调优公版多约 6.4–7.7 GiB/卡。

# H20 输入 layout 与 source reduce 实验

本轮在上一轮推荐配置（scale 专用 pack、原 return 8 CTA、async GEMM、packed 单槽）上继续消融。8×H20，DeepSeek-V4-Flash-FP8，TP/DP/EP=8，H=4096、I=2048、256 experts、top-k=6；global chunk=32768，即每 source 4096。GEMM 保持 78 SM，merged return 关闭。

## 实现与测量边界

- Reduce CTA 扩展至 32/64；新增 compact slots，把展开上限设为 `min(ranks, topk)`，本配置从 8 降到 6，仍按原顺序归并。两个贡献的 BF16 add 和更多贡献的 FP32 累加保持不变。
- 增加 reduce direct-store 消融：直接写 global output，省掉 shared staging/TMA store；所有写线程在完成发布前执行 system fence。原 TMA 路径继续保留。
- FP8 X pack 支持 8/16/32/64 行 tile；行条带仅用于微基准，服务候选采用 32 行、单条带。SF 继续使用上一轮专用 pack。
- 输入直写独立开关 `EP_STREAMING_DIRECT_MERGED_X`：dispatch 提前发布本代 counts，GPU prefix kernel 先快照全部 source counts 并建立 merged offsets，然后各 source copy 直接写 merged X。metadata、weights、SF 仍为 lane layout；每个 copy 仍等待自己的 payload，原 ACK/epoch drain 保留。所有 counts 快照完成后才允许 copy ACK，避免 ingress 被下一代覆盖。SGLang 跳过 X pack 和 merged-X scratch 分配。

这些改动均保留为 opt-in 实验，未修改全局默认。输入直写限 Hopper FP8 full-wave，暂不与 merged return 组合。第一阶段 SGLang/DeepEP 为 `907a2c11a` / `bd13248`；直写阶段为 `4c67794af` / `22a7611`。每阶段比较自身同版本对照；完整 commit、overlay 文件 SHA、测量源码及排除的失败尝试见 [provenance.json](provenance.json)。

## 不计协议等待的 reduce 本体

每个 arm 使用新的 generation；全部 return 完成、八卡 barrier 后才 launch reduce。Nsight 仅取 NVTX 对应 native kernel 的 GPU duration，排除前两次 warmup，忽略 host interval；不把不同 rank/CTA 的并发时间累加成请求耗时。TMA 本身的内存完成依赖仍属于数据处理成本。

| 八 source 各 4096 token | CTA | 归并槽 | 写出 | kernel 均值 |
|---|---:|---:|---|---:|
| 原配置 | 16 | 8 | TMA | 473.644 μs |
| 仅加 CTA | 64 | 8 | TMA | 146.269 μs |
| compact | 16 | 6 | TMA | 409.163 μs |
| compact | 32 | 6 | TMA | 223.874 μs |
| compact | 64 | 6 | TMA | **132.514 μs** |
| compact + direct store | 64 | 6 | global | 138.928 μs |

主要收益来自并行度，compact 进一步降低展开成本。64 CTA 的 compact TMA 比原配置减少约 72% 本体时长。compact TMA 使用 161 registers/thread，compact direct store 为 200，原 TMA 为 190；trace 的 local-memory 字节均为零，不能解释成新增 spill。direct store 未证明比 TMA 更快。

微基准覆盖 single/full/ragged、单 destination、两贡献归并、全空输入，全部逐元素一致。结果及每次样本见 [reduce-report.json](checks/reduce-report.json) 和 [reduce-report-c.json](checks/reduce-report-c.json)。原始 Nsight/SQLite 留在 runtime cache，SHA 已登记。

## X pack tile 微基准

独立 uint8 oracle 检查 FP8 payload、padding 和 row map，全部 12 个组合通过。预热 CUDA graph 中每次重复 50 次，五组采样：

| 合成布局 | 原 8 行 | 32 行、单条带 |
|---|---:|---:|
| single | 7.111 μs | 6.837 μs |
| full | 65.245 μs | 62.357 μs |
| ragged | 282.995 μs | 130.043 μs |
| sparse | 3.443 μs | 3.434 μs |

增加行条带能进一步改善部分 ragged 形状，但会让 sparse 生成更多空 CTA，所以服务只测试 32 行、单条带。以上是合成热缓存微基准，不能替代实际服务中的 X pack 耗时。原始样本见 [x-pack.json](checks/x-pack.json)。

## Profiler-off 的 reduce / tile 消融

每侧独立重启服务，89,016 输入 / 1 输出，预热一次、flush cache 后测三次。第一组 baseline 与 CPU 编译重叠，因此在全部编译结束后又独立重启复测，以下以无编译干扰的复测为主要基线：

| 配置 | 中位数 | 相对基线 |
|---|---:|---:|
| reduce 16 CTA、8 槽、X 8 行，复测 | 13.252859 s | — |
| reduce 64 CTA、8 槽、X 8 行 | 12.970682 s | -2.13% |
| reduce 64 CTA、6 槽、X 8 行 | 12.953851 s | -2.26% |
| 上述配置 + reduce direct store | 12.938236 s | -2.37% |
| reduce 64 CTA、6 槽、TMA、X 32 行 | **12.916574 s** | **-2.54%** |

初始 baseline 为 13.248337 s，与干净复测一致。direct store 相对相同 CTA/slots 的差异只有约 0.12%，且微基准更慢，未据此推荐替换 TMA。六侧短请求输出 SHA 一致。本阶段没有重跑公版，不能把历史公版耗时作为新配对基线。

## 输入直写的同版本单请求对照

两侧都采用 compact reduce 64 CTA、TMA 写出、X tile 32；只切换 direct merged X，独立重启，其他测量条件与上节相同：

| 输入路径 | 三次 request latency | 中位数 | 预热后普通卡显存 |
|---|---|---:|---:|
| lane copy + X pack | 12.937472 / 12.893838 / 12.916858 s | 12.916858 s | 78,016 MiB |
| 直接 copy 到 merged X | 12.897328 / 12.867855 / 12.904069 s | 12.897328 s | 77,124 MiB |

单请求仅改善 **0.15%**，尚不足以建立稳定速度收益；显存快照八张卡均减少 **892 MiB**，符合取消一份 merged-X scratch 的容量。快照不是峰值显存。full-wave 合成满载、每 source 4096/top-k 6/H4096 时，省掉的 FP8 X 中间写读逻辑流量为整节点每层 1,536 MiB；这是布局推导，不是硬件带宽计数。SF 和输出 scatter 仍保留。

两侧短请求输出 SHA 一致。89K/1-output 的可见文本在部分运行中为空，普通路径的既有复测也出现此现象；所有样本 usage 都为 89,016/1，延迟统一使用 send-to-stream-end，保留全部样本，不用可见 TTFT 筛选成绩。这不是长请求输出等价或质量通过的证明。

## 冻结 AgentX 子集

三侧使用同一组直写阶段二进制，按 direct → compact64x32 → baseline 的顺序独立重启。相同 24 条请求、1,507,017 输入 token，0.5 req/s、48 s 发送窗口，radix disabled、profiler off，统计包含 drain：

| 配置 | input token/s | 请求 P50 | 请求 P95 | 整批完成时间 |
|---|---:|---:|---:|---:|
| 上轮推荐：reduce 16 CTA、8 槽、X 8 行 | 22,622.48 | 18.014 s | 30.847 s | 66.616 s |
| compact reduce 64 CTA、X 32 行 | 22,827.85 | 17.860 s | 29.935 s | 66.017 s |
| compact reduce 64 CTA、输入直写 | 22,967.43 | 17.409 s | 29.533 s | 65.615 s |

推荐的 compact64x32 相对基线吞吐 **+0.91%**、P50 **-0.85%**、P95 **-2.96%**，18/24 请求更快。输入直写组合相对基线为吞吐 **+1.52%**、P50 **-3.36%**、P95 **-4.26%**，21/24 请求更快。相同 reduce 配置下，直写本身比保留 X pack 的吞吐高 **0.61%**、P95 低 **1.34%**；结合单请求只改善 0.15%，保留为可选显存优化，稳定速度收益仍需更多独立配对验证。

三侧 24/24 完成、sender 达标，每 DP 各 3 请求。逐请求身份、body SHA、输入 token、发送计划，以及各 DP 的 prefill 计算 token、chunk、forward 数完全一致。没有逐 expert 的服务路由计数，`ep_workload_verified=false`。每侧只有一次独立服务启动，不能外推为饱和吞吐、完整 AgentX 或统计置信结论；没有新增服务 GPU trace，纯 kernel 本体结论只来自前述预就绪实验。全量样本、校验和及百分比见 [report.json](report.json)。

## 数值与生命周期验证

Reduce/tile 四组合通过单槽、双槽各 32 代及 full-wave 大形状 8 代检查。输入直写开/关与 X tile 8/32 四组合通过单槽、双槽、无 packed/scratch 池各 32 代，以及每卡 4096 → 2048 的 8 代检查；后者按 int16 view 对 BF16 结果逐位核对。包含不同 source 人为延迟、空 source、路由变化、单 destination、两贡献 BF16 分支和容量切换。全部 allocator retry=0。

小形状同时使用独立 FP32 oracle，输入直写组最大 NRMSE 为 0.023604；大形状仅做新旧路径对照，未运行 dense oracle。短请求与单层验证不代表完整模型质量评测。16 项相关 CPU 检查通过。

## 推荐实验配置

在上一轮 scale pack / return 8 CTA / async GEMM / packed 单槽配置上增加：

```text
EP_STREAMING_COMBINE_REDUCE_BLOCKS=64
EP_STREAMING_REDUCE_COMPACT_SLOTS=1
EP_STREAMING_REDUCE_DIRECT_STORE=0
SGLANG_DEEPEP_STREAMING_X_PACK_ROWS=32
EP_STREAMING_DIRECT_MERGED_X=0
```

CLI 对应 `--combine-reduce-blocks 64 --reduce-compact-slots --x-pack-rows 32`。需要减少显存时可另加 `--direct-merged-x`；不要与 `--merged-return` 组合。未把 direct store 或 direct merged X 作为必开的性能配置，代码默认开关保持原值。

## 复算

```bash
python validation/agentx/2026-10-03/reduce-layout/analyze_experiment.py NEW_REPORT.json
python validation/agentx/2026-10-03/reduce-layout/analyze_reduce.py \
  .runtime-cache/h20/reduce-layout-20261003/measure/reduce-c.sqlite NEW_REDUCE_REPORT.json
```

服务配置与命令保存在各 plan/manifest；单请求、cohort 和 numerical 原始结果随本目录归档。重复 telemetry 无损 gzip，分析时恢复原字节后验证注册 SHA。冻结 measurement-source 仅保存本次使用的 benchmark 源码快照，不把工作区其余 benchmark 改动纳入实现提交。

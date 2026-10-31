# H20 有效行 activation 与 scratch 复用

2026-10-01，实验分支 `feature/h20-active-ffn`。SGLang 提交
`fd0d1e3cfd7f927be879272f644e5421d67f6478`，未合入 `engineering`。

## 实现与生命周期

Hopper FP8、Float32 scale、owner-rank merge、full-wave 路径提供两个默认关闭的开关：

| 开关 | 行为 |
|---|---|
| `SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION=1` | clamp、SwiGLU、FP8 quant 合并为一次有效行 kernel，直接写 Float32 列主序 scale |
| `SGLANG_DEEPEP_STREAMING_HOPPER_SCRATCH_REUSE=1` | 同一 device/shape 的所有 MoE 层共享最多两个 FFN scratch 槽 |

有效行由 GPU 上的 expert psum 决定。kernel 跳过 expert 间对齐空洞和剩余容量，不读取主机 count。计算保留原两段式的 BF16 中间舍入及量化公式；与之前直接在 FP32 中融合的候选不同。无 clamp 配置继续使用原 activation 路径。

池保存 gate/up、rank-merged FP8 输入、输入 scale、BF16 GEMM 输出、lane 返回输入，以及激活 FP8/scale。使用全局持有的 storage 避免反复分配与 allocator `record_stream` 查询。非池 tensor 继续按原规则记录使用流。

busy 槽可被选中，但下一轮的 compute stream 必须先等待上一轮 `epoch_drained`，再进行第一次 pack/写入。新槽首次使用也等待分配所在流的完成事件。旧轮的 source-ready 和全部 lane return 完成后才记录 drain fence。各代使用独立事件，不重置同一个事件。槽池只管理 FFN storage，transport handle 的四代保留、per-lane ACK、generation、release 和 combine 协议保留。

池按固定形状限制两个槽；进程改变 shape 时会有独立池。本轮服务每层形状一致，不是可任意动态换形的通用内存池。worker 按单个主机线程提交 forward。

## GPU 正确性检查

`tools/verify_hopper_active_ffn.py` 在 H20 上覆盖容量 56,320 / 80,896 / 130,048 / 228,352，32 个 expert 的全空、极少行、128 边界与空洞、1536 行、6144 行分布，共 20 组。最后一档使用 `--capacities 228352` 单独执行。输入包含 clamp 边界、全零和近零值。所有有效行的 FP8 原始字节和 Float32 scale 与原两段式逐位一致；padding 保持 sentinel 不变。

另用三个 CUDA stream、24 代延迟读取检查 scratch 复用：实际使用两个槽，包含 21 次未完成时的复用，24 代读数均精确一致。手动 GPU 检查不加入日常 CI；13 项核心 CPU UT 保留。

每卡 2048 对应 130,048 行容量。独立 kernel 中 dense 两段式约 0.718 ms，1536 / 6144 个有效行的新 kernel 约 0.019 / 0.078 ms。该数字不包含 GEMM、transport、调度和整模型开销。

## 同轮端到端结果

每卡 2048 的四组，以及每卡 4096 的两个新开关组合，都使用各三次未采集 profile 的计时，中位数为：

| 每卡 chunk | 旧路径 | 仅有效行 activation | Activation + scratch 池 | 公版 |
|---:|---:|---:|---:|---:|
| 2048 | 19.92 s | 18.65 s | 18.59 s | 14.82 s |
| 4096 | 37.88 s（此前） | 26.52 s | 19.56 s | 13.30 s（此前） |

2048 的四组是本轮对照，source feature 提交相同，只切换开关；公版仍为 `f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb`。4096 的旧路径/公版引用此前相同配置、输入的三次计时，**未作为本轮重新配对的 control**。完整结果、三次原始数值、开关、server command、源提交与输入 SHA256 见 [summary.json](../validation/agentx/2026-10-01/active-ffn/summary.json) 及同目录 `*-results.json`。

2048 的有效行 activation 降低请求耗时 **6.38%**；加池后总降低 **6.68%**。池相对 activation-only 只有 **0.32%** 的差异，三个样本不足以证明独立的延迟收益。预热后的显存快照则从旧路径约 89–92 GiB，降到 activation-only 约 81–84 GiB，再到池约 78–80 GiB；快照含 allocator 缓存，不是活跃 tensor 峰值。

4096 下池有明确的独立收益：activation-only 三次为 **26.523 / 27.287 / 26.484 s**，池为 **19.563 / 19.561 / 19.566 s**，中位数耗时降低 **26.24%**。池组合相对此前旧路径降低 **48.36%**。此轮整段八步 capture，activation-only 仍有 **39 次 cudaMalloc 返回 2、2021 次 cudaFree**；池是 **0 次失败、0 次 cudaFree**，仅 155 次成功 malloc。此前旧路径为 299 次失败、11281 次 free。因此，跳过容量行计算能缓解压力，但在 4096 下仍需复用 FFN storage，才能消除本轮持续分配重试。

在此次固定长输入中，优化后的 2048 仍比 4096 快，且 2048 仍慢于同轮公版 **25.41%**；4096 慢于此前公版 **47.04%**。这些改动修复了已定位的工程问题，尚未取得公版对照的端到端收益，不据此合入 `engineering`。两个新开关默认仍关闭。

## 阶段证据与剩余等待

六份 capture 各有七个共同闭合 forward，全部一个 DP rank 输入，实际 token 数分别为 2048 / 4096；每份匹配 2408 对 W13/W2/combine，共 14,448 对，未出现缺失或负 interval。

2048 的 GPU 累计 activation/quant 从 **30.04 降到 1.13 ms/卡/forward（−96.24%）**，公版为 4.99 ms。Expert GEMM 则基本不变：旧路径 38.19、池 38.14、公版 36.42 ms。池使 CUDA event query 从 9849.64 降到 7458.36 次/卡/forward，仍远多于公版的 1007.50 次。

下表排除首个 chunk，使用后六个 forward 的每层 expert GPU elapsed interval 平均值，单位 ms/卡/forward。这些阶段包含主机提交和跨流等待，不能视作独立 kernel 耗时，也不能相加当作节点关键路径。

| 每卡 chunk / 路径 | W13 前 | W13 | W13→W2 | W2 | W2 后到输出 |
|---|---:|---:|---:|---:|---:|
| 2048 / 公版 | 205.37 | 24.05 | 5.71 | 12.40 | 18.44 |
| 2048 / 旧路径 | 273.80 | 25.10 | 29.78 | 13.05 | 31.11 |
| 2048 / activation-only | 249.75 | 25.10 | 0.94 | 13.03 | 31.84 |
| 2048 / 加 scratch 池 | 261.96 | 25.07 | 0.95 | 13.02 | 31.84 |
| 4096 / activation-only | 781.69 | 37.65 | 8.18 | 19.40 | 193.62 |
| 4096 / 加 scratch 池 | 647.06 | 37.62 | 1.69 | 19.38 | 62.19 |

2048 下 activation 已不再是主要差距；池减少事件与分配，但没有证明减少前后等待。4096 则显著减少分配相关的前后间隙。GPU readiness 的主机轮询、八个 ingress event join、逐 lane return/release、transport 完成等待和 54/78 SM 配额差异仍存在，本轮没有删除这些协议依赖。下一阶段应分别消融主机等待和 return 提交开销，并约束 GPU 提前排队时的 transport generation 数；不能直接删 fence 或无界排队。

五组 feature 的同一 1799-token / 32-output-token 短探针，生成文本 SHA256 全部与旧路径一致。公版该探针的摘要不同，因此这里只证明新开关保留了所测 feature 输出；没有证明 feature 与公版整模型逐位一致，也没有做语义质量评测。尚未重跑 4-trace/91-request 混合子集。

原始六份 Nsight 报告和 SQLite 的路径、大小、SHA256 见 [trace-manifest.json](../validation/agentx/2026-10-01/active-ffn/trace-manifest.json)。20 组 kernel 检查及 scratch 生命周期证据在同目录。六个测试服务已停止，八张 H20 显存回到 0 MiB，原 R1 服务保持停止。

## 复现

同一固定提交按顺序运行三组，每组使用独立 run ID，GPU 空闲后启动，测完自动停止自己的容器：

```bash
python tools/run_chunk_prefill_compare.py --arm asyncep --global-chunk 16384 \
  --ffn-variant baseline --profile trace --repetitions 3 --verify-short-output \
  --asyncep-revision fd0d1e3cfd7f927be879272f644e5421d67f6478 \
  --run-id new-ffn-baseline
# 另两组分别改为 --ffn-variant active / active-pool，并使用新的 run ID。
```

这里显式选择 `trace` 以复现本报告的 Nsight/NVTX 包装条件。P0 工具现默认 `--profile off`；正式无采样成绩应另用新 run ID 运行，不能与本报告的历史计时直接混成配对。

输入是此前 profiling 的同一条 89,016-token AgentX reset prompt，清缓存、生成 1 token，global chunk=16384、DP8 后每卡 2048，dispatch capacity=2048。每组先预热，再计时三次；另有一个固定 32-token 短请求比较输出文本摘要，以及八步 Nsight capture。该测试仅一个 DP rank 有输入；不代表八个 DP 同时满载、完整 AgentX 子集或质量评测。

Nsight 的 GPU 累计时间和每层 elapsed phase 含重叠与主机提交等待，不能相加当作节点关键路径。大型 trace 留在 `.runtime-cache`，小型证据入 Git。

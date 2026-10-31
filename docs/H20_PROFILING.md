# H20 AgentX 性能回退 profiling（2026-10-01）

此次回退集中在 MoE 的 activation/quant、跨流生命周期管理和全 source wave 等待，attention 与 expert GEMM 不是主要退化点。source-lane dispatch 的设计收益没有直接转化为本配置的整模型收益：H20 集成要求 wave=8，失去了分波重叠，同时小 batch decode 承担了按最大 dispatch 容量处理激活的成本。

原 AgentX 子集的吞吐从 **19.03 降至 15.21 output token/s（-20.09%）**，总耗时从 **858.95 增至 1074.92 秒（+25.14%）**。本次 profiling 使用相同模型、输入和输出预算进一步定位，并完成独立 padding 消融。结果保存在 [profiling/summary.json](../validation/agentx/2026-10-01/profiling/summary.json)。

## 对照口径

- 8×H20，DeepSeek-V4-Flash-FP8：43 层、hidden=4096、intermediate=2048、256 experts、top-k=6，EP8 每卡 32 experts。
- 两版均为 TP8/DP8/EP8、MoE TP1、DeepEP normal、DeepGEMM、DSV4 attention、FP8 KV；CUDA graphs 和 shared expert fusion 关闭。最大 dispatch=1024/rank，prefill chunk=8192/global，max running=32/global。
- 公版 SGLang：`f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb`；AsyncEP：`8e5a2d5838ff0cdd5d37f24fd0047c3484f4dcab`。两侧保留相同 Float32 scale 激活修复，Torch `2.11.0+cu130`。完整参数见两份 `*-server-plan.json`。
- 两侧都加 layer NVTX，Nsight Systems `2026.4.1.191` 采 CUDA API/kernel/NVTX。每组预热、两次 capture 外计时、一次 8-forward CUDA capture；另采一次 CPU 调用栈/shape。每轮只运行一个模型服务。
- 固定输入来自已完成的 AgentX 子集；短输入分别为 1799、324、131、1799 token，第四条重复第一条，用于四并发诊断。长输入为 `9ec047...` 的 reset turn 18，共 89,016 token。固定输出 64 token，长 prefill 单独输出 1 token。输入文件 SHA256：`b240ec48f610a859e4e7a27510eda6cdcd8a4afcf9940fd5f8097a5337fe2dc4`。

这里的短测试用于定位，不是新一轮完整语料成绩。两次重复不足以给出稳定置信区间；NVTX 和 Nsight 包装也有开销，应以原 91-request 子集作为端到端成绩。

## 原 91 次请求：新增耗时主要来自 decode

按 `(source_trace_id, source_outer_idx, source_inner_idx)` 配对，输入、输出 token 数一致。

| 逐请求耗时累计 | 公版 | AsyncEP | 增加 |
|---|---:|---:|---:|
| 请求延迟 | 3203.88 s | 4009.93 s | 806.05 s |
| TTFT | 458.55 s | 563.34 s | 104.78 s |
| 完整 decode | 2745.76 s | 3446.80 s | 701.03 s |

**86.97% 的累计请求延迟增量发生在 decode。** TTFT 包含排队和 prefill；这些是并发请求耗时的累计值，不能当作墙钟总耗时的加和拆分。对应原始数据见 [paired-request-attribution.json](../validation/agentx/2026-10-01/profiling/paired-request-attribution.json)。

## 固定输入复现

下表为两次 capture 外计时的平均值；四并发 TPOT 为四条请求的平均值。TPOT 用首末内容 chunk 时间差除以输出 token 数减一。

| 场景 | 公版 | AsyncEP | 延迟增加 |
|---|---:|---:|---:|
| 短输入 B1，TPOT | 187.91 ms | 221.41 ms | 17.83% |
| 短输入 B4，TPOT | 196.51 ms | 253.66 ms | 29.08% |
| 89k 冷 prefill，TTFT | 20.13 s | 24.57 s | 22.04% |
| 89k 上下文 B1 decode，TPOT | 184.08 ms | 252.33 ms | 37.07% |

长上下文 decode 请求也经过完整 prefill；收到首 token 后才打开 CUDA capture，因此其 CUDA trace 是纯 decode。最初尝试先跑同一 prompt 再测，未观察到 cache hit，TTFT 仍约 20 秒；这不能称作命中 KV cache 的测试。公版最初的 `nsys.5` 因此被替换为 `nsys.6`，不参与 decode 统计。没有把 prefill kernel 混入长上下文 decode 对比。

## GPU：主要问题是 activation 按容量处理 padding

以短输入 B4 的纯 decode 段为例，每项是 **每卡每个完整 forward 的累计 GPU kernel 时间**，包含 43 层，取八卡平均；不是关键路径分摊。

| 组件 | 公版 | AsyncEP |
|---|---:|---:|
| Expert GEMM | 2.418 ms | 2.588 ms |
| Expert activation / quant / scale 处理 | 0.635 ms | **18.612 ms** |
| 公版 expert gather/scatter；AsyncEP rank-merge layout/pack/scatter | 0.226 ms | 0.562 ms |
| Attention kernels | 0.784 ms | 0.785 ms |

单请求 decode 也一样：activation/quant 从 0.278 增至 18.584 ms；长上下文 decode 从 0.277 增至 18.589 ms。AsyncEP 这部分成本几乎不随有效 token 数下降。

在 AsyncEP trace 中，`silu_mul_clamp_kernel` 和第二次 `per_token_group_quant_8bit_v2_kernel` 每层的 grid 都是 **80,896 CTA**。CPU shape trace 同时出现 `[80896, 2048]` 的分配。容量来自 [DeepEP elastic/buffer.hpp](../third_party/DeepEP/csrc/elastic/buffer.hpp)：

```text
lane_capacity = align128(1024 × min(6,32) + (32-1) × 127) = 10112
wave_rows     = 8 × lane_capacity                         = 80896
```

B4 decode 全部 rank 合计只有 4 个输入 token、24 条 expert route；单个 expert rank 的有效行不超过 24，但每卡仍对 80,896 行执行 clamp 和 quant。

直接触发点是 [launch_fp8_streaming_moe](../third_party/sglang/python/sglang/srt/layers/moe/deepep_streaming.py)：rank merge 的 GEMM 用 `layout.expert_psum` 跳过无效行，Hopper activation 分支却对整个 `merged_gate_up` 执行 clamp，再对整个 `merged_activation` 量化。即使 GEMM 跳过 padding，后处理仍读取和写入容量范围。

相比之下，layout/pack/scatter 的直接 GPU 开销约 0.56 ms/forward，远小于 activation 的 18.61 ms。不能把所有回退笼统归因于 layout 转换。

## CPU 与同步：小 batch 每层承担大量事件和跨流管理

同一 B4 decode 段的 CUDA API 调用，按每卡每 forward 归一化：

| API | 公版次数 | AsyncEP 次数 |
|---|---:|---:|
| `cudaEventQuery` | 834 | 5976 |
| `cudaEventRecord` | 961 | 6446 |
| `cudaStreamWaitEvent` | 307 | 2715 |
| `cudaEventCreateWithFlags` | 308 | 1770 |
| `cuLaunchKernelEx` | 899 | 2090 |

Nsight 中 `cudaEventQuery` 的累计 API 时间从 2.20 增至 12.06 ms/卡/forward；create、record、wait 和额外 kernel launch 也都增加。API instrumentation 会放大有大量小调用的路径，不能据此直接宣布它们贡献了端到端回退的精确百分比。

Layer NVTX 的主机区间支持退化集中在 MoE：

| CPU 模块区间，八卡平均/forward | 公版 | AsyncEP |
|---|---:|---:|
| `.mlp.experts` | 70.69 ms | **143.34 ms** |
| `.self_attn` | 61.25 ms | 63.62 ms |
| `.mlp.shared_experts` | 20.67 ms | 21.05 ms |

这些是主机模块的 inclusive 区间，包含调用和等待，不是 CPU 自身执行时间，也不能与 GPU kernel 时间相加。

额外 CPU-only trace 对 rank 0 采到了 8 个完整 FFN forward（344 次 layer 调用）：`aten::record_stream` 从样本中的 18,111 次增至 85,277 次；`aten::empty_strided` 从 2582 增至 3825 次。两份 CPU trace 的 DP 请求分配和 prefill/decode 混合可能不同，作为调用栈与分配形状证据使用，不能当严格配对的 CPU 延迟成绩。八卡归一化的 CUDA API 表才是主对照。

代码中对应三处：

1. `_launch_streaming_moe_waves` 为 8 个 lane 创建 ingress-ready、wave-ready、compute-done、returned 事件，并在多个流上为多份大 tensor 调用 `record_stream`。
2. `_iter_ready_cuda_events` 在主机轮询 wave-ready，未就绪时 `time.sleep(0)`；CPU trace 中其 inclusive 时间含实际等待。
3. `_forward_deepep_streaming` 每层检查全局 inflight 生命周期 fence。大 scratch、跨流引用和 event 管理是进一步收敛 allocator 开销的重点。CUDA API 中大量 query 返回成功，不能把所有 query 都算作显式 busy polling。

## 为什么 async FFN 在这里没有拿到预期收益

Hopper FP8/Float32 scale rank merge 明确要求 `wave_size == lanes`，本轮 lanes=8。因此 W13 前要 join 全部 source 的 readiness，不能先启动前四个 lane 的 FFN。

同一 launcher 仍为每个 source 单独执行 return 和 ACK，并默认给 DeepGEMM 留出 24 个通信 SM。相对公版 normal dispatch，小 batch 要支付更多流、事件和通信 kernel 提交成本。这个结构解释了“保留了异步 transport 机制，但此配置没有分波 FFN overlap”，不能把历史 B200/wave4 或 EP4 组件的加速比直接外推到当前 EP8 公版对照。

长 prefill 的 GEMM 本身确实略快：31.0 → 28.3 ms/卡/forward；activation/quant 却从 4.0 → 18.6 ms，又加上 layout 和调度成本，最终 TTFT 反而增加 22.04%。

通信 kernel 的长时驻留包含等待：例如 notify/copy/reduce kernel 可以等待其他 rank 的生产者。多流 kernel 还可能重叠。因此本报告没有把通信 kernel duration 求和当作 NVLink 数据传输耗时，也没有声称某个百分比一定由链路带宽造成。当前证据不能支持“NVLink 变慢”的结论。

## 纯 prefill 仍存在的问题与测试边界

进一步拆分现有长 prefill trace 后，确认取样的前 7 个完整 chunk 都是 **global 1024 token、仅一个 DP rank 有输入**。89k 是整条输入长度，并不代表一次 GEMM 的 batch 大小。原 20.13 → 24.57 秒的结果是单请求 chunked prefill 的 TTFT，不能作为八个 DP rank 同时满载时的 input token/s 成绩。

每个 chunk 共 6144 条 expert route，八个 expert rank 平均有效行数是 768；activation 仍按每卡 80896 行容量处理，平均有效行占比约 0.95%。即使假设八个 DP rank 都各输入 1024 token，平均有效行也只是 6144，约占容量 7.59%。后一项仅是容量计算，没有做饱和 prefill 实测。

当前纯 prefill 的主要差异如下，GPU 时间仍为八卡平均、每个 forward 的累计 kernel 时间：

| 项目 | 公版 | AsyncEP |
|---|---:|---:|
| Expert GEMM | 30.98 ms | 28.27 ms |
| Expert activation/quant | 3.99 ms | 18.60 ms |
| Expert gather/scatter 或 rank-merge layout/pack/scatter | 0.53 ms | 1.62 ms |
| Attention | 2.525 ms | 2.529 ms |
| `cudaEventQuery` 次数/卡/forward | 861 | 7605 |
| Expert persistent GEMM grid | 78 CTA | 54 CTA |

GEMM 节省约 2.72 ms，activation 增加约 14.62 ms，layout 转换增加约 1.09 ms；这些观测支持优化后处理，但不是总延迟的可加和归因。Full-wave 的全部 source 就绪屏障，以及逐 lane return/ACK 的提交成本，在 prefill 中同样存在。

54 CTA 来自默认 `original_deep_gemm_num_sms - 24`，代码注释原本针对 SM100 的 EP8 dispatch 预留 24 SM；该策略也用于当前 H20。它是需要验证的资源配额问题，而非已经证明的回退原因：当前 GEMM 总时间仍略快。应先确认 H20 通信 kernel 的驻留资源和协议进展，再评估配额，不能直接取消预留或假定改成 78 就更快。

内存分配要区分首次扩容和稳态：AsyncEP `cudaMalloc` 只出现在 capture 的第一个 chunk，每卡累计约 85.06 ms；之后六个 chunk 没有 `cudaMalloc`。公版首 chunk 约 4.67 ms，之后六个 chunk 平均约 0.065 ms/卡/chunk。因此前述窗口均值中的 malloc 时间主要是初始 scratch 扩容，不能称为每个 prefill chunk 的固定成本。但后六个 chunk 的 AsyncEP event query 仍约 7550–7581 次/卡，事件管理增量并未消失。

代码还存在一份可避免的 scratch：Hopper rank merge 时，`swiglu_limit` 分支先分配 `[8,10112,2048]` BF16 `down_input`（316 MiB），并将其加入 persistent tensors；实际 wave 分支使用另一份 `merged_activation`，没有消费此 `down_input`。CPU shape trace 每 8 个完整 forward 有 344 次该形状分配，吻合逐层分配。删除这份冗余 buffer 的峰值显存和性能收益尚未实测，不能按 43 层直接累加为峰值显存。

纯 prefill 的验证顺序应是：有效行 activation 与冗余 scratch 清理；固定 buffer/事件复用并检查生命周期；确认通信驻留资源后评估 H20 GEMM 配额与全 wave 等待；最后分别测 1、4、8 个同时 prefill 的 DP rank，在固定 per-rank chunk 下比较 input token/s 和 TTFT。需要保留单 rank 与八 rank 饱和两种成绩，避免把长上下文长度误当作大 batch。

本节只复核既有 trace 和代码，没有启动新的 GPU 测试。逐 chunk 记录和推导见 [prefill-analysis.json](../validation/agentx/2026-10-01/profiling/prefill-analysis.json)。

## Full-wave GEMM 本体与 FFN 时间线的进一步拆分

当前 prefill trace 中，full-wave 的 W13 与 W2 **都没有比公版慢**。解析 demangled kernel 的 N/K/group-count，W13 对应 N=4096、K=4096、groups=32，W2 对应 N=4096、K=2048、groups=32。两侧每卡每 forward 都各有 43 次 W13 和 W2，完整 capture 的每侧 2408 个 layer/rank 对均可匹配，两个 GEMM 位于同一 compute stream。

为排除首次 scratch 扩容，以下表格取后六个完整 prefill chunk，每侧 2064 对，归一化为八卡平均、每个 forward 的 43 层累计值。区间起点是各 expert 层内第一枚 GPU kernel 的开始，终点是该层公版 `combine` 或 AsyncEP `combine_streaming_reduce_impl` 完成；GEMM 本体使用 kernel start/end，其他区间保留真实 GPU elapsed。

| 局部 GPU 时间线阶段 | 公版 | full-wave | 差值 |
|---|---:|---:|---:|
| 第一枚 expert kernel → W13 开始 | 155.40 ms | 176.44 ms | +21.04 ms |
| W13 kernel 执行 | 20.42 ms | 18.53 ms | -1.90 ms |
| W13 结束 → W2 开始 | 4.76 ms | 18.55 ms | +13.79 ms |
| W2 kernel 执行 | 10.56 ms | 9.70 ms | -0.85 ms |
| W2 结束 → 输出 combine/reduce 完成 | 10.42 ms | 18.04 ms | +7.62 ms |
| 上述局部区间合计 | 201.57 ms | 241.26 ms | +39.69 ms |

W13+W2 的 kernel 执行合计从 30.98 降至 28.23 ms，约快 **8.88%**；整个所选 FFN 局部区间仍增加约 39.69 ms。最大增量在 W13 启动之前，随后是两次 GEMM 之间的 activation/quant，再是 W2 后的返回和输出就绪。这比仅看 GEMM 总时间更能解释“矩阵计算略快、服务却变慢”。

这些时间线区间覆盖了等待与主机提交间隙，可以在该定义内加和；它们不是纯通信耗时，也不是整机端到端关键路径。起点之前的 CPU 准备、expert 层之间的间隙、attention 和调度均未包含。不能把 +21.04 ms 全部认定为网络传输或 full-wave barrier 的独立成本。

对应执行顺序如下：

```text
输入量化 / dispatch / 全 lane 就绪 join / rank-merge pack
  → W13
  → clamp + FP8 quant（当前覆盖整个容量）
  → W2
  → scatter / per-lane return + ACK / combine-reduce / 输出就绪
```

Full-wave 的全部就绪 join 影响的是 W13 的启动时间；capacity activation 影响 W13→W2；多流 return、事件 join 与 reduce 影响 W2→输出完成。54 CTA 与公版 78 CTA 是 GEMM 配置差异，但本次并未观测到它造成 GEMM kernel 退化；是否在饱和 prefill 下限制吞吐需要独立验证。

Decode 的 GEMM 累计时间要另看调用数：B4 四个闭合 decode forward 的 W13、W2 公版各 1221 次，full-wave 各 1376 次，合计 GPU 时间为 2.418 → 2.588 ms/卡/forward。公版有 155 个 layer/rank 片段只有 combine，没有 GEMM；DeepGEMM API 对 `m == 0` 直接返回，而 full-wave 使用非零容量 tensor，因此仍提交 psum GEMM。两侧调用数量和实际工作分布不同，不能仅凭这 7% 的总时间增量断言相同有效行 GEMM 的执行效率下降，也不能直接比较这些不等量片段的阶段区间。

拆分结果与 kernel 参数见 [gemm-pipeline-analysis.json](../validation/agentx/2026-10-01/profiling/gemm-pipeline-analysis.json)。用 `python tools/analyze_cuda_trace.py trace.sqlite pipeline.json --expert-pipeline` 可复算；该模式仅针对本轮 H20 DeepSeek-V4 模型与采样口径。本次没有启动新 GPU 测试。

## 独立 padding 消融与数值边界

停掉模型服务、确认 GPU 空闲后，在单张 H20 上使用完全相同的 clamp+FP8 quant 运算；预先准备有效行输入，packing 不纳入计时。每组 5 次预热、5 组×20 次 CUDA-event 计时。

| activation 输入行数 | 中位耗时 |
|---|---:|
| 全容量 80896 | **0.4418 ms** |
| compact 1 | 0.0337 ms |
| compact 6 | 0.0339 ms |
| compact 24 | 0.0325 ms |
| compact 6144 | 0.0351 ms |

所有非空 compact 样本的 FP8 输出和 Float32 scale 与全容量对应有效行**逐位一致**。全容量单层耗时也与模型 trace 的约 `18.6 / 43 = 0.433 ms` 接近，支持无效行处理是实质成本。该消融只验证 activation 的容量成本；省去的 packing、全模型调度和精度影响仍需集成后复测，不能把 13× 的局部比值称作整模型加速。

另外测试了现有 psum masked+fused activation/quant，再复制 Float32 scale 到 TMA 布局：1–24 有效行约 0.012–0.013 ms。但其有效行反量化结果相对两段式 BF16 activation 存在 NRMSE 约 1.09%–1.43% 的差异。融合 kernel 在 FP32 中计算后直接量化，而当前路径先写 BF16。因此它不是已通过逐位等价验证的替换。这里只记录候选的速度和数值边界，模型生产实现未修改。见 [activation-padding-ablation.json](../validation/agentx/2026-10-01/profiling/activation-padding-ablation.json)。

## 参考 eval 的 chunk 复测

保持上述模型、版本、`mem_fraction_static=0.70`、wave=8 和其余参数，复测 global chunk=4096/16384/32768，即 DP8 后每卡 512/2048/4096。参考的是 `/home/o_qinjin/agentx-eval/dsv4-fixed-chunks/REPORT.md`：64,954/75,252-token 冷输入中，每卡 4096 是测过的最快纯 prefill 配置；同一 eval 的混合请求吞吐则以每卡 1024 最好。不能把两种场景的最优值混用。来源文件哈希与原始 sweep 数字见 [eval-reference.json](../validation/agentx/2026-10-01/chunk-prefill/eval-reference.json)。

复用完全相同的 89,016-token AgentX reset prompt，每次清缓存、只生成 1 token，先预热，再计时。1024 是此前两次计时；2048 新测两次，4096 新测三次，随后补测 512 两次。少量样本用于工程定位，没有置信区间。部分单 token 请求没有可见文本，visible TTFT 为 null，因此此表统一采用**一个输出 token 的请求完成时间中位数**，包含调度、prefill 和首 token 生成；保留原始 TTFT 空值。所有计时请求的 API 输入/输出计数均为 89016/1。

| Global chunk | 每卡 chunk | 公版请求完成时间 | Full-wave 请求完成时间 | Full-wave 相对公版 |
|---:|---:|---:|---:|---:|
| 4096 | 512 | 36.01 s | 43.34 s | +20.36% |
| 8192 | 1024 | 20.13 s | 24.57 s | +22.04% |
| 16384 | 2048 | 14.81 s | 20.15 s | +36.02% |
| 32768 | 4096 | 13.30 s | 37.88 s | +184.71% |

扩大到每卡 2048 后，full-wave 自身请求时间降低 **17.99%**，仍慢于相同 chunk 的公版。扩大到 4096 时公版降低 **33.91%**，full-wave 却增加 **54.18%**。在当前配置、输入和测过的四档中，2048 是 full-wave 的较好折中；4096 适合此次公版纯 prefill。尚未证明二者是所有输入/并发/显存配置下的最优值。

补测每卡 512 时，full-wave dispatch 容量也同步设为 512，没有沿用 1024；packed 容量从 80,896 降到 56,320 行。两次请求完成时间为公版 35.647/36.373 秒、full-wave 43.710/42.976 秒，中位数相对每卡 1024 分别增加 **78.87%/76.42%**。完整输入的 prefill chunk 数从约 87 增到 174，而单个 chunk 的 GEMM 和事件/等待成本没有减半。packed 容量仅减少约 30.38%，按整条输入计算，重复处理的容量行反而更多。该解释针对本轮单请求长 prefill，不能据此判断混合请求或 decode 的最优 chunk。

三档新配置各采集两版的八步 CUDA capture，每份保留前七个共同闭合 forward，均实际输入 512/2048/4096 token，**仅一个 DP rank 有输入**；八个 expert rank 都参与。每份完整匹配 2408 对 W13/W2/输出 combine，43 层/卡/forward，六份共 14,448 对。此轮仍不是八个 DP rank 同时满载的测试，也未重跑完整 AgentX 数据集。

GPU kernel 累计时间如下，单位 ms/卡/forward，不能当作可直接相加的节点关键路径时间：

| 每卡 chunk | Expert GEMM 公版 / full-wave | Activation/quant 公版 / full-wave | Full-wave packed 行容量 |
|---:|---:|---:|---:|
| 512 | 27.11 / 22.26 | 3.35 / 12.98 | 56,320 |
| 1024 | 30.98 / 28.27 | 3.99 / 18.60 | 80,896 |
| 2048 | 36.40 / 38.20 | 4.99 / 30.03 | 130,048 |
| 4096 | 47.41 / 57.19 | 6.57 / 53.14 | 228,352 |

大 chunk 下 GEMM 本身开始慢于公版：2048 约 +4.94%，4096 约 +20.63%。两侧仍分别使用 78/54 个 GEMM CTA，tile/layout 也不同；目前没有单独控制 SM 配额的消融，不能只把差异归因于少用 24 个 SM。

4096 的更大问题是**持续显存分配失败与缓存释放/重试**。整份八步 capture 中，公版 cudaMalloc 全部成功；full-wave 有 299 次返回 `2`（本机 CUDA `driver_types.h` 中的 `cudaErrorMemoryAllocation`），同时有 11,281 次 cudaFree。请求最终完成，没有未恢复的模型 OOM 错误。共同闭合的七步中，每卡每步平均 cudaMalloc 185.41 次、242.84 ms，cudaFree 177.14 次、187.39 ms，且后六步仍持续出现，预热并未消除。扩大 dispatch 容量会放大 lane sidecar、merged scratch 和保留多个 generation 的成本；当前实现已经跨过能稳定复用显存的边界。未单独降低 KV 预算做消融，不能从本轮推导更低 `mem_fraction_static` 下仍必然如此。

512 两版的完整 capture 也都没有 cudaMalloc 失败或 cudaFree；full-wave 整份八步 capture 共 551 次成功 malloc，主要集中于首个 chunk。它的 GEMM 比公版约快 17.89%，activation/quant 却约为公版 3.87 倍，GEMM 前后等待仍更多。这档的主要问题是更频繁地重复固定工作，而非 4096 那种显存分配重试。

2048 的完整 capture 没有 cudaMalloc 失败，也没有 cudaFree。首个闭合 chunk 平均每卡 malloc 69.125 次，此后六个 chunk 合计每卡仅 1.5 次、0.98 ms，表现出稳定复用。GPU memory-used 快照包括 allocator 缓存，2048 的快照也可接近卡容量；不能将快照直接解释成 tensor 活跃显存峰值。

进一步排除首 chunk，以后六步的 expert GPU elapsed interval 平均值对照。该值含跨流等待和主机提交间隙，层之间可能重叠，表中合计不是整节点 wall time：

| 每卡 chunk / 公版或 full-wave | W13 前 | W13 | W13→W2 | W2 | W2 后到输出 |
|---|---:|---:|---:|---:|---:|
| 512 / 公版 | 156.02 | 17.81 | 4.05 | 9.21 | 7.99 |
| 512 / full-wave | 178.12 | 14.53 | 12.95 | 7.66 | 22.23 |
| 2048 / 公版 | 202.82 | 24.02 | 5.73 | 12.39 | 19.00 |
| 2048 / full-wave | 272.64 | 25.10 | 29.78 | 13.05 | 30.93 |
| 4096 / 公版 | 387.59 | 31.28 | 7.61 | 16.06 | 36.06 |
| 4096 / full-wave | 943.86 | 37.69 | 355.29 | 19.49 | 364.97 |

2048 的剩余差距仍主要出现在 GEMM 前后等待和 activation；4096 则额外叠加分配重试与大段等待，不能解释为 GEMM 单独变慢，也不能把通信 kernel 长时驻留当成链路带宽下降。

结果与计时记录见 [chunk-prefill/summary.json](../validation/agentx/2026-10-01/chunk-prefill/summary.json)。六组 server command、源提交、CUDA/pipeline 分析均入 Git；大型 trace 留在 `.runtime-cache/h20/agentx-chunk-{16384,32768}/` 与 `.runtime-cache/h20/agentx-chunk-4096-20261001-512/`，路径与 SHA256 见 [trace-manifest.json](../validation/agentx/2026-10-01/chunk-prefill/trace-manifest.json)。4096 full-wave 曾因空 TTFT 导致汇总 median 报错，已从独立持久化的三条计时记录恢复，并保留 recovery note；该组 capture 的客户端详细返回没有保存，CUDA 原始报告保留。新工具已修复此情况。

复跑本报告的诊断流程使用 `tools/run_chunk_prefill_compare.py --arm public|asyncep --global-chunk 4096|16384|32768 --profile trace --run-id new-round-id`，顺序运行两侧，同一对照使用同一个新标识。工具默认生成时间戳作为独立容器/输出目录，避免覆盖旧结果；检查 GPU 空闲、预热、计时、采集八步 trace，并在 finally 停止自己启动的容器。P0 工具现默认 `--profile off`，无采样成绩应另跑并单独记录。AsyncEP 的 dispatch 容量同步设为 512/2048/4096。公版 normal buffer 不使用该 low-latency 容量，因其构造函数无条件限制 <=1024 而保留 1024；两侧的**实际 prefill chunk 相同**，已由 trace 验证，没有修改公版核心源码。

这些复测没有修改核心实现或混合 AgentX 的默认 chunk，也没有合入 engineering。六组服务均已停止，八张 H20 显存回到 0 MiB；13 项 CPU 检查通过。

## 后续改动顺序

1. 先修 Hopper activation 的有效行处理，保留当前 BF16 舍入与 Float32 scale 语义；避免对 80,896 行容量做整段 clamp/quant。decode 的小 batch 可先使用已测过的公版路径作为稳妥基线。
2. 收敛每层跨流 `record_stream`、临时 tensor 和事件管理，保持 generation/ACK 与生命周期正确；不能直接删掉 fence。
3. 分别评估 prefill 和 decode 的 full-wave 调度与通信 SM 配额。需要测新的 overlap 行为，不能只改 wave size 就假定有收益。
4. 用同一个 4-trace/91-request 子集复验端到端成绩和数值/输出质量，获得稳定收益后再合入 `engineering`。

本次只增加 profiling 工具和证据，未修改核心实现，未增加 CI 或 UT。所有本轮 GPU 服务已停止，原 R1 服务保持用户之前要求的停止状态。

## 复跑和原始 trace

[trace-manifest.json](../validation/agentx/2026-10-01/profiling/trace-manifest.json) 记录 10 份 Nsight 原始报告、16 份 CPU trace 的路径、大小和 SHA256。大型原始文件保存在本机 `.runtime-cache/h20/agentx-prof/`，不进入 Git；配对结果、分析 JSON 与报告进入 Git。

两侧 launch 参数保存在 `validation/agentx/2026-10-01/profiling/*-server-plan.json`。重新启动前先确认八卡没有其他任务，使用新的 Nsight 输出目录和容器名，避免覆盖本轮原始证据。

```bash
# 在对应的 Nsight 包装服务已就绪后执行；同一 prompts.json 用于两侧。
/home/o_qinjin/.venvs/agentx/bin/python tools/profile_agentx_cases.py --arm public
/home/o_qinjin/.venvs/agentx/bin/python tools/profile_agentx_cases.py --arm asyncep

# 导出与分析任一 capture。容器内 /cache 对应 .runtime-cache/h20。
nsys export --type sqlite --output trace.sqlite trace.nsys-rep
python tools/analyze_cuda_trace.py trace.sqlite summary.json
python tools/analyze_cuda_trace.py short-b4-cpu-TP-0-DP-0-EP-0.trace.json.gz cpu.json

# 在相同 GPU runtime 下运行独立消融；输出位置可指定。
python tools/profile_activation_padding.py --output activation-padding-ablation.json
```

Nsight 使用 `--capture-range=cudaProfilerApi --capture-range-end=repeat:6:async --trace=cuda,nvtx --sample=none --cpuctxsw=none`。`profile_agentx_cases.py` 通过 `/start_profile` 启动 8-forward 窗口，长 decode 收到首 token 后才启动。若输出目录已有其它 capture，使用 `--capture-offset` 记录正确文件序号；本轮公版有效序号是 2、3、4、6，AsyncEP 是 1、2、3、4。

CPU profile 使用 `/start_profile` 的 `activities=["CPU"]`、`num_steps=8`、`record_shapes=true`、`with_stack=true`，输出到 `/cache/agentx-prof/<arm>/cpu`，再运行同一 short-B4 输入。Nsight 包装下 CUDA CUPTI subscriber 冲突的警告仅出现在 CPU-only PyTorch profiler 初始化时；本轮独立 CUDA trace 已验证包含八卡 kernel 与 API，CPU trace 的 CPU 调用与 shape 也已导出，未用缺失的 PyTorch CUDA activity 作为证据。

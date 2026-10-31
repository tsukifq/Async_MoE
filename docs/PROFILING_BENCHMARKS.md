# AsyncMoE 开发阶段的 Profiler 与 Benchmark 设计

本文定义开发工具的测量边界、采集接口、工作负载、比较规则和实现顺序，供通信、FFN 和服务集成开发使用。建议扩展现有 timeline 与 runner，建立从局部改动到服务收益的可复现验证链。第一阶段优先解决测量可信度、容量放大、提交等待和 buffer 生命周期，随后扩展到负载下的异步收益。

状态：**P0 的记录、单层聚合、离线比较与服务 off/trace 模式已实现；其余为设计目标**。实际命令、统计限制与已实现范围见 [benchmark 使用说明](../benchmarks/README.md)。P0 已完成 CPU 契约与控制流程测试、历史证据复算，新增 GPU runner 已完成一个 H20 EP4 小型 case 的五对 A/A 实测（变化 +0.34%，95% 区间 −0.43%～+1.14%）；合成 CUDA 图已与 Nsight 交叉检查。完整检测能力和实际 MoE 归因资格仍未通过，详见 [测量资格报告](../validation/measurement/2026-10-01/README.md)。设计检查基于 2026-10-01 工作区：外层 `d763267`，分支 `feature/h20-active-ffn`；DeepEP `d76a17b`、DeepGEMM `ce6de02`、SGLang `fd0d1e3`。该分支包含尚未合入 engineering 的 H20 有效行 activation 和 scratch 池；不能把其能力视为主线已支持。

## Benchmark 的两层结构

当前端到端范围收敛为 **DP+EP 的 prefill，使用可变请求到达率**。Decode、其他并行策略和混合 prefill/decode 不在首期范围。以下通用指标中的 TPOT/ITL 属于后续扩展，不是本期验收项。

顶层固定分成 **microbenchmark** 和 **端到端 benchmark**，共享实验记录与配对统计基础，但各自拥有 case、噪声校准、正确性标准和成绩。Profiler 用于解释两层的差异；正式成绩在 profiler off 下采集。

| 层级 | 边界与工作负载 | 指标与验收 |
|---|---|---|
| Microbenchmark | 独立 kernel、通信原语、FFN、完整单个 MoE 层；扫描 token 数、capacity、路由偏斜、EP、dtype；隔离延迟与持续流水分别建 case | 数值/协议正确；延迟分布、显存和有效工作量；各目标 case 的 A/A 噪声与已知增量检测能力通过验证 |
| 端到端 benchmark | 完整模型真实请求；分别覆盖 prefill、decode、混合输入长度和并发/到达率；明确冷暖缓存、输入输出长度、模型与采样配置 | 请求完成率和输出质量；客户端 TTFT、TPOT/ITL、总延迟、输出 tokens/s、SLO 达标吞吐、显存；固定负载下独立配对验证 |

完整 MoE 层仍属于 microbenchmark，不能称为整模型端到端。当前 `tools/bench.py run` 实现 micro 的隔离单层 case；`tools/run_chunk_prefill_compare.py` 实现端到端的单请求冷缓存长 prefill 子集，仅生成一个 token，不能代表 decode 或饱和吞吐。未来的持续流水层测试仍归 micro；并发请求服务测试归端到端。

新 manifest 的不可变 contract 显式记录 `benchmark_level=micro|end_to_end` 和 `benchmark_scope`。禁止跨层级、跨 scope 比较或合并 speedup。优化报告分别回答“局部机制改善多少”和“完整请求受益多少”；某一层未测试时标记未验证。两层验收均需各自的 A/A、正对照及采样扰动检查，不能共享一个未经验证的百分比门槛。

### 首期端到端：DP+EP prefill 到达率曲线

数据集固定使用 **AgentX 的可复现子集**，不运行整个数据集。子集选择面向 prefill 输入长度，而不是输出生成成本：按目标 tokenizer/chat template 展开后的输入 token 数分层，固定 seed 抽取，保留短、中、长请求及其原始来源 ID。默认混合负载按原始长度分布比例抽样；单独的长度分层 case 用于定位差异，不能把等量分桶的成绩称为原始数据集平均性能。具体条数根据长度分布与试跑预算确定，抽样一次后冻结，不在各到达率点重新抽取。

AgentX 多轮请求须使用数据集回放器重建的完整历史上下文（含工具消息），再冻结为独立 prefill 请求；不能把前一请求在本次实验生成的一个 token 当作后续历史。保存 dataset revision/source hash、root/session/turn ID、请求正文 hash、tokenizer/template 版本、实际 token 数、选择规则和 seed。原始 trace 的输出长度与到达延迟不用于本期发压：统一输出一个 token，由独立的到达时间表控制 RPS。该结果标为 **AgentX-derived prefill subset**，不代表完整 AgentX agent 工作流或质量评估。

现有 `tools/select_agentx_subset.py` 按最低输出 token 成本选完整 root trace，适合此前的完整回放节省成本，但不直接作为本期 prefill 抽样规则。复用其来源审计与 manifest 机制，新增输入长度分层的请求子集，不覆盖旧子集。请求正文保留在本地缓存，版本化记录只存必要 ID、hash 和统计。需要重复子集才能覆盖测量时长时，记录重复轮次，并验证 prefix cache 不会将重复请求变成命中负载。

- **拓扑**：固定 DP+EP 和硬件，先使用现有 DP8/EP8 配置。记录实际 attention/MoE 分组、DP-attention 开关以及服务完整参数；不能只根据启动参数中的 TP 名称推断实际并行方式。后续改变 DP/EP 规模时单独建 case，不混入同一 A/B 对照。
- **请求**：固定模型和请求集，按输入 token 长度分别建 case，再加入固定比例的混合长度；输出严格为一个 token。测量包含首 token 采样和返回，因此指标称客户端 TTFT，不冒充纯 GPU prefill 耗时。校验实际输入/输出 token 数和请求完成状态。
- **缓存**：首期测量无 prefix-cache 命中的 prefill，采用明确关闭缓存的配置或经过验证的无复用请求集；保存实际配置和命中证据。服务和 kernel 先预热。并发测量中禁止逐请求 flush 全局缓存，否则会扰动其他请求。
- **到达过程**：采用 open-loop，按预生成时间表发送，不等待上一个请求完成。支持固定间隔与固定 seed 的 Poisson 到达，每个到达率点独立运行；A/B 重放完全相同的请求、顺序和时间表。先从低负载扫描到排队增长或完成率下降，范围由探测实验决定，不预设某个 RPS 适用于所有长度。
- **发生器**：保存计划发送、实际发送、首 token、完成时间及错误；同时报告实际发送至首 token 的 TTFT 与计划发送至首 token 的总等待，并统计发送迟滞。固定并发上限只能作为安全限制，触发时显式标记限流/未发送，不能延后发送后伪称原目标到达率。发生器跟不上时该点不得用于容量结论。
- **DP 覆盖**：沿用固定的生产请求分配策略，记录每个 DP rank 的请求数、prefill token 数、排队/活跃情况，以及各 EP rank 的工作量。低到达率允许部分 DP 空闲；高负载点必须验证多个 DP 实际参与。缺少 rank 观测时标为未验证，不能把串行单请求结果称为饱和 DP+EP 性能。
- **窗口**：固定预热、发压时长、请求超时和最终 drain 时限。所有计划在发压窗口内到达的请求均保留，包括窗口结束后完成、失败或未发送的请求；另报 drain 时长、尾部未完成数和积压趋势。稳定窗口吞吐与整个 cohort 含 drain 的吞吐分别报告，不能把无限 drain 隐藏在成绩之外。
- **报告**：横轴目标/实际 RPS，并同时给输入 tokens/s；纵轴 TTFT p50/p95/p99、完成吞吐、错误/超时率、积压和显存。通过点须满足预先设定的 TTFT SLO、完成率目标、发生器迟滞预算且无持续积压；SLO 未指定时只输出曲线，不宣布 SLO 容量。样本不足不以 p99 作资格结论。
- **比较**：每个到达率点独立做服务重启配对、交替 AB/BA；同一到达率比较 TTFT/完成率，同一 SLO 比较可持续容量。正式实验 profiler off，归因另采样。两臂不能各选不同到达率后直接比较延迟。

现有 `run_chunk_prefill_compare.py` 是 DP+EP 下的串行单请求诊断基线，不是上述 open-loop runner。实现顺序为：可重放请求/到达时间表、异步发压与完整请求记录、DP 覆盖观测、到达率扫描和配对报告；不扩展模型功能。

## 现有基础与缺口

| 现有入口 | 可复用能力 | 需要补齐的边界 |
|---|---|---|
| [`profiler/moe_timeline.py`](../profiler/moe_timeline.py) | staged/streaming 公共 schema、CUDA event、事件来源、时钟校准、有界后台队列、逐 rank JSONL | 独立的 rank 内采集模式、完整窗口关闭协议、丢失计数、明确的耗时语义和开销资格 |
| [`deepep_streaming.py`](../third_party/sglang/python/sglang/srt/layers/moe/deepep_streaming.py) | lane/wave compute、return、source output 事件；有效行和容量元数据 | compute 区间细分；readiness 与开始消费分离；source-ready、ACK 和 drain 分离；共享 wave 不重复计时 |
| [`fp8_streaming_layer_smoke.py`](../benchmarks/async_deepep/fp8_streaming_layer_smoke.py) | 完整 dispatch→FFN→reduce、随机 FP8 权重、dense oracle、逐 rank/代原始时间；P0 新增同代 rank 聚合 | 旧 p50/p90 继续保留 pooled 口径；每代做输出同步、checksum、drain 和设备同步，只能解释为隔离单层测量；尚无持续流水模式 |
| [`analyze_cuda_trace.py`](../tools/analyze_cuda_trace.py) | CUDA API、kernel、CPU 模块和 expert pipeline 分析 | 固定八 rank，以总 token≤32 推断 decode，GEMM 分类绑定 DSV4/H20 形状；缺少显式 step/stage 和跨 rank 对齐校验 |
| [`profile_agentx_cases.py`](../tools/profile_agentx_cases.py)、[`run_chunk_prefill_compare.py`](../tools/run_chunk_prefill_compare.py) | 固定输入、预热、短 capture、源版本记录；chunk runner 的 P0 新增 off/trace 与统一 manifest | 地址和样本位置硬编码；配对执行顺序仍由调用者安排，自动化调度留待后续 |
| `tools/check.py`、`tools/check_layout.py`、`tools/verify_hopper_active_ffn.py` | 核心协议 CPU 检查、实际 layout kernel、有效行与 scratch fence 验证 | 让正确性结果关联到同一配置和源码版本；历史证据与新跑结果分开 |

[既有 H20 分析](H20_PROFILING.md)已说明 kernel 累计时间、CPU inclusive 区间和请求墙钟不能相加。[有效行优化记录](H20_ACTIVE_FFN.md)进一步显示：2048 chunk 的 activation 已显著降低，但前后等待仍存在；4096 chunk 的 scratch 复用减少了分配重试。因此开发报告必须同时呈现计算、等待、分配与服务结果。

## 每次实验必须回答的问题

1. 改动是否保持数值、generation、ACK、输出依赖和 epoch drain 正确？
2. 相同输入下，source 何时可消费输出，buffer 何时可安全复用，持续运行吞吐是否改善？
3. 差异来自有效计算、padding、通信等待、host 提交、wave join，还是内存压力？证据分辨率是否足以区分？
4. 哪些 token 分布、路由偏斜、到达顺序和容量配置受益或退化？
5. 在关闭 profiler 的服务中，TTFT、TPOT、吞吐和内存是否仍改善？

前四项支撑开发诊断；第五项决定能否声称服务收益。CPU 时序模型只能验证协议假设，不能提供真实 GPU 加速比。

## Profiler 的采集模式

将采集强度与内容粒度分开：`mode=off|counters|timeline|trace`，`detail=summary|component|lane`。保留现有 `arrival/full` 的兼容映射。硬件计数器作为独立诊断任务，不与正常运行成绩混用。

| 模式 | 采集内容 | 实现约束与用途 |
|---|---|---|
| `off` | benchmark 外层边界计时、运行前后环境与内存快照 | runtime 内不创建 profiling event、不复制元数据、不启动 collector；正式成绩默认使用此模式 |
| `counters` | host 已知的 token、容量、wave、提交数、池命中与配置 | 初始化缓存开关；计数缓存到窗口末尾；GPU 才知道的有效行/路由直方图在该模式标为 unavailable，避免 `.item()`/D2H |
| `timeline` | 选定 step/layer 的 CUDA event、host 区间，按需采样 lane 元数据 | 首先支持单 device 相对时间；预留有限 event/metadata slot，后台收集；不在 forward 中同步或写日志 |
| `trace` | 短窗口 NVTX + Nsight Systems；单独的 PyTorch shape/stack capture | 仅用于解释已发现的差异；固定窗口、rank 集合和 stage；不从 capture 运行取正式延迟 |

建议初始开销预算：同样的未采样运行相比新开关关闭路径，目标额外开销≤1%；`counters`≤1%；默认采样率下 `timeline`≤3%。这些是待实测的工程目标，报告须同时给出绝对时间和区间；无法分辨 1% 差异时标为不确定。分别校准小 batch decode、prefill 和容量压力场景，不能只在大 GEMM 下测开销。`trace` 不设低开销保证。

Nsight 支持按 CUDA Profiler API/NVTX 限定窗口，适合这种阶段采集。[Nsight Systems 文档](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#focused-profiling) PyTorch 的 shape/stack 采集会增加开销，shape 记录还会暂时持有 tensor 引用，所以内存和调用栈诊断应单独运行。[PyTorch profiler 文档](https://docs.pytorch.org/docs/stable/profiler)

### 事件身份与来源

每条记录至少携带 `run_id, case_id, arm, repeat_id, node_id, pid, device_uuid, ep_group_id, rank, step_id, layer_id, generation`。work item 再携带 `source_rank, owner_rank, wave_id, compute_group_id`。generation 需限定在 buffer/EP group 实例内，不能作为全服务唯一键。

由 scheduler/forward context 显式提供 `stage=prefill|decode|mixed|idle`、每个 DP rank 的输入 token、prefill/decode token 数、有效 request 数和 cache hit 计数。同一 EP forward 的不同 DP rank 可以处于不同 stage；同时保存 rank 局部 stage 和集合级 stage。跨 rank 对齐使用 scheduler 的共同 step 标识或经验证的 EP collective 序号，不能简单匹配第 N 条记录。

每个时间点携带 `clock_domain, stream_id, timestamp, provenance, precision`。`precision` 区分直接观测、proxy、估计和缺失；未采到的事件用 null 和原因表示。

| 事件 | 语义与接入位置 |
|---|---|
| `host.layer_enter/exit`、`host.submit_begin/end` | Python 调用边界；进一步标记 ready 轮询与分配阶段。`submit` 可以包含等待，不能命名为纯 CPU 算力开销 |
| `gpu.layer_entry`、`gpu.dispatch_input_ready` | 调用流起点、通信流完成输入依赖；保留现有事件来源 |
| `gpu.lane_ready_observed`、`gpu.wave_ready_observed` | doorbell wait 后、wave join 后的流上观测；受 stream 排队影响，属于 readiness proxy |
| `gpu.pack_begin/end`、`gpu.w13_begin/end`、`gpu.activation_begin/end`、`gpu.w2_begin/end`、`gpu.scatter_begin/end` | 在实际运行这些操作的 stream 上记录；一个 wave 只记录一份 compute，由 lanes 引用 |
| `gpu.return_begin/end`、`gpu.source_output_ready` | return 的局部区间和 source reduce 完成；输出可消费不等于所有 transport storage 可复用 |
| `gpu.epoch_drained`、`gpu.scratch_reuse_begin/end` | 安全复用 fence 与下一次写入前等待；遵循实际所有权，分别记录 FFN scratch 与 transport credit |
| `protocol.ack_observed`、`protocol.generation_acquired` | 仅在已有观测点或专项 instrumentation 中记录；缺失时不可用 return-end 代替远端 ACK |

当前 `gemm_start` 包围的是 wave/lane compute 入口，可能包含 layout/pack 和 activation；新 reader 映射为 `compute_envelope_start`，只有实际 W13 kernel/事件才映射为 `w13_begin`。现有实现已把 consumer-start 标为 proxy，应保留这个区分。精确的 publication 时间需专项设备 instrumentation；不为了默认采样给通信 kernel 增加逐 token 原子操作。

### 耗时和重叠的计算契约

| 指标 | 计算与限制 |
|---|---|
| `source_output_latency_ms` | 同 device 的 output-ready event 减 layer-entry event；是 rank 局部端到端区间，包含依赖和提交空隙 |
| `drain_after_output_ms` | 同 device 的 epoch-drained 减 output-ready；单独揭示延迟复用成本，不加回 source latency |
| `pre_w13_elapsed_ms`、`post_w2_elapsed_ms` | layer-entry→W13-start、W2-end→source-ready；为待解释区间，不能直接命名为通信时间 |
| `stage_envelope_ms` | 一个阶段最早开始到最后完成；含空隙与等待 |
| `kernel_sum_ms` | 所属 kernel duration 之和；共享 wave 按 compute-group 去重；可因并行大于墙钟 |
| `kernel_union_ms` | 同 device/同时间窗口内相关 kernel 区间的并集长度；不等于 SM 有效利用率 |
| `resident_overlap_ms` | 通信类和 compute 类 kernel 区间并集的交集长度；附分母 `compute_union_ms`，不可把轮询 kernel 驻留称作有效数据传输 |
| `observed_wave_join_delay_ms` | 最早到达 lane 的 ready-observed→wave-ready-observed；包含等待晚 lane 的效应，proxy 不能拆出精确传输和调度贡献 |
| `host_poll_ms`、`poll_query_count` | 分别记录 inclusive 墙钟与调用数；CPU on-CPU 时间需要独立采样，不能用两者替代 |

保留 v1 `critical_path_ms` 供旧 reader 使用，新报告命名为 rank 局部 output latency。只有依赖边和时钟资格齐全时，才发布跨 rank 的 observed dependency path；不从 kernel duration 加和推导“节点关键路径”。单 device CUDA event 无需跨 rank 校准；设备间禁止相减各自的 event 时间。需要跨 rank readiness 先后关系时才启用现有 host anchor，保存误差区间、校准 ID、事件距 anchor 的时间；区间重叠时顺序未知，跨主机未经校准不排序。

真实异步收益由配对 benchmark 验证。即使 timeline 中存在 overlap，也可能因资源争用没有输出延迟或吞吐收益。Nsight Compute 的硬件计数采集另跑孤立 kernel，默认不对含持久等待 kernel 的整条流水进行 replay；其采集开销会影响 host/CUDA event 测得的 workload duration。[Nsight Compute 文档](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

### 工作量与内存指标

每个 case 保存 `tokens_by_rank`、有效 route 行数、非空 expert 数、expert 行数分布、`active_span_rows`、alignment holes、allocated capacity 和 activation 实际处理行数。分别给出 `useful_rows/capacity_rows` 与 `processed_rows/useful_rows`；全空时后一比率为 null，同时保留绝对行数。capacity 和有效 token 数必须是两个独立自变量。

内存区分 allocated、reserved、测量窗口 peak、scratch pool live bytes、pool slot 数、allocator retry/OOM、runtime CUDA allocation API 次数。warmup 后重置 peak，cold/setup 峰值另外保存。池需报告 shape 数与总字节上界：当前每 shape 两槽不等于整个进程有固定内存上界。

只有有可靠来源时才报告 physical bytes 和链路带宽。逻辑 payload 字节、跨 rank 复制字节与硬件链路计数分列，包含 dtype/scale/metadata、local/remote 和多目标复制口径；有效 route 字节不能直接充当 NVLink 实际流量。

### 采样窗口与资源生命周期

由共同的 step/layer 选择规则决定采样集合，不能各 rank 随机采样后声称是同一次 EP 调用。默认先覆盖首层、中间层、末层及固定步长样本，密集 lane 采样只在诊断窗口开启。

复用现有有界 collector，新增窗口级 `selected, emitted, dropped, failed, pending`。达到预算时跳过样本并累计计数；丢样不使服务失败，但该窗口不能用于要求完整 rank 集合的计算。关闭窗口时停止提交，在 forward 外等待有限时间、flush，再核对预期身份集合与重复记录；超时保留 incomplete 状态。

event/metadata slot 必须在 GPU 完成且 collector 消费完成后才能复用。不能通过重录仍被引用的 event 节省创建开销。当前 collector 在后台同步、校准并暂留 closure，这仍可能争用 GIL、显存与 GPU；要报告 event 数、D2H 字节、queue delay、serialization/write 时间以及保留资源字节。后台收集不自动意味着低扰动。

## Benchmark 的四个层次

| 层次 | 输入和边界 | 主要输出 | 运行时机 |
|---|---|---|---|
| Kernel | 固定张量、route/expert layout；pack、W13、activation/quant、W2、scatter 单独或完整 FFN | kernel latency、有效工作量、容量、误差、scratch bytes | 修改计算/layout 后；目标为分钟级反馈 |
| MoE layer | 真实 DeepEP dispatch→FFN→source reduce，固定各 rank 输入 | 逐 rank/代 output latency、同代最慢 rank、host submit、drain、memory | 修改通信、FFN 或集成后；目标为十分钟级小集合 |
| Pipeline | 同一真实协议的多代提交、不同 source 到达时刻、有界 inflight | source completion、持续吞吐、credit/reuse wait、generation 正确性 | 修改调度、ACK、fence、pool 后 |
| Service | 固定模型与请求 manifest，显式 cache/arrival/concurrency | TTFT、TPOT、E2E latency、input/output token/s、错误/超时、内存 | 有希望的候选或集成变更后；先短探针，再固定子集 |

以上时间是开发预算目标，具体由机器实测确定，超时必须保留部分结果并标为 incomplete。每层都支持 `check → measure → diagnose`：先独立完成正确性，再关闭 profiler 测量，需要解释差异时重放同一 case 采样。

### 隔离延迟和持续运行分开

`isolated` 保留现有 smoke 的逐代完成与 drain，测单层边界。oracle、checksum 和保存输出均在计时边界外；其同步改变后续调度，因此此模式不用于证明跨代流水收益。warmup 要覆盖通信、JIT、实际 tensor shape 和 pool，保存每次 warmup 数据，达不到预设稳定条件则终止为 unstable，不能事后删除慢样本。

`steady_state` 使用独立 runner。准备输入后执行一次窗口边界协调，按 generation credit 和 scratch fence 有界提交，窗口内部不做全局 barrier、逐代 device synchronize、D2H、checksum 或日志。保留源码要求的 source-ready、ACK 与 drain。窗口末尾等待结果和 drain，再读回输出、时间和计数；每代使用不同输入/路由或 sentinel，避免 stale output 恰好通过校验。先验证 inflight=1，再测协议实际支持的 2/4 等窗口；不支持的配置直接标为 unsupported。

窗口至少分为启动、稳态、尾部 drain；报告含尾部的有限窗口吞吐，只有在预先定义的稳定窗口中才另报 steady-state 吞吐。计数分母必须匹配：输入 token 只按 source 计一次，不能再乘 top-k 或 EP size。控制进程测得的整体 makespan包含开始/完成通知开销，明确标记为 coordinator wall time；逐 rank CUDA 窗口时间另列，不能冒充精确跨设备 makespan。

### 最小固定工作负载

先固定下列 case 家族，通过成对切换一个因素定位问题，避免默认运行所有参数的笛卡尔积。H20 优先采用 DSV4 FP8/Float32 scale 的 H=4096、I=2048、experts=256、top-k=6；B200 MXFP4 使用单独 profile 和能力检查，不跨架构套用门槛。

| Case 家族 | 固定或扫描变量 | 想暴露的问题 |
|---|---|---|
| `sparse_decode` | EP8 的 global B1/B4/B32；记录实际 `tokens_by_rank`；固定 capacity=1024 | 小有效行下的事件、提交、空 lane 和 padding 固定成本 |
| `capacity_only` | 固定 token/route/权重，capacity=1024/2048/4096；另在固定容量下扫描有效 token | activation 按容量执行、scratch 放大、allocator retry |
| `single_source_prefill` | 一 source 有 512/1024/2048/4096 token，其余为 0 | 重现现有单 DP 活跃的 chunk 路径，区分配置 chunk 与实际 token |
| `balanced_prefill` | EP4/EP8 各 source 均有 256/512/1024 token | 与单 source 不同的满载路由和 rank merge 收益 |
| `routing_skew` | 均匀、单 destination、单 owner 热点、多 expert 偏斜；固定种子 | destination tail、空 lane completion、owner GEMM 不均衡 |
| `arrival_skew` | 一 source 晚到；延迟取孤立 layer 时间的 0/0.25/1/2 倍 | early compute、full-wave join、慢 source 对快 source 的影响 |
| `reuse_pressure` | inflight=1 和已支持的更大窗口；短→长→短、shape 交替 | generation 越代、未完成复用、pool 总容量、排队和 drain |

这是新增 runner 的配置目标。当前 smoke 只支持 EP4/EP8、各 rank 相同且正数 token、两种路由；异构/零 token case 必须先完成 adapter 和正确性资格。对 full-wave 限制、dtype/scale、wave 必须整除 lane 数等限制做显式 capability validation；禁止静默回退成别的 backend 然后继续比较。

arrival injection 在 producer 的输入依赖前独立控制，不在 benchmark 主线程插入 `sleep` 来声称模拟 GPU overlap。记录实际观测到的到达分布；若用设备延迟 kernel，要单列其 SM 占用和干扰，用无注入 control 校准。host 提交抖动另设 case，不与 GPU producer skew 混为一类。

数值/协议边界增加全空 owner、部分空 source、127/128/129 行、极端路由和跨代不同输入。GPU 正确性至少覆盖：随机权重、与独立 FP8/dense oracle 的误差、布局逐元素对照、padding sentinel、source-ready 输出依赖、stale/future generation、延迟 reader 下的 ACK/drain/复用。容差沿用各 backend 已验证的数值契约；checksum 只是完整性辅助，不能替代逐元素检查。

### 服务测试从固定探针扩展

先保留现有 short B1/B4、89k cold prefill、long-context decode，并增加一次足以让多个 DP rank 实际活跃的并发 prefill 探针。短输入、长输入和 cache 状态均来自固定 manifest；不能从设置了并发数推断八个 DP 都满载。

每个请求记录发送、首个非空内容、最后内容、流结束、input/output token 数、完成状态和 request ID。TTFT 是发送到首个内容；TPOT 仅在 output tokens>1 时计算，并说明 SSE chunk 可能不等于单 token，chunk interval 不能直接命名为 token ITL。prefill/decode/mixed 按 server 元数据分类，完整请求延迟不按这类分类拆加。额外保存 queue/prefill 时间的服务端观测，才能解释 TTFT。

关闭 profiler 的正式运行直接启动服务，不套 Nsight launcher，也不启用 layer NVTX；chunk runner 的 P0 已实现这一模式。另开相同配置的诊断运行，用共同、闭合的 forward 窗口采样；cold cache、warm cache、JIT warmup 分开。P0 前的脚本及当前 `trace` 模式在 capture 外计时仍运行于 Nsight/NVTX 包装下，历史结果保留原口径，不追溯改名为完全无 profiler 成绩。

短探针过关后重跑既有 4-trace/91-request AgentX 子集，保存所有请求及失败。AgentX 会话存在依赖，不把 turn 当作独立重复。进一步测试吞吐时区分固定并发 closed-loop 与固定到达率 open-loop；后者记录计划发送时间、实际发送延迟、排队和超时，防止负载生成器限速掩盖拥塞。大规模语料和负载曲线留到这一层结果稳定后运行。

## 对照和统计规则

### 对照臂的含义

| 对照 | 允许变化 | 回答的问题 |
|---|---|---|
| 同源码 feature off/on | 一个优化开关，或明确预注册的一组改动 | 这个改动本身是否有效 |
| streaming 与同 backend 的 sync control | 调度方式；数值路径、容量、SM 配额尽量匹配 | 异步调度是否抵偿自身开销 |
| rank-merge off/on、不同 wave | layout/GEMM 分组及声明的必要参数 | batching 与计算粒度的代价；不能把收益全称为 overlap |
| 当前候选与固定公版 SGLang | 明确的版本/实现差异，统一模型和请求 | 对用户实际使用是否有净收益 |

公版若不使用某个 capacity 参数，manifest 标为 unused，不假装两边 buffer 相同。显式记录 compute/comm SM 预算、TP/DP/EP、graphs、shared-expert fusion、精度、quant scale 和 cache 配置。机制实验先匹配这些参数；产品配置若有意不同则另命名对照，报告全部差异。保留当前历史对照中的 graphs-off 设置，后续独立验证各自部署配置的 graphs-on，不混成一个结论。

2048 下建议先复现 baseline→active→active-pool 的配对比较；4096 用于 allocator 压力。之后针对 ready 轮询、wave join、逐 lane return 分别消融，同时验证 generation/ACK/drain。多个改动累计比较可用于选候选，独立归因仍需单因素对照。

### 多 rank 聚合与独立重复

单层以 `(repeat_id, iteration/generation)` 组成配对集合。先检查预期 EP ranks 齐全、没有重复，再计算 `max_rank_local_latency = max_r(latency_r)`，随后对各代取 p50/p95。报告每 rank 分布、最慢 rank 身份与旧的 pooled-rank p50；后者仅作为旧格式诊断字段。起点未完全同步时，max local latency 仍不是跨 rank 全局 span，报告必须保留这个名称和限制。

rank、layer 和 generation 属于同一次运行内的相关观测，不作为独立实验次数。主比较以独立进程/服务重启后的配对 block 为单位，固定工作负载种子，采用平衡的 AB/BA 顺序；每个 arm 独立完成同样的 warmup。ABBA 也可作为一个 block，但四次运行不能自动算成四个独立 A/B 配对。

建议开发探索从至少 5 个配对 block 开始，预算允许时做 10–20 个；这是起始预算，不保证统计功效。预先选择主指标与 case 集合，报告每个 block 的 latency ratio `B/A`、中位变化和对 block 重采样的 95% bootstrap 区间。样本太少时只给原始值和探索性判断。p99 只在样本量与独立性足够的服务实验中展示，并附样本数；默认小套件不设 p99 gate。

慢样本、OOM、超时和 profiler drop 不删除。外部进程干扰、GPU 频率/温度变化、构建失败等按预定义规则标为 invalid/incomplete，保留原始失败并重跑整个配对 block。记录 GPU 型号/UUID、拓扑、驱动/CUDA/Torch、时钟/功耗设置与采样快照；不在 runner 中擅自改变共享机器的全局时钟配置。

### 开发回归判定

正确性失败为 `FAIL`；不支持的 shape/backend 为 `UNSUPPORTED`；缺 rank、manifest 不兼容、capture 丢失为 `INVALID`；重复不足或区间无法区分为 `INCONCLUSIVE`。性能判定独立保存，不复用正确性 PASS。

先通过 A/A 重复估计每个 case 的噪声，再设置工程阈值。初始可用 3% latency 退化作为需要调查的目标阈值；只有配对 ratio 的区间下界仍高于 1.03 才标 `REGRESSION`，上界低于 0.97 才标明显 `IMPROVEMENT`。其他结果按区间是否落入预设容忍带区分 `WITHIN_TOLERANCE` 和 `INCONCLUSIVE`，不把“未检出差异”写成“证明没有回退”。阈值需要按噪声和绝对时间修订，吞吐指标方向相反。

OOM、allocator retry 和 memory budget 单独判定；一次实质内存回退不能被多个快 kernel 的平均加速掩盖。开发报告逐 case 展示，不能只保留几何平均成绩。profiler overhead 的资格也使用同样的配对和失败记录规则。

## 文件结构与接口

建议使用 JSON manifest/JSONL 原始样本，第一阶段依赖标准库完成校验和统计，GPU/backend import 放在执行 adapter。大型 trace、tensor 和日志继续留在 `.runtime-cache/`；`validation/` 只接纳经检查的小型证据和 hashes。

```text
profiler/
  moe_timeline.py             复用采集原语和 v1 reader
  schema.py                  v2 身份、clock、provenance 和完整性契约
  analyze.py                 离线窗口检查与指标计算
benchmarks/
  cases/                     小型固定 JSON case 集合
  common/                    manifest、采样、统计、comparison
  async_deepep/              现有 smoke 与新增 layer/pipeline adapter
tools/
  bench.py                   统一入口，调用已有 runner
.runtime-cache/bench/<run>/
  manifest.json              解析后的配置、命令、版本、输入 hash
  samples.jsonl              所有 warmup/measurement/failure 原始记录
  profile/rank-*.jsonl        可选采样
  summary.json               指标、样本数、完整性、置信区间
  comparison.json            配对关系、配置差异、逐 case 判定
```

manifest 必需信息：schema version、run/arm/repeat/case、外层与三个 submodule 的实际 SHA、tracked/untracked 改动摘要及源码快照定位、构建产物或容器 digest、依赖与设备信息、解析后的相关环境开关、输入/路由/权重 seed 和 hash、完整 shape、warmup/measurement/timeout 策略、profiler 模式与预算。开发模式允许 dirty tree，但记录可复现的 diff 和涉及文件 hashes；正式资格默认要求固定源码。只采集影响实验的环境变量，避免转储整个进程环境。

版本/优化开关差异必须落在比较声明的 allowlist 内；dtype、输入、计时边界、case 定义或硬件不一致时拒绝直接给 speedup。历史 v1 数据通过 reader 显式保留 `rank_pooled` 与旧分位数定义，不能悄悄按新统计口径覆盖。

以下是完整方案的**目标 CLI**。P0 已有 `validate/run/analyze/compare`，实际必需参数见使用说明；`--profile timeline` 等 P1 参数尚不支持：

```bash
python tools/bench.py validate --suite dev-h20
python tools/bench.py run --suite dev-h20 --arm candidate --profile off
python tools/bench.py compare --baseline <run-dir> --candidate <run-dir>
python tools/bench.py run --case sparse_decode_b4 --profile timeline --steps 8
python tools/bench.py analyze --run <run-dir>
```

`validate` 只展开配置和能力检查；`run` 默认禁止覆盖已有 run ID，输出每阶段状态，超时只清理自己启动的进程/服务。服务 adapter 复用已有 owner 标记。`analyze/compare` 不需要 CUDA/模型即可重新生成报告。

第一版报告用终端表格与 JSON 足够：每行一个 case，依次显示 correct/complete、baseline/candidate、变化区间、逐 rank tail、peak memory、allocator retry 和指向诊断样本的链接。需要时间线时导出 Chrome/Perfetto 或使用 Nsight，暂不开发专用 dashboard。

## 实现顺序和验收

| 阶段 | 实现范围 | 验收条件 |
|---|---|---|
| P0 测量基础 | 公共 manifest/reader/compare；smoke 新增同代 rank 聚合；服务 runner 增加真正 off 与可选 capture | CPU 上可重算旧证据；缺 rank、重复 generation、配置不匹配会拒绝比较；保留旧输出；一条配对 GPU case 可追溯 |
| P1 当前瓶颈 | step/stage NVTX、W13/activation/W2 与 output/drain 边界；容量和稀疏输入套件；trace analyzer 参数化 | 能复现 capacity 放大与 scratch 压力；wave 去重；prefill/decode 不靠 token 阈值猜测；off/counters/timeline 开销分别量化 |
| P2 异步收益 | producer skew、异构 token、空 lane、真实有界多代流水 | 延迟 reader 和不同 generation 输入校验通过；能区分 isolated latency 与持续 throughput；无 unbounded event/buffer 保留 |
| P3 服务回归 | 固定探针、91-request 子集、配对自动化，随后负载曲线 | feature 数值资格、完成率和服务指标关联同一版本；服务回归可定位到对应 stage/层/case |

日常 CPU CI 保留现有小型协议检查，仅新增关键统计/分析契约测试：缺失或重复 rank、跨 clock 运算拒绝、wave 共享区间去重、区间并集与包络不同、丢样窗口、warmup 排除和失败样本保留。使用人工可算的 fixtures；不对每个 JSON 字段做镜像测试。GPU correctness 在改数学/同步时强制执行相应子集；GPU 性能结果先作开发诊断，噪声完成校准后再作合入门槛。

第一轮实现建议只完成 P0，并选 `sparse_decode` 与 `capacity_only` 做 P1 的纵向验证。先让一次优化能够回答“改了哪里、在何种负载有效、是否引入等待或内存回退”，再扩展 case 数量和自动化规模。

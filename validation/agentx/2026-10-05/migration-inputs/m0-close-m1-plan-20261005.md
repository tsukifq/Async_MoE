# M0 收尾与 M1 补测（2026-10-05）

背景：设计文档《AsyncEP 调度与 expert 迁移设计（H20）》（claude.ai，第 9 节补测清单、第 11 节里程碑）。本文件自包含，不需要访问该文档。

范围：M0 收尾（0 GPU）+ M1 第一批补测 #1–#6（约 1.5 小时 GPU）。
不做：迁移实现、D0、第二批补测（#7–#10）、`migration-next.md` 中的单 owner / 单 helper 原型、公版长 soak 对照、重跑 soak。这些等 M1 数据和 G1 选型之后再定。

## 一、M0 收尾：soak 判定改为运行时平稳性（0 GPU，不重跑）

原判定"首尾 5 分钟端到端延迟几何均值差 ≤3%"有一个隐含前提：每个 DP 的输入低于其处理能力。固定顺序的 64 请求循环（64 是 8 的倍数）加上 round-robin，使同一批请求每轮落到同一个 DP。从 `.runtime-cache/h20/async-gate-20261005/gate-v1/fixed2/server.log` 的 `Prefill batch` 行粗算（5 分钟窗口，窗口 0 从空系统启动）：

| 窗口 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| DP3 prefill 行/秒（≈forward/秒） | 1.18 | 1.20 | 1.19 | 1.19 | 1.20 |
| DP3 每 forward 的 new-token | 4077 | 4072 | 4079 | 4081 | 4077 |
| 全部 DP 的 token/秒 | 29709 | 29206 | 29839 | 29623 | 29433 |
| DP3 `#queue-req` 最大值 | 3 | 4 | 5 | 6 | 7 |

- DP3 每个窗口处理约 1.45M token，DP0 约 0.88M（1.65 倍）。DP3 一直满 chunk，处理能力约 1.19 × 4077 ≈ 4.85k token/s。
- 若 DP3 对应到达位置 2（`soak-diagnosis.json` 的 `arrival_slots`：654,099 token/循环 = 5.11k token/s），则超出约 0.26k token/s，每个 128 s 循环积压约 33k token ≈ 6.9 s。
- 实测每循环最长延迟 39.9 → 123.7 s，12 个循环平均每循环 +7.0 s，与上式一致。

结论：这是单个 DP 的输入超过处理能力导致的排队，不是运行时退化。原判定指标混入了排队，不适用于这个负载；这是计划的设计问题，不是执行问题。

要做的：

1. **保留原 verdict 和原数据**，不删除、不改写。新增 `soak-stationarity.json` 和 README 中"修正判定"一节。
2. **运行时平稳性（新判定）**：每个完整 5 分钟窗口计算：
   - 饱和 DP（该窗口内每个 forward 都有 prefill 工作的 DP）的 forward 速率和每 forward token 数；
   - 全部 DP 的 token/秒。
   跳过窗口 0（从空系统启动）。通过条件：窗口 1 与最后一个完整窗口相差 ≤3%。若有比日志行（1 秒时间戳）更精确的 forward 计时来源，优先使用并注明。
3. **排队解释的验证**：确认 DP3 与到达位置的对应关系（从日志中请求分配到 DP 的记录、rid，或 round-robin 起点推导）。用"该 DP 的提供负载 − 实测处理能力"预测每循环最长延迟增量，并与实测对照。差异超过 20% 时说明还有其他因素，M0 不关闭，先报告。
4. **其余条件照旧**：0 错误/超时，显存平台，allocator retry 0（均已满足）。
5. 每个窗口的 per-DP token 数一并写入 `soak-stationarity.json`。请求调度（DP 分配策略）与本设计正交，不在范围内，baseline 与 AsyncEP 都保持默认 round-robin。
6. 以后若需要端到端稳定性证据，soak 应改为每个循环用不同 seed 打乱顺序，或循环长度不被 8 整除；本轮不做。

## 二、M1 第一批补测

产出目录：`validation/agentx/<运行日期>/migration-inputs/`。每项一个 JSON，README 中每项一节。口径与 `async-gate/migration-input.json` 一致：C4/C128 层；至少两个 DP 有 prefill；S = 该层 attention 最晚结束的 source；百分位取 floor(p·(n−1))。数据源默认是阶段 A 的 `validation/agentx/2026-10-05/async-hardening-a/{fixed2,lane}/chain.json.gz`。

### 0 GPU

**#1 帮手空闲窗口（最重要）。** 对每个合格层、每块 g ≠ S 的 GPU：

- a_g：g 的 attention 结束；r_g：S 的行在 g 上就绪的时刻（含 S 的组的 transport ready）。
- idle_g：[a_g, r_g] 内 g 上没有任何 kernel 运行的时间（kernel 区间求并后取补）；r_g ≤ a_g 时记 0。
- busy_early_g：[a_g, r_g] 内早到组 GEMM 的时间。
- blocked_g：r_g 之后、S 所在组的 W13 启动之前，在 g 上执行的其他组 GEMM，即 S 的行在帮手上被挡住的时间。
- 需求 D：S 的 GPU 上 `early_gemm_after_attention_before_own_w13_union`（已有，fixed2 p50 1.50 ms）。

报告：

- idle_g 分布，按层类型、按 g 相对 S 的 attention 先后顺序；
- 每层 Σ_g idle_g / D 的分布，以及 min(D, Σ_g idle_g) 的分布；
- blocked_g 的分布。如果帮手上 S 的行本来就会被挡，说明帮手自己也在关键路径上，迁移会加重这一点。

如果 chain 缺少某些 rank 的 kernel 区间，写明缺口，给出能算出的下界。

**#1b 新口径重算上限。** forward 时间 = 第一层 attention 开始到最后一层所有 source 输出完成的最大值。每个 forward 计算三个上限：

- Σ_layer D / forward 时间：完全移走时的迁移上限，替代旧的 9.2%；
- Σ_layer min(D, S 的 GPU 在该层的空闲) / forward 时间：只调整顺序时的上限，替代旧的 3.5%；
- Σ_layer min(D, Σ_g idle_g) / forward 时间：受帮手容量限制的迁移上限。

报告各上限的分布和中位数。

**#2 层间漂移。** 对每个 forward、每个 source、每层记录 layer start、attention end 和 source output end。报告：每层各 source 的起点相对最早 source 的偏移分布，以及早到 source 相对 S 领先的层数（fixed2 预期约为 0）。逐层轨迹按 forward 存成压缩 JSON，作为 M2 多层模拟器的校准输入。

**#3 最慢者的持续性。** 每个 forward 的 S 取 C4 层中最晚 attention source 的众数。报告：同一 S 的连续 forward 数分布；长尾 forward 中 S 与上一个 forward 相同的比例。数据用阶段 A 的两个错峰 cohort；attention-tail 报告的数据若包含 forward 序列，也一并统计。AgentX64 的结果并入 #4。

**#6 显存余量。** 用 soak 与 burst 的 `gpu-monitor.jsonl`，按卡列出峰值、总显存和余量（总量 − 峰值）。不用平均值或空载值。

### GPU

**#5 NVLink 权重拉取微基准（约 45 分钟）。** 在容器内用独立脚本测，不起服务：

- **权重：** 按真实形状，W13 [4096, 4096] FP8 + W2 [4096, 2048] FP8 + scale，每个 expert 24 MiB；n = 1、2、8、32 个 expert。
- **拓扑：** owner → 1 个 helper；owner → 7 个 helper 同时拉取。两种分法都测：每个 helper 拉 n/7，以及每个 helper 各拉 n。
- **拷贝方式：** 跨设备 copy engine（`cudaMemcpyPeerAsync` 或跨设备 `copy_(non_blocking=True)`）；SM 拷贝 kernel 只在实现成本低时加测。
- **干扰条件：**
  - 空闲；
  - 并发 DeepEP normal dispatch+combine：4096 token/rank、hidden 4096、FP8、top-6、EP8，使用调优公版的 DeepEP 配置；
  - 并发 owner 上的计算负载（grouped GEMM 或 attention 代理 kernel）。
- **报告：** 拉取带宽与完成时间；被干扰方的变慢比例（dispatch/combine、owner 计算）。每格至少重复 20 次，给出中位数和 p90。
- 与 `migration-next.md` 微基准的前两项一致。本次只测传输，不实现迁移。

**#4 forward 级日志（约 45 分钟）。**

- **记录内容：** 每个 forward、每个 DP 的请求 extend 长度与 prefix 长度；每层（43 层）、每个 source DP、每个 expert（256 个）的行数。
- **实现：**
  - 每层 MoE 处对 topk_ids 做设备侧 bincount，写入预分配的 GPU 缓冲（[forward 槽, 43, 256] int32）；
  - 每个 forward 结束后 non_blocking 拷到 pinned host 环形缓冲，由后台线程落盘；
  - 不新增 `synchronize`、`.item()`、`.cpu()` 等阻塞调用；
  - 开关默认关闭，在 worktree 中实现，运行期间不改主工作区。
- **负载：** fixed2，profiler 关闭；两个错峰 cohort、AgentX64 0.375、AgentX64 0.5，各跑一次。不作为正式成绩。另测一次开关打开与关闭的延迟（单 cohort 即可），确认开销 <1%；明显更大时说明原因，并用 trace 定位。
- **派生输出：**
  1. AgentX64 上最慢者的持续性（同 #3）；
  2. 用已有 attention 成本表（`tools/calibrate_attention_cost.py`）预测每个 forward 的 S 和 Δ，报告预测 S 的分布和按层类型的预测 Δ 分布；
  3. expert 负载偏斜：每层每个 owner 的行数变异系数、最大值/均值；
  4. 同一 expert 在相邻 forward 的行数相关性；
  5. 每个 forward 中 S 的 owner 上来自早到 source 的行数分布，即迁移的搬运量。

## 三、顺序与约束

1. 先做第一部分和 #1、#1b、#2、#3、#6（均为 0 GPU），可与 #5 并行。#4 最后做。
2. 沿用测量规则：环境监控、源快照哈希、无关进程检查、运行期间不改主工作区。
3. 完成后提交验证目录和工具。M2（多层模拟器）的计划由 Claude 根据 M1 数据另写。

## 四、README 末尾需回答的问题（交 Claude 复核）

- Σ idle_g / D 的分布：帮手容量能否覆盖需求？
- 新口径下，完全移走、受帮手容量限制、只调整顺序这三个上限分别是多少？
- AgentX64 上 S 能持续多少个 forward（决定 B2 跟随最慢者缓存是否可行）？
- 并发 dispatch/combine 时，NVLink 拉取的带宽和干扰各是多少？
- 显存余量能否容纳 B2 的约 4.5 GB/帮手？如果不能，能覆盖多大比例的 expert？

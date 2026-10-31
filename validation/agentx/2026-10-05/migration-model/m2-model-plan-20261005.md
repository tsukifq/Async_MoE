# M2：多层离线模型与方案选择（G1）（2026-10-05）

目标：在不改运行时、不用 GPU 的前提下，用同一个模拟器和 M1 的实测输入，比较只调整顺序（D0）、动态批处理（D1）和几种迁移方案的 forward 时间，扣除迁移成本，给出 G1 的判定草案：迁移是否继续，选哪种方案，M4（设备侧执行）是否需要。

不做：任何运行时实现（迁移、D0、D1）、新的 GPU 运行、端到端测量。模型给的是方案间的相对比较，不是端到端收益。

## 一、输入（均已提交）

| 输入 | 来源 | 用途 |
|---|---|---|
| 错峰 cohort 的时间链（fixed2、lane） | `validation/agentx/2026-10-05/async-hardening-a/{fixed2,lane}/chain.json.gz` | 逐 forward、逐层、逐 rank 的 attention 起止、publish、transport ready、各组 W13/W2、return、source output；P0 校准 |
| 逐 forward、逐层、逐 source、逐 expert 行数，及 AgentX64 每层每 DP 的 attention 完成时间 | `migration-inputs/raw/expert-on-v7/`、`forward-rows.json.gz` | 迁移量、帮手 GEMM 规模、热点 expert；AgentX64 的到达 |
| 层间漂移 | `migration-inputs/{fixed2,lane}-drift.json.gz` | 多层推进校准 |
| 帮手空闲（含非活跃 GPU） | `migration-inputs/{fixed2,lane}-capacity.json.gz` | 对照模型给出的帮手空闲 |
| 权重拉取带宽与干扰、无通信窗口 | `weight-fetch.json.gz`、`no-dispatch-windows.json.gz` | 拉取时间与对 dispatch/combine 的干扰 |
| 显存余量 | `memory-headroom.json` | 预算 B |
| GEMM 效率曲线 | `.runtime-cache/h20/plans/result.json`（192/384/768 行/expert，W13、W2 分开），以及 group-cost 的小行数数据 | 每 expert 的 GEMM 成本 |
| attention 成本表 | `async-hardening-a/attention-cost.json` | 每个 forward 预测 S（规划器只能用预测） |

错峰 cohort 的时间链没有逐 expert 行数。用 v7 同名 cohort（同一组请求）的行数补齐：按每个 forward 各 DP 的 query token 数对齐，对不上的 forward 按 token 数缩放，并报告对齐率。

## 二、模拟器

离散事件模拟。每块 GPU 既是 attention source，也是 expert owner。建议放在 `profiler/migration_sim.py`，配 `tools/run_migration_sim.py` 和单元测试。

**每个 source s、每层 l：**

1. attention：持续时间取实测；source 在自己上一层输出完成之后，加上实测间隔，开始下一层。
2. publish 链：attention 结束后，经过实测持续时间完成 dispatch publish。
3. transport：s 的行在实测或建模的延迟之后到达各 owner。
4. return 与 reduce：各 owner 算完 s 的行后 return；s 收齐所有 owner 的 return 之后 reduce，得到该层输出。持续时间取实测，或按行数建模。

**每块 GPU：**

- attention 与 GEMM 串行，GEMM 不可抢占；按实测保留 attention 期间早到组启动的比例（fixed2 约 12%），不要假设完全并行。
- GEMM 组成本 = Σ_expert 曲线(该 expert 在组内的行数) + 每组固定 0.3 ms（activation/scatter/pack）。对曲线未覆盖的行数插值，小行数取下限。
- 组的组成和启动规则由策略决定（第三节）。

**跨代：**

- `sync`：fixed2 现状。主机槽同步，不跨代。
- `lane`：K = 3，早到 source 最多领先 3 代。

迁移策略必须同时跑 `sync` 和 `lane`。设计假设"lane 修复是迁移的前提"，要用这组对照来验证。

**迁移机制（第三节的迁移策略使用）：**

- **规划器：** 每个 forward 用成本表预测 S，只对 C4/C128 层生成计划。最佳方案另跑一次"已知真实 S"，报告预测带来的损失。
- **缓存：** 缓存 S 所在 owner 的 expert 权重，分布在 7 块帮手上。分配规则：先按预测 S 的 owner 选 expert；帮手的优先次序为非活跃 DP 的 GPU 在前，其余按预测 attention 完成的先后。只用这一条规则，不在 M2 中搜索最优分配。
- **拉取：** S 变化时，按层块（该层所选 expert × 24 MiB + scales）拉取，只在模拟中 owner 没有 dispatch/copy/return 活动的时段进行，带宽取 #5 的 idle 值（7 帮手分摊约 346 GB/s）。某层的块拉完之前，该层照常发往 owner（回退）。另做一个敏感性变体：允许与通信重叠，按 #5 的实测干扰同时拖慢拉取和 dispatch/combine。
- **重定向：** 早到 source 发往已缓存 expert 的行改发到帮手；S 自己的行不变。
- **帮手执行：** 外来行在帮手上单独成组，事件门控，按到达启动；帮手上 S 的行优先于外来行。外来组一旦启动不可抢占，会挡住随后到达的 S 的行，模型必须体现这一点。
- **回传（默认，保持逐位一致）：** 帮手把每个外来行的结果单独写回 owner，每行 4096 × 2 字节（BF16），按 owner 入站带宽计时；与 dispatch 并发时用 #5 的受干扰带宽。owner 收齐后照常做本地 reduce 和 return。最佳方案另跑一次"帮手直接 return 给 source"（不逐位一致），只报告差值。
- **重复发送：** 现有数据只有 expert 直方图，没有 token 级信息。报告两个边界：不额外发送（乐观）；每个被重定向的行都额外发送一次 token，每行 4096 字节 FP8 + scale（悲观）。

## 三、策略

| 编号 | 策略 | 说明 |
|---|---|---|
| P0 | fixed2，sync | 校准基准 |
| P0L | fixed2，lane | 与 lane 时间链对照 |
| P1 | D1：运行时动态批处理，lane | GPU 空闲时把已到达、未计算的 source 合成一组 |
| P2 | D0：本地 source 优先，lane | 本地 source 的链和含本地 source 的组优先；不建模 SM 配额 |
| P3 | A：静态冗余，lane | 每个 owner 按全局热度选 1/4 的 expert，常驻在其他卡上（约 7.9 GiB/卡） |
| P4a | B2 全量，lane | 缓存 S owner 的全部 32 个 expert（约 4.4 GiB/帮手） |
| P4b | B2 热点 16，lane | 每层只缓存上一个 forward 早到行最多的 16 个 |
| P4c | B2 热点 8，lane | 同上，8 个 |
| P5 | P4 中最好的 + D0 | |
| P6 | P5 + D1 | 判断 M4 是否需要 |

迁移策略（P3–P6）另跑 `sync` 版本。B1（每层现拉）根据 #5 已排除，不建模。

热点参考值（Claude 用 v7 数据算出）：S owner 上早到行的覆盖率，热点 8 个约 74%（C4）/ 69%（C128），热点 16 个约 92% / 90%；用上一个 forward 挑热点，覆盖率与事后最优几乎相同。请复算并写入报告。

## 四、负载与校准

**负载：**

1. 错峰 cohort：wide-staggered 和 reversed，用阶段 A 时间链，92 个 forward。
2. AgentX64 0.375 和 0.5：用 v7 的到达。attention 持续时间按成本表估计，并用 v7 相邻两层的完成间隔约束；MoE 各段用在错峰 cohort 上校准过的函数（按 token 数、行数）。

**校准门槛（P0）：**

- 错峰 cohort：逐 forward 时间的绝对误差中位数 ≤3%；逐层"S 输出完成 − S 的 attention 结束"p50 误差 ≤10%。P0L 对 lane 时间链做同样的检查。
- AgentX64（重建）：逐 forward 时间的绝对误差中位数 ≤5%；逐层完成间隔的 p50 误差 ≤10%。
- 一致性检查（不作为门槛）：P1 在错峰 cohort 上 S 的 MoE 关键路径变化应与之前逐层模型的结果（约 −10%）同量级；P2 不应超过 #1b 的只调整顺序上限（p50 3.53%）。

校准未过就先修模型，不做第五节的判定。

## 五、输出与判定规则

**每种策略、每个负载输出：**

- forward 时间相对 P0 的变化（主指标；均值和 p50，分 forward 列出）；
- S 的 MoE 关键路径；帮手上 S 的行被推迟的时间；早到 source 是否变成新的最慢者；
- 额外 NVLink 字节（拉取、回传、重复发送）；
- 每卡额外显存；
- 回退到 owner 的层比例、缓存命中率、S 切换次数，以及每次切换后多少个 forward 才拉完。

**判定草案（最终由 Claude 复核、用户决定）：**

1. 校准未过：不判定。
2. 迁移继续的条件，三项同时满足：
   - P5 相对 P2，错峰 cohort 的 forward 时间至少多省 2 个百分点；
   - P5 相对 P2，AgentX64 0.5 至少多省 1 个百分点，0.375 不变差；
   - 额外显存 ≤ 8 GiB/卡（最小余量 11.2 GiB 减去约 3 GiB 给暂存、workspace 和 allocator）。

   否则只做 D0，迁移搁置。
3. 选方案：在 P3、P4a–c 中，选收益达到最佳 80% 以上、显存最小的一个。
4. M4：P6 相对 P5 至少多省 1 个百分点时才建议做。
5. 回传方式：直接 return 比回传到 owner 多省 1 个百分点以上时，列为待用户决定的事项（逐位一致与性能的取舍），不要自行改默认。
6. 敏感性：对选中的方案，同时取以下悲观参数，即拉取带宽减半、重复发送取悲观边界、帮手 GEMM +20%、每组开销 0.45 ms。在这些条件下，若收益低于 1 个百分点，必须在结论中标出。

## 六、交付

- 代码：`profiler/migration_sim.py`、`tools/run_migration_sim.py`、单元测试。测试至少覆盖：不可抢占、回退、缓存未命中、K 上限、S 切换。
- 结果：`validation/agentx/<日期>/migration-model/`，包括：
  - 校准报告（逐 forward 误差、逐层误差、P0 与 P0L）；
  - 策略对照表（三个负载，sync/lane）；
  - 敏感性表；
  - 预测 S 与真实 S 的对照；
  - 拉取和回传的字节账；
  - README 中的 G1 判定草案，及其依据和不确定性。
- 不需要的：GPU 运行、实现、第二批补测、端到端测量。

完成后提交，交 Claude 复核。

# M2 校准修订（2026-10-05，配合 m2-model-plan-20261005.md）

M2 按计划在校准失败处停下，没有用残差强行通过，这个做法是对的。本文件只修订校准方法，策略、判定规则和交付保持原计划不变。

## 一、诊断（Claude，基于 `migration-model/calibration.json.gz`）

**错峰 cohort（P0）：forward 偏慢，S 的 MoE 路径却偏快。**

- forward 有符号误差 p50 +6.9%，95% 的 forward 模拟比实测慢。
- 逐层"S 输出完成 − S 的 attention 结束"，模拟 p50 5.03 ms，实测 5.80 ms（−13%，每层约 −0.5 ms）。
- P0L 的情况相同：forward +4.4%，每层约 −0.4 ms。

两个方向相反，说明误差不是统一比例，而是时间被放在了错误的段里。最可能的原因是：模型里 attention 与早到组 GEMM 的交错比实际多。早到组 GEMM 插进 S 的 attention，使 attention 和 forward 变长；S 的 attention 结束后排队的早到组 GEMM 相应变少，S 的路径就变短。实测只有 12.1% 的早到组 W13 在 S 的 attention 结束前启动。

这恰好是 D0 和迁移要改变的机制，所以必须先把它校准对。用全局缩放或按 forward 加残差，都会掩盖这个问题。

**AgentX64：模型偏快。** 每层约 −1.3 至 −1.5 ms（约 −7%），forward 有符号误差 p50 为 −4.0%（0.375）和 −5.9%（0.5）。另有少数 forward 偏慢 30% 以上，如 0.375 的 forward 176、0.5 的 forward 413。AgentX64 没有 MoE 各段的实测，现有数据无法分离偏差来源。

## 二、修订

**1. 分段误差分解（0 GPU，先做）。** 对错峰 cohort 每个合格层，逐段对比模拟和实测的有符号偏差：

- S 的 attention 开始、结束和时长；
- S 的 publish 完成；
- S 所在组 transport ready；
- D（S 的 attention 结束到 S 所在组 W13 启动之间，早到组 GEMM 的区间并集）；
- S 所在组 W13 开始到 W2 结束；
- return、reduce 到 source output；
- 到下一层 attention 开始的间隔。

非 S 的 GPU 同时对比 idle、busy_early、blocked。报告每段偏差的 p50/p90，以及各段占 forward 偏差的份额。

**2. 机制校准指标。** 在 fixed2 链上校准 P0，在 lane 链上用同一套规则检查 P0L。以下指标替代原来"forward ≤3% / 层指标 ≤10%"的门槛：

| 指标 | 实测（fixed2） | 允许偏差 |
|---|---|---|
| 早到组 W13 在 S 的 attention 结束前启动的比例 | 12.1% | ±5 个百分点 |
| D 的 p50 / p90 | 1.50 / 3.05 ms | ±15% |
| S 输出完成 − S 的 attention 结束，p50 | 5.80 ms | ±10% |
| 帮手覆盖率 Σmin(D, Σidle)/ΣD（含非活跃 GPU） | 78.7% | ±10 个百分点 |
| forward 有符号误差 p50 | — | 绝对值 ≤5% |

forward 门槛从 3% 放宽到 5%，理由是策略之间在同一个模型内成对比较，共同的偏差影响小；但偏差必须报告。

**3. 交错规则。** 根据第 1 步定位到的段来修改。建议先试下面这条规则，再与实测的 12.1% 对照：

- 本地 attention 作为一个整体占用 GPU；
- attention 开始前已就绪的 GEMM 组可以先执行；
- attention 进行中才就绪的组，等 attention 结束后再执行。

如果偏差不在这里，按分解结果改其他段。不允许按 forward 或按层加残差，也不允许为不同策略设不同参数。

**4. 差值检验（需要一次 GPU trace，约 30 分钟）。** 用 formal revision 在两个错峰 cohort 上跑 full-wave（8 个 source 一组）的 Nsight trace，生成时间链。模型用同一套参数模拟 full-wave。通过条件：模型预测的"fixed2 相对 full-wave 的 forward 时间变化"与实测相差不超过 1.5 个百分点。这是现有条件下唯一能直接检验"改变调度方式后，模型能否预测其效果"的办法，比绝对误差更能说明模型能否用于 G1。

**5. AgentX64。** 不再要求 forward 误差 ≤5%：

- 直接用错峰 cohort 校准后的参数重建，报告有符号偏差；
- 要求层间隔的有符号偏差 p50 在 ±8% 以内；
- 首个 forward，以及含主机长停顿（层间隔 >100 ms）的 forward，单列报告，不计入门槛；
- 偏差 >30% 的 forward 要逐个说明原因，例如分批对不齐或首尾估计错误。

策略结论在 AgentX64 上以相对 P0 的变化报告，并标注"重建负载"。

**6. 时间盒：只修一轮。**

- 机制指标和差值检验都通过：按原计划跑策略、sync/lane 和敏感性，给出 G1 草案。
- 仍未通过：停止打磨模型，在 README 中写明剩余偏差及其来源，交 Claude 复核。下一步改为做最小原型直接测量（M3-lite：B2 热点 16、固定分组、单个开关，在错峰 cohort 上跑诊断 trace），由实测结果判定 G1。M3-lite 的计划届时另写。

## 三、不变的约束

不改运行时、不实现迁移。GPU 只用于第 4 步的 full-wave trace。完成后提交，交 Claude 复核。

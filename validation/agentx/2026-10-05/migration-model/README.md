# M2 多层离线模型（2026-10-05）

后续的一轮机制校准、剩余偏差与 full-wave 采集阻塞见 [校准修订报告](../migration-model-calibration-fix/README.md)。本目录保留原始未通过检查点。

状态：**校准未通过，G1 不判定。策略、模式对照及敏感性扫描没有运行。**

本次仅运行 CPU 分析与单元测试；未使用 GPU，未修改运行时。

| 校准臂 | forward 绝对误差 p50 | 层指标 p50 误差 | 门槛 |
|---|---:|---:|---|
| P0 | 6.916% | 13.212% | FAIL |
| P0L | 4.366% | 11.332% | FAIL |
| agentx64-0p375 | 5.311% | 6.110% | FAIL |
| agentx64-0p5 | 6.804% | 7.428% | FAIL |

cohort 的门槛为 3% / 10%；AgentX 重建为 5% / 10%，另外要求实测 attention-end span 误差 p50 ≤5%。逐 forward / 逐层误差见 `calibration.json.gz`；未排除难校准的 forward。

cohort 行数 query-vector 精确对齐：182/184（98.91%）；prefix 也一致：140。对不齐的按本地 token 数缩放，零行 donor 单独记账。query 对齐不证明逐 expert 路由逐位相同。

AgentX v7 只有 43 层 attention 完成事件，开始时间为空，且没有末层 output 事件。forward 参考包含从 cohort 函数估计的首尾；这是重建检查，不是独立的完整 forward 测量。实测 42 个相邻层完成间隔和首末 attention span 另外核对，不能用填充残差强制通过。

模拟器将 attention 的核执行分段，与 W13/W2 共用 GPU；每个 GEMM 核不可抢占。cohort 使用已有 SQLite 提取的 CUDA launch release 与 attention kernel service，不用 attention 整段墙钟时间重复占用计算资源。每组仍计固定 0.3 ms；GEMM 曲线按 32-expert batch 除以 32，W13/W2 分别插值。24/48/96 行来自原 split 样本，非新增小 M 实测。

校准的 FFN 归一化使用各 owner 当层已测组驻留并集，不把重叠驻留直接求和。主机提交间隙剔除了已测 attention / GEMM 排队。实测 outputs 只用于校准标签和下一层间隔输入；没有用每层误差残差校正输出。

## G1 判定草案

按照计划第五节第 1 条：**不判定**。不能据此建议继续迁移，也不能据此认定只做 D0、选择 P3/P4、需要 M4 或改变逐位一致回传。

剩余误差尚未定位到唯一原因。当前串行资源模型对多 stream 交错、GEMM 驻留重叠及 source 推进的近似，以及跨运行的行数补齐，都需要复核。分段和并集口径减少了误差，但还未达到门槛；没有把观测层完成时间作为硬 deadline，也没有把逐 forward 残差加回去。

代码已提供 P0/P0L、P1、P2、P3、P4a–c、P5、P6，sync/lane，以及 8 个敏感性变体的门控执行路径。`strategies.json` 与 `sensitivity.json` 明确标记未运行；没有生成可误读为预测收益的策略数值。先修订计算资源模型并重新校准，门槛通过后同一命令才进入扫描。

## 热点覆盖复算

| 层型 / 热点 | 当次 oracle 覆盖 | 上个 forward 选择覆盖 |
|---|---:|---:|
| C128-hot16 | 89.32% | 88.82% |
| C128-hot8 | 69.42% | 68.79% |
| C4-hot16 | 91.10% | 90.64% |
| C4-hot8 | 73.70% | 73.12% |

这里覆盖的是 expert 行，不能推断 token 重复发送量。乐观额外发送为 0，悲观每行 4224 B（4096 B FP8 + 128 B scale）。默认结果回传为每行 8192 B BF16；expert 权重为 25,171,968 B。

## 实现、限制与复现

- sync 在上一代本地 owner return 完成后复用槽；lane 的每个 owner/source 段在上一代本地 return 完成后才 copy，source 提交另受 K=3 credit 约束。ACK 的额外驻留未在行直方图内单独记录。
- 权重拉取在 owner 的模拟 copy/return 时段暂停，不赠送 forward 结束后的免费预取；未完成块在后续 forward 续传，块未齐则回退。S 变化时清掉旧 S 缓存。
- 帮手按非活跃 GPU 优先、预测 attention 成本排序，expert 用轮转 round-robin 分摊；同一 S 保留已分配权重的位置。P3 热点是这份已捕获数据的静态 profile，存在工作负载特定性。
- 每卡额外显存包含所有目标权重及 scales；8 GiB 是判定预算，3 GiB 暂存预算已在门槛之外保留。直回 source 只作为敏感性项，默认回 owner。
- 阶段 A 时间链与 v7 行捕获来自不同运行时快照 / 不同 forward 分批；并非同一次 trace。M1 单次 profiled AgentX 状态不能代表未采样端到端性能。
- forward 输入分批冻结；每个 forward 独立重建多层调度，缓存状态跨 forward 保留。不模拟变快后的请求排队 / 重新分批，也不把结果解释为端到端收益。
- 346 GB/s 与通信重叠 193 GB/s / +84.48% 干扰来自 M1 partition32 microbenchmark；应用到短时动态窗口仍是模型假设。

```bash
/home/o_qinjin/.venvs/agentx/bin/python tools/run_migration_sim.py \
  --input-root validation/agentx/2026-10-05 \
  --gemm validation/agentx/2026-10-05/migration-model/inputs/gemm.json \
  --output /tmp/async-moe-m2-replay
```

attention-service artifact 默认从 input-root/migration-model/inputs 读取。原 SQLite 仅用于离线提取，结果 artifact 已归档；复现主分析不需要 GPU 或 SQLite。校准失败退出码为 2；没有绕过门槛的开关。输入 hash、参数、预测命中 / 对齐详情见 `manifest.json`。

## 验证记录

主 checkout 的 136 项 CPU 单元测试全部通过，其中模拟器 30 项覆盖独立调度、K 上限、逐 lane 复用、缓存回退 / S 切换、帮手不可抢占阻塞 S、逐行 BF16 回 owner，以及全部策略和敏感性的合成输入路径。隔离 worktree 的 109 项检查也通过（未初始化 SGLang 子模块，其 parser 测试在主 checkout 完整核对）。校准命令退出 2，真实数据的策略扫描没有运行。

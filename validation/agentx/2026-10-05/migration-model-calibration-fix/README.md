# M2 一轮校准修订（2026-10-05）

状态：**校准未通过：停止模型修订，策略、sync/lane 扫描和敏感性均未运行；G1 不判定。**

运行时未修改，迁移未实现。只修一轮：attention 服务时间合并成一个不可抢占的 GPU 任务；已有 GEMM 可以在它开始前执行，执行期间新就绪的组等待它结束。所有策略使用同一规则和参数。

没有按层或 forward 添加残差，没有全局缩放。服务时间仍是原 attention kernel service 总和；没有把含 GEMM 重叠的墙钟 attention span 再算一遍。旧 kernel 交错规则仅保留用于诊断。

## 机制门槛

| 臂 | 指标 | 实测 | 修订模型 | 偏差 | 通过 |
|---|---|---:|---:|---:|---|
| P0 | 早到组在 S attention 结束前启动 | 12.069 | 1.463 | -10.605pp | FAIL |
| P0 | D p50 (ms) | 1.497 | 1.588 | +6.103% | PASS |
| P0 | D p90 (ms) | 3.052 | 3.871 | +26.854% | FAIL |
| P0 | S output − attention end p50 (ms) | 5.800 | 5.547 | -4.368% | PASS |
| P0 | 含非活跃 GPU 的帮手覆盖率 | 78.705 | 97.081 | +18.377pp | FAIL |
| P0 | forward 有符号误差 p50 | 0.000 | 2.764 | +2.764% | PASS |
| P0L | 早到组在 S attention 结束前启动 | 14.435 | 13.297 | -1.138pp | PASS |
| P0L | D p50 (ms) | 1.189 | 0.983 | -17.305% | FAIL |
| P0L | D p90 (ms) | 2.719 | 3.350 | +23.209% | FAIL |
| P0L | S output − attention end p50 (ms) | 5.819 | 6.114 | +5.071% | PASS |
| P0L | 含非活跃 GPU 的帮手覆盖率 | 72.040 | 91.552 | +19.512pp | FAIL |
| P0L | forward 有符号误差 p50 | 0.000 | 10.138 | +10.138% | FAIL |

旧规则（修改前已冻结）：

| 臂 | 提前启动比例 | D p50 / p90 (ms) | S 路径 p50 (ms) | forward 有符号误差 p50 |
|---|---:|---:|---:|---:|
| P0 | 81.752% | 0.000 / 1.098 | 5.034 | +6.898% |
| P0L | 76.874% | 0.000 / 1.297 | 5.159 | +4.319% |

P0 旧规则 attention 段平均偏长 1.843 ms/层，却把 attention 后的排队与 D 压短，支持交错位置错误的诊断。整体 attention 后 fixed2 提前比例偏低，不能用只看 forward 的改善宣称校准成功。

比例门槛 ±5 pp，D p50/p90 ±15%，critical p50 ±10%，覆盖率 ±10 pp，forward 有符号误差 p50 ±5%。P0L 对照自己的 lane 实测参考。分位数使用 floor(p×(n−1))，与 M1 复核脚本一致。

覆盖率严格为 Σmin(D, Σidle)/ΣD。实测 idle 是所有 kernel 驻留的补集，包含其他代；非活跃帮手窗口从最早早到 source publish 完成到 S 组 ready。模拟 busy 包含 compute 和 dispatch/copy/return；尚未表达 producer/shared-expert 与常驻协议核的全部驻留，空闲容量可能偏乐观。

## 分段定位

| 臂 | 段 | 有符号误差 p50 (ms) | p90 (ms) |
|---|---|---:|---:|
| P0 | attention | -0.0500 | -0.0364 |
| P0 | publish | +0.0000 | +0.0000 |
| P0 | transport | +0.0000 | +0.0000 |
| P0 | queue | -0.0281 | +1.0339 |
| P0 | own_gemm_span | -0.3054 | +0.2102 |
| P0 | own_return | -0.0639 | -0.0326 |
| P0 | other_owner_wait | +0.0000 | +7.1197 |
| P0 | reduce | +0.0000 | +0.0000 |
| P0 | next_attention_gap | +0.0000 | +0.0000 |
| P0 | attention_start_offset | +5.6009 | +65.4803 |
| P0 | attention_end_offset | +5.5424 | +65.2018 |
| P0 | publish_offset | +5.6070 | +65.6198 |
| P0 | transport_ready_offset | +5.6070 | +65.6198 |
| P0 | D | +0.0237 | +1.1922 |
| P0L | attention | -0.0508 | -0.0369 |
| P0L | publish | +0.0000 | +0.5600 |
| P0L | transport | +0.0000 | +0.0000 |
| P0L | queue | -0.0000 | +1.2177 |
| P0L | own_gemm_span | -0.4081 | +0.1421 |
| P0L | own_return | -0.0725 | -0.0345 |
| P0L | other_owner_wait | +0.0403 | +7.3622 |
| P0L | reduce | -0.0000 | +0.0000 |
| P0L | next_attention_gap | +0.0000 | +0.1909 |
| P0L | attention_start_offset | +8.9571 | +65.0611 |
| P0L | attention_end_offset | +8.9077 | +64.9500 |
| P0L | publish_offset | +9.2135 | +65.1837 |
| P0L | transport_ready_offset | +9.2487 | +65.1837 |
| P0L | D | -0.0421 | +1.2917 |

| 臂 | helper 活跃性 | 段 | 偏差 p50 / p90 (ms) |
|---|---|---|---:|
| P0 | active | idle | +0.5598 / +6.3504 |
| P0 | active | busy_early | -0.0241 / +1.2439 |
| P0 | active | blocked | -0.1086 / +0.0000 |
| P0 | inactive | idle | +0.1943 / +5.2610 |
| P0 | inactive | busy_early | +0.0000 / +0.0000 |
| P0 | inactive | blocked | +0.0000 / +0.0000 |
| P0L | active | idle | +0.1441 / +5.3199 |
| P0L | active | busy_early | -0.2181 / +1.2891 |
| P0L | active | blocked | -0.0984 / +0.4268 |
| P0L | inactive | idle | +0.0065 / +9.9117 |
| P0L | inactive | busy_early | +0.0000 / +0.0000 |
| P0L | inactive | blocked | +0.0000 / +0.0000 |

| 臂 | 固定 source 路径段 | forward 偏差贡献均值 (ms) | 占总有符号偏差 |
|---|---|---:|---:|
| P0 | attention | -3.716 | -10.13% |
| P0 | final_owner_boundary | +0.557 | +1.52% |
| P0 | initial_offset | +0.000 | +0.00% |
| P0 | next_attention_gap | +2.291 | +6.25% |
| P0 | other_owner_wait | +48.007 | +130.90% |
| P0 | own_gemm_span | -13.063 | -35.62% |
| P0 | own_return | -5.800 | -15.82% |
| P0 | publish | +3.867 | +10.54% |
| P0 | queue | +2.710 | +7.39% |
| P0 | reduce | +0.000 | +0.00% |
| P0 | transport | +1.822 | +4.97% |
| P0 | unattributed_inactive_path | -0.000 | -0.00% |
| P0L | attention | -5.003 | -7.20% |
| P0L | final_owner_boundary | +14.530 | +20.91% |
| P0L | initial_offset | +0.000 | +0.00% |
| P0L | next_attention_gap | +5.963 | +8.58% |
| P0L | other_owner_wait | +56.003 | +80.58% |
| P0L | own_gemm_span | -13.278 | -19.10% |
| P0L | own_return | -7.736 | -11.13% |
| P0L | publish | +8.864 | +12.75% |
| P0L | queue | +6.174 | +8.88% |
| P0L | reduce | -0.000 | -0.00% |
| P0L | transport | +3.984 | +5.73% |
| P0L | unattributed_inactive_path | +0.000 | +0.00% |

份额按总有符号 forward 偏差计算；各段可相互抵消，单项可超过 100%。D 是重叠排队诊断，已包含在路径时间中，不再参与贡献求和。

分段细节、非 S GPU 的 idle/busy_early/blocked 及旧规则对照归档于校准修订目录。累计 attention/publish/ready 时间点是相对 forward 起点的漂移，不参与贡献求和。forward 贡献采用固定的最后输出 source，覆盖全部层和首尾边界；各段有符号贡献严格相加，不能逐层换 S 后当作 forward 分解。

## full-wave 差值检验

状态：blocked_gpu_occupied。
本次补采开始时 8 卡空闲，首次启动因采集脚本漏关 source-waves，被 formal revision 的 wave 2/4 限制拒绝，未进入 Nsight 捕获。已改用既有 full-wave 路径：wave size 8、source-waves=0。21:20 外部 xcore-llm TP8 服务又占用了全部 8 卡（每卡约 77.9 GiB），修正后的服务尚未启动，差值仍未验证。

```json
{}
```

formal full-wave 采集工具为 `tools/profile_migration_fullwave.py`，固定 SGLang 08354b7、8 source 一组、source-waves=0、DP local chunk 4096、到达率 0.5，包含 wide-staggered 与 reversed，先 warmup 后只采一次 Nsight。formal `deepep_streaming.py:2044–2050` 明确规定：source-waves 模式只支持 2/4；非 source-waves 的 Hopper rank merge 要求 full source wave。采集前拒绝占用中的 GPU；不改运行时。

原 fixed2/lane 诊断链使用 SGLang 9736c7d 与 host-slot-sync DeepEP，formal 使用 08354b7/source-waves。差值同时含版本影响，不能宣称是同版本调度 A/B。差值工具只匹配 query/prefix/mode/source 相同的批次，参数与 FFN 输入来自 fixed2，不拿 full-wave 时间标签重新拟合。

## AgentX64：重建负载

| 到达率 | forward 有符号误差 p50 | 层间隔有符号误差 p50 | 排除 forward | >30% 异常 | 门槛 |
|---|---:|---:|---:|---:|---|
| agentx64-0p375 | -4.049% | -7.497% | 20 | 13 | PASS |
| agentx64-0p5 | -5.852% | -8.373% | 1 | 1 | FAIL |

层间隔门槛为逐区间有符号误差 p50 在 ±8% 内。首个 forward 和任一实测层间隔 >100 ms 的 forward 单列，不参加门槛；forward 误差和 attention span 只报告。层间隔超过 100 ms 只是预设的暂停代理，现有数据没有 host 时间链，不能证明暂停发生在主机。

| 到达率 / forward | 有符号误差 | span 偏差 (ms) | 首尾偏差 (ms) | 最大实测层间隔 (ms) | 说明 |
|---|---:|---:|---:|---:|---|
| agentx64-0p375/176 | +30.66% | +110.93 | -0.11 | 12.19 | 首个 forward，cost/MoE 函数重建偏慢；首尾不足以解释差距 |
| agentx64-0p375/249 | -40.97% | -471.04 | -0.74 | 435.08 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/268 | -33.33% | -420.18 | +0.32 | 437.06 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/318 | -39.93% | -504.33 | -0.54 | 447.19 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/320 | -42.97% | -505.93 | +0.42 | 449.59 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/327 | -34.31% | -427.81 | -1.01 | 452.50 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/355 | -40.75% | -501.61 | +2.75 | 445.84 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/356 | -30.51% | -355.96 | +1.84 | 458.41 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/361 | -63.29% | -1177.93 | -0.64 | 1192.88 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/376 | -56.72% | -1138.46 | -1.23 | 1186.56 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/378 | -62.70% | -1243.52 | +0.01 | 1240.41 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/399 | -55.81% | -1073.75 | -0.51 | 1128.44 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p375/401 | -37.79% | -441.89 | +0.49 | 432.16 | 实测长间隔未建模；暂停来源尚无 host/MoE 时间戳证实 |
| agentx64-0p5/413 | +32.51% | +115.30 | -0.11 | 9.50 | 首个 forward，cost/MoE 函数重建偏慢；首尾不足以解释差距 |

逐 forward 解释及暂停层列表见 `calibration.json.gz`。没有证据将这些偏差直接归因于 batch 错配。AgentX 缺 attention 开始、MoE 各段和最后 output，首尾来自 cohort 函数；即使门槛通过也仅支持重建负载相对 P0 的变化。

## 停止判定与剩余偏差

本轮之后停止打磨模型。失败项见上表；缺失的 full-wave 检验保持关闭，不视为通过。`strategies.json`、`sensitivity.json` 标记 not_run，`g1.json` 标记 not_adjudicated。

交错偏差由旧规则的分段结果直接支持；整体 attention 修正不保证 FFN 曲线归一化、W13/W2 排队及 return/其他 owner 的完成次序也准确。实测组驻留并集拟合不等于可移植的单组 service，producer/shared 与协议驻留仍缺模型表达。这些是剩余偏差的候选来源，当前证据不能唯一归因。

按修订计划，后续可另立 M3-lite 计划，以 B2 热点16、固定分组和单开关诊断 trace 直接检验；本次未实现该原型。G1 暂不作继续迁移、选择缓存方案或改变逐位一致回传的建议。

## 复现与证据

query-vector 精确对齐 182/184；prefix 也一致 140。这不证明 expert 路由逐位相同。

`manifest.json` 记录输入和源码 hash、参数、row 对齐；新门槛必须同时提供机制报告及独立 full-wave 差值报告才能进入扫描，没有 force/skip 开关。完整复现命令见修订结果目录 README。

本轮额外的限制：forward 的分批冻结，每个 forward 独立模拟；模型没有相邻 forward 的 GPU 驻留，实测帮手 idle 则包含这些驻留。二者以及未表达的 producer/shared/protocol 会影响覆盖率。当前差值工具还没有在真实 full-wave trace 上执行。

### CPU 复现

以下在项目根目录执行。原始 SQLite 保留在 `.runtime-cache/h20/async-hardening-20261005/a-{fixed2,lane}/trace.sqlite`；分段分析使用它们的所有 kernel 驻留。完整模型 run 文件留在 runtime cache，逐层对比和每个 helper 的记录已归档于 `before/`、`after/`，无需解读旧日志猜数值。`before`/`after` 各 92 forward、3157 个合格层；帧和参数一致，只有 attention 交错规则改变。

```bash
/home/o_qinjin/.venvs/agentx/bin/python tools/run_migration_calibration_fix.py \
  --project-root /home/o_qinjin/Async_MoE \
  --attention-rule kernels --output /tmp/async-moe-m2-before
/home/o_qinjin/.venvs/agentx/bin/python tools/run_migration_calibration_fix.py \
  --project-root /home/o_qinjin/Async_MoE \
  --output /tmp/async-moe-m2-after
/home/o_qinjin/.venvs/agentx/bin/python tools/run_migration_sim.py \
  --input-root validation/agentx/2026-10-05 \
  --gemm validation/agentx/2026-10-05/migration-model/inputs/gemm.json \
  --before-calibration /tmp/async-moe-m2-before \
  --mechanism-calibration /tmp/async-moe-m2-after \
  --fullwave-difference validation/agentx/2026-10-05/migration-model-calibration-fix/fullwave-difference.json \
  --output /tmp/async-moe-m2-calibration-fix
```

输出目录必须新建；校准失败退出 2。`checks.json` 核对所有输入 / 源码 hash、35 个修订前后输入相同、参数只改变交错规则、M1 的实测指标和时间路径可加性。旧规则/新规则的数值由保存的同一轮 run 重生成报告；没有再修调度规则或拟合参数。

### 未完成的 GPU 步骤

`fullwave/status.json` 为修正后计划的 `blocked_gpu_occupied`。GPU 初始化尝试 1 次，实际捕获 0 次；首次失败有启动记录，但没有调用 `/start_profile`，Nsight 日志明确记录 `No reports were generated`，所属容器已退出、GPU 已释放。失败计划、启动记录、日志和监控归档于 `fullwave/initialization-failure/`，先前占用状态保留在 `fullwave/history/`。准备命令、formal 源码和二进制 audit 见 `fullwave/plan.json`。这项仍需要约 30 分钟的 8 卡独占窗口，本提交不是全部实验完成的声明。

保留的工作树可使用修正后的 `fullwave-formal` 计划执行。脚本只停止本任务所属容器；同一 run 不重复启动，campaign 的 `capture-started.json` 以独占创建保证不同 run-id 也不能再次触发捕获。目前该 marker 尚不存在。

```bash
/home/o_qinjin/.venvs/agentx/bin/python \
  .runtime-cache/h20/m2-calibration-fix-20261005/repo/tools/profile_migration_fullwave.py \
  --project-root /home/o_qinjin/Async_MoE --run-id fullwave-formal --execute
```

采集之后的 CPU 分析路径为：用 `nsys export --type sqlite` 导出 `nsys.1.nsys-rep`，再执行：

```bash
/home/o_qinjin/.venvs/agentx/bin/python tools/analyze_async_chain.py \
  .runtime-cache/h20/m2-calibration-fix-20261005/fullwave-formal/trace.sqlite \
  /tmp/async-moe-fullwave-chain.json.gz \
  --model-config validation/agentx/2026-10-05/migration-inputs/raw/expert-on-v7/model-config.json \
  --context validation/agentx/2026-10-05/migration-model-calibration-fix/fullwave/context.json \
  --attention-cost-model validation/agentx/2026-10-05/async-hardening-a/attention-cost.json
/home/o_qinjin/.venvs/agentx/bin/python tools/compare_migration_fullwave.py \
  --project-root /home/o_qinjin/Async_MoE \
  --fullwave-chain /tmp/async-moe-fullwave-chain.json.gz \
  --output /tmp/async-moe-fullwave-difference.json
```

差值以 full-wave 为分母，按 query/prefix/mode/source 完全相同的批次配对，对两个 cohort 和 pooled 分别检查 ≤1.5 pp；未匹配的 forward 单列，版本差异限制单列。不将 full-wave 标签用于重新归一化 FFN。即使未来差值通过，本轮其余失败项也使 G1 保持不判定，须先复核下一阶段计划。

### 验证

原模型检查点的完整 CPU 测试 143 项通过。本次修正后 isolated CPU 测试 117 项通过（未初始化 SGLang 子模块的 27 项另在主工作区检查）；新增校准测试确认正常过滤 decode 不会误判为 trace 缺失，但 partial trace 仍拒绝。真实 EP8 cohort 的 CPU full-wave 预检完成，43×8=344 个 W13 组均包含全部 8 source；这只是模型路径验证，不能替代实测差值。

35 份修订前后输入 hash 相同，模型参数只有 attention_rule 改变；固定 source 路径未归因残差最大 8.19e−12 ms。模型的一轮修订、机制和 AgentX 指标完全保留，没有再修模型。`manifest.json` 的 `analysis_source_files` 保留原分析源码 hash，`source_files` 记录交付的采集/分析工具版本。GPU 捕获路径仍未实跑。

采集修正合入主工作区后，完整 CPU 单元测试 **144 项通过**；原有 88 个用户文件内容仍保留。

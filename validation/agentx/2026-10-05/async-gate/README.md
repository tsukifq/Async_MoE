# 异步基础门槛：固定 2-source

按 [2026-10-05 新计划](gate-plan.md) 执行，补充门槛结果：**未通过**。
基础配置采用 formal 的固定 2-source；未启用 lane 或优先级实验。已有正确性、机制、到达率和单请求证据保留，不重做 GPU 实验。

## 新测的结果

| 检查 | 结果 | 门槛 |
|---|---:|---|
| 连续发送 | 1834.00 秒，918 请求 | ≥1800 秒 |
| 请求状态 | {'COMPLETED': 918} | 全部完成，0 错误/超时 |
| 首 5 分钟延迟几何均值 | 13.366721 s | 与尾窗比较 |
| 尾 5 分钟延迟几何均值 | 16.606405 s | 首尾请求顺序完全相同 |
| 首尾漂移 | +24.237% | 绝对差 ≤3% |
| allocator retry | 0，8 DP 均采集 | 0 |
| GPU 显存持续增长检查 | True | 后期窗口无持续增长 |
| RSS，首/尾/最大 | 30206.2 / 30357.0 / 30357.0 MiB | 记录走势 |
| wide-long burst 公版延迟几何均值 | 17.485229 s | 8 条同时提交 |
| wide-long burst fixed2 延迟几何均值 | 17.299143 s | 同一组 8 条 |
| burst fixed2 相对公版变化 | -1.064% | ≤+3% |

![Soak 延迟与每卡显存](soak.svg)

0.5 RPS 固定间隔循环回放冻结 AgentX64，radix 关闭，输出 1 token。发送窗 1836 秒，最后一次计划发送在 1834 秒；首尾窗分别为 0–300、1536–1836 秒，包含相同顺序的 150 条请求，不在循环之间重启或清缓存。

DP8+EP8、global chunk 32768/per-DP 4096、graphs 关闭，镜像及参数与 formal 原样对齐。仅增加 owned 容器名字和 opt-in allocator 查询 hook；该 hook 只扩展 `/server_info` 的 CPU allocator counters，不包装 forward、不增加 CUDA 同步、事件或张量回读。GPU monitor 每秒，allocator/RSS 每 30 秒，最终再取累计计数。

显存判定预先设定为后期 5 分钟中位数连续上涨且净增超过 64 MiB，或最后三个完整后期窗口持续上涨超过 64 MiB时失败；缺失样本或环境异常也失败。完整每卡时间序列和窗口中位数保留，不能由此排除更小、更慢的泄漏。

burst 先完成同样的 formal warmup 和 wide-long warmup，再测量一块。8 条请求必须在 100 ms 内提交，主指标为 actual send 到验证完 usage/SSE DONE 的延迟几何均值。只用于 3% 回退门槛；不把单块结果称为精确性能提升。

## 复用证据与迁移输入

本轮整体未通过，原因是 soak 首尾漂移 +24.237%。918 请求均成功，累计 allocator retry/oom 为 0，显存已进入平台；这些结果不能抵消延迟漂移失败。循环回放中 DP3 的 waiting queue 从约 1–2 个累积到 6 个，每个完整 64 请求循环的最长延迟由 39.94 s 增至约 123.70 s。详见 `soak-diagnosis.json`。

固定的 64 请求循环是 DP8 的整数倍，round-robin 可能反复将同一批长请求分给同一 DP。当前证据支持负载积压，尚无干预或同样长时间的公版对照来区分可持续到达率、负载分配和异步运行时的影响。保留失败判定，不改 3% 门槛、不丢弃首窗、不用内存稳定代替延迟稳定；本轮不转入迁移实现。

`reused-evidence.json` 保存已有 0.25/0.375/0.5、单请求和 full-wave 对照的源文件哈希、原统计量和重复块数。原报告的统计资格保留；新计划采用基础回退门槛，未重新宣称 1% 级别的精确结论。

阶段 A 的 fixed2/lane `summary.json` 已补 `migration_input`，可独立重算。整组 queued GEMM 与截取到 S 组启动前的实际 GEMM 区间分别统计；口径和数字见 `migration-input.json`。当前输入按所附 reproducer 得到 fixed2 queued GEMM p50=2.201264 ms，不能直接复现计划背景引用的 1.63/3.46 ms，未用这些估计作为 gate。

权重实际尺寸见 `migration-preflight.json`，下一阶段的 fetch/分担路径和 microbenchmark 设计见 [migration-next.md](migration-next.md)。本轮没有启用迁移，不能声称已获得迁移收益或通过多代迁移压力检查。

## 复现

```bash
python tools/run_async_gate.py --project-root /home/o_qinjin/Async_MoE --run-id UNIQUE_ID
# 先检查 dry-run plan.json，再使用新的 UNIQUE_ID 加 --run 执行。
python validation/agentx/2026-10-05/async-gate/build_report.py --raw /path/to/gate-run
python -m pytest -q tests/unit/test_async_gate.py tests/unit/test_async_chain.py
```

服务命令、ledger、GPU/allocator/RSS 采样、summary/verdict 与启动脚本源码已归档。原始 server log、完整 metrics 和运行时位置由 `artifact-index.json` 的大小与 SHA256 标识；保留运行时脚本的启动版本。主仓库验证目录在 GPU 服务停止后提交。

## 修正判定：运行时平稳性（2026-10-05）

按后续 M0 收尾计划新增 [soak-stationarity.json](soak-stationarity.json)，没有重跑、覆盖或删除原 verdict。跳过启动窗口0后，窗口1→5的DP3 forward速率 +1.133%、tokens/forward −0.138%、全部DP吞吐 +0.399%，均在3%以内。DP3对应arrival slot2，每循环654099 token；提供负载超过实测服务速率，预测延迟每循环 +6.98437s，实测 +6.97938s，误差0.0716%，满足预设20%门槛。饱和由每条prefill日志的正等待队列推断，原日志没有global forward ID。

原端到端延迟判定仍为 FAILED；M0按新增运行时平稳性门槛关闭。918/918完成、allocator retry/oom=0、显存平台和环境判定原样保留。该关闭不等于端到端长soak已通过，也不等于获得迁移收益。完整口径、窗口token数和M1输入见 [migration-inputs/README.md](../migration-inputs/README.md)。

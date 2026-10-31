# Microbenchmark 与端到端 Benchmark

## 后续主对照约定（2026-10-23）

按用户决定，后续主 benchmark 直接比较 **AsyncMoE 已验证配置 vs 现有公版默认 P0（BM128、`CUDA_DEVICE_MAX_CONNECTIONS=8`、原 padding）**，报告相对公版默认配置的端到端整体收益。模型、拓扑、请求序列、缓存条件与测量协议继续按对应实验统一控制。

BM64 / 连接数消融保留为按需归因材料。常规 benchmark 沿用默认 P0，无需重复四组参数矩阵。执行细则与已完成消融见[当前 prefill harness 的基线约定](../.runtime-cache/h20/prefill-e2e-bench-20261015/repo/benchmarks/README.md#后续主对照约定2026-10-23)。

Benchmark 分为两层，独立报告、独立校准噪声，不能用单层加速比代替整模型收益：

**端到端首期仅针对 DP+EP prefill，变化请求到达率。** 固定模型与并行拓扑，每个请求生成一个 token，使用可重放的 open-loop 时间表（固定间隔/Poisson）扫描负载。报告 TTFT 分布、实际 RPS/输入 tokens/s、完成率、积压及逐 DP 工作量。Decode 和其他并行策略暂不实施。具体测量窗口、缓存和发生器规则见 [首期设计](../docs/PROFILING_BENCHMARKS.md#首期端到端dpep-prefill-到达率曲线)。

数据使用 **AgentX 固定子集**：按完整请求的输入 token 长度分层抽样，冻结来源 ID、正文 hash 和抽样 seed；A/B 和所有到达率点复用同一子集。多轮上下文从数据集重建，不依赖本次生成结果。现有按输出成本选完整 trace 的子集工具保留原用途；prefill 子集选择器尚待实现。

| 层级 | 测量对象 | 主要指标 | 当前入口 |
|---|---|---|---|
| Microbenchmark | kernel、dispatch/combine、FFN、完整单个 MoE 层 | 延迟分布、有效工作量、容量放大、显存；有持续运行模式后再测吞吐 | grouped GEMM 工具；`tools/bench.py run` 当前运行隔离 MoE 层 |
| 端到端 | 完整模型的真实请求，从客户端发送到输出；随后扩展并发负载 | TTFT、TPOT/ITL、请求延迟、输出 tokens/s、请求完成率、显存 | `tools/run_chunk_prefill_compare.py` 当前仅单请求冷缓存长 prefill、一个输出 token |

单个 MoE 层即使包含 dispatch→FFN→combine，也属于 microbenchmark。当前端到端 case 不能衡量持续 decode、并发吞吐或 SLO 下的容量；这些是待实现的端到端套件，不是已有能力。CPU 协议检查属于 correctness test，不产生性能成绩。

新 run 的 manifest 使用 `contract.benchmark_level=micro|end_to_end` 和 `benchmark_scope` 明确分类；比较器按不可变 contract 拒绝跨层级或跨 scope 比较。旧记录不回填分类，新旧 contract 不一致时需要重新运行，不能放宽契约。两层分别执行 A/A 和已知增量正对照；micro 定位局部差异，端到端验证用户可见收益。

## 现有开发检查

- `async_deepep/fp8_streaming_layer_smoke.py`：小型 source-lane / rank-merge 层测量入口；支持随机 FP8 权重、独立 dense oracle 和保存逐元素对照输出。
- `async_deepep/layer_tail_contract.py`：CPU 确定性时序契约。
- `async_deepep/grouped_gemm_launch_threshold.py`、`gemm_parity_sweep.py`：小型 grouped FFN kernel 工具。

GPU 二进制输出和日志留在 `.runtime-cache/`，精简的原始 JSON 进入 `validation/`。新的 H20 FP8 测试见 [测试记录](../docs/H20.md)；没有新的 B200 或完整服务资格结果。

分层套件、固定工作负载、A/B 统计与回归规则见 [Profiler 与 Benchmark 设计](../docs/PROFILING_BENCHMARKS.md)。P0 已提供以下入口；当前 smoke 仍是逐代同步的隔离单层测试，不能作为持续流水吞吐测量。

## CPU 上检查配置和分析证据

```bash
python3 tools/bench.py validate --suite dev-h20
python3 tools/bench.py analyze --run validation/source_lane/rank-merge-t512.json
python3 tools/bench.py analyze --run .runtime-cache/bench/a-0
```

`validate` 仅检查配置，不能替代 GPU 资格。`analyze` 支持原 v1 smoke JSON 与新 run 目录，重新检查所有 rank、代数、warmup、时间和原 pooled aggregate；新 run 还检查原始文件 SHA256 与 manifest。报告保留 pooled-rank 分位数，新增逐代最慢 rank 的分布和每 rank 的分布。它们均为 rank 局部区间，不能当作跨 GPU 全局 makespan。旧文件缺少完整 provenance，因此只允许分析，不能直接交给 `compare`。

## Microbenchmark：在 GPU 环境运行单层配对

使用装有匹配 PyTorch、DeepEP、DeepGEMM 扩展的 Python，从仓库根目录运行。内置 `dev-h20` 是两个待 GPU 资格验证的 EP4/FP8 case：每 source 1 或 256 token、capacity=1024、H=4096、I=2048、top-k=6。包含随机权重和 dense reference；不是 EP8 global B1 测试。

以下运行一个独立配对 block，仅切换有效行 activation：

```bash
python tools/bench.py run --suite dev-h20 --case small-ep4 \
  --arm baseline --pair-id activation --repeat-id 0 \
  --ffn-variant baseline --output .runtime-cache/bench/a-0
python tools/bench.py run --suite dev-h20 --case small-ep4 \
  --arm candidate --pair-id activation --repeat-id 0 \
  --ffn-variant active --output .runtime-cache/bench/b-0
python3 tools/bench.py compare \
  --baseline .runtime-cache/bench/a-0 --candidate .runtime-cache/bench/b-0 \
  --allow-difference treatment.environment.SGLANG_DEEPEP_STREAMING_HOPPER_ACTIVE_ACTIVATION
```

每个 `run` 的每个 case 启动独立 worker 进程，默认 `--profile off`，关闭内置 timeline。`--rank-merge 0` 选单 lane control；`--rank-merge 1` 默认 full wave。`--ffn-variant active-pool` 增加 scratch 复用。P0 不支持 steady-state 或 timeline 模式，未知参数直接报错。

一个 block 只输出探索性 ratio，状态为 `INCONCLUSIVE`，不把 rank/iteration 数算成独立重复。继续使用新的目录和 `--repeat-id 1/2/3/4`，相邻 block 交替 AB/BA 顺序，再将全部目录传入 `--baseline` 和 `--candidate`。至少五个配对 block 才给 bootstrap 区间；五个是起始预算，不保证统计功效。`--threshold` 默认 0.03，需依据 A/A 噪声校准。

比较要求双方 `pair-id/repeat-id` 完全对应、同臂配置和源码一致、GPU 环境一致、输入与计时契约一致。优化开关或源码差异必须通过精确的 `--allow-difference treatment.*` 字段声明；不能放宽输入、shape 或 timing contract。OOM/超时/缺 rank 不会被丢弃来凑配对。复制同一次执行的目录也不能增加独立重复数。

每个新目录保存 `manifest.json`、`status.json`、逐 case 原始 JSON、`samples.jsonl`、日志、命令和 `summary.json`。源版本记录包括仓库及子模块 SHA、tracked diff、untracked 文件 hash；未跟踪文件正文不自动归档，重要改动应提交后再作正式资格。记录包元数据不能独立证明安装的 native 扩展与仓库源码匹配，仍需在已构建验证的环境执行。显存峰值沿用旧 smoke 的含 warmup 口径，报告明确标注。

已有目录一律拒绝覆盖，包括失败的 run。默认单 case 超时 900 秒，可用 `--timeout` 修改；超时/中断清理本次启动的进程组，并保留失败状态和日志。离线命令默认向 stdout 输出，`--output` 只能写新文件。退出码：0 表示正常完成分析（包括不确定），1 表示正确性失败或性能回归，2 表示输入无效或执行未完成；CI 应读取 JSON 状态，不能把退出 0 等同于性能提升。

## 端到端 Benchmark：服务的无采样测量与诊断

`run_chunk_prefill_compare.py` 默认 `--profile off`，直接启动服务，不加载 Nsight，不打开 layer NVTX，也不调用 `/start_profile`。`trace` 恢复原短窗口诊断流程，capture 外的计时仍标为受 Nsight/NVTX 包装影响，不能进入正式比较。

```bash
python tools/run_chunk_prefill_compare.py --arm asyncep --global-chunk 16384 \
  --ffn-variant active --profile off --repetitions 3 \
  --asyncep-revision fd0d1e3cfd7f927be879272f644e5421d67f6478 \
  --pair-id service-active --repeat-id 0 --run-id service-active-off-0
```

诊断另跑一次，换新的 `--run-id` 并加 `--profile trace`。此入口仍依赖已有容器、模型和固定 AgentX prompt；保留原先的 GPU 空闲检查和容器 owner 清理。每个服务进程内的 `--repetitions` 不是独立 block，多个 block 必须重新启动服务。

原有 `*-results.json` 路径保持兼容；统一 run 位于 `.runtime-cache/agentx-chunk-<chunk>-<run-id>/<arm>/`，可用 `tools/bench.py analyze/compare`。服务正确性状态仅证明请求完成和 token 覆盖，不能替代整模型数值/质量评估。P1 的细粒度事件、异构/空 source case 和持续流水 runner 尚未实现。

单请求入口默认预热 **2** 次（`--warmups`）。此前只预热 1 次时，5 组中有 3 组的第一个测量值最慢。

### Open-loop cohort 的口径

`run_prefill_rate_compare.py` 每次运行写一个 `cohort.json`，登记为 `cohort` case，其余原始文件登记为 `raw`，因此可以直接交给 `tools/bench.py compare`。

- **主指标**是全部请求延迟的几何平均（`request_latency_geomean_s`）。两侧回放同一批冻结请求，两次运行该值之比就等于逐请求延迟比的几何平均。
- `cohort_makespan_s` 取最后一条请求的 stream end，不再取 drain 轮询循环的退出时间（旧值按 0.2 s 量化）。它和 `cohort_input_tokens_s` 都只反映最后完成的那条请求，`makespan_request` 会写明是哪一条。旧 24 条子集里，每一轮都是序号 23 决定总时长。因此这两项不作为吞吐结论。
- 请求未全部完成或发送迟滞超出预算时，判为 `FAIL`；不会因此读不出这次运行。

### 测量期 GPU 环境

两个服务入口只在测量窗口内运行 `benchmarks/common/gpu_monitor.py`（单请求为全部计时请求，cohort 为发压加 drain），默认每秒采样一次，原始样本写入 `gpu-monitor.jsonl`，汇总写入结果 JSON：

- 出现不属于本容器的 GPU 进程（以 `docker top` 的宿主 PID 为准）、热或硬件降频（`hw_slowdown`、`sw/hw_thermal_slowdown`、`hw_power_brake_slowdown`）、采样出错或采样间隔超过 5 倍周期时，`qualified=false`。
- `sw_power_cap` 只记录比例，不判无效。
- `compare` 中任一对的环境不合格，该 case 判为 `INVALID_ENVIRONMENT`。旧数据没有监控记录，报告为 `environment_verified=false`。

### 独立重启的 A/A 与 A/B

`tools/run_paired_restarts.py` 按 AB、BA 交替执行若干独立重启块。每次启动前等待 GPU 空闲；任何一次失败就停止。最后在 `.runtime-cache/paired/<pair_id>/` 写入 `ledger.json` 和 `comparison.json`。两臂参数相同、只是标签不同时，就是 A/A 噪声测量。

```json
{"runner": "cohort", "pair_id": "public-aa-cohort-20261004",
 "common_args": ["--subset", ".runtime-cache/prefill-rps-20261002/subset", "--rates", "0.5", "--arms", "public"],
 "baseline": {"label": "public-a", "args": []},
 "candidate": {"label": "public-b", "args": []}}
```

```bash
python tools/run_paired_restarts.py --plan aa.json --repeats 5        # 只打印顺序
python tools/run_paired_restarts.py --plan aa.json --repeats 5 --run
```

`--arm-label`、`--pair-id`、`--repeat-id`、`--run-id`、`--output` 由驱动脚本设置，计划文件里不能写。做 A/B 时，必须在 `allow_differences` 中显式列出允许不同的 `treatment.*` 路径。

### 缩短 cohort 扫描时间

`run_prefill_rate_compare.py --rates 0.25 0.375 0.5` 现在为每个配置只启动一次服务、预热一次，按给定顺序运行三档。每档请求必须全部完成；下一档开始前要求 `/flush_cache` 成功。每档保留独立 manifest、请求记录、GPU 监控和结果，`session-<arm>/timing.json` 记录启动、预热、各档和退出用时。失败会停止该服务，不继续污染后续档位。就绪轮询为 2 秒，容器停止超时为 5 秒；清缓存后的固定等待和运行之间的固定等待已移除。

配对计划可将单个 `candidate` 改成非空的 `candidates` 数组；每个元素仍为 `{"label": "...", "args": [...]}`，可单独声明 `allow_differences`。同一块公版仅测一次。三个配置的顺序依次为 ABC、BCA、CAB；两个配置仍为 AB、BA。所有配置必须使用相同的到达率顺序。三个配置、三档、三个重启块共启动 **9 次**，而非逐档两两比较所需的 36 次。

多候选或多档的 `comparison.json` 按 `comparisons[候选标签][到达率]` 分别统计。单候选单档保留旧格式。独立样本数是重启块数，同一进程的多档、共用公版的多个对比都不能增加独立样本数；3 块仍只报告探索性比例。进程复用方式、预热策略和到达率顺序写入不可变 contract，不与旧的逐档独立重启结果混算。需要在当前启动结束后停止队列时，在 `.runtime-cache/paired/<pair_id>/` 中创建 `STOP` 文件，已完成的结果会保留。

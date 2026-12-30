# Async MoE

[English](README.md) · [构建](docs/build.md) · [自动调优与对照测试](docs/tuning.md) · [执行设计](docs/design.md) · [动态专家放置](docs/adaptive.md) · [H100 实测](docs/measurements/) · [H20 实测](docs/validation.md) · [参与开发](CONTRIBUTING.md)

Async MoE 面向多轮 Agent 推理的 **Prefill 阶段**。同一轮中，有些卡只需处理短增量，有些卡还在读取很长的 KV 前缀。接收卡按专家合并先到的行，提前启动 FFN。某个来源在本卡的工作完成后，即可独立回传。

整模路径基于 **DeepEP 2.6 direct** 和 **SGLang 0.5.23**，为 DeepSeek V4 Flash FP8 提供单机四卡和八卡的 [H20 与 H100 配置](docs/hopper.md)。也可以通过[独立 API](docs/api.md) 接入自己的 FFN。

| 模式 | 执行方式 | 每卡每层的专家布局 |
|---|---|---|
| `public` | 基准脚本中的上游 DeepEP 2.6 direct 对照 | 与 `async` 的拓扑和主专家数一致 |
| `async` | 按专家聚合先到的行，按来源提前回传 | 四卡每卡 64 个主专家，八卡每卡 32 个 |
| `rawopt` | 异步执行，分块选择物理副本 | 仅八卡，每卡 32 个主专家和 2 个副本，默认固定布局 |

建议先测 `async`。使用 `rawopt` 时可分别开启[注意力耗时估计](docs/design.md#optional-expert-replicas)和[动态换槽](docs/adaptive.md)。逻辑专家选择保持不变，物理分组变化可能影响浮点归约顺序和贪心输出。

**研究候选版 0.2.0rc1** 的[验证范围](docs/hopper.md#evidence-and-limitations)按卡型和卡数列出。H20 保留历史成绩，本次未在 H20 上复测。安装包内容、升级与回退方式见[发布说明](docs/release.md)。

## 先在 CPU 上理解调度

用 Git 获取源码，运行演示只需要 Python 3.10 或更新版本。

```bash
git clone --depth 1 --branch codex/hopper-release https://github.com/tsukifq/Async_MoE.git
cd Async_MoE
python -S -m examples.plan_prefill
```

示例中两个来源分别为同一专家提供 24 和 40 行，合起来正好是一个 64 行的计算块。最后一路尚未到达时已经可以开工。空来源和最后不足一块的行也有对应的输出。CPU 示例只演示行归属和调度决策。

## 从哪里开始

| 想做的事 | 入口 | 支持范围 |
|---|---|---|
| 看懂分槽与跨来源合并 | [CPU 调度参考](async_moe/schedule.py) | 来源数、专家数、对齐粒度可配 |
| 验证完整单层 | [四卡和八卡合成测试](tests/integration/ep8_ffn.py) | 实际运行 FP8 GEMM、SwiGLU 和回传，无需模型文件 |
| 对比服务吞吐 | [SGLang 入口](integrations/sglang/launch.py) | SGLang 0.5.23，单机 H20 或 H100，EP4 或 EP8，DeepSeek V4 Flash FP8 |
| 接入自己的 FFN | [独立 API](docs/api.md) | BF16 或 FP8 通信，已验证单机 H20 EP2/4/8 |
| 构造多轮工作负载 | [会话基准](benchmarks/agent_sessions.py) | 前缀与增量长度可配，逐会话串行，跨会话并发 |

独立 API 为每个就绪来源触发一次回调。整模路径还包含跨来源拼块、图调度、紧凑输入与副本选择。两条路径的性能结论需要分别验证。

## 为什么需要整套执行路径

- **按来源到达。** 同一 token 给同一张卡只发送一份激活。接收端按来源发布就绪信号，空来源也会完成协议。
- **跨来源合并。** 先计算每个专家凑满 64 行的部分，最后再补齐尾块。GPU 在线决定各专家占用的行数，主机利用已有 DP 计数减少空提交。
- **复用与回传。** 已知只有一个活跃来源时，可以直接写入 GEMM 输入。多来源时聚集本轮要用的行，保留 W2 输出位置映射。计算区与回传区各自遵守复用条件。
- **可选副本。** 每卡 32 个主专家加 2 个副本。在线路由只在同一逻辑专家的物理副本之间选择。可以额外启用基于前缀与查询量的注意力耗时估计，参数针对当前 H20 配置。

## 在 H20 和 H100 上运行

按[构建说明](docs/build.md)重新安装 Python 包、编译原生扩展并准备 `build/runtime`。启动器默认自动识别同一 NVLink 域内的可见设备，使用前请自行核对互联拓扑。四卡和八卡都保持每个 attention rank 分块 4,096 token。可用 `--profile` 显式指定配置，实际启动时会核对可见卡的型号与数量。

| 配置 | FFN 的 SM 预算 | 首批等待上限 | 首批目标行数 |
|---|---:|---:|---:|
| `h20-ep4`、`h20-ep8` | 78 | 96 μs | 3,072 |
| `h100-ep4`、`h100-ep8` | 132 | 64 μs | 2,048 |

预算随可见设备的 SM 数量封顶。首批有效输入门限默认均为 3,072 token。可通过 `--gemm-sms`、`--first-wait-us`、`--first-rows` 和 `--first-tokens` 调整。H100 四卡默认使用锁页主存保存输入嵌入表，单卡需要约 0.95 GiB 的额外锁页内存。启动时会核验整张表。H100 不使用 H20 的注意力时间拟合系数。

H20 四卡沿用八卡调度参数。内置配置是调优起点，历史回放成绩对应当时各自的参数、拓扑和负载。

```bash
python -m integrations.sglang.launch async --runtime build/runtime --check

# 以下两条命令仅用于八卡冗余专家
test -f build/replicas.json || python -m async_moe.ep8 build/replicas.json
python -m integrations.sglang.launch rawopt --runtime build/runtime --check --layout build/replicas.json
```

将 `--check` 换为 `--model /path/to/checkpoint` 可以启动本机服务。两种模式都使用异步预填充。在无 GPU 的开发机上，可加 `--profile h100-ep4 --dry-run` 查看启动参数。默认示例无需任何特定 trace。另开终端运行会话基准。

```bash
python benchmarks/agent_sessions.py --suite --warmup 2 --freeze-gc
```

基准依次测混合长度、等长、单会话。用独立进程交错重启，按服务端真实缓存命中数换算新增 token/s。运行 `python -m benchmarks.check_tokens` 可额外检查 9 组固定输入的首 token 和前五候选。在参考环境中，开启副本后有一组首 token 发生变化。单层合成检查通过也不能保证整模输出逐位相同。

## 自动调优与端到端对照

[四套 JSON](async_moe/configs/sm90) 按 GPU 型号和 EP 规模区分参数。启动时优先使用显式命令行参数，接着是 `--config` 指定的文件或 `ASYNC_MOE_CONFIG_DIR` 下的同名文件，最后使用内置配置。支持单机同型号整卡，运行前用 `nvidia-smi topo -m` 核对 NVLink 连接。

按[构建说明](docs/build.md#gpu-reference-environment)准备好依赖，在干净源码树里用下面的命令一次构建两个隔离的运行目录。公版使用上游 DeepEP 2.6.0，两边共用相同的模型处理、拓扑和显存策略。脚本会生成默认的 `build/replicas.json`，无需重复生成。已有异步环境可[单独构建公版](docs/tuning.md#manual-setup)。

```bash
bash tools/prepare_pair.sh
source tools/hopper.sh
export PYTHONPATH="$PWD:$PWD/build/extension${PYTHONPATH:+:$PYTHONPATH}"

# 只预览计划，无需 GPU
python -m benchmarks.autotune --profile h100-ep8 --dry-run

# 设置 MODEL 为本地模型目录，在分配的同一组卡上运行
python -m benchmarks.autotune --model "$MODEL" --workload long --output results/search
ASYNC_MOE_CONFIG_DIR="$PWD/results/search" python -m benchmarks.benchmark_e2e \
  --model "$MODEL" --workload long --pairs 3 --output results/compare
```

两个脚本默认比较 `public` 和 `async`。调优各自筛选预算，再测试调度参数，反向复测前两名，按固定请求集的请求吞吐选优，平分时取 P95 更低者。每个候选都独立启动服务。正式测试重新启动服务并交替顺序，结果写入 `results/compare/report.json`。需要严格指定调优结果时，改用 `--config results/search/h100-ep8.json`，文件名与硬件和卡数对应。

默认长预填充使用每卡一个会话、每个会话四轮的合成输入，最长 92,672 token。每个请求仅生成一个 token。报告同时列出请求吞吐、新增 token 吞吐、缓存命中、P50/P95/P99 和耗时。两边命中数不一致时，优先看固定请求集的完成时间。这个负载与下方的历史回放分别报告。

EP8 可以选择 `--modes public async rawopt --layout build/replicas.json`。近期 H20 实验中的第二批 FFN 提前启动和空计算节点跳过默认关闭。先在目标机验证四种开关组合，再用 `--overlap` 加入搜索。详见[验证和调优流程](docs/tuning.md#optional-ep8-experiments)。

## 学习和复用专家布局

按[动态放置说明](docs/adaptive.md)构建适配器。启动 `rawopt` 时加 `--adaptive-slots 2 --adaptive-budget --placement-log-dir build/profile1`，允许控制器根据历史访问量分批调整两个冗余槽。预热完成且请求排空后，[导出布局](docs/adaptive.md#reuse-a-learned-placement)。下次启动将 `--layout` 指向导出的文件，省略 `--adaptive-slots` 即可固定权重位置并保留在线分流。

## H100 八卡公开合成负载

候选版使用 DeepEP 2.6 direct 的内置配置，未额外调参。对 `long` 合成长预填充负载，每个模式与各自的公版交错重启三对，共 12 次独立启动。六对的逐请求缓存命中数均一致。

| 模式 | 请求吞吐变化 | P95 变化 | 每卡采样峰值中位数 |
|---|---:|---:|---:|
| async | +24.30% | −22.17% | 48.43 GiB |
| rawopt，固定 32+2 | +24.19% | −22.10% | 50.57 GiB |

两组对照各有独立的公版基线。每次只计时 32 个请求，无法据此判断两种异步模式间的微小差异。建议先用更省显存的 `async`。参见[运行命令与逐次结果](docs/measurements/#synthetic-long-prefill)，也可以在 CPU 上执行 `python -S docs/measurements/summarize.py` 复算。

## H100 八卡历史结果

DeepEP 2.6 direct、SGLang 0.5.23、DeepSeek V4 Flash FP8，单机八张 H100 80 GB。AgentX S-M6 长预填充回放分别调优，每种模式独立启动六次，每次两轮计时。P95 含排队时间。

| 模式 | 请求/s | 相对公版 | P95 | 每卡采样峰值中位数 |
|---|---:|---:|---:|---:|
| public | 6.429 | — | 15.862 s | 67.02 GiB |
| async | 8.170 | +27.08% | 11.887 s | 69.69 GiB |
| rawopt，固定 32+2 | 8.187 | +27.35% | 11.819 s | 71.83 GiB |

固定双副本相对纯异步只多 0.22%，每卡增加约 2.14 GiB。另一组八卡 H100、DeepEP 2.6 direct 开发版实验中，冻结预热学到的双副本布局使新增 token 吞吐在 AgentX 上提高 2.78%，切换到 OpenSWE 后降低 1.50%。建议先用 `async`。可用[脱敏窗口和参数](docs/measurements/)复算吞吐，原始回放输入未随包分发。

## H20 八卡历史结果

以下为八卡 H20 整模预填充的**新增 token 吞吐**相对[单独测量的上游 DeepEP 2.6 direct 基线](docs/validation.md#agent-replays)的变化。各组分别合并两次独立启动，扣除实际缓存命中，不计预热请求。

| Agent 负载回放 | `async` | `rawopt` 开启动态放置 |
|---|---:|---:|
| AgentX 独立任务预热 | +9.11% | +13.28% |
| OpenSWE | +7.30% | +8.87% |
| SWE-rebench | +3.04% | +2.59% |

[研究回放](docs/validation.md#agent-replays)的输入需另外准备。仓库提供可直接复测的[合成会话基准](docs/validation.md#end-to-end-suite)。三次独立配对中，`async` 的吞吐变化中位数分别为混合长度 **−11.89%**、等长 **+6.99%**、单会话 **+7.96%**。当来源到达时间接近时，小批 GEMM 和额外提交可能抵消重叠收益，建议按目标服务的前缀和到达分布复测。

## 适用范围和历史版本

当前版本是单机预填充研究原型，decode 由 SGLang 的常规路径处理。跨机、训练及其他模型形状尚未验证。当前构建按固定版本获取上游源码并应用补丁。[v1.5 及更早的版本](https://github.com/tsukifq/Async_MoE/tree/v1.5/releases)保留了各自的目录结构和构建说明。

本项目的原创代码使用 [MIT 许可证](LICENSE)。上游代码保留[对应的许可与声明](THIRD_PARTY_NOTICES.md)。

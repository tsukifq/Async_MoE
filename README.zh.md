# Async MoE

[English](README.md) · [构建](docs/build.md) · [执行设计](docs/design.md) · [动态专家放置](docs/adaptive.md) · [验证记录](docs/validation.md) · [参与开发](CONTRIBUTING.md)

当前分支为 `dev/async-scheduling`。查看[开发版整模结果与分析](experiments/README.zh.md)、[分次测量](experiments/results.md)和[无需 trace 的合成会话](experiments/service.md#start-with-generated-sessions)。默认运行路径保持不变。

Async MoE 面向多轮 Agent 推理的 **Prefill 阶段**。同一轮中，有些卡只需处理短增量，有些卡还在读取很长的 KV 前缀。接收卡按专家合并先到的行，提前启动 FFN。某个来源在本卡的工作完成后，即可独立回传。

整模路径基于 **DeepEP 2.6 direct** 和 **SGLang 0.5.23**，已在单机八卡 H20、DeepSeek V4 Flash FP8 上验证。也可以通过[独立 API](docs/api.md) 接入自己的 FFN。

| 模式 | 执行方式 | 每卡每层的专家布局 |
|---|---|---|
| `async` | 按专家聚合先到的行，按来源提前回传 | 32 个主专家 |
| `rawopt` | 异步执行，分块选择物理副本 | 32 个主专家和 1 或 2 个副本，默认固定布局 |

建议先测 `async`。使用 `rawopt` 时可分别开启[注意力耗时估计](docs/design.md#optional-expert-replicas)和[动态换槽](docs/adaptive.md)。逻辑专家选择保持不变，物理分组变化可能影响浮点归约顺序和贪心输出。

## 先在 CPU 上理解调度

用 Git 获取源码，运行演示只需要 Python 3.10 或更新版本。

```bash
git clone --branch dev/async-scheduling --depth 1 https://github.com/tsukifq/Async_MoE.git
cd Async_MoE
python -S -m examples.plan_prefill
```

示例中两个来源分别为同一专家提供 24 和 40 行，合起来正好是一个 64 行的计算块。最后一路尚未到达时已经可以开工。空来源和最后不足一块的行也有对应的输出。CPU 示例只演示行归属和调度决策。

## 从哪里开始

| 想做的事 | 入口 | 支持范围 |
|---|---|---|
| 看懂分槽与跨来源合并 | [CPU 调度参考](async_moe/schedule.py) | 来源数、专家数、对齐粒度可配 |
| 验证完整单层 | [八卡合成测试](tests/integration/ep8_ffn.py) | 实际运行 FP8 GEMM、SwiGLU 和回传，无需模型文件 |
| 对比服务吞吐 | [SGLang 入口](integrations/sglang/launch.py) | SGLang 0.5.23，单机 H20 EP8，DeepSeek V4 Flash FP8 |
| 接入自己的 FFN | [独立 API](docs/api.md) | BF16 或 FP8 通信，已验证单机 H20 EP2/4/8 |
| 构造多轮工作负载 | [会话基准](benchmarks/agent_sessions.py) | 前缀与增量长度可配，逐会话串行，跨会话并发 |

独立 API 为每个就绪来源触发一次回调。整模路径还包含跨来源拼块、图调度、紧凑输入与副本选择。两条路径的性能结论需要分别验证。

## 为什么需要整套执行路径

- **按来源到达。** 同一 token 给同一张卡只发送一份激活。接收端按来源发布就绪信号，空来源也会完成协议。
- **跨来源合并。** 先计算每个专家凑满 64 行的部分，最后再补齐尾块。GPU 在线决定各专家占用的行数，主机利用已有 DP 计数减少空提交。
- **复用与回传。** 已知只有一个活跃来源时，可以直接写入 GEMM 输入。多来源时聚集本轮要用的行，保留 W2 输出位置映射。计算区与回传区各自遵守复用条件。
- **可选副本。** 每层每卡 32 个主专家加 1 或 2 个副本。在线路由只在同一逻辑专家的物理副本之间选择。可以额外启用基于前缀与查询量的注意力耗时估计，参数针对当前 H20 配置。

## 八卡实验

按[构建说明](docs/build.md)准备原生扩展和 `build/runtime`，再运行以下命令。

```bash
python -m integrations.sglang.launch async --runtime build/runtime --check
python -m async_moe.ep8 build/replicas.json
python -m integrations.sglang.launch rawopt --runtime build/runtime --check --layout build/replicas.json
```

将 `--check` 换为 `--model /path/to/checkpoint` 可以启动本机服务。两种模式都使用异步预填充。`async` 每卡使用 32 个主专家，上面的 `rawopt` 示例每层每卡额外分配 2 个副本。需要给 KV 缓存多留空间时，可运行 `python -m async_moe.ep8 build/one.json --replicas 1`，启动时指定 `--layout build/one.json`。在参考模型上，每卡能省 1.008 GiB 权重显存。默认示例无需任何特定 trace。另开终端运行会话基准。

```bash
python benchmarks/agent_sessions.py --suite --warmup 2 --freeze-gc
```

基准依次测混合长度、等长、单会话。用独立进程交错重启，按服务端真实缓存命中数换算新增 token/s。运行 `python -m benchmarks.check_tokens` 可额外检查 9 组固定输入的首 token 和前五候选。在参考环境中，开启副本后有一组首 token 发生变化。单层合成检查通过也不能保证整模输出逐位相同。

## 学习和复用专家布局

布局文件决定每层每卡实际分配的冗余槽数。`--adaptive-slots` 决定其中允许在线换权的数量。单槽布局可用 `--adaptive-slots 1`。双槽布局设置同一参数时，第一槽固定，第二槽可换，两个槽都占用显存。

按[动态放置说明](docs/adaptive.md)构建适配器。启动 `rawopt` 时加 `--adaptive-slots 2 --adaptive-budget --placement-log-dir build/profile1`，允许控制器根据历史访问量分批调整两个冗余槽。预热完成且请求排空后，[导出布局](docs/adaptive.md#reuse-a-learned-placement)。下次启动将 `--layout` 指向导出的文件，省略 `--adaptive-slots` 即可固定权重位置并保留在线分流。

单槽布局允许在线调整时用 `--adaptive-slots 1`。在八卡 H20 上还可加 [`--peer-staging`](docs/adaptive.md#optional-peer-staging) 减少换权缓冲区和通信工作区。小批次换权耗时可能增加，建议在相同显存预算下比较缓存命中率和请求吞吐。

## 发布版测量

下表保留发布版的测量结果。开发分支另行配对重启，加入了公版 EPLB 对照，见[开发版结果与限制](experiments/README.zh.md#八卡端到端结果)。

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

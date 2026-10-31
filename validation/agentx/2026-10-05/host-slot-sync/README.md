# 早到达 source 的计算推进：host slot 同步修复

已在独立 worktree 实现并验证 opt-in 的按 lane 复用。受控 source 偏移实验中，
下一代早组的实际 W13 能在上一代无关慢组结束前执行。没有更改数学、分组策略、
主工作区的 submodule 指针或默认行为；尚未获得 AgentX64 到达率下的收益资格。

## 实现与依赖

DeepEP 基础版本 `9efb9bea77a4deb4c823f36d76be9a46e384c8e2`，实验分支
`experiment/h20-host-slot-sync`；修复已提交为 `8f0d458`，完整改动保存在 `implementation.patch`。
SGLang 使用独立、干净的 `9736c7d615e55d1e91372523f42bbd3a671bfbc9` worktree，
无需新增消费者接口：现有 per-lane release 在该 lane 的组计算与 return 后提交。
native 扩展和所有包文件的 hash 见 `build-manifest.json`。

该提交与已有构建使用的 `buffer.hpp` 字节一致，SHA256 为
`d5fc8191efeea086b89b4ad43cae32922823ef3944f1d0820f267aae2d654308`。
新 [async-gate 计划](../async-gate/gate-plan.md) 使用原 formal 固定 2-source 为迁移基础，
lane 仍为默认关闭的实验开关；本次提交没有切换主仓库 submodule 指针或门槛运行时。

| 开关 | 行为 |
|---|---|
| 默认全部关闭 | 原有 slot host synchronize 和整层 comm fence |
| `EP_STREAMING_SLOT_GPU_WAIT=1` | packed writer streams 在 GPU 上等旧 slot；整层 comm fence仍保留，用作对照 |
| 再加 `EP_STREAMING_SLOT_LANE_DRAIN=1` | writer 只等该 lane 的旧消费者完成；严格 per-lane 路径不再向下一代 comm stream 加整层 drain |
| `EP_STREAMING_SLOT_MAX_INFLIGHT=3` | 最多三个已提交、未 drain 的代，包括待提交的新代；提交前归还 credit，必要时 host 等最旧 drain |

每个 slot 保存各 lane 的独立完成事件，避免下一代清空 native 状态后丢失旧依赖。
该事件覆盖组计算、该 lane return 和 release/ACK。整层 drain 仍保留用于对象保活、
销毁与 credit；legacy whole-view release 回退到整层依赖。Transport ingress 的
generation-1 ACK 等待及 return buffer 的 reduce ACK 等待全部保留。

首次分配保留 allocation-stream fence。容量、dtype 或 layout key 变化时，先完整
drain 再重建，保护共享 symmetric region 的布局；动态 token/路由/组变化无需换 key。
Lane 模式拒绝 direct merged X。仅 H20 EP8 获得本轮 GPU 检查；其他 GPU 和 EP4
未做本轮资格。K=1/2/3 已测试；代码允许的更大 K 尚未验证。

K 与 SGLang 的 completed-result grace=4 不同；后者不是四个物理 transport 槽。
这里的 credit 不替代任何 ACK 或 reader/writer 依赖。

## 因果干预与实际 kernel

固定 source 7 的 producer delay，固定两个 source 一组，single packed slot。
每个 source 的下一代输入依赖自己的上一代 source-ready，保留所有结果用于 oracle。
事件探针默认 scratch 池开启；下表是区间开始早于上一代整层 drain 的次数，
不把事件区间称为纯 GEMM 执行时间。

| 对照 | 跨代提前次数 / 88 |
|---|---:|
| 原 host wait | 0 |
| 整槽 GPU wait | 0 |
| Lane wait，K=1 | 0 |
| Lane wait，K=2 | 53 |
| Lane wait，K=3 | 78 |

双槽原行为仅 11/88 个正差，且只有两个超过 0.1 ms，未表现出稳定跨代推进；
它不能消除已有的整层 comm fence。单纯将 host 等待搬到整槽 GPU 等待也不足以解耦。

另跑原行为和 lane 模式的 Nsight：各 1792 个 W13/W2/return kernel 全部通过
NVTX 与 launch correlation 匹配，没有漏配。下一代早组 W13 在上一代 lane 7
return 完成前启动：原行为 **0/88**，修复 **49/88**；其中 48 次还早于上一代
慢组 W13 开始。实际 kernel 分析见 `probe-*-kernel-analysis.json`。

![GPU 0 上原行为与修复的实际 kernel 时间线](early-source-kernel-timeline.svg)

这证明受控偏移场景下的跨代解耦，不是服务性能成绩。Nsight 与无采样结果分开报告。
粒度仍为 fixed2 的 source 组：组内两 source 都 ready 后才能计算，未改变分组算法。

## 正确性与压力检查

- 小输入、4096-token 容量、单/双槽、关闭 scratch 池、变化路由、空 source/全空、
  动态分组和容量缩小：1344 次分组对照逐位一致。
- 原行为与修复同 seed 的 **288 个输出 BF16 存储字节 hash 完全相同**。
- 全部小输入与偏移探针共 **3248 次独立 dense oracle 检查**通过；大输入只做逐位对照。
- K=1/2/3 控制与固定/轮换慢 source 的 24 代检查通过；实际 credit 限流触发，
  最大提交深度没有超过 K；所有检查 allocator retry 为零。
- 四个独立模型服务按 host-a / lane-a / lane-b / host-b 启动，八并发 AgentX 文本
  logprob，每组 4088 个位置。有限值和 null mask 检查通过；交叉平均差异
  0.08524/0.09113，匹配 A/A 约 0.08529/0.08762，满足预先使用的 smoke 门槛。
- `tools/check.py`：84 项 CPU 检查通过。所有模型服务已自动停止，最终八卡显存为零。

**压力覆盖限制：** 即使关闭 scratch 池并将 source delay 加大十倍，实际 GPU
推进仍最多观察到一代。已验证的是 K=3 提交上限及该负载下的复用正确性，尚未证明
source 真正领先两至三代时的安全。不能仅归因于 scratch；更深推进的其他约束需继续
通过 transport/stream trace 定位。

模型 logprob 为冒烟检查，不是质量评估。单请求长 prefill 的四次服务中位数约
12.95–13.02 秒，未显示服务加速。后续需在固定 AgentX64、0.375/0.5/0.25 RPS 下
独立配对比较，并记录 DP 工作量、TTFT 和 memory；未通过前保持开关默认关闭。

## 重现和证据

源 worktree 与 runtime 位于 `.runtime-cache/h20/host-slot-sync-20261005/`。
`check_slot_sync.py`、`probe_early.py` 和三个驱动脚本已归档；均需要现有 H20
容器环境，使用新输出路径。`model-smoke-commands.json` 保存实际服务命令。
原始 trace/日志保留在本地缓存，路径、hash 和大小见 `artifact-index.json`；
精简 JSON、patch、包构建 hash 和模型 logprob 记录保存在本目录。

本轮实现的环境设置：

```bash
EP_STREAMING_PACKED_BUFFER_SLOTS=1
EP_STREAMING_SLOT_GPU_WAIT=1
EP_STREAMING_SLOT_LANE_DRAIN=1
EP_STREAMING_SLOT_MAX_INFLIGHT=3
EP_STREAMING_DIRECT_MERGED_X=0
```

这些开关必须使用本目录 patch 对应的新扩展。修改主工作区 Python 或设置环境变量
不会让旧 DeepEP 二进制自动获得该实现。

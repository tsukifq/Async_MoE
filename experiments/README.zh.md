# 调度实验与后续工作

[English](README.md) · [现有执行路径](../docs/design.md) · [动态副本协议](../docs/adaptive.md)

`dev/async-scheduling` 从公开的 DeepEP 2.6 direct 版本分出。默认启动器不会加载这里的代码。不同实验各自构建 SGLang 目录，默认服务行为保持不变。

## 先在 CPU 上试跑

在本分支的仓库根目录，用 Python 3.10 或更新版本运行

```bash
python -m pip install pytest numpy
python -m pytest -q experiments
python -S - <<'PY'
from experiments.scheduling import second_gate, tile_delta
print(second_gate([0, 0, 0, 2048, 2048, 2048, 2048, 2048]))  # (5, 6, 8, 8)
print(tile_delta(70, 58, 6), tile_delta(64, 64, 6))         # -1 1
PY
```

| 方向 | 已保留的实验 | 还需要验证 |
|---|---|---|
| [提前启动第二轮 FFN](scheduling.py) | 对 5–7 个活跃来源的 EP8 短队列检查最坏到达顺序下的尾部容量。示例中分别等 5、6、8、8 个通知，空来源也发通知。图数不变，条件不满足时返回 `None` | 已对接可选原生提交器，待核对空图、小 GEMM、暂存搬运、峰值显存和来源回传时间 |
| [按 BM64 计算改派代价](scheduling.py) | `wave_quota` 保留早期 H20 当前层路由的配额计算，假设本来源在副本侧还没有积压。`tile_delta` 还可计算副本已有部分行时的变化。同一专家从 70/58 移 6 行能省一块，从 64/64 移 6 行会多一块 | 已按多来源预算回放，仍需考虑在线执行成本 |
| [同层 FFN 积压反馈](backlog.py) | 比较上一轮、此前同层均值和二者等权组合。每个计分段单独重置 | 测量下一轮 dispatch 前能拿到多少有效反馈，对照已有分块路由器，避免新增关键路径同步 |

### 提前提交第二轮 FFN

按[构建文档](../docs/build.md)准备 DeepEP 扩展、SGLang 0.5.23 和空闲八卡后运行

```bash
mkdir -p build
python -m async_moe.ep8 build/replicas.json
for delta in 0 1 2; do
  python -m experiments.prepare_gate "build/gate-$delta" --delta "$delta" || exit 1
  python -m integrations.sglang.launch rawopt --runtime "build/gate-$delta" \
    --layout build/replicas.json --check || exit 1
done
```

三个版本都使用 attention 耗时估计。对照组 0 计算相同的容量上界，第二张图仍等齐八路。1 和 2 分别在首轮通知数上加 1 或 2，第二张图还要等前一张图发布计划。后缀等齐八路，最后始终提交图 7。整条路径沿用原来的图数、缓冲区和完成事件。满队列、审计、单来源及无法证明尾部容量充足的情况均保持原计划。

每次早发有两种情况。满槽从剩余上界扣除 28,288 行。未满槽时，每个已到达的物理专家最多余 63 行，再给最坏情况下尚未到达的来源和最后一次对齐预留空间。按这两种情况中较大的上界验证剩余容量。

三个版本分别在 H20 EP8 上跑过 10 步构造输入，包括 5–7 个活跃来源和主槽极端偏斜。每组 482,123,776 个 BF16 元素及逻辑专家映射均无差异，1 和 2 的第二轮门限分别改变了 4 步和 3 步。测试还覆盖了 16 次单来源按卡调用。这里只验证提交和数值。

### 对照实际路由

[分块路由回放器](replay.md)从历史物理槽还原每个 token 的逻辑选择，再按 128 个 token 的块重算路由。每个候选都使用自己此前产生的积压。按来源的 token 数划分同一份 64 行改派预算，凑整时逐 token 检查真实目标集合，按最终路由统计去重后的本地和远端访问。

在两组 H20 EP8 诊断中，原路径逐位置复现了 3,307,908,816 个物理 ID 和 1,320,272 个有效 slot 的四项规划记录。多来源时，先取每层各接收卡未完成 BM64 行数的最大值再求和。反馈增益为 32、延迟 1 步时，AgentX 和 OpenSWE 分别下降 1.15% 和 0.26%。延迟 2 步时分别下降 0.93% 和 0.24%。仅按来源凑整时，接收侧对齐后的总工作量只下降 0.012% 和 0.073%。以上固定了原先的到达与完成窗口，不能换算成吞吐提升。

### 如何解读积压回放

用 `python -m experiments.backlog observations.npz` 读取[四个数组](README.md#replay-the-previous-forwards-backlog)。[合成用例](test_backlog.py)展示了边界条件。每卡在最后一个活跃来源回调时，统计尚未结束的非空 W2 槽的对齐行数。跨过该时刻的槽整槽计入。收尾时长只在本卡时钟上相减。

相邻两轮都要有积压，当前层还需有正的收尾时长。各主卡和副本卡对等权，包含没有访问的副本，实际平局跳过，预测平局得半分。此前在单机 H20 EP8、DeepSeek V4 Flash FP8、每卡 4,096 token 的固定布局诊断中，等权组合预测本地 FFN 收尾更慢的一侧，AgentX 为 69.67%（277 次 forward），OpenSWE 为 68.96%（457 次 forward）。这是探索性的排序命中率，不能据此推算吞吐收益。

## 两个独立的换槽实验

按[构建说明](../docs/build.md)准备 SGLang 0.5.23。每份补丁都从原始适配器单独生成，使用[应用命令](README.md#reproduce-the-two-placement-prototypes-separately)。只检查源码时加 `--sources-only`。整模对照使用编译过的提交器以及相同的初始布局和迁移预算。

- [延迟归并](patches/defer-counts.patch)在累计 65,536 个 token 后的首个四步边界再做计数归并。包括空闲卡在内的所有进程必须拿到一致、未填充的 DP8 计数，43 层每个真实 token 都必须有 6 条有效路由。各卡计数不一致可能导致集合通信挂起。此前每组两对启动，主机控制时间减少，但 OpenSWE 和 SWE-rebench 的吞吐分别变化 −0.06% 和 −1.11%。
- [更新恢复参照表](patches/learn-anchor.patch)在连续两次观察满足条件后，把已生效的布局设为恢复目标，每次服务最多更新一次。此前四组单次配对都减少了搬权量，吞吐变化为 −2.42% 至 +0.26%。

## 下一步要解决的问题

先把未完成的工作量归因到逻辑专家，结合目标卡真实可重叠的 attention 窗口选落点，扣除驱逐、搬权和发布成本。分开验证逐批路由与低频换槽。若引入同一专家的第三份物理拷贝，需要更新当前唯一副本约束，并保持每层全机额外 16 个槽的总预算。

用相同预热和独立重启跨负载比较 `async`、冻结与动态 `rawopt`。上游 DeepEP 2.6 和 SGLang EPLB 使用独立环境测量，EPLB 采用相同的副本预算。检查逻辑 top-k、权重、回传完整性和同路由数值，结合 EPLB 首 token 差异、实际新增 token 吞吐和 P95 判断能否合入。

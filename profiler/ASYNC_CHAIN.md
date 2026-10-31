# DP+EP prefill 时间链与迁移指标

统一分析器使用 Nsight 时间轴、CUDA launch correlation 和显式 scheduler/group/source/generation NVTX 身份，支持公版及异步路径。已验证的 AgentX 时间链见 [阶段 A](../validation/agentx/2026-10-05/async-hardening-a/README.md)。采样 hook 默认关闭，formal 性能测量不启动 Nsight 或时间链 hook。

```bash
python tools/analyze_async_chain.py TRACE.sqlite /tmp/chain.json.gz \
  --model-config /home/o_qinjin/models/DeepSeek-V4-Flash-FP8/config.json \
  --context validation/agentx/2026-10-05/async-hardening-a/fixed2/context.json
python tools/summarize_async_chain.py /tmp/chain.json.gz /tmp/summary.json
```

`summary.migration_input` 在至少两个 active DP 的 C4/C128 层，选取 attention 最晚结束的 source S 所在 GPU。按组统计不含 S、但包含 prefill 工作的早到组 W13/W2 GEMM：

| 字段 | 含义 |
|---|---|
| `all_early_gemm_kernel_sum_ms` | 所有早到组的 GEMM kernel 耗时之和 |
| `all_early_gemm_union_ms` | 这些 kernel 的区间并集，避免跨 stream 重叠重复计时 |
| `early_gemm_queued_after_attention_kernel_sum_ms` | W13 在 S attention 完成后启动的早到组，整组 GEMM 耗时；与用户提供的 `check_straggler_order.py` 口径一致 |
| `late_early_groups_starting_before_own_w13_kernel_sum_ms` | 上述组中 W13 先于 S 所在组启动的部分，仍为整组耗时 |
| `early_gemm_after_attention_before_own_w13_union_ms` | 实际处在 S attention 完成至 S 所在组 W13 启动之间的早到 GEMM 区间并集 |

同时保留 per-forward 求和、合格层数、全部 capture forward 数和缺失证据。p50/p90 使用 supplied reproducer 的离散 floor 分位数。公版没有显式 source 分组时返回缺失证据，不猜测组身份。

这些时间用于选择迁移候选；不是迁移后的端到端收益。需要另外扣除权重 fetch、token/output 搬运、SM 竞争及 downstream 依赖成本。混合组内各 source 的精确 GEMM 时间也不能从整体 kernel 得到。

新的异步门槛及长期运行入口见 [async-gate](../validation/agentx/2026-10-05/async-gate/README.md)。credit 等待频率不用于判定异步是否失败。

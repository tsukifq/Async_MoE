# 公版 prefill chunk 复测

本轮关闭 profiler，公版 SGLang `f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb`，
H20 DP8 attention + EP8。复用 89,016-token AgentX prompt，生成一个 token，
每档独立启动服务、预热一次、测量三次；每次请求前调用 flush cache。
其余配置沿用现有 runner（CUDA graphs/shared-expert fusion 关闭，显存比例 0.70）。

| Global chunk | 每 DP rank chunk | 请求完成时间中位数 | 三次范围 |
|---:|---:|---:|---:|
| 8192 | 1024 | 18.095 s | 17.957–18.142 s |
| 16384 | 2048 | 14.646 s | 14.644–14.703 s |
| 32768 | 4096 | 13.254 s | 13.250–13.305 s |

每卡 4096 在本轮测过的三档中最快，较 1024 延迟降低约 26.8%，较 2048 降低约 9.5%。
作为后续 AgentX prefill 子集实验的优先起点使用 global chunk=32768，保留 16384
作到达率曲线对照。未测试更大 chunk，不能宣布全局最优。

这里是一个活跃 attention DP rank、八个 expert rank 的单请求测量，不是多个 DP
同时 prefill 的容量成绩，也不是 AgentX 子集回放。三次请求属于同一服务进程，
没有独立重复 sweep 或置信区间。每档有一次响应没有可见文本，故统一比较请求完成
时间，visible TTFT 的 null 原样保留。API 没有提供 cached-token 数字，不填为零。

此前实验见 [H20 profiling](../../../../docs/H20_PROFILING.md)：同一 89k 输入的
历史请求延迟为每卡 1024/2048/4096 对应约 20.13/14.81/13.30 秒，方向一致。
历史进程有 profiler 包装，不与本轮合并统计，也不把跨轮差异归因于某项优化。
`/home/o_qinjin/agentx-eval/dsv4-fixed-chunks/REPORT.md` 另有 22 请求、
0.25/0.5 RPS 的混合 prefill/decode 实验，其吞吐最优配置不能直接用于纯 prefill。

各 chunk 目录保留 manifest、状态、原始请求记录和汇总；源快照和完整服务日志位于
summary.json 列出的本地 raw_run，日志 hash 已保存。三个测量服务均由 runner 停止。

复现时使用新 run ID，依次执行（CHUNK 为 8192、16384、32768）：

```bash
python tools/run_chunk_prefill_compare.py --arm public --global-chunk CHUNK \
  --repetitions 3 --profile off --pair-id public-chunk-off --repeat-id 0 \
  --run-id NEW_RUN_ID
```

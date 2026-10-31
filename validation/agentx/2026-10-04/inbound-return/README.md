# Full-wave 入站 return 门控独立开关

第 4 项的代码和正确性检查已完成；本目录提供用户执行的 0.5 req/s、64 请求、3 对独立重启 A/B。未运行端到端性能测试。

## 开关语义

SGLang `08354b72820df77227a01679a1246309efa9226b` 包含 scale stride 修复，并新增 `SGLANG_DEEPEP_STREAMING_HOPPER_INBOUND_RETURN_WAIT`，benchmark CLI 对应 `--inbound-return-wait`。

| 配置 | source reduce 之前的门控 |
|---|---|
| full-wave，默认关闭 | 等本卡所有 outgoing return 完成事件 |
| full-wave，开启 | CUDA stream memory wait 等本 source 的各 destination 入站 return doorbell |
| 2/4-source | 始终使用入站门控；新开关默认 0 不会关闭它 |

仅改变 source reduce 的前置依赖。full-wave 原有 ingress join、GEMM 粒度、transport 等待，以及 drain 中的 outgoing return/ACK/epoch 生命周期屏障保持原行为。门控开启要求 Hopper FP8 rank merge、`--async-gemm`、普通 input/return，以及具备 `get_streaming_return_ready_seq` 的 DeepEP overlay；缺少能力时直接拒绝启动。

## 验证结果

H20×8，full-wave 入站门控开启，与已验证的 4/2-source 路径比较：336 个 rank-generation，通过全部 224 次逐位比较和 288 个独立 FP32 oracle 检查。覆盖双槽变化路由、全空/部分空闲 source、重复 destination、单槽 4096→2048 token/卡，以及 packed/scratch 复用均关闭。最大 NRMSE 0.0235393，最小 cosine 0.999723，allocator retry 均为 0。

1,568 次实际 GEMM scale 视图仍被 DeepGEMM 原样接收。rank 0 原生 trace 的 28 次 GEMM 内无 copy，未出现 FP32 scale 同类型 copy 或 transpose。对应关闭开关的检查见相邻 `scale-stride/`。这两轮是有限层级正确性测试，不用于报告性能收益。

8 项新增 CLI 检查覆盖 full-wave 单开关差异、参数依赖、public 拒绝、未验证的 layout 组合、缺失 native capability；与 GEMM 配置及 service benchmark 相关检查合计 15 项通过。

原始数值结果和 scale 审计以无损 `.json.gz` 存于 `artifacts/`，汇总见 `summary.json`；`commands.json` 保存实际执行命令。原生 trace 留在 cache，SHA 见汇总；代码和 overlay 指纹见 `provenance.json`。

## 用户执行第 4 项

在项目根目录运行：

```bash
/home/o_qinjin/.venvs/llm-base/bin/python tools/run_paired_restarts.py \
  --plan validation/agentx/2026-10-04/inbound-return/cohort-plan.json \
  --repeats 3 --run
```

已完成两侧真实 runner 的 dry-run：固定现有 64 请求子集 `.runtime-cache/prefill-agentx64-20261003/subset`，0.5 req/s，顺序 AB/BA/AB。两侧使用同一提交、DeepEP overlay 和 full-wave 参数，服务参数完全一致，唯一环境差异为门控 `0→1`。详细核验见 `dry-run.json`。重复执行需要更换 plan 的 `pair_id`，避免覆盖结果。

此计划不替代第 3 项“最佳公版 vs 修复后 2-source”。第 3 项可使用当前 SGLang 完整 SHA 和 `--source-wave-size 2`，保持既有参数；最佳公版配置应先由第 2 项融合冒烟/A/B 决定。3 对按用户计划执行；现有分析器要求至少 5 对才自动给明确判定，因此 3 对结果可能标为 INCONCLUSIVE，应查看各对原始差值。

第 6 项 pack/scatter 融合与自适应分组待上述对比和 10K 请求 trace 后继续。

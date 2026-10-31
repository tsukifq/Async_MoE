# H20 DP8/EP8 prefill 到达率探索 — 2026-10-02

当前 active activation + scratch reuse 的 AsyncEP 端到端仍慢于公版。两档每个请求均成功，实际输入/输出 token 数、请求 SHA、计划发送时间和各 DP 的 compute token 总量完全一致。

| 到达率 req/s | 实现 | 完成延迟 p50 秒 | p95 秒 | 发送窗口内完成 | 含排空总时长 秒 | 含排空输入吞吐 ktok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 0.125 | public | 10.39 | 21.38 | 23/24 | 193.01 | 7.81 |
| 0.125 | asyncep | 18.29 | 33.53 | 23/24 | 198.01 | 7.61 |
| 0.5 | public | 18.40 | 31.27 | 13/24 | 66.82 | 22.55 |
| 0.5 | asyncep | 34.34 | 57.12 | 10/24 | 91.63 | 16.45 |

低负载 p50 慢 76.0%，p95 慢 56.9%；高负载 p50 慢 86.6%，p95 慢 82.7%，总时长多 37.1%，输入吞吐低 27.1%。这只说明当前实现组合在本次请求集上的表现；没有在相同到达率口径下测试关闭两个新优化的 AsyncEP，因此不能据此量化新优化相对旧 AsyncEP 的收益。

## 口径

- 使用最新 benchmark 设计的纯 prefill 首期：DP8 + EP8，chat streaming，一请求输出一个 token；Nsight、layer NVTX 和 DeepEP timeline 全关闭。
- 8×H20，同一 Docker image、模型和 DeepEP/DeepGEMM 二进制。公版 f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb（v0.5.16 + 共用 Hopper Float32 activation 修复）；AsyncEP fd0d1e3cfd7f927be879272f644e5421d67f6478，source-lane/rank-merge/async FFN 路径，active activation=1、scratch reuse=1。
- 两边 global chunk=32768，服务响应确认每 DP chunk=4096；TP8、DP8 attention、EP8、DeepEP normal、DeepGEMM、FP8 KV、CUDA graphs off、shared-expert fusion off、max-running-requests=32、mem-fraction=0.70、round-robin。
- 两边 `--disable-radix-cache`，保存的 `server-info.json` 核对为 true。仅预热结束后 flush 一次，压力窗口内不 flush；不把 usage 中 null 的 cached-token 字段解释为零。
- 每档独立重启服务、八个代表请求并发预热。低档 AB，高档 BA；每档只有一个独立配对。固定间隔、相同 24 请求顺序，不使用前一请求的模型输出构造后续请求。全局 inflight 上限 32，超限显式 NOT_SENT；180 秒网络读超时，发送窗口结束后最多排空 240 秒。两档所有请求均 24/24 完成，没有丢弃、错误或 drain timeout。
- 0.125 req/s 的发送窗口为 192 秒；0.5 req/s 为 48 秒。窗口内完成数和含排空 cohort 吞吐分开报告，后者不是稳态容量。
- 两边各 DP 都接收 3 个请求并完成 3 次 prefill。每 DP compute token 分布一致，范围 108032–263168，最大/最小约 2.44；计数含模型输入对齐，区别于 usage 的真实输入数。高档公版队列峰值最高 1、AsyncEP 最高 2。普通 running 指标不完整覆盖 chunked-prefill 活跃请求，零值不代表 GPU 空闲。
- 未直接观测逐 expert 接收行数，也未证明持续 full-wave 饱和；EP8 配置和 DP 实际工作得到验证，饱和容量仍未验证。

## 子集与限制

从已重建的完整 AgentX 98827 次请求均匀抽取 256 个候选，用当前 DSV4 编码器和本地 tokenizer 计算真实输入长度，再在 ≤131072 token 的预算内按候选池长度占比选择 24 次：短 3、中 2、长 19；平均 62792.375 token，总计 1507017 token。历史采用原始 raw_messages delta 和 reset_context。来源、候选排除数、请求 ID、seed、payload/tokenizer/encoder SHA 见 subset-manifest.json。该预算子集不能代表完整 AgentX 的超长上下文分布。

仅探索性结论：未指定 SLO、每档少于 benchmark 规定的 5 个独立配对，正式统计状态 INCONCLUSIVE，不给显著性/容量/p99 结论。各进程内部 24 请求不是独立重启样本。首 token 有时不产生可见文本；primary metric 是发送到 stream end 的完成延迟，visible TTFT 按覆盖样本单列，未用完成延迟补造 TTFT。此处未评估输出质量，也未覆盖 decode。

GPU 源码子模块及公版工作树干净；根仓库存在此前的新 benchmark 等未提交工作，测量时完整差异和未跟踪文件 SHA 保存在原始 manifest/source 快照。common manifest 的 sglang 子模块字段指向根仓库 pin；公版实际挂载修订由 plan.json、public-source.json 和服务命令单独记录。container-packages.json 为 distribution metadata；实际 SGLang 导入源码由 PYTHONPATH/挂载修订决定。模型只保存配置/索引和路径指纹，没有重新散列全部权重。

## 复现与证据

```
/home/o_qinjin/.venvs/agentx/bin/python tools/prepare_prefill_subset.py \
  --output .runtime-cache/prefill-rps-REPLAY/subset
/home/o_qinjin/.venvs/agentx/bin/python tools/run_prefill_rate_compare.py \
  --subset .runtime-cache/prefill-rps-REPLAY/subset \
  --output .runtime-cache/prefill-rps-REPLAY/pilot --rates 0.125 0.5 --run
```

新增 runner 使用现有 benchmark manifest/source snapshot，保留有限 open-loop 调度、逐请求状态、发送滞后、窗口/排空统计及 DP 指标。当前 adapter 尚未接入 `tools/bench.py compare` 的正式统计流程；此目录 comparison.json 是经请求与 token 对齐核查的探索性汇总。

完整本地原始产物位于 `.runtime-cache/prefill-rps-20261002/pilot-b/`（服务日志、metrics 样本、backlog、source 快照）；该目录被 Git 忽略。raw-artifacts.json 给出完整清单与 SHA。此处保存小体积结果、逐请求账本、实际服务配置及复现计划，原始 prompts 留在缓存中。pilot-a 因 runner 错读扁平配置响应而在计时前停止，不计入结果。测量后 runner 仅改了失败状态保存和非有限到达率拒绝，计时逻辑未改；测量时的版本 SHA 在 source 快照中。

CPU 检查 45 项通过；本次自有服务全部停止，最后核对 8 张 H20 显存均为 0 MiB。

## 本轮延迟差距归因

使用完整原始 run manifest 校验 metrics-before、metrics-after、逐请求账本和 summary 的 SHA，然后对服务 histogram 做窗口前后差分。E2E、queue、prefill 三项 observation count 均为 24；输入和 uncached-input histogram 均为 1507017，输出为 24。完整推导见 [latency-attribution.json](latency-attribution.json)。

下表为本轮服务端**每请求均值**，单位秒，不是前述 p50/p95。均值在所定义边界内可加和；并发请求的累计值含重叠，不能作为整节点 wall time 分摊。

| 到达率 | 区间 | 公版 | AsyncEP | 差值 |
| --- | --- | ---: | ---: | ---: |
| 0.125 | 首个 forward 前排队 | 0.00028 | 0.00029 | 0.00001 |
| 0.125 | Prefill 区间 | 10.496 | 17.320 | +6.824 |
| 0.125 | 剩余服务区间 | 0.336 | 0.577 | +0.242 |
| 0.125 | 服务 E2E | 10.832 | 17.897 | +7.065 |
| 0.5 | 首个 forward 前排队 | 2.816 | 9.167 | +6.351 |
| 0.5 | Prefill 区间 | 14.955 | 22.782 | +7.826 |
| 0.5 | 剩余服务区间 | 0.553 | 0.717 | +0.164 |
| 0.5 | 服务 E2E | 18.324 | 32.665 | +14.341 |

低档额外累计请求延迟的 96.58% 在 prefill 区间；高档 54.57% 在 prefill、44.28% 在排队、1.14% 在剩余区间。prefill 边界是 scheduler 的 first-forward-entry → prefill-finished，包含 inter-chunk 调度、主机提交和同步等待，不能称为纯 GPU 计算。queue 是 wait-queue-entry → first-forward-entry；remaining 是 E2E 减去两者的残差，不能进一步单独解释为 tokenizer 或 HTTP 时间。代码边界见 `req_time_stats.py` 的 set_forward_entry_time / set_prefill_finished_time。

两个实现的 chunked-prefill observation count 均为低档 359、高档 364；相同区间平均值分别是 0.666→1.091 秒、0.930→1.417 秒。该区间是上一个 chunk 完成到下一个 chunk 完成，包含间隙，也不是 kernel 时间。客户端完成延迟均值比服务 E2E 均值只多约 7–9 ms，HTTP 发送/返回不是主要差距。各 DP 相同 token 总量意味着工作分布不均衡会影响两边，但无法解释 AsyncEP 的额外回退。

高档短请求也被放大：序号 17 的 2945-token 请求为公版 18.52 秒、AsyncEP 44.76 秒；序号 22 的 2947-token 请求为 9.39 / 30.18 秒。结合队列指标，这与长请求阻塞后续短请求一致；没有逐请求 server queue trace，不能逐条精确划分这两次请求的等待。

结合既有同 feature revision 的单活跃 DP profiling，进一步定位的优先级是 FFN 的 W13 前等待/提交、W2 后 return/ACK 和 join，再做大 chunk GEMM 的资源配额消融。历史每卡 4096 的 optimized trace 与此前同配置 public trace，W13 前区间是 647.06 / 387.59 ms/卡/forward，W2 后区间是 62.19 / 36.06；GEMM 合计约 57.03 / 47.41，activation/quant 1.82 / 6.57。这些只作历史定位线索，不能将旧单 DP、带 instrumentation 的阶段占比外推为本轮多 DP 的精确归因。

当前代码仍要求 Hopper rank merge wave=8：join 八个 lane 的 readiness 后主机 `_iter_ready_cuda_events` 轮询才提交 W13；W2 后逐 lane 等 transport、提交 combine-return/release，再 join 全部 return 并 reduce。scratch 池解决 storage 分配，复用仍等待 epoch_drained。默认 GEMM 使用 54 SM，公版为 78 SM；这与 GEMM 的大 chunk 退化有关联，尚无只改变配额的消融，不能宣布它就是原因。现有 activation 优化与池均未移除上述依赖，也未实现 Hopper 的分波 FFN 重叠。

另一个代码确认、性能未消融的配置点：`fused_moe_triton/layer.py::_run_deepep_streaming_dispatch` 没有传递 `expected_m_per_expert`，launcher 默认 None，继续以 None 传给 DeepGEMM 的 `expected_m_for_psum_layout`。SM90 描述符因此设 `expected_m=m`、`expected_num_groups=1`，当前 m 是容量行数 228352。heuristics/sm90.hpp 的 get_layout_info 用这两个 expected 值估计 blocks/waves；GPU 执行则按真实 expert psum 跳过空洞。这不等于所有容量行都做了 GEMM，但会让 tile 选择依赖最大容量而非有效 expert 分布。应将有效行估计 hint 与 SM 配额分别消融，避免把 GEMM 退化全部归于 54 SM。

复算命令（输出文件需不存在）：

```bash
python tools/analyze_prefill_rate.py .runtime-cache/prefill-rps-20261002/pilot-b new-attribution.json
```

本节未启动新的 GPU profiling；已确认本轮服务区间和排队的差距，具体 kernel/host/transport 在本轮的比例仍需独立 trace 或消融确认。

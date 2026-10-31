"""Render the measured public comparison; never substitute projected speedups."""
import gzip,json,statistics
from pathlib import Path
BASE=Path(__file__).resolve().parent
r=json.loads((BASE/'report.json').read_text());c=r['cohort'];s=r['cold']
cc=c['cases']['cohort'];sc=s['cases']['cold-prefill']
t={arm:json.loads(gzip.decompress((BASE/f'traces/{arm}/analysis.json.gz').read_bytes())) for arm in ('public','asyncep')}
x=json.loads((BASE/'trace-comparison.json').read_text())['arms']
def metric(group,key):return tuple(group['arms'][arm]['median'][key] for arm in ('baseline','candidate'))
def delta(a,b):return 100*(b/a-1)
def ci(case):return ('['+', '.join(f'{100*(v-1):.2f}%' for v in case['ratio_ci95'])+']') if case['ratio_ci95'] else '样本不足 5 对，不给出确认性区间'
perf=[]
for label,key in [('请求延迟几何均值 / s','latency_geomean_s'),('请求 P50 / s','latency_p50_s'),('请求 P95 / s','latency_p95_s'),('整批完成时间 / s','cohort_makespan_s'),('整批输入 token/s','cohort_input_tokens_s')]:
    a,b=metric(c,key);perf.append(f'| {label} | {a:.4f} | {b:.4f} | {delta(a,b):+.2f}% |')
cost=[]
for label,key in [('W13 时长总和','w13'),('W2 时长总和','w2'),('activation/quant 时长总和','activation_quant'),('输入 layout/pack 时长总和','input_layout'),('输出 layout 时长总和','output_layout')]:
    a,b=(x[arm]['known_kernel_ms'][key]['mean'] for arm in ('public','asyncep'));cost.append(f'| {label} | {a:.4f} | {b:.4f} | {delta(a,b):+.1f}% |')
for label,key in [('GEMM 区间并集','gemm_union_ms'),('上述 payload 加输入量化的区间并集','payload_union_ms')]:
    a,b=(x[arm][key]['mean'] for arm in ('public','asyncep'));cost.append(f'| {label} | {a:.4f} | {b:.4f} | {delta(a,b):+.1f}% |')
a,b=metric(s,'median_s');mem=list(s['memory_after_warmup']['candidate_minus_baseline_mib_by_rank'].values())
requests=json.loads((BASE/'request-summary.json').read_text())
text=f'''# H20：调优公版与当前 2-source AsyncEP 的新对照

当前收益主要体现在多请求 prefill。固定 AgentX 子集，5 组独立重启的配对请求延迟变化为 **{cc['latency_change_percent']:+.2f}%**，95% bootstrap 区间 **{ci(cc)}**，按 1% 实用门槛判定为 **{cc['status']}**。这是本轮新跑的公版/2-source 对照，没有串联此前公版/full-wave、full-wave/2-source 的百分比。

89K 单请求为 **{a:.6f} → {b:.6f} s**，两对配对变化 **{sc['latency_change_percent']:+.2f}%**；只有 2 个独立配对，属探索性回归检查，判定 {sc['status']}。不能宣称所有 prefill 都有同样收益。

## 比较范围

- H20×8，DeepSeek V4 Flash FP8；TP/DP/EP=8，normal DeepEP，global chunk 32768（每 DP 4096），双方 GEMM 78 SM。
- 公版固定 `f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb`，即此前固定的 upstream 加公共 float-scale FP8 activation 修复，使用 H20 调优的 normal 配置。不是本轮更新的上游最新版，也不是未经调优的公版。
- AsyncEP 为 SGLang `35978746a48bed8252d23f7ce2bc6a1d3cc98b2b`、DeepEP `cbfb3a12f1ac053d893eddba55561c9bbe4bd1c4`，2-source、async GEMM、active activation、scratch reuse、copy 8 warps/device wait、scale pack、X pack 32 行、return 8 CTA、reduce 64 CTA/compact slots、packed 单槽。direct merged X、merged return 关闭，M hint off。
- CUDA graph/shared expert fusion 的固定设置与上轮一致；其默认行为审计见 [前次基线核对](../../2026-10-03/baseline-refresh/README.md)。未评测 auto-mode decode、TBO 或完整 AgentX 数据集。

完整启动参数、二进制哈希、源代码指纹、环境信息见 plan、manifest 和 provenance。仓库默认仍为 full-wave，本报告的收益对应显式开启的 2-source 实验配置。本轮事先固定 5 对 cohort、2 对 cold，AB/BA 交替，无按结果扩样。仅新增验证与分析文件，没有修改运行实现或全局默认值。

## 无 profiler 的端到端结果

24 条固定请求，1,507,017 输入 token，0.5 req/s，48 秒发送窗口，等待所有请求完成。每次均 24/24 完成，输入身份、body SHA、发送计划一致，sender/GPU 环境检查通过。以下数值为每次独立服务统计量的跨重启中位数。

| 指标 | 调优公版 | 2-source AsyncEP | 中位数相除的变化 |
|---|---:|---:|---:|
{chr(10).join(perf)}

主结论使用每对比值的中位数 {cc['latency_change_percent']:+.2f}%，与上表两侧中位数直接相除的计算顺序不同。各对延迟变化和统计区间见 [report.json](report.json)。吞吐按整个 cohort 的完成时间计算，包含固定发送窗口，不代表饱和服务容量。

逐请求描述性比较中，{requests['faster_request_medians']}/{requests['total_requests']} 条请求的配对延迟变化中位数小于 0；按输入长度档的结果见 [request-summary.json](request-summary.json)。这些请求共享同一服务运行，不作为额外独立样本。其中 sequence 2 的 10,114-token 请求配对变化中位数为 {requests["requests"][2]["median_pair_change_percent"]:+.2f}%，仍有回退；不能将整体收益理解为每条请求都变快。逐 DP token/chunk 差异全部保留；未验证逐 expert 路由相同，`ep_workload_verified=false`。

![端到端配对与 GPU payload 成本](public-source-waves.svg)

## 原生 GPU trace：差距在何处

每侧另开服务，使用冻结子集中按输入长度排序的同一 8 条长请求并发（采集前选定），采集 8 个 forward。只在双方完整 frame 索引的交集、全 8 DP 每卡 4096 token 的相同输入形状下比较本体成本：公版 {x['public']['layer_rank_pairs']} 个层/卡样本、frame {x['public']['frames']}；AsyncEP {x['asyncep']['layer_rank_pairs']} 个、frame {x['asyncep']['frames']}。frame 从 0 开始。这是每侧一个诊断 capture 的描述性数据，不能把各层/卡当独立实验。

下表单位为每层/卡 **ms**。输出 layout 在公版是 `ep_gather`（加权并合并本地 expert），在 AsyncEP 是加权 scatter；AsyncEP 的本地 expert 合并在后续 return kernel 内，未混入该列。

| 非轮询 GPU 工作 | 调优公版 | 2-source AsyncEP | 变化 |
|---|---:|---:|---:|
{chr(10).join(cost)}

严格排除了 host 等待、event/stream 间隙，以及 dispatch/return/reduce/notify 的协议驻留时间。已分类的 GPU kernel 仍可能受资源竞争影响；并发 kernel 时长总和不是墙钟时间，区间并集也不是独占算力或不可隐藏的关键路径。输入形状匹配不等于逐 expert 工作量相同，因此不把差异全部解释为 GEMM 实现效率。

公版每层一组 W13/W2，2-source 为四组 W13/W2。分组后小 M 的效率、重复权重访问、每组 expert 对齐和多 stream 资源竞争都是可能的成本来源；本轮没有硬件计数器或逐 expert 实际行数，不能量化各自占比。每组还独立执行 activation、输入 pack、输出 scatter；时长增加不表示搬运字节数同比增加。公版的 activation 统计包含两次 clamp、torch.cat、SiLU、量化和 scale 对齐；AsyncEP 则包含 4 次融合 activation 与其后 4 次隐式 scale copy。

### 新定位：scale 的隐式复制

2-source 的 scale 池总 M=228352，每组 M=57088。当前 `narrow(...).t()` 视图的列 stride 仍是 228352，而 DeepGEMM 要求与该组对齐后的 M=57088 一致，于是 `get_mn_major_tma_aligned_tensor` 退回 `out.copy_`。

原生 trace 每层/卡有 8 个 FP32 copy：W13 前 4 个、W2 前 4 个；grid 分别为 7136、3568，和 scale 元素数逐项吻合。二者平均时长总和约 **0.2842 ms**，另有 expert-psum 元数据复制约 0.0090 ms。W13 前的 copy 已计入输入 layout，W2 前的 copy 已计入 activation/quant，未遗漏、也未重复相加。

融合 activation 本身约 0.6217 ms，公版排除末尾 scale 转换的 clamp/拼接/SiLU/量化约 0.7916 ms。但加上 W2 前 scale 转换，两侧变成 0.7870 与 0.8050 ms，本体融合收益大部分被抵消。优先让每组 scale scratch 自带正确 stride，才能保留这部分收益。0.2842 ms 是并发 kernel 时长总和，不是可直接兑现的墙钟节省。

公版 `SGLANG_OPT_FIX_MEGA_MOE_MEMORY` 在所固定版本中默认 False，trace 确认实际执行的是上述未融合路径。本次公版调优指 DeepEP 通信参数，未测试额外开启该可选融合路径后的结果。源码 SHA、stride 推导与 kernel 签名对应关系见 `source-audit.json`。

## 已确认的收益机制与证据边界

2-source 的全部 prefill 完整样本中，只检查有数据 source/group 后，{t['asyncep']['all_prefill']['early_w13_populated']}/{t['asyncep']['all_prefill']['layer_rank_pairs']} 在所有有效 source copy 完成前启动 W13。全 8 DP 样本中，{x['asyncep']['early_return']}/{x['asyncep']['layer_rank_pairs']} 在最后一组 W2 完成前已有 return 启动，{x['asyncep']['early_source_output']}/{x['asyncep']['layer_rank_pairs']} 的本 source 输出早于本卡全部 outgoing return 完成。

这说明流水已经实际运行：组内 copy 就绪即可计算，已算完组可以提前 return，source 只等待自身入站贡献再 reduce。入站 CUDA memory wait 不在 SM 上轮询，完整 drain 则保护 buffer 生命周期。收益体现为关键依赖缩短和重叠；并不是 W13/W2 本体比公版更快。

此前同版本 full-wave/2-source 的 5 对测试有约 6.4% 延迟改善，见 [source-wave 验证](../source-waves/README.md)。那次和本次共同支持 source 流水是主要收益来源，但本轮仍没有把分组计算与入站 return 门控分别消融，不能给它们各分配若干百分点。提前量也不能直接当成节省量。

## return / reduce 和显存仍需关注

源代码核对确认：return 已在 destination 合并本 token 的本地 expert 输出后再传回，source reduce 按去重 destination 读取。不存在“所有 top-k expert 均各自单独回传一份”的额外网络流量结论。

当前保留的加权 scatter 会生成 lane 输出，再由 return 读取、归并和传送；输入也保留 lane → merged X 的额外 pack。它们是可继续减少的本地搬运。既有 direct merged X/merged return 实验只覆盖 full-wave，不能直接叠加到 2-source，需保持分组就绪与生命周期约束。此前 merged return 的单请求收益并不稳定，因此不能只凭少一次 scatter 就断言端到端必然更快。

本轮没有两侧预就绪输入下的 return/reduce 独立微基准，故不报其本体差额。协议 kernel 的整体持续时间仍不等于数据搬运或归并耗时。

89K 预热后的 NVML 快照显示，AsyncEP 每卡比公版多 **{min(mem)/1024:.2f}–{max(mem)/1024:.2f} GiB**，详见 report 的 `memory_after_warmup`。这是设备占用快照，不是峰值或纯 allocator 占用；source-lane 与预分配 scratch 的容量仍是差距。

## 下一步优先级

1. 修正每组 scale scratch 的 stride，消除 8 次隐式 FP32 copy 和相应临时分配；以 profiler-off 对照确认收益。
2. 依据有效 source 数与每组工作量选择 full-wave/2-source，减少轻负载拆分代价；补 4-source 的同负载对照后再定阈值。
3. 让输入 copy 按组直接生成 GEMM 所需布局，输出侧合并加权 scatter 与 return 的读取路径，同时验证局部归并效率。
4. 单独消融入站 return 门控，结合预就绪微基准拆出 return/reduce 本体；公版也补测可选 fused activation，建立更强的对照。

## 数值与复核

公版首次 profiling 初始化失败：辅助脚本误传了仅供 AsyncEP 使用的 4096 streaming 容量参数，修复后公版保持 1024、真实 global chunk 仍为 32768。失败发生在服务就绪前，没有请求或 capture；原始失败日志与修复记录保留在 `failed-public-profile`、`profile-retry.json`。所有 profiler-off 测量从始至终使用正确参数，不受影响。

运行实现沿用前次 source-wave 的单层数值和生命周期检查，本轮未改 kernel。另在 cold 计时后采集 8 个并发 teacher-forced 提示，完整跨实现与自身重启 logprob 差异见 report。请求成功的 PASS 不是模型质量等价证明；本轮没有设定模型质量验收阈值。

```bash
/home/o_qinjin/.venvs/llm-base/bin/python validation/agentx/2026-10-04/public-source-waves/analyze_results.py NEW_REPORT.json
```

分析器验证 manifest 注册 artifact 的哈希，再用归档 benchmark 源码重算配对结果。metrics 为无损 gzip。`analyze_trace.py` 从原始 Nsight SQLite 重算 GPU 工作；`trace-index.json` 记录本机原始 trace 的路径与 SHA，精简的解析结果随报告归档。`artifact-index.json` 列出全部归档文件的 SHA/大小。
'''
(BASE/'README.md').write_text(text)

# M0 收尾与 M1 第一批补测

按 [M0/M1计划](m0-close-m1-plan-20261005.md) 和 [补充计划](m1-addendum-20261005.md) 执行。只增加 profiler、微基准、离线分析和验证数据；没有实现 expert 迁移、D0 或第二批补测。采样时主工作区未修改，服务使用独立 SGLang worktree，结束后才提交工具和报告。

所有 headline 层统计限定 C4/C128、至少两个 prefill source；S 为该层 attention 最晚完成的 source。forward 持续性采用 C4 层 S 的众数。百分位统一取 `floor(p*(n-1))`，运行长度中的短尾和长度1不删除。上限是可移除时间/forward时间，不能直接称为端到端提升。

## M0：修正判定，关闭运行时平稳性问题

原 `async-gate/verdict.json` 和所有原始数据保持不变，原延迟判定仍为 **FAILED**（首尾几何均值 +24.237%）。新增 [soak-stationarity.json](soak-stationarity.json) 的运行时平稳性判定 **通过**：跳过启动窗口0，比较完整5分钟窗口1和5。

| 指标 | 首尾变化 | 门槛 |
|---|---:|---:|
| 饱和 DP3 的 prefill forward/s | +1.133% | ≤3% |
| DP3 每个 prefill forward token 数 | −0.138% | ≤3% |
| 全部 DP 的 token/s | +0.399% | ≤3% |
| 排队模型预测每128s循环延迟增量 | 6.98437 s | 与实测误差≤20% |
| 实测循环0→12的最长延迟斜率 | 6.97938 s | 模型误差0.0716% |

round-robin 起点为 DP1，arrival slot2对应 DP3：首请求2950 token在DP1记为3072（padding）；第二请求43145在DP2分为4096+39049；第三请求2951在DP3记为3072。64请求循环每次重现同一分配，DP3提供负载654099/128≈5110 token/s，大于实测服务速率，形成持续排队。流体模型是预先规定的端点对照，没有用拟合斜率反推服务速率。

时间间隔由 reporter 的 `tokens / throughput`（perf_counter，throughput保留0.01 token/s）重建，再以秒级日志中点对齐；同时保存粗粒度窗口和每DP token数。饱和证据是稳态每条DP3 prefill日志均有正等待队列，原日志没有全局forward ID，因此“每个global forward均有prefill”是推断而非直接trace证明。输入token和执行padding token口径略有差异，排队模型仅是一阶解释。

其余原条件沿用：1834秒连续发送、918/918完成、0错误/超时、allocator retry/oom为0、显存平台和环境检查通过。因此 M0 按修正后的**运行时**门槛关闭；没有把原端到端稳定性失败改写成通过，也没有重跑 soak。以后端到端 soak 应逐循环换seed打乱顺序，或使用非DP8整数倍的循环长度。

## #1：帮手容量（含非活跃 source 的 GPU）

[fixed2-capacity.json.gz](fixed2-capacity.json.gz)、[lane-capacity.json.gz](lane-capacity.json.gz) 保存逐层、逐帮手记录。原始 Nsight SQLite SHA256 必须和阶段A时间链一致；GPU→DP映射已由原链审计。空闲严格取**所有观测kernel驻留区间求并的补集**，包含协议轮询和其他代；kernel运行时未使用的SM不算空闲。

活跃帮手窗口为自己的 attention end→S组 transport ready。非活跃帮手窗口按补充计划取“该层第一个早到source的publish kernel结束→S组transport ready”，不是其缺失的attention端点。旧口径赋0作为下界，新口径并列保留；fixed2原11316/22099条帮手记录来自非活跃source。

| 指标（D>0的层） | fixed2 下界 | fixed2 含非活跃 | lane 下界 | lane 含非活跃 |
|---|---:|---:|---:|---:|
| Σidle/D p50 | 0.813 | 3.071 | 0.783 | 3.088 |
| Σidle/D p90 | 8.781 | 28.927 | 12.201 | 42.582 |
| Σidle≥D 的层比例 | 45.90% | 70.20% | 46.62% | 66.50% |
| Σmin(D,Σidle)/ΣD | 60.29% | 78.70% | 56.15% | 72.04% |

大比值常来自小D；均值不能替代覆盖率。纳入非活跃GPU以后多数层有容量，但仍有29.8%的fixed2正需求层不能完整覆盖，并非所有空闲都可用。固定分组的帮手仍会被自身早到组挡住：活跃帮手 blocked p50=0.196ms、p90=1.055ms，67.9%的记录blocked>0；idle p50=0.027ms、p90=3.538ms，busy_early p50=1.824ms。原blocked分布只含有完整attention端点的10783条记录，不把非活跃记录的缺失值算入分位数。

按活跃source数分组的fixed2结果（完整lane对应值在JSON）：

| 活跃source数 | 正D层数 | Σidle/D p50 下界→含非活跃 | 完整覆盖层比例 下界→含非活跃 | 需求时间覆盖率 下界→含非活跃 |
|---:|---:|---:|---:|---:|
| 2 | 455 | 0.034→1.280 | 23.30%→54.95% | 30.30%→68.06% |
| 3 | 450 | 0.867→4.822 | 46.67%→84.22% | 59.71%→91.90% |
| 4 | 605 | 0.700→3.214 | 43.14%→69.75% | 53.63%→78.13% |
| 5 | 642 | 1.057→3.751 | 51.87%→79.44% | 63.28%→85.78% |
| 6 | 246 | 3.578→9.360 | 77.24%→91.46% | 81.11%→93.28% |
| 7 | 82 | 0.534→0.903 | 30.49%→50.00% | 53.17%→67.82% |
| 8 | 409 | 0.984→0.984 | 49.14%→49.14% | 64.67%→64.67% |


按活跃source数分组的capacity-limited上限如下。每项是这些层在**整个forward时间**中占比的条件中位数，只统计出现该N的forward；JSON同时给出全92个forward含零贡献的分布，不可把条件中位数相加。

| 活跃source数 | 参与forward数 | 容量上限p50 下界 | 容量上限p50 含非活跃GPU |
|---:|---:|---:|---:|
| 2 | 14 | 1.77% | 3.29% |
| 3 | 14 | 3.38% | 5.10% |
| 4 | 15 | 4.88% | 6.99% |
| 5 | 16 | 6.72% | 9.83% |
| 6 | 6 | 10.02% | 11.39% |
| 7 | 2 | 8.00% | 10.41% |
| 8 | 10 | 7.03% | 7.03% |

## #1b：新口径上限与字段单位

forward时间为第一层最早attention开始→第42层八个source输出完成的最大值，共92个forward（包含无合格D的forward，记0；没有只挑长尾forward）。D是S GPU在自己的attention结束之后、自己组W13开始之前执行早到组GEMM的区间并集。三个上限逐forward计算，下面为p50（括号为均值）：

| 时间上限 | fixed2 | lane |
|---|---:|---:|
| 完全移走 ΣD/T | 8.38%（7.50%） | 5.99%（6.18%） |
| 容量限制，下界 Σmin(D,Σidle)/T | 4.08%（4.47%） | 3.19%（3.44%） |
| 容量限制，含非活跃GPU | 6.60%（5.96%） | 4.72%（4.52%） |
| 只调整顺序 Σmin(D,idle_S)/T | 3.53%（3.08%） | 2.75%（2.42%） |

[fixed2-bounds.json](fixed2-bounds.json)、[lane-bounds.json](lane-bounds.json) 的summary字段已改为 `migration_fraction`、`capacity_limited_fraction`、`capacity_including_inactive_fraction`、`reorder_fraction`，为无量纲比例。逐forward的 `*_ms` 才是毫秒，`*_fraction`为比例。旧9.2%/3.5%不能跨口径沿用。容量上限把不同GPU的idle毫秒当作可互换工作量，未扣weights/tokens搬运、expert效率变化、协议干扰、碎片化和预测失败；只是M2的乐观输入。

阶段A链来自已有诊断版运行时（链内context保留精确revision），不是本轮formal服务；fixed2和lane上限差别不能作为formal端到端因果效果。

## #2：层间漂移

[fixed2-drift.json.gz](fixed2-drift.json.gz)、[lane-drift.json.gz](lane-drift.json.gz) 保存每forward/source/layer的start、attention end、source output end和相对最早source起点偏移，供多层模拟器校准。无attention的rank端点保留null，不编造起点。

当S开始某层attention时，其他活跃source已开始的最高层减去该层层号：fixed2的10783次观察全部领先0层；lane总领先45层，均值0.00417，p50/p90均0。同时提供跨forward坐标 `43×forward差+layer差`，结果与上述相同；只用同case中观测到的prefill attention起点，不把缺失活动当作确实没有领先。不能据此期待普遍的多层提前。

## #3：错峰cohort中的最慢者持续性

[fixed2-persistence.json](fixed2-persistence.json)、lane/public对应JSON保留完整序列和每次run长度。仅连接同一case里连续forward ID且有至少两个prefill source的C4层，不跨无长尾forward的间断，不跨cohort边界。相同比例分母为连续的长尾forward对。

fixed2和lane：wide-staggered的run长度p50/p90=6/8，平均5.75，相邻同S比例84.44%；reversed为1/2，平均7.75，同S90%。reversed只有4段，包含27forward的长run，floor分位数不能替代最大值。公版staggered对应runs分别 `[4,6,10,7,8,5,6,1]` 和 `[27,2,1,1]`，相邻同S84.78%/90%。其他公版cohort序列也保存，不混为一个序列。

## #4：forward级行数日志、观察开销和AgentX64

正式 #4 采用v7：[forward-rows-summary.json](forward-rows-summary.json) 为小报告，[forward-rows.json.gz](forward-rows.json.gz) 保留逐层/owner/expert/forward派生数据，`raw/expert-on-v7/rows/`保存完整原始计数。43个main layer全部记录，包括前三个HashTopK；model config的第44项为MTP，不计入43层。528个采集forward、八卡各609条（包含健康检查/预热），八卡最终written=forward_ct=609、pending=0、free_slots=64，无writer error。每个活跃source每层计数之和均为真实query tokens×6，**0项不符**；不把DP padding计为真实expert行。

设备histogram写入预分配64×43×256 int32环，GPU和pinned host各2,818,048bytes/卡。活跃forward覆写所有43行后异步D2H，不完整就失败；IDLE source已知全零，直接写常量，不新增GPU清零/事件/零数据传输。后台线程写base64 little-endian int32，避免大Python整数列表。已完成attention事件通过小型C++批量读取库在一次释放GIL的调用内读出；0/21/43事件与PyTorch逐事件读取完全一致。没有在forward新增host GPU synchronize、`.item()`或`.cpu()`，没有逐forward跨卡collective，开关默认关闭。

预先固定off-v4的wide-staggered cohort对照，source顺序、RR相位、参数和prompt相同：off **14.620233s**、v7 on **14.718207s**，变化 **+0.6701% <1%**。这是一次cohort开销筛查，**不代表所有到达率下已证明<1%，也不是精确提升/退化估计**。v4、v5、v6相对同off基线分别+1.389%、+1.162%、+2.162%，均不作为正式#4输入；原v3相对早期off有+0.896%的筛查，但缺结束时钟校准，也不混入本次formal统计。所有候选结果都保留，不更换off基线来让候选过线。

attention到达使用MQALayer完成事件，启动/结束采用独立CUDA stream + GPU0 IPC release/join；不把CPU提交时刻当GPU到达。两端对齐包络0.03472/0.03741ms，按两端elapsed duration仿射校正各GPU时钟（最大约4.9ppm，整段可漂约2.3ms）；再加float32 timestamp ULP标记近似并列。97.27%的层arrival顺序可在该误差包络内分辨；98.29%的forward C4众数可确认。这个资格以线性时钟漂移假设为条件，事件代表module完成，不等同Nsight里最后一条分类attention kernel。

| case | 长尾forward数 | run长度 p50/p90 | run均值 | 相邻长尾forward同S比例 |
|---|---:|---:|---:|---:|
| wide-staggered | 47 | 6/8 | 5.875 | 84.78% |
| reversed | 31 | 1/2 | 7.750 | 90.00% |
| AgentX64 0.375 | 213 | **10/16** | 9.261 | **90.91%** |
| AgentX64 0.5 | 176 | **3/12** | 5.029 | **81.50%** |

0.375的213个C4众数全部在时钟包络内可确认；0.5有8个forward众数不确定，完整观测序列与去掉不确定点、断开间隙的保守序列都保存。后者run p50/p90仍为3/12，同S比例85.53%（分母改变，不能替代完整序列的81.50%）。支持B2按forward复用，但短run和切换仍需进入模拟，不能只用均值摊薄每次冷启动搬运。

独立attention成本表预测：C4 Δ p50/p90=1.640/3.395ms；C128=0.520/1.477ms。层S点估计命中率C4 96.12%、C128 94.22%，其中近似并列点仍标注未分辨。90364个headline source成本特征中2419个超出已校准query bucket或prefix范围；这些预测是外推而非实测。forward预测S在DP0…7的数量分别44/84/57/100/41/63/24/54（467个合格forward）。

owner内32expert负载CV p50/p90=1.373/2.134，max/mean=6.124/11.314；同expert相邻forward行数相关系数p50/p90=0.852/0.934（同case连续ID，不跨间断；零方差expert不定义相关性）。逐层最慢source的owner上来自更早source的expert行数，跨41层累加的forward p50/p90=465852/772513；按forward C4众数固定owner、仅计该层比它早完成attention的source，p50/p90=461142/765707。两个搬运口径并列保留；这是**expert rows，不是去重token字节数**，不能直接乘hidden得到实际NVLink流量。

### 补充#2：0.375延迟差异的复核

[expert-row-variation.json](expert-row-variation.json) 保留请求长度/DP映射、active source数、环境与所有版本延迟。v2/v3/v4/v5/v6/v7的0.375 GM分别16.05/11.07/10.20/15.95/15.94/10.91s，补跑v4 off为9.98s；v7 on相对此off为+9.22%。所有GPU monitor无foreign/thermal/hardware slowdown、SM稳定1980MHz，sender lag最多约2.8ms，DP输入长度集合与RR相位匹配。

差异伴随着batch/排队结构变化：v2的0.375有45/32/15个6/7/8-source prefill forward，v3为39/12/0，v4为31/7/0；v5/v6又回到49/35/13与48/35/13，v7为38/12/0。输入请求相同并不意味着相同GPU执行批结构。v2缺前三层计数且startup epoch有约6ms偏差，排除出formal。

**归因仍未唯一确定。** 单次off对照满足补充计划要求，但不能区分hook扰动诱发的batch/排队变化和自然运行波动；也不能把所有差异归因于固定的每层observer成本，更不能把16.05→11.07称作模型加速。cohort<1%资格仅用于本次诊断行数日志，不掩盖AgentX64的对照差异。下一阶段性能结论应使用关闭profiler的重复对照、报告batch结构；本轮没有新增端到端性能成绩或扩大到第二批补测。

## #5：带负载的NVLink权重拉取

[weight-fetch.json.gz](weight-fetch.json.gz) 为36格结果，每格20次；n=1/2/8/32，owner→一个帮手、总n个分给7帮手、每帮手复制n个，idle/DeepEP normal/owner GEMM proxy三个条件。实际FP8 W13 `[4096,4096]` + W2 `[4096,2048]` 和FP32 scales合计25171968bytes/expert（24MiB+6144bytes）。传输为同dtype连续tensor的跨设备 `copy_(non_blocking=True)`，未实现SM拷贝或迁移。各helper进程在物理GPU0分配独立的source权重副本（不是同一IPC tensor），用于产生同owner→helper的字节流；没有模拟真实缓存索引或pointer重定向。

每次16次连续拷贝后除以16；GPU0本地begin/end事件与远端IPC完成事件join测真正的collective makespan，初始化100ms gate不计时。不将不同GPU的event零点直接相减。原样本、每rank局部overlap、baseline、p50/p90和源哈希都保留。使用公版tuned DeepEP normal（EP8、4096token/rank、hidden4096、FP8、top6、SMS64，dispatch12/256、combine6/256）；cached handle排除layout/CPU元数据阶段，只量通信干扰，不是完整模型。

| 并发条件/拓扑 | n | 拉取p50 ms | p50 GB/s | 被干扰工作 p50 / p90 |
|---|---:|---:|---:|---:|
| idle / 一个帮手 | 32 | 2.113 | 381.2 | — |
| idle / 分给7帮手 | 32 | 2.328 | 346.0 | — |
| dispatch+combine / 一个帮手 | 2 | 0.381 | 131.8 | +5.16% / 见JSON |
| dispatch+combine / 一个帮手 | 8 | 1.061 | 189.6 | +20.36% / +20.71% |
| dispatch+combine / 一个帮手 | 32 | 3.799 | 212.0 | +82.13% / +82.36% |
| dispatch+combine / 分给7帮手 | 8 | 1.492 | 134.9 | +24.45% / +24.59% |
| dispatch+combine / 分给7帮手 | 32 | 4.172 | 193.0 | +84.48% / +84.71% |
| dispatch+combine / 每帮手32个 | 32×7 | 37.612 | 149.9 aggregate | +71.89% / +71.94% |
| owner计算 / 分给7帮手 | 32 | 2.330 | 345.7 | +0.21%左右 |
| owner计算 / 每帮手32个 | 32×7 | 14.510 | 388.6 aggregate | −0.63% / −0.39% |

计算代理是owner BF16矩阵乘，结果接近测量波动，不能把负值解释成加速。最大复制格用512次计算保证整个拷贝窗口>99.995%和owner工作重叠；同格dispatch也用512次baseline与工作重测以统一循环数。其他格64次工作；变慢比例量整个有限工作循环，不是仅拷贝期间的瞬时影响，因此短拷贝可能稀释瞬时干扰。

主微基准最后一个NVML样本误将刚退出的四个owned PID记成foreign。原monitor判定保留；[weight-fetch-environment-audit.json](weight-fetch-environment-audit.json) 证明这四个PID在之前130个样本均属于本次容器，最后样本为`[No data]`的退出残留。无实际foreign工作、无thermal/hardware slowdown；两个长循环补测环境也通过。不是忽略环境失败或改GPU monitor全局判定。

**B1：不能把dispatch窗口内逐层预取视为免费重叠。** 8expert的载荷约192MiB、1.06ms就已使协议慢20%；32expert的768MiB需3.80ms并使协议慢82%。后者也大于S早到组需求D p50约1.50ms。可以建模小块/错峰预取，但本数据不支持在当前dispatch窗口拉整层32expert成为推荐策略；M2必须把协议干扰、token搬运和GEMM效率一起扣除。

**B2：缓存容量可以，冷启动搬运时间还需因果调度验证。** 41×768MiB=31488MiB=**30.75GiB**（计划“约31.5GiB”是粗估；另加scales）。串行一次搬完整owner到1帮手估计41×2.113≈86.6ms；总量分给7帮手约41×2.328≈95.4ms。每个帮手都复制完整owner则搬215.25GiB、约594.7ms，并非同一B2设计，单帮手也装不下30.75GiB。

从fixed2原SQLite对8卡全部dispatch/copy/return/reduce/ACK/reuse kernel求并，保存 [no-dispatch-windows.json](no-dispatch-windows.json.gz)。forward内无这些通信kernel驻留的时间总量p50/p90=435.46/566.88ms，但最长连续窗仅10.16/13.04ms；按每块2.33ms整段计算，可容纳32expert块数p50=112（需41块）。因此**总时间有分段预取空间，但一次性约95ms预取塞不进典型单窗**。统计包括所有代；驻留轮询不等于NVLink正在传payload，且没有NVLink硬件流量计数。总量和整块槽位未证明每层权重能赶在首次使用之前，不能直接宣称B2可行或已隐藏95ms成本。需由M2检验逐层截止时间、预测何时可得、S切换、启动第一层、碎片化及缓存摊销。

## #6：每卡显存余量

[memory-headroom.json](memory-headroom.json) 使用原fixed2 soak和burst采样最大值，公版仅有burst；总显存由同机 `hardware.csv` 记录。8卡总显存各97871MiB。不会用平均或空载数替代峰值。

| GPU/DP | fixed2峰值MiB | 余量MiB | 可存24MiB+scales expert数 |
|---:|---:|---:|---:|
| 0 | 85456 | 12415 | 517 |
| 1 | 85706 | 12165 | 506 |
| 2 | 84442 | 13429 | 559 |
| 3 | 86366 | 11505 | 479 |
| 4 | 82316 | 15555 | 647 |
| 5 | 85866 | 12005 | 500 |
| 6 | 84478 | 13393 | 557 |
| 7 | 85450 | 12421 | 517 |

最小余量11.24GiB，能容纳B2约4.5GB，也能容纳4.5GiB。把一个owner的41×32expert均摊7卡约4.39GiB/卡（约4.72GB），若每层都按5/5/5/5/4/4/4固定分，最大帮手需4.80GiB+scales，仍能装。必须明确GB/GiB与分法；这只证明weights存储空间，不保证新activation、传输暂存、GEMM workspace和allocator余量足够。

## 复现、数据资格与提交内容

两个计划原文、实际运行脚本、hook快照、完整v7正式诊断行数、请求/backlog、server日志、monitor及权重微基准的样本均由 `artifact-index.json` 索引原始/存储SHA256。gzip重新压缩保留逐字节的解压数据，不要求压缩文件SHA相同。超过观察开销门槛的版本只用于诊断，不混入正式#4。

```bash
python tools/analyze_soak_stationarity.py --root PROJECT --output OUT/soak-stationarity.json
python tools/analyze_migration_capacity.py --chain validation/agentx/2026-10-05/async-hardening-a/fixed2/chain.json.gz --sqlite ORIGINAL_FIXED2_SQLITE --output OUT --arm fixed2
# 同样对lane运行；SQLite哈希必须匹配chain.trace_sha256。
python tools/analyze_m1_auxiliary.py --root PROJECT --hardware OUT/raw/hardware.csv --sqlite ORIGINAL_FIXED2_SQLITE --output OUT
python tools/analyze_expert_row_capture.py --capture OUT/raw/expert-on-v7 --off OUT/raw/expert-off-v4 --cost-table validation/agentx/2026-10-05/async-hardening-a/attention-cost.json --output OUT/forward-rows.json.gz
python tools/merge_weight_fetch_reports.py --raw OUT/raw --audit OUT/weight-fetch-environment-audit.json --output OUT/weight-fetch.json.gz
python tools/analyze_expert_row_variation.py --raw RUNTIME_M1_ROOT --output OUT/expert-row-variation.json
python tools/archive_m1_inputs.py --raw RUNTIME_M1_ROOT --root PROJECT --output OUT
python -m pytest -q tests/unit
# GPU重测仅在检查冻结配置及GPU空闲后运行，使用独立run-id：
python tools/run_expert_row_capture.py --root PROJECT --arm on --run-id UNIQUE
```

#4只检查输入top-k histogram守恒，不冒充模型输出逐位一致验证；不增加新模型逻辑。GPU histogram与torch bincount对照已覆盖0/6/17700/24576项且完全一致。阶段A SQLite保留在runtime缓存（约GiB），链与kernel源SHA已归档；未复制大型SQLite到git。

## 原计划第四节：交复核的五个回答

1. **帮手容量能否覆盖？** fixed2 Σidle/D p50下界0.813、含非活跃3.071；完整覆盖45.9%→70.2%的正D层，需求时间覆盖60.3%→78.7%。多数层有空间，不能认为所有层都可覆盖；活跃帮手本身也常有blocked工作。
2. **三个新上限多少？** fixed2完全移走p50 **8.38%**；容量受限下界 **4.08%**、含非活跃 **6.60%**；只调整顺序 **3.53%**。相应均值7.50%/4.47%/5.96%/3.08%。都未扣迁移成本，不是实测加速。
3. **AgentX64的S能持续多久？** 0.375档run p50/p90 **10/16** 个forward、同S **90.91%**；0.5档 **3/12**、同S **81.50%**。0.5有8个众数不确定，去掉这些点并断开间隙后p50/p90仍3/12。这里只是两次冻结回放的诊断分布，不是B2可行性保证。
4. **带负载拉取的带宽与干扰？** dispatch/combine并发时，2–32expert一个帮手约132–212GB/s；8expert约1.06ms、协议+20.36%，32expert约3.80ms、协议+82.13%。7帮手分摊32expert约193GB/s/4.17ms、协议+84.48%。B1不能按免费重叠估计；B2分摊41层约95.4ms需分段和lookahead，不是一段无dispatch窗口。
5. **显存能否放B2？** 能，最小11.24GiB余量覆盖约4.5GB/帮手；实际均摊4.39GiB、固定每层分法最大4.80GiB也能放。尚未计activation/staging/workspace，不能据此推出运行时安全或性能收益。

# Hopper source-wave scale stride 修复

SGLang `fc937322e` 修复了分组 W13 输入 scale 和 pooled W2 activation scale 的列跨度。原实现从整池 `[scale_columns, total_rows]` 沿行切片，2-source 的列跨度仍为 `total_rows`，触发 DeepGEMM 的隐式 FP32 copy。新实现将同一分配按组划分为互不重叠的连续区间，得到 `[wave_rows, scale_columns]`、stride `(1, wave_rows)` 的视图。

无额外分配、GPU kernel 或设备同步。full-wave 的布局不变；池内存仍由原有 epoch-drained 屏障保护，可在不同 forward 间切换 8/4/2-source。Blackwell 的输入 scale 路径未改动。本次覆盖 pooled 与非 pooled Hopper 输入，以及 pooled activation 输出。

## 验证

H20×8；沿用 source-waves DeepEP overlay，无需重新编译。三个有限测试均 PASS：

| 测试 | rank-generation | 检查 |
|---|---:|---|
| 双槽、变化路由、小输入 | 144 | 全空、部分 source 空闲、重复 destination、容量变化、独立 FP32 oracle |
| 单槽、4096→2048 token/卡 | 48 | 大 shape、原生 kernel trace、full-wave 数值参照 |
| packed/scratch 复用均关闭 | 144 | 变化路由和独立 FP32 oracle |

8/4/2-source 的 224 次成对比较全部逐位一致。288 个独立 oracle 检查通过，最大 NRMSE 0.0235393，最小 cosine 0.999723；allocator retry 均为 0。实际 1,568 次 W13/W2 调用的 scale 经 DeepGEMM `get_mn_major_tma_aligned_tensor` 后指针全部不变，stride 均正确。

rank 0 的原生 trace 捕获 28 次 GEMM：GEMM 范围内 copy 为 0，FP32 同类型 copy 和 FP32 transpose kernel 均为 0。14 次 int32 psum 元数据 copy 仍存在；8 次数值比较用 BF16→FP32 转换不属于 scale 重排。

上一轮服务 trace 中，2-source 每层有 4 次输入 scale copy 和 4 次 activation scale copy，时长总和约 0.284 ms。此次确认去除了该机制，**未测端到端加速，也不能把 kernel 时长总和直接当成 forward 节省时间**。

## 重放与交接

完整命令在 `commands.json`；重放时更换输出路径。原始数值结果、每次 scale 检查和日志见 `artifacts/`，源代码与 overlay 指纹见 `provenance.json`。原生 trace 留在 runtime cache，其路径和 SHA 在 `artifacts/summary.json`。

```bash
python3 validation/agentx/2026-10-04/scale-stride/summarize.py \
  .runtime-cache/h20/scale-stride-20261004
```

后续正式 64 请求对比应使用修复后的 SGLang 完整 SHA，保持 `--source-wave-size 2`，以及既有 `--async-gemm`、M hint off、78 SM、普通 input/return、source-waves overlay。新增的 full-wave return 门控将单独提交，不影响此修复的基准点。公版融合开关、3 对正式 A/B 和 10K 请求 trace 按计划由用户运行。

# Optional core timeline support

仅保留 SGLang 核心路径使用的 `moe_timeline.py`。prepared service、native metadata/submit、resident routing 等实验模块保存在 `deferred/extended-runtime`。

开发阶段的采集模式、事件语义、测量边界与实现顺序见 [Profiler 与 Benchmark 设计](../docs/PROFILING_BENCHMARKS.md)。P0 已提供 [实验记录和离线分析入口](../benchmarks/README.md)；细粒度 timeline 扩展仍在后续阶段。

当前 event 指标是 rank 内的时间区间，包含调度与资源等待。`critical_path_ms` 是 `rank_local_output_latency_ms` 的兼容别名，不表示分布式关键路径；`overlap` 是 `envelope_overlap` 的兼容别名，不表示有效 kernel 重叠。`output_to_epoch_drained_ms` 只有显式采集 `epoch_drained` 才有值。逻辑 payload 速率的新字段 `logical_payload_GB_per_s` 单位为十进制 GB/s，不代表物理链路带宽。

[H20 实测资格报告](../validation/measurement/2026-10-01/README.md)记录了合成 CUDA 图与 Nsight 的边界交叉检查及五对单层 A/A 实验。实际 MoE 分阶段归因、producer readiness 与 profiler 开销尚未完成资格验证。

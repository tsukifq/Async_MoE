# Async_MoE v0

v0 保存 2026-12-02 封存的 H20 DeepEP v1 运行版本。八卡公版 `P0`、八卡纯异步 `L2-4s` 和四卡带固定冗余专家的 `rawopt` 使用各自冻结的 SGLang 和 DeepEP 组合。

| 模式 | 本标签内的运行源码 |
|---|---|
| EP8 公版 | [P0 SGLang](tree/.runtime-cache/h20/prefill-e2e-bench-20261015/prefill-extra-decode-20261021-v1/P0/python/sglang) |
| EP8 异步 | [L2-4s SGLang](tree/.runtime-cache/h20/prefill-e2e-bench-20261015/prefill-extra-decode-20261021-v1/L2-4s/python/sglang) · [已部署的 DeepEP](tree/.runtime-cache/h20/dynamic-pair-control-cost-20261012/row-source-return-parallel-v1/host-build/runtime/deps/deep_ep) |
| EP4 异步加冗余专家 | [rawopt 运行源码](tree/.runtime-cache/h20/async-raw-ctxfix-20261031/service-v2/C-b0-4-rawopt/source/python) · [专家布局](tree/.runtime-cache/h20/async-raw-ctxfix-20261031/service-v2/inputs/layout.json) · [启动器](tree/.runtime-cache/h20/async-raw-ctxfix-20261031/repo/tools/async_stage_ledger/run_service.py) |

`tree/` 中的运行文件从已核验的封存包逐项提取，路径相对于归档时的项目根目录。[运行清单](RUNNABLE_CORE.json) 记录了配置校验值、启动参数、模型、宿主环境和外部依赖。[EP8 服务命令](tree/project-management/deployment/runnable-core-20261104-213333) 记录了原机器上的挂载和环境变量。[退役源码](retired-source) 另存了 H20 来源回传实现的 DeepEP 和 SGLang 两份完整 Git 源码快照。

### 恢复原 H20 环境

原始 `runtime.tar.gz` 保存在 H20 项目的 `project-management/archives/deepep-v1-20261202/`。在该目录执行 `sha256sum -c SHA256SUMS`；通过后按 [恢复说明](archive/README.txt) 解包到空目录。完整复跑还需要 [库存](archive/inventory.json) 登记的模型、虚拟环境和共享运行库。其他机器需要按运行清单重新映射路径。

源码快照可独立校验。在本目录执行：

```bash
(cd retired-source && sha256sum -c SHA256SUMS)
```

# Async_MoE v1

v1 对应 2026-12-02 的 H20 DeepEP v2.1 direct 发布。EP4 采用 FlashInfer 确定性 top-k。EP8 采用按目标卡紧凑搬入、映射回传和单来源直写。两套目录分别保留发布时的 DeepEP、SGLang Python 包、原生扩展、专家映射、启动器和算子验收结果。

| 目录 | 卡数 | 服务模式 |
|---|---:|---|
| [ep4](ep4/README.md) | 4 | 公版 `public`、纯异步 `async`、异步加冗余专家 `rawopt` |
| [ep8](ep8/README.md) | 8 | 公版 `public`、纯异步 `async`、异步加冗余专家 `rawopt` |

在匹配的 H20 SGLang 容器中挂载本目录和模型（默认路径 `/model`），沿用发布时的 JIT 缓存。以下命令均从本目录运行：

```bash
(cd ep4 && sha256sum --quiet -c FILES.sha256 && sha256sum --quiet -c SHA256SUMS)
(cd ep8 && sha256sum --quiet -c FILES.sha256)
bash ep4/launch.sh async
```

八卡使用 `bash ep8/launch.sh async`。同拓扑公版对照把模式改为 `public`。历史镜像摘要见 [EP8 验收记录](ep8/validation/transport.json)。

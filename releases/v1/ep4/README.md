# H20 EP4 版 DeepEP v2 与 FlashInfer 确定性 top-k

此发布用于四张 H20 上的 DeepSeek-V4-Flash-FP8。主机归档位于 `~/Async_MoE/project-management/deployment/h20-v2-ep4-current`，已有专用容器内位于 `/run/r2/h20-v2-ep4-current`。两个目录均含完整 SGLang 源码、DeepEP 原生扩展、EP4 返回与提交库、R2 专家位置表以及校验清单。

## 启动

在已分配四卡的容器内运行以下命令。实测镜像 ID 为 `sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152`，模型挂载在 `/model`，Python 环境位于 `/opt/sglang`。JIT 缓存需要可写。

```bash
cd /run/r2/h20-v2-ep4-current
export XDG_CACHE_HOME=/run/r2/home/.cache
bash launch.sh async
```

每次启动传入一个模式。所有模式默认使用 FlashInfer 0.7.2 的 fused top-k，并同时启用 deterministic 和 small-index tie-break。以 `bash launch.sh public` 启动公版同步 DeepEP v2，以 `bash launch.sh async` 启动异步 FFN。需要复现本地稳定 C4 的有符号零和 NaN 行为时，使用 `bash launch-stable-c4.sh <模式>`。

| 模式 | FFN 与专家路由 |
|---|---|
| `public` | 公版同步 DeepEP v2/direct，沿用公版加权顺序 |
| `matched` | 同步 DeepEP v2/direct，使用与异步版相同的 W2 后加权 |
| `async` | 异步多流 FFN，保留原专家路由 |
| `public-eplb` | 公版同步 FFN 与固定 R2 专家位置表 |
| `static` | 异步 FFN 与静态冗余专家映射 |
| `rawopt` | 异步 FFN 与基于实际工作量的冗余专家分流 |

`launch-stable-c4.sh` 设置 `SGLANG_DSV4_STABLE_C4_TOPK=1`。Hopper 的原生 C4 indexer 采用稳定阈值、同分优先低逻辑位置，并按逻辑位置输出选中项。FFN 和专家映射由上述服务模式决定。端口默认 30080，可用 `H20_PORT` 修改。模型目录可用 `H20_MODEL_PATH` 修改。

## 分流账本

采集 `rawopt` 的账本时，给服务设置 `SGLANG_DEEPEP_V2_LEDGER_DIR` 指向一个已有的可写实验目录。测量后在该目录创建 `snapshot-request`，访问服务的 `/server_info`。各 rank 会写入 `snapshot-0.json` 至 `snapshot-3.json`。结束采集时移除标记文件。正常运行可省略该环境变量。

## 核验范围

在相同固定几何下，FlashInfer 和稳定 C4 在四条真实请求上得到相同的贪心输出、已采样的 logprob 和有序 top-5。FlashInfer 在遇到截止位置的异号零或 NaN 时可选择不同的下标。

此前的稳定 C4 基准使用同一模型和 EP4 代码。四个固定的真实长请求分别路由到 rank 0–3，prompt 长 43,338–62,528，均先预热原始前缀。稳定选择器下，`matched` 与 `async` 的路由、缓存命中和 prefill 分块一致。四个 rank 的贪心输出、采样的输入尾部与两步输出 token logprob，以及输入和输出的有序 Top-5，逐项精确一致。逐请求比较及对应清单见 `validation/`。

独立 CPU oracle 对四组形状各检查八行，覆盖 k=17、512、1024 与最大宽度 16,385。H20 上验证了相同输入的物理页索引、可选逻辑索引、并列值、NaN、有符号零和短行填充。需要复验算子时，可在已分配的 H20 容器内执行 `PYTHONPATH="$PWD/python:$PWD/DeepEP" /opt/sglang/bin/python verify_stable_c4.py --device cuda`。

完整包内运行 `sha256sum -c FILES.sha256` 可逐个核验发布文件。`SHA256SUMS` 核验入口、说明、验证证据和完整清单。macOS 精简副本包含同一组入口与清单，可用 `shasum -a 256 -c SHA256SUMS` 核验。原稳定 C4 候选与其历史发布的运行文件哈希关系见 `validation/PROMOTION.json`。

# Async_MoE v1.5

v1.5 对应 DeepEP 2.6.0（`091d508330867de3e77c00c2c1afda14bb6e1219`）和 DeepJIT（`18fe520b0473fc45d32d2f0e86923da707de19ab`）。H20 EP4、EP8 在 2026-12-07 接通异步 FFN；本标签收录 12 月 8 日的 W2 前加权精度修正。同步和异步模式都使用 256 个主专家，冗余专家数为零。

[CUDA 实现](DeepEP-091d508/csrc/async_moe) 按来源就绪调度计算和回传。[AsyncEPBuffer](DeepEP-091d508/deep_ep/buffers/async_ffn.py) 与上游 EPBuffer 共用 NCCL context 和注册窗口。已部署的 EP4、EP8 运行文件和原生扩展均随此标签保存。

### 源码与验证

在本目录执行以下命令。重建目标必须是尚不存在的目录。`prepare.sh` 使用标签内的两份上游源码包、[v1 发布](../v1) 和三份项目补丁。

```bash
sha256sum --quiet -c sources/release.sha256
bash sources/prepare.sh /tmp/async-moe-v1.5-sources
python3 validation/check_results.py
```

复核脚本比较 176 份已记录的算子输出摘要，并核对服务测试记录。另一次 43 层整模回放比较了 1,312 个请求的完整词表，169,615,360 个 FP32 logits 逐字节一致。[整模比较](validation/precision/full43/exact-parity.json) · [EP4 四层比较](validation/precision/operator-ep4/operator-comparison.json) · [EP8 四层比较](validation/precision/operator-ep8/operator-comparison.json)

### H20 服务

启动器要求可用的 SGLang 镜像 `sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152`、DeepSeek-V4-Flash-FP8 模型，以及本目录下的 `toolchain/cuda-13.4`、`toolchain/nvidia/nccl` 和 `toolchain/elfutils`。已验证的版本为 CUDA Toolkit 13.4.92 和 NCCL 2.32.3。原 H20 上可从 `project-management/workspaces/deepep26-async/toolchain/` 复制该工具链到本目录，例如：

```bash
cp -a --reflink=auto ~/Async_MoE/project-management/workspaces/deepep26-async/toolchain .
bash launch.sh 4 async
```

八卡使用 `bash launch.sh 8 async`。同步对照把模式改为 `public`。模型默认位于 `~/models/DeepSeek-V4-Flash-FP8`。设置 `H20_MODEL_PATH`、`H20_GPU_DEVICES` 或 `H20_PORT` 可以覆盖模型路径、设备和服务端口。

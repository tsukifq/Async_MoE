# H20 EP8 的紧凑搬入、映射回传和单来源直写

H20 上的版本目录为 `~/Async_MoE/project-management/deployment/h20-v2-ep8-slot-20261202`。将它挂入原 H20 SGLang 镜像、沿用原来的 `/model` 和 JIT 缓存挂载后，`bash launch.sh async` 启动 32 专家/rank 异步 FFN，`bash launch.sh rawopt` 启动 32 主专家加 2 副本/rank，`bash launch.sh public` 启动公版 DeepEP v2 对照。三个入口共用 FlashInfer 确定性 top-k。补丁相对于八卡 S-M6 的旧 release。

多来源 prefill 按目的卡保存每个收到的 token 的一份 FP8 激活和 scale。每条专家路由保留自己的行映射和权重。两个 FFN 计算流共用八个逻辑 slot，各 slot 的 W2 输出保留至本轮映射回传读完。每个来源独立取得自己的回传完成信号。单来源 prefill 在八个物理 rank 的批次计数只含一个非零项、且匹配本 rank 输入时，直接写入已预热的 BM64 专家输入。权重仍在 W2 之后应用。接收侧每条来源 lane 达到 256 个 token 时使用 4 个 CTA 合作搬入。用 `ASYNCEP_FFN_SINGLE_SOURCE_SLOT=0` 可以单独关闭直写。

## 算子对照

在一台八卡 H20 上，用旧 EP8 release 和当前 release 分别运行 `verify_slot_transport.py`。在同一输出目录先运行 `legacy`，再运行 `compact`，每个版本从对应的 `h20.env` 启动，校验脚本使用该版本的原生扩展。以下为单个版本的运行方式，`MODE` 取 `legacy` 或 `compact`，`EXPERTS` 取 32 或 34。

```bash
source "$ASYNC_MOE_V2_ROOT/h20.env"
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export NCCL_BUFFSIZE=1048576 NCCL_MAX_CTAS=8 OMP_NUM_THREADS=2 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
torchrun --master-addr=127.0.0.1 --master-port=29673 --nproc-per-node=8 \
    "$CHECK_SCRIPT" "$MODE" "$EXPERTS" "$RESULT_DIR" --capacity 4096
```

用例使用合成 FP8 权重和固定物理专家路由，实际执行 DeepEP dispatch、两次 DeepGEMM、SiLU 与量化、映射回传和源端归并。12 轮连续提交共用三个控制 bank，涵盖冷启动、多来源、每个 rank 单独作为来源、空来源和 4,096 token 单来源满容量。E34 用已知的接收行数初始化工作计数，检查所有任务完成后回到零。每个非空结果按完整 BF16 字节与旧版比对。模型服务的 prefix-cache 命中、路由器的改派比例、模型 logprob 和端到端吞吐需要在服务回放中测量。

验证报告记录原生库、专家布局、回归脚本和输出摘要的 SHA256。

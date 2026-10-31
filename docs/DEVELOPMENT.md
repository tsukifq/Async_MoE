# Git 与核心检查

## GitHub 开发入口

本 GitHub 仓库以 `main` 为新主线。克隆后从 `main` 创建功能分支，向 GitHub `origin` 推送：

```bash
git clone --recurse-submodules https://github.com/tsukifq/Async_MoE.git
cd Async_MoE
git switch -c feature/short-name
```

首次快照来源和服务器完整历史的位置见 [归档说明](../ARCHIVE.md)。
下文的 `engineering` 和本机裸仓库路径描述的是原 H20 工作区，不是新克隆的 GitHub 仓库。

## 原 H20 工作区约定

日常主线为 `engineering`，`origin` 是本机裸仓库 `/home/o_qinjin/git/Async_MoE.git`。`deferred/extended-runtime` 保存此次精简前的扩展实现；历史分支不删除。

```bash
git switch engineering
git switch -c feature/short-name
git submodule update --init --recursive
python tools/check.py
# 只提交本次工程改动
git add <本次文件>
git commit -m "说明本次改动"
git push -u origin HEAD
```

组件版本只由 Git submodule 指针管理。先保存并推送子模块提交，再提交外层指针。切换到其他外层分支后，需要重新运行 `git submodule update --init --recursive`。

提交作者信息使用开发者自己的 `git config user.name/user.email`。自动整理提交使用 `Codex <codex@local>`，不改动开发者身份配置。本机 origin 不代替异机备份，也不会自动发布到 GitHub。

## 日常 CPU 与证据检查

```bash
python -m pip install -r requirements-dev.txt
python tools/check.py
python tools/verify_baseline.py
```

默认 CI 仍只有一个 CPU 任务，运行核心协议与 benchmark 测量契约检查。历史收益复算不运行 GPU，独立于日常 CI。

Profiler、分层 benchmark 和性能回归工具的方案见 [开发测量设计](PROFILING_BENCHMARKS.md)。P0 的实验记录、rank 聚合、离线比较和服务 off/trace 模式已实现，命令见 [benchmark 使用说明](../benchmarks/README.md)。

## Layout kernel 检查

安装 PyTorch/Triton 的环境可以执行实际 kernel 的 CPU interpreter：

```bash
python tools/check_layout.py
# 当前机器可使用
/home/o_qinjin/.venvs/llm-base/bin/python tools/check_layout.py
```

## B200 单层重测入口

在匹配的独立 B200 环境构建 DeepEP、DeepGEMM 与 SGLang 后，两个 arm 使用相同参数、同一张量/路由 seed，仅改变 rank-merge 开关。下面固定完整 4-source wave：

```bash
SGLANG_DEEPEP_STREAMING_WAVE_SIZE=4 SGLANG_DEEPEP_STREAMING_RANK_MERGE=0 \
  python benchmarks/async_deepep/fp8_streaming_layer_smoke.py \
  --output .runtime-cache/wave4.json --world-size 4 --tokens 512 --max-tokens 1024 \
  --hidden 7168 --intermediate 2048 --iterations 16 --warmup-iterations 6 --weight-format mxfp4

SGLANG_DEEPEP_STREAMING_WAVE_SIZE=4 SGLANG_DEEPEP_STREAMING_RANK_MERGE=1 \
  python benchmarks/async_deepep/fp8_streaming_layer_smoke.py \
  --output .runtime-cache/rank-merge.json --world-size 4 --tokens 512 --max-tokens 1024 \
  --hidden 7168 --intermediate 2048 --iterations 16 --warmup-iterations 6 --weight-format mxfp4
```

256/512/1024 token 点都应按相同条件重复。完整 rank-merge wave 配置为 wave_size=world_size；旧的 EP8 分裂 wave compact-scale 布局不在此次基线资格内。源码构建、数值验证、warmup 和真实服务对照都需要单独完成，不能用历史数据替代。

收益口径和 H20 限制见 [核心基线](BASELINE.md)。

## H20 测试分支

`feature/h20-validation` 提供 Hopper FP8 rank merge 和手动 GPU 检查。配置、修复和 2026-10-01 的实测见 [H20 测试记录](H20.md)。CI 仍只执行核心 CPU UT；切换分支后更新子模块指针，未发布的 SGLang 提交由本机镜像仓库保存。

Async_MoE · DeepEP v1 · H20 · 2026-12-02

在本目录运行 sha256sum -c SHA256SUMS。inventory.json 记录收录范围、Git HEAD、符号链接及共享依赖。
恢复到单独的空目录：tar -xzf runtime.tar.gz -C /path/to/empty-directory
成员路径保留原机器的 home/ 或 data/ 前缀。移机复现时，按库存恢复环境和模型挂载，核对绝对路径。

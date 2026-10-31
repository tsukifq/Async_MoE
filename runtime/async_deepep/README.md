# Core Async DeepEP helpers

- `protocol.py`、`generation.py`、`layer.py`、`wavefront.py`：协议状态与确定性时序模型。
- `lane_gemm.py`、`streaming_layer.py`：source-lane FFN 提交和 source-local completion 适配。
- `csrc/`：核心 CUDA 编译检查与独立 litmus。

实际 owner-rank layout 转换和 grouped FFN 位于 SGLang 子模块。版本与核验记录见 [核心基线](../../docs/BASELINE.md)。

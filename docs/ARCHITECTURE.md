# Core architecture

SGLang 服务入口：`srt/layers/moe/fused_moe_triton/layer.py`。核心 FFN 入口：`srt/layers/moe/deepep_streaming.py`；owner-rank layout/pack/scatter：`deepep_streaming_kernels.py`。

```text
source attention → DeepEP source-lane dispatch → pack_done_seq
                 → expert layout / pack → W13 → activation → W2
                 → weighted scatter → lane return → source reduce
```

source-lane dispatch 不要求 destination 的总输入已完整。FFN 只消费对应 lane/wave 已完整发布的数据。rank merge 将同 owner expert 的多 source 行合成一次 grouped FFN，随后恢复 lane order；完整 wave 仍需等所有成员 lane ready。

DeepEP 协议位于 `deep_ep/include/deep_ep/common/streaming.cuh`，kernels 位于 `deep_ep/include/deep_ep/impls/`，Python 生命周期入口位于 `deep_ep/buffers/elastic.py`。

`runtime/async_deepep/` 只保留协议模型、generation/ACK、source-local completion 和 FFN 适配。weight fetch、迁移规划及 host submit 优化留在 deferred 分支。

必须保持 matching-generation acquire、source ACK、输出依赖和 epoch drain。减少开销不能通过删除这些依赖完成。source 输出就绪与 allocator drain 是不同事件；同步 fallback 不与异步 epoch 混用。

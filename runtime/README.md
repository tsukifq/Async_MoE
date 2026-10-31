# Core runtime helpers

`async_deepep/` 保留 source-lane 协议、generation/ACK、生命周期模型、FFN 适配和 CUDA litmus。通信、layout 转换和服务集成直接维护在 `third_party/`。

prepared/native submit、weight fetch 和迁移规划保存在 `deferred/extended-runtime`。本主线不导入这些模块。

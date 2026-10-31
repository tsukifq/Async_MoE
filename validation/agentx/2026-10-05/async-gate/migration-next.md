# 门槛后的迁移实验入口

本文件只定义下一阶段的可测方案；当前 gate 不启用权重 fetch 或迁移。固定 2-source 的 formal revision/overlay 为对照，lane 另列开关。D0 不作为迁移前置优化。

## 显存与候选工作

`migration-preflight.json` 从模型 safetensors header 读取实际形状，不加载权重：每个 routed expert 的 W1/W3/W2 FP8 权重共 24 MiB，磁盘 FP32 scale 共 6 KiB。SGLang 的运行时 scale packing/padding 仍须实际盘点。

每个 EP owner 有 32 experts，一层完整权重为 768 MiB；两个层窗口双缓冲至少 1.5 GiB。复制同一 owner 的全部 43 层需要 32.25 GiB 加 scales，不适合作为当前模型服务的默认方案。先根据 burst/soak 的每卡峰值留出余量，再决定缓冲预算；不得用空载显存或平均显存确定容量。

下一阶段先测试单 owner、单 helper、固定一个早到 source 组。迁移指标使用 slow-source GPU 上不含 S 的组 GEMM，并同时查看 helper 的实测工作时间链。只按 S 的可移走时间选择 helper，会把瓶颈转移到另一张 GPU。预测 S 可使用已有独立公版 attention 成本表，但不得将预测命中率当作收益。

## 初始数据路径

1. 模型加载阶段发布不可变 expert weight 和 scale 的只读访问描述；注册及设备映射不进入 forward 热路径。
2. 为下一层提前 fetch S owner 的候选权重至有限、预分配的 helper 缓冲；使用 layer/expert/layout/version key 和 GPU 完成事件保护复用。先测完整 owner 与 expert 子集两种 fetch 粒度。
3. 早到组 ingress ready 后，将其 S-owned expert 行交给 helper。保持原 FP8 payload、scale、token/source/expert mapping 和 top-k 权重；独立检查输入搬运和重排成本。
4. helper 运行原 W13/activation/W2。结果回到原 owner 的对应 source 输出区域，之后仍由原 owner 执行已有 return；保持 source reduce 的 owner 顺序和加权次数，避免改变累加顺序。
5. ready、return/ACK、source output-ready 与 allocator drain 分别建依赖。helper 读完前不能 release 原 ingress；消费者等待实际输出事件并 record_stream；空 source/空迁移仍须完成协议。

DeepEP 现有 Engram 接口用于 KV/CPU storage fetch，其条目布局、注册窗口和 scale 处理不能直接视为已支持 FP8 expert 权重。运输方案需要独立验证，不在当前 gate 中合入。

## 先做的 microbenchmark

固定 H20 EP8、H=4096、I=2048、FP8 expert weights、原 grouped GEMM 和 source 映射，分别记录：

- 冷 fetch 与命中后的 fetch，1/2/8/32 experts；完整 W13/W2 和对应 scale，报告真实字节与 GPU 执行区间。
- 单 fetch、多 helper 并发，以及与 attention/GEMM 并发；同时报告远端 owner attention 延迟，防止把读权重干扰漏出测量边界。
- ingress ready → input ready → weight ready → W13/W2 → result returned → source reduce 的完整链。每项允许重叠，不把各阶段耗时简单相加。
- 无迁移、仅 fetch、fetch+迁移三臂；warm cache 与 cold cache 分开。容量固定，记录每卡峰值显存、allocator retry 和 host waits。
- 全元素/逐位对照原 fixed2 与 full-wave，并用独立 FP32 oracle；覆盖空 source、路由变化、缓冲轮换、权重 key 变化和跨 stream 消费。

microbenchmark 通过后再比较 AgentX64 的 0.375/0.5，以及 0.25、wide-long burst、单请求回退；迁移与 lane 分别作为开关。理论 9.2% 只表示旧错峰数据的乐观空间，验收使用实际完整请求延迟和冻结的配对重复块。
